#include "live_policy_ingest.h"
#include "live_policy.h"
#include "live_policy_migrate.h"
#include "calibration.h"
#include "plan_cache.h"
#include "sha256.h"
#include "v2/manifest.h"

#include <nlohmann/json.hpp>
#include <algorithm>
#include <cerrno>
#include <fcntl.h>
#include <fstream>
#include <optional>
#include <regex>
#include <set>
#include <sstream>
#include <stdexcept>
#include <sys/file.h>
#include <unistd.h>

namespace bc::serving {
namespace {
using Json = nlohmann::json;
namespace fs = std::filesystem;
constexpr const char* kMarker = "RHP16_CALIBRATION_JSON ";
constexpr uint64_t kMaxExact = (uint64_t(1) << 53) - 1;
const std::set<std::string> kMeasurements = {
    "txn_p50_ns", "txn_p95_ns", "copy_bytes_per_s", "heat_gap_max_ns", "heat_watermarked",
    "hot_set_k", "marginal_error_ppm", "marginal_observations",
    "drift_half_life_observations", "observation_rate_per_s",
    "tail_share_gain_ppm", "tail_lane_service_ns_per_s",
    "tail_lane_row_ns", "lane_lost_ns", "effect_rows_per_s",
    "effect_noise_max_ns", "effect_row_noise_ns", "effect_window_noise_ladder", "abort_quiescent_ns"
};
[[noreturn]] void invalid(const std::string& message) {
    throw std::runtime_error("calibration-ingest: " + message);
}
std::string read_text(const fs::path& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) invalid("cannot read " + path.string());
    std::ostringstream out;
    out << in.rdbuf();
    if (!in.eof() && in.fail()) invalid("read failed: " + path.string());
    return out.str();
}
void check_record(const Json& row, const std::string& key,
                  const std::string& layout, const std::string& objective) {
    if (!row.is_object() || row.size() != 7)
        invalid("record must contain exactly plan_cache_key, layout, objective, seeded, evidence, measurements, absent");
    for (const auto& name : {"plan_cache_key", "layout", "objective", "seeded", "evidence"})
        if (!row.contains(name) || !row.at(name).is_string() ||
            row.at(name).get<std::string>().empty())
            invalid(std::string("missing or invalid ") + name);
    if (row.at("plan_cache_key") != key || row.at("layout") != layout ||
        row.at("objective") != objective)
        invalid("plan key/layout/objective mismatch with the verified manifest");
    const std::string date = row.at("seeded").get<std::string>();
    if (!std::regex_match(date, std::regex("[0-9]{4}-[0-9]{2}-[0-9]{2}")))
        invalid("seeded must be a YYYY-MM-DD UTC date");
    if (!row.at("measurements").is_object() || !row.at("absent").is_object())
        invalid("measurements and absent must be objects");
    for (auto it = row.at("measurements").begin(); it != row.at("measurements").end(); ++it) {
        if(it.key()=="effect_window_noise_ladder") {
            const Json& ladder=it.value();
            if(!ladder.is_array() || ladder.size()<3)
                invalid("invalid measured window noise ladder");
            uint64_t previous=0;
            for(const auto& pair:ladder) {
                if(!pair.is_array() || pair.size()!=2 ||
                   !pair[0].is_number_unsigned() || !pair[1].is_number_unsigned() ||
                   pair[0].get<uint64_t>()<=previous ||
                   pair[0].get<uint64_t>()>kMaxExact || pair[1].get<uint64_t>()>kMaxExact)
                    invalid("invalid measured window noise ladder pair");
                previous=pair[0].get<uint64_t>();
            }
            continue;
        }
        if (!kMeasurements.count(it.key()) || !it.value().is_number_integer() ||
            (it.value().is_number_integer() && !it.value().is_number_unsigned() &&
             it.value().get<int64_t>() < 0) ||
            it.value().get<uint64_t>() > kMaxExact ||
            (it.value().get<uint64_t>() == 0 && it.key() != "lane_lost_ns" && it.key() != "heat_watermarked") ||
            (it.key() == "heat_watermarked" && it.value().get<uint64_t>() > 1))
            invalid("invalid measured quantity: " + it.key());
    }
    for (auto it = row.at("absent").begin(); it != row.at("absent").end(); ++it) {
        if (!kMeasurements.count(it.key()) || !it.value().is_string() ||
            it.value().get<std::string>().empty() ||
            row.at("measurements").contains(it.key()))
            invalid("invalid or contradictory absent reason: " + it.key());
    }
    for (const auto& field : kMeasurements)
        if (!row.at("measurements").contains(field) && !row.at("absent").contains(field))
            invalid("quantity omitted without an absent reason: " + field);
}
struct Lock {
    int fd = -1;
    explicit Lock(const fs::path& path) {
        fd = ::open(path.c_str(), O_CREAT | O_RDWR | O_CLOEXEC, 0600);
        if (fd < 0) invalid("cannot create cache lock " + path.string());
        if (::flock(fd, LOCK_EX) != 0) {
            ::close(fd);
            invalid("cannot lock calibration cache");
        }
    }
    ~Lock() { if (fd >= 0) { ::flock(fd, LOCK_UN); ::close(fd); } }
};
bool complete_record(const Json& record) {
    LivePolicyRecord probe;
    for (const char* part : {"costs", "priors"})
        if (record.contains(part)) probe.measurements.update(record.at(part));
    return live_policy_record_complete(probe);
}
// The parts of a record that one measurement owns: what moves into `history` when another takes its place.
const char* const kMeasurementParts[] = {"seeded", "evidence", "measured_under", "provenance", "costs", "costs_absent", "priors",
                                         "priors_absent"};
Json measurement_of(const Json& record) {
    Json out = Json::object();
    for (const char* k : kMeasurementParts)
        if (record.contains(k)) out[k] = record.at(k);
    return out;
}
} // namespace

LivePolicyTarget live_policy_target_from_manifest(const fs::path& manifest) {
    const auto loaded = v2::load_manifest(manifest, v2::PlanUse::serving);
    if (!loaded)
        invalid("strict v1 serving manifest rejected: " + v2::render_human("calibration-ingest", loaded.error()));
    const auto& m = loaded.value();
    // An engine-only manifest has no handoff, so it has no live policy to calibrate.
    if (!m.spec.handoff) invalid("manifest has no helper hand-off to calibrate");
    LivePolicyTarget target;
    target.plan_key = v2::plan_cache_key(m);
    target.layout = m.spec.intent.layout;
    target.objective = std::string(v2::kObjectiveNames[static_cast<size_t>(m.spec.intent.service.objective)]);
    if (target.plan_key.size() != 64) invalid("manifest has no measured plan-cache key");
    const Json raw = Json::parse(read_text(manifest));
    target.identity = policy_identity(raw.at("spec"));
    if (!m.spec.plan.engine_memory)
        invalid("manifest has no measured engine plan provenance");
    // Prefer the build's immutable source-slice identity when available.
    // Native release metadata is read-only; absence is recorded explicitly,
    // never replaced by a fabricated Git commit or an activation refusal.
    std::string revision = "unavailable";
    const fs::path home = raw.at("spec").at("processes").at("engine")
                             .at("runtime").at("radiance_home").get<std::string>();
    const fs::path build_metadata = home.parent_path() / "bigcherry-build-metadata-radiance.json";
    std::error_code ec;
    // Provenance enrichment must never turn a valid calibration observation
    // into an ingest failure just because optional build metadata is absent
    // or corrupt; the explicit "unavailable" value remains auditable.
    try {
        if (fs::is_regular_file(build_metadata, ec) &&
            fs::file_size(build_metadata, ec) < (1u << 20)) {
            const Json metadata = Json::parse(read_text(build_metadata), nullptr, false);
            if (metadata.is_object() && metadata.contains("source_slice_id") &&
                metadata.at("source_slice_id").is_string()) {
                const std::string slice = metadata.at("source_slice_id").get<std::string>();
                if (std::regex_match(slice, std::regex("[0-9a-f]{32}")))
                    revision = "source_slice:" + slice;
            }
        }
    } catch (const std::exception&) {
        revision = "unavailable";
    }
    target.provenance = LivePolicyProvenance{target.plan_key,
                                             m.spec.plan.engine_memory->engine_identity,
                                             revision,
                                             raw.at("metadata").at("instance_id").get<std::string>(),
                                             sha256_hex(raw.at("spec").at("facts").dump()),
                                             policy_measurement_conditions(raw.at("spec"))};
    return target;
}

void ingest_live_policy_record(const fs::path& log, const fs::path& cache,
                               const std::string& key, const std::string& layout,
                                const std::string& objective,
                               const Json& identity,
                               const LivePolicyProvenance& provenance) {
    if (log.empty() || cache.empty()) invalid("log and calibration cache are required");
    std::istringstream lines(read_text(log));
    std::string line;
    std::optional<std::string> payload;
    while (std::getline(lines, line)) {
        if (line.rfind(kMarker, 0) != 0) continue;
        if (payload) invalid("more than one calibration record in helper log");
        payload = line.substr(std::char_traits<char>::length(kMarker));
    }
    if (!payload) invalid("no settled calibration record in helper log");
    ingest_live_policy_marker(*payload, cache, key, layout, objective, identity, provenance);
}

void ingest_live_policy_marker(const std::string& payload, const fs::path& cache,
                               const std::string& key, const std::string& layout,
                               const std::string& objective,
                               const Json& identity,
                               const LivePolicyProvenance& provenance) {
    if (cache.empty()) invalid("calibration cache is required");
    const Json record = Json::parse(payload, nullptr, false);
    if (record.is_discarded()) invalid("malformed JSON record");
    check_record(record, key, layout, objective);
    if (!identity.is_object() || !identity.contains("engine_cards") || !identity.contains("helper_cards") || !identity.contains("model"))
        invalid("missing layout identity");
    if (!provenance.measured_under.is_object()) invalid("missing measurement conditions");
    if (provenance.source_revision.empty() || provenance.run_id.empty() || provenance.host_facts_digest.empty() ||
        provenance.source_plan_key.empty() || provenance.source_engine_build.empty())
        invalid("missing or invalid source plan, build, revision, run or host-facts provenance");

    Json fresh = {{"kind", "radiance.live_policy"}, {"layout", layout}, {"objective", objective},
                  {"seeded", record.at("seeded")}, {"evidence", record.at("evidence")}, {"identity", identity}};
    Json under = provenance.measured_under;
    fresh["measured_under"] = under;
    fresh["provenance"] = {{"measured_with", "stored plan " + provenance.source_plan_key + ", engine build " + provenance.source_engine_build},
                           {"source_plan_key", provenance.source_plan_key}, {"source_engine_build", provenance.source_engine_build},
                           {"source_revision", provenance.source_revision}, {"run_id", provenance.run_id},
                           {"host_facts_digest_text", provenance.host_facts_digest}};
    fresh["costs"] = Json::object();
    fresh["priors"] = Json::object();
    for (auto it = record.at("measurements").begin(); it != record.at("measurements").end(); ++it)
        fresh[live_policy_is_cost(it.key()) ? "costs" : "priors"][it.key()] = it.value();
    for (auto it = record.at("absent").begin(); it != record.at("absent").end(); ++it)
        fresh[live_policy_is_cost(it.key()) ? "costs_absent" : "priors_absent"][it.key()] = it.value();

    if (!cache.parent_path().empty() && !fs::exists(cache.parent_path()))
        invalid("calibration cache parent directory does not exist");
    Lock lock(cache.string() + ".lock");
    std::vector<Json> rows;
    if (fs::exists(cache)) {
        const std::string current = read_text(cache);
        if (!current.empty()) {
            // Fail closed on any malformed, duplicate or unconverted row: the store is rewritten whole.
            (void)read_live_policy_record(cache, identity);
            const Json root = toml_text_to_json(current, cache.string());
            for (auto it = root.begin(); it != root.end(); ++it)
                if (it.key() != "schema_version" && it.key() != "live_policy_record")
                    invalid("the store holds " + it.key() + ", which is not a live-policy record");
            if (root.contains("live_policy_record"))
                for (const Json& row : root.at("live_policy_record")) rows.push_back(row);
        }
    }
    const auto same = std::find_if(rows.begin(), rows.end(), [&](const Json& r) { return r.at("identity") == identity; });
    if (same == rows.end()) {
        rows.push_back(fresh);
    } else {
        Json history = same->contains("history") ? same->at("history") : Json::array();
        if (complete_record(*same) && !complete_record(fresh)) {
            history.push_back(measurement_of(fresh));
            (*same)["history"] = history;
        } else {
            history.push_back(measurement_of(*same));
            *same = fresh;
            (*same)["history"] = history;
        }
    }
    fs::path temp = cache.string() + ".tmp." + std::to_string(::getpid());
    try {
        {
            std::ofstream out(temp, std::ios::binary | std::ios::trunc);
            if (!out) invalid("cannot create temporary calibration file");
            out << live_policy_store_text(rows);
            out.flush();
            if (!out) invalid("cannot flush temporary calibration file");
        }
        // Validate the *whole* file using the same reader the next serving start uses.
        const auto ingested = read_live_policy_record(temp, identity);
        if (!ingested) invalid("read-back of ingested record failed");
        const int fd = ::open(temp.c_str(), O_RDONLY | O_CLOEXEC);
        if (fd < 0 || ::fsync(fd) != 0) {
            if (fd >= 0) ::close(fd);
            invalid("cannot sync calibration file");
        }
        ::close(fd);
        fs::rename(temp, cache); // single atomic replacement, never a partial TOML
        // Make directory entry durable as well as the synced TOML content.
        const fs::path parent = cache.parent_path().empty() ? fs::path(".") : cache.parent_path();
        const int directory = ::open(parent.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC);
        if (directory < 0 || ::fsync(directory) != 0) {
            if (directory >= 0) ::close(directory);
            invalid("cannot sync calibration cache directory");
        }
        ::close(directory);
    } catch (...) {
        std::error_code ec;
        fs::remove(temp, ec);
        throw;
    }
}
void seed_empty_calibration_store(const std::filesystem::path& store) {
    std::error_code ec;
    if (!std::filesystem::is_regular_file(store, ec) || std::filesystem::file_size(store, ec) != 0 || ec) return;
    std::ofstream out(store, std::ios::binary | std::ios::trunc);
    if (!out) throw std::runtime_error("cannot write the calibration store " + store.string());
    out << kEmptyCalibrationStore;
}

} // namespace bc::serving
