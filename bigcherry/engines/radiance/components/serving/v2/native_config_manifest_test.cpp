#include "engine_admission.h"
#include "manifest.h"
#include "native_config_snapshot.h"
#include "s10_resolver.h"
#include "serving_codec.h"

#include "jcs.h"
#include "sha256.h"

#include <algorithm>
#include <chrono>
#include <iostream>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <stdexcept>

namespace v3 = bc::serving::v2;
using Json = nlohmann::json;
using Code = v3::ConfigErrorCode;

namespace {

void check(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

std::string read(const char* path) {
    std::ifstream in(path, std::ios::binary);
    check(in.good(), "cannot open test input");
    std::ostringstream out;
    out << in.rdbuf();
    return out.str();
}

void rehash(Json& doc) {
    std::string digest, why;
    if (!bc::serving::manifest_content_digest(doc, &digest, &why))
        throw std::runtime_error(why);
    doc.at("metadata")["content_digest"] = digest;
}

void refused(Json doc, Code code, const char* message) {
    rehash(doc);
    const auto result = v3::read_manifest(doc.dump(), "native manifest fixture", v3::PlanUse::serving);
    if (result || result.error().code != code) {
        throw std::runtime_error(result ? message :
            std::string(message) + ": " + v3::render_human("fixture", result.error()));
    }
}

}  // namespace

int main(int argc, char** argv) {
    check(argc == 2, "expected the measured fixture");
    const std::string old_bytes = read(argv[1]);   // the committed example is an edition 3 manifest
    {
        Json retired = Json::parse(old_bytes);   // the same document under the retired edition is refused
        retired["apiVersion"] = "bigcherry/v2";
        retired.at("metadata")["contract_version"] = 2;
        rehash(retired);
        const auto old = v3::read_manifest(retired.dump(), "retired wire fixture", v3::PlanUse::serving);
        check(!old && old.error().code == Code::unsupported_version, "reader accepted the retired v2 edition");
    }

    const std::string yaml = "# café\r\ncards: [0]\r\nmodels:\r\n  tiny: {model: tiny.rad}\r\n";
    const auto execution_root = std::filesystem::canonical(std::filesystem::current_path());
    const auto fixture_id = std::to_string(std::chrono::steady_clock::now().time_since_epoch().count());
    const auto fixture_root = std::filesystem::temp_directory_path() / ("bc-native-config-root-" + fixture_id);
    check(std::filesystem::create_directory(fixture_root), "cannot create distinct execution-root fixture");
    const auto temporary_yaml = std::filesystem::temp_directory_path() / ("bc-native-config-" + fixture_id + ".yaml");
    {
        std::ofstream out(temporary_yaml, std::ios::binary);
        out << yaml;
    }
    const auto snapshot = bc::serving::NativeConfigSnapshot::read(temporary_yaml, execution_root);
    check(snapshot.yaml_utf8() == yaml &&
              snapshot.manifest_field().at("resolution_root") == execution_root.string(),
          "native snapshot did not preserve the caller-selected execution root");
    snapshot.require_execution_root();
    bool relative_root_refused = false;
    try { (void)bc::serving::NativeConfigSnapshot::read(temporary_yaml, "relative-root"); }
    catch (const std::invalid_argument&) { relative_root_refused = true; }
    check(relative_root_refused, "native snapshot accepted a relative execution root");
    bool file_root_refused = false;
    try { (void)bc::serving::NativeConfigSnapshot::read(temporary_yaml, temporary_yaml); }
    catch (const std::invalid_argument&) { file_root_refused = true; }
    check(file_root_refused, "native snapshot accepted a file as the execution root");
    bool nul_root_refused = false;
    try {
        const std::string bad_root = execution_root.string() + std::string("\0suffix", 7);
        (void)bc::serving::NativeConfigSnapshot::read(temporary_yaml, bad_root);
    } catch (const std::invalid_argument& error) {
        nul_root_refused = std::string(error.what()).find("absolute UTF-8 path") != std::string::npos;
    }
    check(nul_root_refused, "native snapshot accepted an execution root containing NUL");
    bool invalid_utf8_root_refused = false;
    try {
        std::string bad_root = execution_root.string();
        bad_root.push_back(static_cast<char>(0xff));
        (void)bc::serving::NativeConfigSnapshot::read(temporary_yaml, bad_root);
    } catch (const std::invalid_argument& error) {
        invalid_utf8_root_refused = std::string(error.what()).find("absolute UTF-8 path") != std::string::npos;
    }
    check(invalid_utf8_root_refused, "native snapshot accepted an execution root with invalid UTF-8");
    const auto other_root = fixture_root;
    const auto mismatched_root = bc::serving::NativeConfigSnapshot::read(temporary_yaml, other_root);
    bool root_refused = false;
    try { mismatched_root.require_execution_root(); }
    catch (const std::invalid_argument&) { root_refused = true; }
    check(root_refused, "native snapshot accepted execution under a different root");
    std::filesystem::remove(temporary_yaml);
    std::filesystem::remove(fixture_root);
    const std::string root = "/fixture";
    const std::string yaml_digest = bc::serving::sha256_hex(yaml);
    Json doc = Json::parse(old_bytes);
    doc["apiVersion"] = v3::kApiVersion;
    doc.at("metadata")["contract_version"] = v3::kContractVersion;
    doc.at("spec")["native_config"] = {{"yaml_utf8", yaml}, {"sha256", yaml_digest}, {"resolution_root", root}};
    doc.at("provenance")["/spec/native_config"] = {
        {"origin", "detected"}, {"source", "fixture YAML"}, {"class", "fact"},
        {"lifecycle", "startup_only"}, {"confidence", "exact"}, {"inputs", Json::array()}};

    v3::Manifest measured;
    if (const auto error = v3::decode(doc, "", &measured))
        throw std::runtime_error(v3::render_human("fixture", *error));
    v3::Manifest unmeasured = measured;
    unmeasured.spec.plan.state = v3::PlanState::kUnmeasured;
    v3::S10Inputs measuring_inputs;
    measuring_inputs.profile.name = unmeasured.spec.intent.power.profile;
    const auto resolved_unmeasured = v3::resolve_s10(unmeasured, measuring_inputs);
    check(resolved_unmeasured.ok(), "S10 resolver rejected the selected generated v3 edition");
    {   // mixed-architecture TP: ranks of one role on two card types resolve per architecture (they were refused)
        v3::Manifest mixed = unmeasured;
        mixed.spec.intent.power.profile = "mixed-test";
        auto& gpus = mixed.spec.facts.gpus;
        const std::string first_bdf = mixed.spec.processes.engine.device.gpus.front();
        v3::GpuFact other = *std::find_if(gpus.begin(), gpus.end(), [&](const v3::GpuFact& g) { return g.bdf == first_bdf; });
        other.bdf = "0000:ee:00.0";
        other.arch = "gfx1201";
        other.hip_ordinal = 90;
        for (auto& g : gpus) if (g.bdf == first_bdf) g.arch = "gfx1100";
        gpus.push_back(other);
        mixed.spec.processes.engine.device.gpus.push_back(other.bdf);
        mixed.spec.processes.engine.scheduler.tp = 2;
        v3::S10Inputs inputs;
        inputs.profile.name = "mixed-test";
        v3::S10PowerRule xtx;
        xtx.role = "engine"; xtx.arch = "gfx1100"; xtx.evidence = "fixture";
        xtx.settings.vddgfx_offset_mv = -125; xtx.settings.sclk_max_mhz = 2700;
        v3::S10PowerRule r9700;
        r9700.role = "engine"; r9700.arch = "gfx1201"; r9700.evidence = "fixture";
        r9700.settings.power_cap_w = 200;
        inputs.profile.rules = {xtx, r9700};
        const auto resolved = v3::resolve_s10(mixed, inputs);
        if (!resolved) std::cerr << v3::render_human("mixed tp", resolved.error());
        check(resolved.ok(), "S10 refused mixed-architecture TP ranks with architecture-specific settings");
        // a stock plan keeps the digest it had: its roles are on one architecture or empty
        v3::S10Inputs stock;
        stock.profile.name = unmeasured.spec.intent.power.profile;
        check(v3::resolve_s10(unmeasured, stock).ok(), "stock S10 resolution changed");

        // PWR08 S3: apply needs the capability probe; settings must lie inside its ranges
        const auto control = [](int64_t lo, int64_t hi) {
            v3::S10ControlProbe c;
            c.minimum = lo; c.maximum = hi; c.supported = true; c.original_readable = true;
            return c;
        };
        v3::S10Inputs apply = inputs;
        apply.mode = v3::PowerMode::kApply;
        apply.power.probe = [&](const std::string& bdf) {
            v3::S10DeviceProbe probe;
            probe.bdf = bdf; probe.driver = "amdgpu";
            probe.controls["vddgfx_offset_mv"] = control(-500, 0);
            probe.controls["sclk_max_mhz"] = control(500, 5000);
            probe.controls["power_cap_w"] = control(1000000, 400000000);
            return probe;
        };
        const auto refusal_of = [&](const v3::S10Inputs& in) {
            const auto r = v3::resolve_s10(mixed, in);
            return r.ok() ? std::string() : v3::render_human("apply", r.error());
        };
        const auto applied = v3::resolve_s10(mixed, apply);
        check(applied.ok() && applied.value().spec.plan.power.mode == v3::PowerMode::kApply,
              "an apply inside the probed ranges was refused");
        v3::S10Inputs out_of_range = apply;
        const auto base_probe = [&](const std::string& bdf) {
            v3::S10DeviceProbe probe;
            probe.bdf = bdf; probe.driver = "amdgpu";
            probe.controls["vddgfx_offset_mv"] = control(-500, 0);
            probe.controls["sclk_max_mhz"] = control(500, 5000);
            probe.controls["power_cap_w"] = control(1000000, 400000000);
            return probe;
        };
        out_of_range.power.probe = [&](const std::string& bdf) {
            auto probe = base_probe(bdf);
            probe.controls["power_cap_w"] = control(1000000, 100000000);   // 200 W is above this card's cap range
            return probe;
        };
        check(refusal_of(out_of_range).find("outside") != std::string::npos, "an apply ignored the probe range");
        v3::S10Inputs unpaired = apply;
        unpaired.profile.rules[0].settings.sclk_max_mhz.reset();
        check(refusal_of(unpaired).find("paired SCLK") != std::string::npos, "an apply ignored the gfx1100 pairing rule");
        // a site override replaces one card's setting, by BDF only; a BDF the host does not have is refused by the writer
        v3::S10Inputs site = apply;
        site.power.site_overrides[first_bdf].sclk_max_mhz = 2600;
        const auto with_site = v3::resolve_s10(mixed, site);
        check(with_site.ok(), "a site override was refused");
        const auto& device_settings = with_site.value().spec.plan.power.devices;
        const auto first = std::find_if(device_settings.begin(), device_settings.end(), [&](const auto& d) { return d.bdf == first_bdf; });
        check(first != device_settings.end() && first->settings.sclk_max_mhz == 2600 && first->settings.vddgfx_offset_mv == -125,
              "the site override did not replace only the named setting of that BDF");
    }
    {   // RSC02: the engine admission document is derived, strict, and loses nothing on the wire
        using bc::serving::EngineAdmission;
        // A member added to EngineAdmission changes this size: extend the wire (engine_admission_to_json/from_json) and
        // this test's expectations before updating it.
        static_assert(sizeof(EngineAdmission) == 688, "EngineAdmission changed: extend the wire and this test");
        const auto serving = bc::serving::engine_admission_from_manifest(measured, false);
        check(serving.ok() && serving.value().expected && !serving.value().measuring && !serving.value().bdfs.empty(),
              "no serving admission from a measured manifest");
        check(serving.value().prefix_cache_save.empty(), "a manifest named a kept cache file");
        {
            EngineAdmission kept = serving.value();
            kept.prefix_cache_save = "/dev/shm/kept/a.kv";
            kept.save_shm_reserve = 123456;
            kept.save_ram = "/dev/shm/kept/a.kv";
            kept.save_disk = "/var/cache/kept/a.kv";
            kept.save_progress = "/run/kept/a.progress";
            const auto wire = bc::serving::engine_admission_to_json(kept);
            const auto read = bc::serving::engine_admission_from_json(wire);
            check(read.ok() && read.value().prefix_cache_save == kept.prefix_cache_save &&
                  read.value().save_shm_reserve == kept.save_shm_reserve &&
                  read.value().save_ram == kept.save_ram && read.value().save_disk == kept.save_disk &&
                  read.value().save_progress == kept.save_progress, "a kept cache path was lost");
            for (const char* key : {"prefix_cache_save", "save_ram", "save_disk", "save_progress"}) {
                auto bad = wire;
                bad["host"][key] = "relative.kv";
                check(!bc::serving::engine_admission_from_json(bad).ok(), "a relative cache path was admitted");
            }
        }
        {   // RSC74: a helper prepares at most four positive ascending lanes; a longer list is not cut
            v3::Manifest lanes = measured;
            check(lanes.spec.processes.helper_common.has_value(), "the fixture has no helper settings");
            for (const std::vector<int64_t>& bad : {std::vector<int64_t>{4, 8, 16, 24, 32}, {0, 16}, {16, 4}}) {
                lanes.spec.processes.helper_common->lanes.small_lanes = bad;
                const auto status = validate_semantics(lanes);
                check(status && status->code == Code::invalid_value &&
                          status->path.find("small_lanes") != std::string::npos, "invalid small_lanes were admitted");
            }
        }
        {   // ENG29: helpers inside the engine travel in the admission, in order; helpers that are processes do not
            check(serving.value().runners.empty() && !bc::serving::helpers_in_engine(measured), "a process helper became a runner");
            v3::Manifest inside = measured;
            check(inside.spec.processes.helper_common && !inside.spec.processes.helpers.empty(), "the fixture has no helpers");
            inside.spec.processes.helper_common->runtime.run = v3::HelperRun::kEngine;
            const auto in_engine = bc::serving::engine_admission_from_manifest(inside, false);
            check(in_engine.ok() && in_engine.value().runners.size() == inside.spec.processes.helpers.size(), "a runner was lost");
            const auto wire = bc::serving::engine_admission_to_json(in_engine.value());
            const auto read = bc::serving::engine_admission_from_json(wire);
            check(read.ok() && bc::serving::engine_admission_to_json(read.value()) == wire, "the admission wire changed a runner");
            auto swapped = wire;
            swapped["runners"][0]["helper"]["index"] = 1;
            check(!bc::serving::engine_admission_from_json(swapped).ok(), "a runner out of order was admitted");
            auto other = wire;
            other["runners"][0]["measuring"] = true;
            check(!bc::serving::engine_admission_from_json(other).ok(), "a measuring runner was admitted to a serving start");
        }
        {
            EngineAdmission moved = serving.value();
            moved.effective_expert_split = "20,20,24";
            moved.expert_split_reason = " rank 0 short 16 MiB";
            const auto read = bc::serving::engine_admission_from_json(bc::serving::engine_admission_to_json(moved));
            check(read.ok() && read.value().effective_expert_split == moved.effective_expert_split &&
                      read.value().expert_split_reason == moved.expert_split_reason,
                  "the admission wire lost the chosen expert split or its reason");
        }
        const Json wire = bc::serving::engine_admission_to_json(serving.value());
        const auto back = bc::serving::engine_admission_from_json(wire);
        if (back.ok() && bc::serving::engine_admission_to_json(back.value()) != wire) std::cerr << wire.dump(1) << "\n" << bc::serving::engine_admission_to_json(back.value()).dump(1) << "\n";
        if (!back.ok()) std::cerr << v3::render_human("admission", back.error());
        check(back.ok() && bc::serving::engine_admission_to_json(back.value()) == wire, "the admission wire lost or invented a member");
        {   // Slice A: the kernel tune pin is the engine process's RADIANCE_TUNE, from the typed field, and nothing else
            const std::string pin = "all_reduce:nblocks=4,nthreads=256,ts_pieces=4,ts_fuse=1,ts_once=1,ts_duplex=1";
            check(!serving.value().env.contains("RADIANCE_TUNE"), "an unpinned manifest exported RADIANCE_TUNE");
            v3::Manifest pinned = measured;
            if (!pinned.spec.processes.engine.tuning) pinned.spec.processes.engine.tuning = v3::EngineTuning{};
            pinned.spec.processes.engine.tuning->tune_pin = pin;
            const auto with_pin = bc::serving::engine_admission_from_manifest(pinned, false);
            check(with_pin.ok() && with_pin.value().env.contains("RADIANCE_TUNE") &&
                      with_pin.value().env.at("RADIANCE_TUNE") == pin,
                  "the tune pin did not reach the engine environment as RADIANCE_TUNE");
            const Json pinned_wire = bc::serving::engine_admission_to_json(with_pin.value());
            const auto pinned_back = bc::serving::engine_admission_from_json(pinned_wire);
            check(pinned_back.ok() && pinned_back.value().env.at("RADIANCE_TUNE") == pin,
                  "the tune pin env did not survive the admission wire");
        }
        {   // the buffer probe and the log level are the engine process's RADIANCE_DUMP_BUF and RADIANCE_LOG, from the typed fields
            check(!serving.value().env.contains("RADIANCE_DUMP_BUF") && !serving.value().env.contains("RADIANCE_LOG"),
                  "an undiagnosed manifest exported the probe or the log level");
            v3::Manifest probed = measured;
            if (!probed.spec.processes.engine.diagnostics) probed.spec.processes.engine.diagnostics = v3::EngineDiagnostics{};
            probed.spec.processes.engine.diagnostics->probe_buffers = "pre_attn,post,comb,router_logits,expert_ids,final_hidden,logits";
            probed.spec.processes.engine.diagnostics->log_level = "trace";
            const auto with_probe = bc::serving::engine_admission_from_manifest(probed, false);
            check(with_probe.ok() && with_probe.value().env.contains("RADIANCE_DUMP_BUF") &&
                      with_probe.value().env.at("RADIANCE_DUMP_BUF") == "pre_attn,post,comb,router_logits,expert_ids,final_hidden,logits" &&
                      with_probe.value().env.contains("RADIANCE_LOG") && with_probe.value().env.at("RADIANCE_LOG") == "trace",
                  "the probe and the log level did not reach the engine environment");
            const auto probed_back = bc::serving::engine_admission_from_json(bc::serving::engine_admission_to_json(with_probe.value()));
            check(probed_back.ok() && probed_back.value().env.at("RADIANCE_DUMP_BUF") == with_probe.value().env.at("RADIANCE_DUMP_BUF") &&
                      probed_back.value().env.at("RADIANCE_LOG") == "trace",
                  "the probe env did not survive the admission wire");
            v3::Manifest only_level = measured;
            if (!only_level.spec.processes.engine.diagnostics) only_level.spec.processes.engine.diagnostics = v3::EngineDiagnostics{};
            only_level.spec.processes.engine.diagnostics->log_level = "debug";
            const auto level = bc::serving::engine_admission_from_manifest(only_level, false);
            check(level.ok() && level.value().env.at("RADIANCE_LOG") == "debug" && !level.value().env.contains("RADIANCE_DUMP_BUF"),
                  "a log level alone exported the probe, or not the level");
            v3::Manifest oracle = measured;
            if (!oracle.spec.processes.engine.diagnostics) oracle.spec.processes.engine.diagnostics = v3::EngineDiagnostics{};
            oracle.spec.processes.engine.diagnostics->op_oracle = "*";
            oracle.spec.processes.engine.diagnostics->op_oracle_from = "120";
            oracle.spec.processes.engine.diagnostics->op_oracle_max = "400";
            const auto with_oracle = bc::serving::engine_admission_from_manifest(oracle, false);
            check(with_oracle.ok() && with_oracle.value().env.at("RADIANCE_OP_ORACLE") == "*" &&
                      with_oracle.value().env.at("RADIANCE_OP_ORACLE_FROM") == "120" &&
                      with_oracle.value().env.at("RADIANCE_OP_ORACLE_MAX") == "400",
                  "the op oracle did not reach the engine environment");
            v3::Manifest stamped = measured;
            if (!stamped.spec.processes.engine.diagnostics) stamped.spec.processes.engine.diagnostics = v3::EngineDiagnostics{};
            stamped.spec.processes.engine.diagnostics->aql_stamp = "8";
            stamped.spec.processes.engine.diagnostics->aql_stamp_out = "/run/stamps.csv";
            const auto with_stamp = bc::serving::engine_admission_from_manifest(stamped, false);
            check(with_stamp.ok() && with_stamp.value().env.at("RADIANCE_AQL_STAMP") == "8" &&
                      with_stamp.value().env.at("RADIANCE_AQL_STAMP_OUT") == "/run/stamps.csv",
                  "the dispatch timing did not reach the engine environment");
        }
        {   // RSC26: the tier's verify setting crosses the wire; anything but a known value is refused
            Json checked = wire; checked["host"]["kv_tier_verify"] = "sample";
            const auto taken = bc::serving::engine_admission_from_json(checked);
            check(taken.ok() && taken.value().kv_tier_verify == "sample", "the wire dropped kv_tier_verify");
            checked["host"]["kv_tier_verify"] = "some";
            check(!bc::serving::engine_admission_from_json(checked).ok(), "an unknown kv_tier_verify was admitted");
        }
        {   // a KL run: its files, no plan to admit; record and score each have one shape
            const auto record = bc::serving::engine_admission_from_manifest(
                measured, false, EngineAdmission::Quality{true, "/ref", "/corpus", ""});
            check(record.ok() && !record.value().expected && record.value().quality && record.value().quality->record,
                  "a record admission carries a plan or lost its files");
            const Json record_wire = bc::serving::engine_admission_to_json(record.value());
            const auto record_back = bc::serving::engine_admission_from_json(record_wire);
            check(record_back.ok() && bc::serving::engine_admission_to_json(record_back.value()) == record_wire,
                  "the quality wire lost a member");
            Json both = record_wire; both["quality"]["output"] = "/out";
            check(!bc::serving::engine_admission_from_json(both).ok(), "a record that also names a report was accepted");
            Json score_without_report = record_wire; score_without_report["quality"]["record"] = false;
            check(!bc::serving::engine_admission_from_json(score_without_report).ok(), "a score without a report was accepted");
            check(!bc::serving::engine_admission_from_manifest(unmeasured, true, EngineAdmission::Quality{true, "/r", "/c", ""}).ok(),
                  "a measuring start took a quality run");
        }
        const auto measuring = bc::serving::engine_admission_from_manifest(unmeasured, true);
        check(measuring.ok() && measuring.value().measuring && !measuring.value().expected, "a measuring admission carries a plan");
        const auto refused_with = [&](Json doc, Code code, const char* field) {
            const auto r = bc::serving::engine_admission_from_json(doc);
            check(!r.ok() && r.error().code == code && r.error().path.find(field) != std::string::npos, field);
        };
        for (const char* retired : {"dec11", "gemv"}) {
            Json old = wire; old["settings"][retired] = true;
            refused_with(old, Code::unknown_field, retired);
        }
        Json extra = wire; extra["surprise"] = 1;
        refused_with(extra, Code::unknown_field, "surprise");
        Json inner = wire; inner["host"]["extra"] = 1;
        refused_with(inner, Code::unknown_field, "host.extra");
        Json missing = wire; missing["settings"].erase("shm");
        refused_with(missing, Code::missing_field, "settings.shm");
        Json negative = wire; negative["host"]["kv_mib"] = -1;
        refused_with(negative, Code::invalid_type, "host.kv_mib");
        Json no_devices = wire; no_devices["bdfs"] = Json::array();
        refused_with(no_devices, Code::invalid_value, "bdfs");
        Json stray_env = wire; stray_env["env"]["LD_PRELOAD"] = "/x";
        refused_with(stray_env, Code::unknown_field, "env.LD_PRELOAD");
        Json plan_for_measuring = wire; plan_for_measuring["measuring"] = true;
        refused_with(plan_for_measuring, Code::invalid_state, "expected");
        Json no_plan = wire; no_plan["expected"] = nullptr;
        refused_with(no_plan, Code::invalid_state, "expected");
        Json bad_plan = wire; bad_plan["expected"] = Json::object();
        check(!bc::serving::engine_admission_from_json(bad_plan).ok(), "an empty expected plan was accepted");
    }
    v3::Manifest wrong_edition = unmeasured;
    wrong_edition.api_version = "bigcherry/v2";
    wrong_edition.metadata.contract_version = 2;
    const auto refused_edition = v3::resolve_s10(wrong_edition, measuring_inputs);
    check(!refused_edition && refused_edition.error().code == Code::unsupported_version,
          "S10 resolver accepted a manifest outside the selected generated edition");
    measured.spec.plan.engine_memory->cache_key = v3::plan_cache_key(measured);
    const auto written = v3::write_s10(measured);
    if (!written)
        throw std::runtime_error(v3::render_human("writer", written.error()));
    const auto accepted = v3::read_manifest(written.value(), "written manifest", v3::PlanUse::serving);
    if (!accepted)
        throw std::runtime_error(v3::render_human("reader", accepted.error()));
    const auto engine = v3::engine_view(accepted.value());
    check(engine && engine.value().native_config && engine.value().native_config->yaml_utf8 == yaml &&
              engine.value().native_config->identity.sha256 == yaml_digest &&
              engine.value().native_config->identity.resolution_root == root,
          "the engine view lost exact native configuration");
    const auto helper = v3::helper_view(accepted.value(), accepted.value().spec.processes.helpers.at(0).role);
    check(helper && helper.value().native_config && helper.value().native_config->sha256 == yaml_digest &&
              helper.value().native_config->resolution_root == root,
          "the helper view lost the native configuration identity");
    const auto measuring = v3::read_manifest(written.value(), "measuring start", v3::PlanUse::measuring);
    check(!measuring && measuring.error().code == Code::plan_mismatch, "measuring accepted a serving manifest");

    const Json original = Json::parse(written.value());
    Json bad = original;
    bad.at("spec").erase("native_config");
    refused(bad, Code::missing_field, "the successor accepted missing native configuration");
    bad = original;
    bad.at("spec").at("native_config")["surplus"] = true;
    refused(bad, Code::unknown_field, "the successor accepted an extra native field");
    bad = original;
    bad.at("spec").at("native_config")["yaml_utf8"] = yaml + "\n";
    refused(bad, Code::invalid_value, "the successor accepted a stale YAML digest after rehashing the envelope");
    bad.at("spec").at("native_config")["sha256"] = bc::serving::sha256_hex(yaml + "\n");
    refused(bad, Code::plan_mismatch, "the successor accepted a plan measured for different YAML");
    bad = original;
    bad.at("spec").at("native_config")["resolution_root"] = "/different-root";
    refused(bad, Code::plan_mismatch, "the successor accepted a plan measured under a different root");
    bad.at("spec").at("native_config")["resolution_root"] = "relative";
    refused(bad, Code::invalid_value, "the successor accepted a relative execution root");

    measured.spec.native_config.yaml_utf8 += '\n';
    const auto stale_write = v3::write_s10(measured);
    check(!stale_write && stale_write.error().code == Code::invalid_value, "the writer accepted a stale YAML digest");
    measured.api_version = "bigcherry/v2";
    measured.metadata.contract_version = 2;
    const auto old_write = v3::write_s10(measured);
    check(!old_write && old_write.error().code == Code::unsupported_version, "the successor writer accepted v2");
}
