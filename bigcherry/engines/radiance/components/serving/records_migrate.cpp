#include "records_migrate.h"

#include "jcs.h"
#include "serving_codec.h"
#include "stored_manifest_cache.h"
#include "v2/manifest.h"

#include <fcntl.h>
#include <unistd.h>

#include <cstdio>
#include <fstream>
#include <map>
#include <set>
#include <sstream>
#include <stdexcept>
#include <nlohmann/json.hpp>

namespace bc::serving {
namespace {
using Json = nlohmann::json;
namespace fs = std::filesystem;
using session::StoredManifestIndex;
using session::complete_file_identity;
using session::complete_file_identity_bytes;
using session::read_stored_index;
using session::write_stored_index;

std::string slurp(const fs::path& p) {
    std::ifstream in(p, std::ios::binary);
    if (!in) throw std::runtime_error("cannot read " + p.string());
    std::ostringstream s;
    s << in.rdbuf();
    return s.str();
}

void write_atomic(const fs::path& p, const std::string& bytes) {
    const fs::path tmp = p.string() + ".tmp." + std::to_string(::getpid());
    {
        std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
        out << bytes;
        out.flush();
        if (!out) throw std::runtime_error("cannot write " + tmp.string());
    }
    const int fd = ::open(tmp.c_str(), O_RDONLY);
    if (fd >= 0) { ::fsync(fd); ::close(fd); }
    if (::rename(tmp.c_str(), p.c_str()) != 0) {
        ::unlink(tmp.c_str());
        throw std::runtime_error("cannot publish " + p.string());
    }
}

// Exact helper leaves only. Engine settings moe_native, moe_fp16 and moe_ahalf stay.
const std::set<std::string> removed_switches{"fuseroute", "lane_quant", "native", "fp16", "ahalf"};
constexpr char probe_path[] = "/spec/experiment/diagnostics/gemv";

// Erases the removed kernel switches wherever a `kernels` object carries them (the processes' common settings, a helper's
// settings, an experiment's shape overlay).
bool strip_kernel_switches(Json& node, const std::string& key) {
    bool any = false;
    if (node.is_object()) {
        if (key == "kernels")
            for (const auto& leaf : removed_switches) any = node.erase(leaf) > 0 || any;
        for (auto it = node.begin(); it != node.end(); ++it) any = strip_kernel_switches(it.value(), it.key()) || any;
    } else if (node.is_array()) {
        for (Json& item : node) any = strip_kernel_switches(item, "") || any;
    }
    return any;
}

// The removed helper expert-split settings and the shelved queue warm-up. No other member of a helper `placement`
// object was ever written, so an emptied object goes too.
bool strip_helper_leftovers(Json& settings) {
    if (!settings.is_object()) return false;
    bool any = false;
    if (settings.contains("runtime") && settings["runtime"].is_object()) any = settings["runtime"].erase("queue_warm") > 0;
    if (!settings.contains("placement") || !settings["placement"].is_object()) return any;
    Json& placement = settings["placement"];
    bool split = false;
    for (const char* leaf : {"balance", "balance_speeds_milli"}) split = placement.erase(leaf) > 0 || split;
    if (split && placement.empty()) settings.erase("placement");
    return any || split;
}

// A heat file named before its form was declared was always read as hot-first.
bool declare_heat_form(Json& spec) {
    if (!spec.contains("handoff") || !spec["handoff"].is_object() || !spec["handoff"].contains("placement")) return false;
    Json& placement = spec["handoff"]["placement"];
    if (!placement.is_object() || !placement.contains("heat_file") || placement.contains("heat_form")) return false;
    placement["heat_form"] = "hot-first";
    return true;
}

// A helper used to name one kernel library; it now loads an ordered list, so the one it named is the list.
bool list_plugins(Json& processes) {
    if (!processes.contains("helpers") || !processes["helpers"].is_array()) return false;
    bool any = false;
    for (Json& helper : processes["helpers"]) {
        if (!helper.is_object() || !helper.contains("plugin_file") || helper.contains("plugins")) continue;
        helper["plugins"] = Json::array({helper["plugin_file"]});
        helper.erase("plugin_file");
        any = true;
    }
    return any;
}

// Brings a manifest document to the current form; true when anything changed.
bool to_current(Json& doc) {
    bool any = false;
    if (doc.contains("spec")) any = strip_kernel_switches(doc["spec"], "spec");
    if (doc.contains("spec") && doc["spec"].is_object()) any = declare_heat_form(doc["spec"]) || any;
    if (doc.contains("spec") && doc["spec"].is_object()) {
        Json& spec = doc["spec"];
        if (doc.contains(Json::json_pointer(probe_path))) {
            auto& experiment = spec["experiment"];
            auto& diagnostics = experiment["diagnostics"];
            auto& gemv = diagnostics["gemv"];
            if (gemv.is_object() && gemv.erase("probe_mode")) {
                any = true;
                if (gemv.empty()) diagnostics.erase("gemv");
                if (diagnostics.empty()) experiment.erase("diagnostics");
                if (experiment.empty()) spec.erase("experiment");
            }
        }
        if (spec.contains("handoff") && spec["handoff"].is_object() && spec["handoff"].contains("transport") &&
            spec["handoff"]["transport"].is_object())
            any = spec["handoff"]["transport"].erase("gemv_large_rows") > 0 || any;
        if (spec.contains("processes") && spec["processes"].is_object()) {
            Json& processes = spec["processes"];
            any = list_plugins(processes) || any;
            if (processes.contains("helper_common") && processes["helper_common"].is_object()) {
                any = processes["helper_common"].erase("gemv") > 0 || any;
                any = strip_helper_leftovers(processes["helper_common"]) || any;
            }
            if (processes.contains("helpers") && processes["helpers"].is_array())
                for (Json& helper : processes["helpers"])
                    if (helper.is_object() && helper.contains("settings") && helper["settings"].is_object()) {
                        any = helper["settings"].erase("gemv") > 0 || any;
                        any = strip_helper_leftovers(helper["settings"]) || any;
                    }
        }
    }
    if (any && doc.contains("provenance") && doc["provenance"].is_object()) {
        std::vector<std::string> drop;
        for (auto it = doc["provenance"].begin(); it != doc["provenance"].end(); ++it) {
            const std::string& k = it.key();
            const bool helper_gemv = k.rfind("/spec/processes/helpers/", 0) == 0 &&
                                     (k.size() >= 14 && (k.compare(k.size() - 14, 14, "/settings/gemv") == 0 ||
                                                         k.find("/settings/gemv/") != std::string::npos));
            const size_t slash = k.rfind('/');
            const bool kernel_switch = slash != std::string::npos && removed_switches.count(k.substr(slash + 1)) &&
                                       k.substr(0, slash).ends_with("/kernels");
            const bool balance = k.rfind("/spec/processes/helper", 0) == 0 && k.find("/placement/balance") != std::string::npos;
            const bool warm = k.rfind("/spec/processes/helper", 0) == 0 && k.ends_with("/runtime/queue_warm");
            if (balance || warm || kernel_switch || k == probe_path || k == std::string(probe_path) + "/probe_mode" ||
                k == "/spec/handoff/transport/gemv_large_rows" || k == "/spec/processes/helper_common/gemv" ||
                k.rfind("/spec/processes/helper_common/gemv/", 0) == 0 || helper_gemv)
                drop.push_back(k);
        }
        for (const auto& k : drop) doc["provenance"].erase(k);
        std::vector<std::string> renamed;
        for (auto it = doc["provenance"].begin(); it != doc["provenance"].end(); ++it)
            if (it.key().rfind("/spec/processes/helpers/", 0) == 0 && it.key().ends_with("/plugin_file")) renamed.push_back(it.key());
        for (const auto& k : renamed) {
            doc["provenance"][k.substr(0, k.size() - std::string("plugin_file").size()) + "plugins"] = doc["provenance"][k];
            doc["provenance"].erase(k);
        }
    }
    return any;
}

struct Converted {
    std::string text;      // the new manifest bytes
    std::string digest;    // its content_digest
};

// The converted bytes of a manifest, or an exception naming why they would not read back strictly.
Converted convert_text(const std::string& bytes, const std::string& source) {
    Json doc = Json::parse(bytes);
    to_current(doc);
    v2::Manifest m;
    if (const auto e = v2::decode(doc, "", &m))
        throw std::runtime_error((e->path.empty() ? std::string() : e->path + ": ") + e->message);
    const bool measured = m.spec.plan.engine_memory.has_value();
    if (measured) doc["spec"]["plan"]["engine_memory"]["cache_key"] = v2::plan_cache_key(m);
    std::string digest, why;
    if (!manifest_content_digest(doc, &digest, &why)) throw std::runtime_error("content digest: " + why);
    doc["metadata"]["content_digest"] = digest;
    std::string text = doc.dump(2) + "\n";
    const auto back = v2::read_manifest(text, source, measured ? v2::PlanUse::serving : v2::PlanUse::measuring);
    if (!back.ok()) throw std::runtime_error(v2::render_human("strict re-read", back.error()));
    return {std::move(text), digest};
}

bool is_old_form(const std::string& bytes) {
    Json doc = Json::parse(bytes);
    return to_current(doc);
}

bool is_manifest_name(const fs::path& p) {
    const std::string n = p.filename().string();
    return n.rfind("manifest-native-", 0) == 0 && n.size() > 5 && n.compare(n.size() - 5, 5, ".json") == 0 &&
           n.find(".replay-index") == std::string::npos && n.find(".s8-evidence") == std::string::npos;
}

// The indexes that name a manifest: the one beside it and the work root's named-config indexes that point at its directory.
struct IndexRef { fs::path file; };

void update_index(const fs::path& index_file, const fs::path& manifest, const std::string* s8_identity) {
    StoredManifestIndex entry = read_stored_index(index_file);
    entry.digest = complete_file_identity(manifest);
    if (s8_identity) entry.s8_digest = *s8_identity;
    write_stored_index(index_file, entry);
}
}  // namespace

std::vector<RecordsMigrateRoot> records_migrate(const std::vector<fs::path>& roots, bool apply) {
    std::vector<RecordsMigrateRoot> out;
    for (const fs::path& root : roots) {
        RecordsMigrateRoot r;
        r.root = root;
        // Manifests: every stored manifest below the root, and the run directory each top-level index of the root names.
        std::set<fs::path> manifests;
        std::vector<fs::path> top_indexes;
        std::error_code ec;
        // A root that is not a directory is a mistyped path, not an empty store: say so instead of reporting zero records.
        if (!fs::is_directory(root, ec)) throw std::runtime_error("records-migrate: --root " + root.string() + " is not a directory");
        for (auto it = fs::recursive_directory_iterator(root, fs::directory_options::skip_permission_denied, ec);
             !ec && it != fs::recursive_directory_iterator(); it.increment(ec)) {
            if (!it->is_regular_file(ec)) continue;
            if (is_manifest_name(it->path())) manifests.insert(it->path());
            else if (it->path().parent_path() == root && it->path().extension() == ".json") top_indexes.push_back(it->path());
        }
        for (const fs::path& index : top_indexes) {
            try {
                const StoredManifestIndex entry = read_stored_index(index);
                if (!entry.directory.empty() && fs::is_regular_file(fs::path(entry.directory) / entry.manifest_filename))
                    manifests.insert(fs::path(entry.directory) / entry.manifest_filename);
            } catch (const std::exception&) {}   // not an index
        }
        std::map<fs::path, std::string> s8_identity;   // converted manifest -> its s8 evidence's new identity
        std::set<fs::path> changed;
        for (const fs::path& manifest : manifests) {
            ++r.manifests;
            try {
                const std::string bytes = slurp(manifest);
                if (!is_old_form(bytes)) { ++r.current; continue; }
                const Converted c = convert_text(bytes, manifest.string());
                ++r.converted;
                // The sibling S8 evidence names the manifest by digest.
                const fs::path s8 = manifest.string() + ".s8-evidence.json";
                std::string s8_text;
                if (fs::is_regular_file(s8)) {
                    Json evidence = Json::parse(slurp(s8));
                    evidence["manifest_digest"] = c.digest;
                    s8_text = evidence.dump(2) + "\n";
                    s8_identity[manifest] = complete_file_identity_bytes(s8_text);
                }
                if (!apply) continue;
                write_atomic(manifest, c.text);
                if (!s8_text.empty()) write_atomic(s8, s8_text);
                changed.insert(manifest);
            } catch (const std::exception& x) {
                r.failed.push_back(manifest.string() + ": " + x.what());
            }
        }
        if (apply) {
            // Indexes last: each one's digest is the file identity of the manifest it names, so it follows the converted bytes.
            std::set<fs::path> indexes;
            for (const fs::path& manifest : changed) {
                const fs::path beside = manifest.string() + ".replay-index.json";
                if (fs::is_regular_file(beside)) indexes.insert(beside);
            }
            for (const fs::path& index : top_indexes) indexes.insert(index);
            for (const fs::path& index : indexes) {
                try {
                    const StoredManifestIndex entry = read_stored_index(index);
                    const fs::path manifest = index.filename().string().find(".replay-index.json") != std::string::npos
                                                  ? index.parent_path() / entry.manifest_filename
                                                  : fs::path(entry.directory) / entry.manifest_filename;
                    if (!changed.count(manifest)) continue;
                    const auto s8 = s8_identity.find(manifest);
                    update_index(index, manifest, s8 == s8_identity.end() ? nullptr : &s8->second);
                } catch (const std::exception& x) {
                    if (fs::is_regular_file(index) && index.filename().string().find(".replay-index.json") != std::string::npos)
                        r.failed.push_back(index.string() + ": " + x.what());
                }
            }
        }
        out.push_back(std::move(r));
    }
    return out;
}

std::vector<std::string> records_migrate_report(const std::vector<RecordsMigrateRoot>& roots, bool apply) {
    std::vector<std::string> lines;
    for (const auto& r : roots) {
        lines.push_back("records-migrate: " + r.root.string() + ": " + std::to_string(r.manifests) + " stored manifest(s), " +
                        std::to_string(r.current) + " already current, " + std::to_string(r.converted) +
                        (apply ? " converted, " : " to convert, ") + std::to_string(r.failed.size()) +
                        (apply ? " failed" : " would fail the strict re-read"));
        for (const auto& f : r.failed) lines.push_back("  FAIL " + f);
    }
    if (!apply) lines.push_back("records-migrate: dry run, nothing written (--apply converts)");
    return lines;
}

}  // namespace bc::serving
