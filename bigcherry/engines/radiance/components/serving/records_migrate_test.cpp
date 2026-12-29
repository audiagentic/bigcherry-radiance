// RUM26 S3c: the one-time conversion of stored manifests written before the private GEMV was removed. The legacy form is the
// committed measured example with the three removed fields put back (and a cache_key and digest that belong to it), stored
// with its S8 evidence and replay indexes. Card-free.
#include "records_migrate.h"

#include "jcs.h"
#include "s8_replay.h"
#include "stored_manifest_cache.h"
#include "v2/manifest.h"

#include <cassert>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <stdexcept>
#include <unistd.h>

#ifndef BC_CONTRACT_V2_DOCS_DIR
#error "BC_CONTRACT_V2_DOCS_DIR must name the committed strict-v2 manifest fixtures"
#endif

namespace fs = std::filesystem;
namespace v2 = bc::serving::v2;
using Json = nlohmann::json;
using bc::serving::session::PlanReuseOutcome;
namespace session = bc::serving::session;
using bc::serving::session::StoredManifestIndex;

namespace {
void require(bool ok, const std::string& why) {
    if (!ok) throw std::runtime_error(why);
}
std::string load(const fs::path& p) {
    std::ifstream in(p, std::ios::binary);
    if (!in) throw std::runtime_error("cannot read " + p.string());
    return {std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
}
void store(const fs::path& p, const std::string& s) {
    fs::create_directories(p.parent_path());
    std::ofstream(p, std::ios::binary) << s;
}
std::string digest_of(Json doc) {
    doc["metadata"].erase("content_digest");
    std::string d, why;
    require(bc::serving::manifest_content_digest(doc, &d, &why), why);
    return d;
}
}  // namespace

int main() {
    try {
        Json current = Json::parse(load(fs::path(BC_CONTRACT_V2_DOCS_DIR) / "example.flashnext-4gpu.json"));
        // Engine switches have similar names but remain part of the public contract.
        current["spec"]["processes"]["engine"]["kernels"] =
            {{"moe_native", false}, {"moe_fp16", true}, {"moe_ahalf", false}};
        current["provenance"]["/spec/processes/engine/kernels"] = current["provenance"]["/spec/handoff/telemetry"];
        current["metadata"]["content_digest"] = digest_of(current);
        require(current["spec"]["handoff"]["placement"]["heat_form"] == "hot-first", "the example's heat form moved");
        Json legacy = current;
        legacy["spec"]["handoff"]["transport"]["gemv_large_rows"] = 32;
        legacy["spec"]["processes"]["helper_common"]["gemv"] = {{"mode", 1}, {"w4h2", true}};
        legacy["spec"]["processes"]["helper_common"]["kernels"]["fuseroute"] = true;
        legacy["spec"]["processes"]["helper_common"]["kernels"]["lane_quant"] = true;
        legacy["provenance"]["/spec/handoff/transport/gemv_large_rows"] = {
            {"class", "derived"}, {"confidence", "estimate"}, {"inputs", Json::array()}, {"origin", "calibration"}};
        for (const char* leaf : {"native", "fp16", "ahalf"}) {
            legacy["spec"]["processes"]["helper_common"]["kernels"][leaf] = true;
            legacy["provenance"][std::string("/spec/processes/helper_common/kernels/") + leaf] =
                legacy["provenance"]["/spec/handoff/transport/gemv_large_rows"];
        }
        legacy["spec"]["experiment"]["diagnostics"]["gemv"]["probe_mode"] = 1;
        legacy["provenance"]["/spec/experiment/diagnostics/gemv/probe_mode"] =
            legacy["provenance"]["/spec/handoff/transport/gemv_large_rows"];
        // older still: the helper's expert split settings, and a heat file named without its form
        legacy["spec"]["processes"]["helper_common"]["placement"] = {{"balance", false}, {"balance_speeds_milli", Json::array()}};
        legacy["provenance"]["/spec/processes/helper_common/placement/balance"] =
            legacy["provenance"]["/spec/handoff/transport/gemv_large_rows"];
        legacy["spec"]["processes"]["helper_common"]["runtime"]["queue_warm"] = false;
        for (Json& helper : legacy["spec"]["processes"]["helpers"]) {   // one library, before the ordered list
            require(helper["plugins"].size() == 1, "the example's helpers load more than one library");
            helper["plugin_file"] = helper["plugins"][0];
            helper.erase("plugins");
        }
        require(legacy["spec"]["handoff"]["placement"].erase("heat_form") == 1, "the example declares no heat form");
        legacy["spec"]["plan"]["engine_memory"]["cache_key"] = std::string(64, 'a');   // what the old settings made of it
        legacy["metadata"]["content_digest"] = digest_of(legacy);
        const std::string legacy_text = legacy.dump(2) + "\n";
        require(!v2::read_manifest(legacy_text, "legacy", v2::PlanUse::serving).ok(),
                "the strict reader still reads the removed fields");

        const fs::path root = fs::current_path() / ("bc-records-migrate-" + std::to_string(::getpid()));
        fs::remove_all(root);
        const fs::path run = fs::absolute(root / "run");
        const fs::path manifest = run / "manifest-native-test.json";
        store(manifest, legacy_text);
        const Json s8_legacy = {{"version", 1}, {"manifest_digest", legacy["metadata"]["content_digest"]},
                                {"produced_at_unix_s", 1}, {"p1_record", {{"kind", "bc_serve_v2_measured_inputs"}}},
                                {"calibration_records", Json::array()}};
        store(manifest.string() + ".s8-evidence.json", s8_legacy.dump(2) + "\n");
        StoredManifestIndex entry;
        entry.key = std::string(64, 'b');
        entry.manifest_filename = manifest.filename().string();
        entry.digest = bc::serving::session::complete_file_identity(manifest);
        entry.model_digest = std::string(64, 'c');
        entry.s8_digest = bc::serving::session::complete_file_identity_bytes(load(manifest.string() + ".s8-evidence.json"));
        entry.input_digests = {{"effective_values", std::string(64, 'd')}};
        bc::serving::session::write_stored_index(manifest.string() + ".replay-index.json", entry);
        StoredManifestIndex top = entry;
        top.directory = run.string();
        const fs::path top_index = root / "named.json";
        bc::serving::session::write_stored_index(top_index, top);

        // before: the stored plan hits, and cannot be read by the strict reader
        // dry run: reports, writes nothing
        const auto dry = bc::serving::records_migrate({root}, false);
        require(dry.size() == 1 && dry[0].manifests == 1 && dry[0].converted == 1 && dry[0].current == 0 && dry[0].failed.empty(),
                "dry run did not find the one convertible record");
        require(load(manifest) == legacy_text, "dry run wrote");
        const auto report = bc::serving::records_migrate_report(dry, false);
        require(report.at(0).find("1 to convert") != std::string::npos && report.at(0).find("0 would fail") != std::string::npos,
                "dry run report: " + report.at(0));

        // apply
        const auto done = bc::serving::records_migrate({root}, true);
        require(done[0].converted == 1 && done[0].failed.empty(), "apply failed");
        const std::string converted = load(manifest);
        const auto read = v2::read_manifest(converted, "converted", v2::PlanUse::serving);
        require(read.ok(), "converted manifest does not read strictly");
        Json back = Json::parse(converted);
        require(back == current, "the converted manifest is not the current-form manifest (key and digest rebuilt)");
        for (const fs::path& index : {fs::path(manifest.string() + ".replay-index.json"), top_index}) {
            const StoredManifestIndex after = bc::serving::session::read_stored_index(index);
            require(after.digest == bc::serving::session::complete_file_identity(manifest), "index digest does not follow the manifest");
            require(after.key == entry.key && after.input_digests == entry.input_digests && after.model_digest == entry.model_digest,
                    "the index lost something it should keep");
            // the S8 evidence reads back under the new manifest digest and the index's identity of it
            (void)bc::serving::session::read_stored_s8_evidence(manifest.string() + ".s8-evidence.json", back["metadata"]["content_digest"],
                                                      after.s8_digest);
        }
        // a start finds the stored plan: unchanged inputs hit, moved inputs (the removed field left effective_values) carry it
        require(bc::serving::session::lookup_stored_manifest(top_index, entry.key, entry.input_digests).outcome == PlanReuseOutcome::hit,
                "the migrated record is not found");
        require(bc::serving::session::lookup_stored_manifest(top_index, entry.key, {{"effective_values", std::string(64, 'e')}}).outcome ==
                    PlanReuseOutcome::carried,
                "a migrated record whose inputs moved is not carried");

        // idempotent
        const auto again = bc::serving::records_migrate({root}, true);
        require(again[0].converted == 0 && again[0].current == 1 && again[0].failed.empty(), "second apply was not a no-op");
        require(load(manifest) == converted, "second apply rewrote the manifest");

        // a record that cannot be converted is named, not half-written
        const fs::path broken = root / "run2" / "manifest-native-broken.json";
        Json bad = legacy;
        bad["spec"]["intent"].erase("layout");
        store(broken, bad.dump(2) + "\n");
        const auto failed = bc::serving::records_migrate({root}, true);
        require(failed[0].failed.size() == 1 && failed[0].failed[0].find("manifest-native-broken.json") != std::string::npos,
                "a record that cannot be converted was not reported");
        require(load(broken) == bad.dump(2) + "\n", "a failed record was rewritten");

        // a mistyped root is an error, not an empty store
        bool refused = false;
        try { (void)bc::serving::records_migrate({root / "no-such-dir"}, false); }
        catch (const std::exception& x) { refused = std::string(x.what()).find("is not a directory") != std::string::npos; }
        require(refused, "a root that is not a directory was accepted");

        fs::remove_all(root);
        std::cout << "records_migrate_test: ok\n";
        return 0;
    } catch (const std::exception& x) {
        std::cerr << "records_migrate_test: FAILED " << x.what() << "\n";
        return 1;
    }
}
