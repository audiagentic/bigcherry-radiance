// RSC12 S5: the static key and index are distinct from the strict-v2
// manifest digest, live-room admission and the per-start execution record.
// Every test is CPU-only, with real file bytes and deterministic failure.
#include "sha256.h"
#include "stored_manifest_cache.h"

#include <cassert>
#include <array>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include <sys/resource.h>
#include <sys/wait.h>
#include <unistd.h>

#ifdef __clang__
#if __has_feature(address_sanitizer)
#define BC_TEST_ADDRESS_SANITIZER 1
#endif
#elif defined(__SANITIZE_ADDRESS__)
#define BC_TEST_ADDRESS_SANITIZER 1
#endif

namespace fs = std::filesystem;
namespace ss = bc::serving::session;
using Json = nlohmann::json;

namespace {
void expect(bool ok, const std::string& why) {
    if (!ok)
        throw std::runtime_error(why);
}
struct Temporary {
    fs::path root;
    Temporary() {
        std::string name = (fs::temp_directory_path() / "rsc12-stored-cache-XXXXXX").string();
        std::vector<char> chars(name.begin(), name.end());
        chars.push_back('\0');
        const char* made = ::mkdtemp(chars.data());
        if (!made)
            throw std::runtime_error("mkdtemp");
        root = made;
    }
    ~Temporary() {
        std::error_code unused;
        fs::remove_all(root, unused);
    }
};
void write(const fs::path& path, const std::string& data) {
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    if (!out || !(out << data))
        throw std::runtime_error("write " + path.string());
}
ss::StaticResolutionInputs base() {
    ss::StaticResolutionInputs s;
    s.effective_values = {{"service", {{"max_context", 8192}}}, {"layout", {{"name", "fixture"}}},
                        {"engine", {{"model", "/models/fixture.rad"}, {"radiance_home", "/installed/build-a/radiance_home"},
                                    {"tp", 1}, {"max_model_len", 8192}, {"max_num_seqs", 8}, {"kv_cache_dtype", "fp8"}}},
                        {"tuning", {{"tp_ownership", "kv=1"}, {"prefill_governor", "kind=budget"}}},
                        {"memory", {{"helper_budgets_mib", {7000}}, {"host_pool_mib", 9216}}}};
    s.ordered_devices = Json::array({{{"role_group", "engine_cards"},
                                      {"bdf", "0000:0d:00.0"},
                                      {"arch", "gfx1201"},
                                      {"hip_ordinal", 1},
                                      {"vram_total_mib", 24576}}});
    s.model_digest = std::string(64, 'd');
    s.power_profile = "stock";
    s.file_digests = {{"config.toml", std::string(64, 'e')},
                      {"heat.csv", std::string(64, 'f')},
                      {"calibration.toml", std::string(64, '0')},
                      {"experiment.json", std::string(64, '1')}};
    return s;
}
} // namespace

int main() {
    try {
        Temporary t;
        // FIPS 180-4 vectors and a multi-update block-boundary fixture guard
        // against changing the repository's existing manifest hash grammar.
        expect(bc::serving::sha256_hex("abc") ==
                   "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
               "incremental SHA-256 standard vector");
        expect(bc::serving::sha256_hex("") ==
                   "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
               "incremental SHA-256 empty vector");
        bc::serving::Sha256 stream;
        stream.update(std::string(63, 'a'));
        stream.update("b");
        stream.update(std::string(65, 'c'));
        expect(stream.hex_digest() ==
                   bc::serving::sha256_hex(std::string(63, 'a') + "b" + std::string(65, 'c')),
               "incremental SHA-256 must match flat hash across block boundaries");
        const fs::path model = t.root / "model.bin";
        const fs::path saved = t.root / "run-1" / "manifest-record.json";
        fs::create_directories(saved.parent_path());
        const fs::path work_root = t.root / "work";
        fs::create_directory(work_root);
        const fs::path index = ss::named_store_index(work_root, "fixture");
        expect(index.parent_path().parent_path() == work_root / "cache" &&
                   index != ss::named_store_index(work_root, "other-config"),
               "the named store lives under the work root, one index per config");
        {   // RSC51: the per-config host pool terms
            const fs::path terms_root = t.root / "terms-work";   // the store checks below count the folders of theirs
            const fs::path terms = ss::pool_terms_path(terms_root, "fixture");
            const std::string digest = bc::serving::sha256_hex("model");
            expect(terms != ss::pool_terms_path(terms_root, "other-config") && !ss::read_pool_terms(terms, digest),
                   "no record reads as none, one record per config");
            ss::write_pool_terms(terms, {digest, 1271398400, 10920448});
            const auto read = ss::read_pool_terms(terms, digest);
            expect(read && read->embedding_bytes == 1271398400 && read->staging_bytes == 10920448, "the terms round trip");
            expect(!ss::read_pool_terms(terms, bc::serving::sha256_hex("other model")), "another model's terms are not read");
            for (const std::string bad : {std::string("{"), std::string("{\"version\":1}"),
                     "{\"version\":1,\"model_digest\":\"" + digest + "\",\"host_embedding_bytes\":-1,\"staging_bytes\":0}"}) {
                write(terms, bad);
                expect(!ss::read_pool_terms(terms, digest), "a damaged, missing or negative term reads as none");
            }
        }
        std::string contents((2U * 1024U * 1024U) + 5U, 'm');
        write(model, contents);
        const std::string first = ss::complete_file_identity(model);
        expect(first == ss::complete_file_identity_bytes(contents),
               "identity from authenticated multi-megabyte bytes must match the streamed path identity");
        std::string old_accumulator = "bigcherry/rsc12/chunked-file-v1\n";
        constexpr size_t chunk_bytes = size_t{1024} * size_t{1024};
        for (size_t off = 0; off < contents.size(); off += chunk_bytes) {
            const size_t count = std::min(chunk_bytes, contents.size() - off);
            old_accumulator +=
                std::to_string(count) + ":" + bc::serving::sha256_hex(contents.substr(off, count)) + "\n";
        }
        expect(first ==
                   bc::serving::sha256_hex("bytes=" + std::to_string(contents.size()) + "\n" + old_accumulator),
               "streamed full fingerprint must preserve the chunk digest used for small files");

        // The key takes the model's container identity (serving_test covers it); here any two digests stand for two.
        const std::string model_id(64, 'd');
        const std::string model_other(64, '9');

        auto s = base();
        s.model_digest = model_id;
        const auto base_with_model = [&] {
            auto b = base();
            b.model_digest = model_id;
            return b;
        };
        const std::string original = ss::static_resolution_key(s);
        expect(original == ss::static_resolution_key(base_with_model()), "equal static inputs mean equal key");
        const auto changed = [&](const std::string& what) {
            expect(ss::static_resolution_key(s) != original, what + " must invalidate stored key");
            s = base_with_model();
        };
        const auto unchanged = [&](const std::string& what) {
            expect(ss::static_resolution_key(s) == original, what + " must NOT invalidate the stored key");
            s = base_with_model();
        };
        // The key is what the engine's memory measurement depends on: each keyed group is a miss.
        for (const auto& [name, value] : std::vector<std::pair<std::string, Json>>{
                 {"tp", 2}, {"max_model_len", 16384}, {"max_num_seqs", 4}, {"max_num_batched_tokens", 4096},
                 {"kv_cache_dtype", "bf16"}, {"num_speculative_tokens", 1}, {"checkpoint_interval", 2048},
                 {"no_prefix_cache", "on"}, {"prefix_resume", "off"}, {"placement", "vram"},
                 {"ngram_placement", "disk"}, {"tp_wire", "wht6"}, {"kernels", "libother"}, {"gpu_headroom_mib", 512}}) {
            s.effective_values["engine"][name] = value;
            changed("engine." + name);
        }
        for (const char* name : {"tp_ownership", "expert_split", "state_cache_dtype", "p2p", "pipelined_prefill",
                                 "pipelined_prefill_min_rows", "prefill_interleave"}) {
            s.effective_values["tuning"][name] = "other";
            changed(std::string("tuning.") + name);
        }
        s.effective_values["tuning"]["expert_split"] = "128,128";
        const auto split_key = ss::static_resolution_key(s);
        expect(split_key != original, "whole-expert layout must not reuse a width-sharded plan");
        s.effective_values["tuning"]["expert_split"] = "96,160";
        expect(ss::static_resolution_key(s) != split_key, "unequal expert ownership must invalidate stored key");
        s = base_with_model();
        for (const char* section : {"limits", "lora", "vision"}) {
            s.effective_values[section] = {{"x", 1}};
            changed(section);
        }
        // A native YAML's own stated options: the vision tower and anything else the resolver does not project. The plan
        // sequence of one config: tower on (measure), unchanged (reuse), tower off (re-measure), unchanged, on again.
        {
            const auto key_for = [&](std::map<std::string, std::vector<std::string>> stated) {
                auto k = base_with_model();
                k.native_options = ss::plan_native_options(stated);
                return ss::static_resolution_key(k);
            };
            const std::map<std::string, std::vector<std::string>> enabled = {{"--max-model-len", {"65536"}}, {"--temp", {"0.7"}}};
            auto disabled = enabled;
            disabled["--mm-max-patches"] = {"0"};
            const std::string on = key_for(enabled), off = key_for(disabled);
            expect(on != off, "stating mm-max-patches 0 changes the key");
            expect(key_for(enabled) == on && key_for(disabled) == off, "start 2 and 4: an unchanged config reuses");
            expect(key_for(enabled) == on, "start 5: re-enabling finds the first plan again");
            auto sampled = disabled;
            sampled["--temp"] = {"0.2"};
            sampled["--top-p"] = {"0.9"};
            sampled["--port"] = {"9"};
            sampled["--model"] = {"/elsewhere/model.rad"};
            expect(key_for(sampled) == off, "sampling, listener and model path are plan-neutral");
            auto draft = enabled;
            draft["--draft-hybrid"] = {"off"};
            expect(key_for(draft) == on, "changing draft proposal source preserves the measured plan");
            draft["--num-speculative-tokens"] = {"7"};
            expect(key_for(draft) != on, "draft depth still changes the plan");
            auto vision = enabled;
            vision["--vision-tower-placement"] = {"host"};
            expect(key_for(vision) != on, "the tower placement is keyed");
            auto unknown = enabled;
            unknown["--some-future-option"] = {"1"};
            expect(key_for(unknown) != on, "an unclassified option is keyed (fail-safe)");
        }
        s.effective_values["memory"]["helper_budgets_mib"] = {14000};
        changed("helper budgets");
        s.effective_values["memory"]["host_pool_mib"] = 16384;
        changed("the configured host pool");
        s.ordered_devices[0]["arch"] = "gfx1100";
        changed("GPU architecture");
        s.ordered_devices[0]["vram_total_mib"] = 32768;
        changed("VRAM total");
        s.ordered_devices.push_back(s.ordered_devices[0]);
        changed("another card");
        s.model_digest = model_other;
        changed("another model container");
        // Everything else is provenance for the key: it re-seals the stored measurement, never re-measures it.
        s.effective_values["layout"]["name"] = "renamed";
        unchanged("the config name");
        s.effective_values["tuning"]["prefill_governor"] = "kind=off";
        unchanged("the prefill governor");
        s.effective_values["engine"]["rope_scaling"] = "linear";
        unchanged("an unlisted engine setting");
        s.operator_sets = {"helper.combine_min_rows=3"};
        unchanged("an operator --set of an unlisted setting");
        s.ordered_devices[0]["bdf"] = "0000:0e:00.0";
        unchanged("a card's bus address");
        s.power_profile = "efficient";
        unchanged("the power profile");
        for (const char* file : {"config.toml", "heat.csv", "calibration.toml", "experiment.json"}) {
            s.file_digests[file][0] = 'a';
            unchanged(file);
        }
        // A schema update that adds a defaulted option stales nothing: at its default it is neither in the key nor
        // among the recorded input digests (which decide whether a stored manifest is sealed again).
        const auto recorded = ss::static_input_digests(s);
        for (const char* section : {"engine", "tuning", "limits", "lora", "vision", "helper"}) {
            const std::string what = std::string("a new defaulted option in ") + section;
            s.defaults[std::string(section) + ".added_later"] = 7;
            s.effective_values[section]["added_later"] = 7;
            expect(ss::static_input_digests(s) == recorded, what + " changes no recorded input");
            unchanged(what);
        }
        s.defaults["engine.added_later"] = 7;
        s.effective_values["engine"]["added_later"] = 8;
        expect(ss::static_input_digests(s) != recorded, "the same option away from its default is a changed input");
        s = base_with_model();
        // What a different installed build changes, and the run's own transport, is provenance, not identity.
        s.effective_values["engine"]["radiance_home"] = "/installed/other-build/radiance_home";
        unchanged("the installed runtime path");
        s = [&] {
            auto projected = base_with_model();
            projected.effective_values["handoff"] = {{"shm", "/r3-serve-first"}};
            projected.effective_values["memory"] = {{"host_kv_mib", 8}};
            return projected;
        }();
        const std::string with_transport = ss::static_resolution_key(s);
        s.effective_values["handoff"] = {{"shm", "/r3-serve-second"}};
        s.effective_values["memory"] = {{"host_kv_mib", 2}};
        expect(ss::static_resolution_key(s) == with_transport,
               "the per-start transport name and the host KV tier never enter the key");
        // The live heat file defaults to a path under the start's run directory: where it is written never
        // decides the plan, whether it is recorded at all does.
        s = base_with_model();
        s.effective_values["handoff"] = {{"histogram", "/runs/first/heat.live"}};
        const std::string with_histogram = ss::static_resolution_key(s);
        s.effective_values["handoff"] = {{"histogram", "/runs/second/heat.live"}};
        expect(ss::static_resolution_key(s) == with_histogram, "the run-directory heat path never enters the key");
        s = base_with_model();
        s.effective_values["handoff"] = {{"heat", "/prefix-a/heat/mixed.hot-first"}};
        const std::string with_heat = ss::static_resolution_key(s);
        s.effective_values["handoff"] = {{"heat", "/prefix-b/heat/mixed.hot-first"}};
        expect(ss::static_resolution_key(s) == with_heat, "the installed location of the heat file never enters the key");
        s.file_digests["heat.csv"][0] = 'b';
        expect(ss::static_resolution_key(s) == with_heat, "changed heat bytes do not re-measure");
        s = base_with_model();
        s.ordered_devices[0]["vram_available_mib"] = 42;
        bool unexpected_live = false;
        try {
            (void)ss::static_resolution_key(s);
        } catch (const std::exception&) {
            unexpected_live = true;
        }
        expect(unexpected_live, "live VRAM must not enter a static fingerprint");
        s = base_with_model();

        write(saved, "unchanged strict-v2 manifest bytes\n");
        const std::string digest = ss::complete_file_identity_bytes("unchanged strict-v2 manifest bytes\n");
        expect(digest == ss::complete_file_identity(saved),
               "fingerprint over authenticated bytes must preserve the persisted chunked identity");

        // The store is reached from any later run directory: it names the run that wrote the manifest.
        ss::StoredManifestIndex entry{original, saved.filename().string(), digest, model_id};
        entry.directory = saved.parent_path().string();
        entry.input_digests = ss::static_input_digests(s);
        ss::write_stored_index(index, entry);
        using Outcome = ss::PlanReuseOutcome;
        const auto now_inputs = ss::static_input_digests(s);
        auto outcome = [&]() {
            return ss::lookup_stored_manifest(index, original, now_inputs);
        };
        expect(ss::read_stored_index(index).input_digests == now_inputs, "per-input digests round-trip");
        {
            const auto hit = outcome();
            expect(hit.outcome == Outcome::hit && hit.manifest == saved,
                   "a later start in another run dir finds the manifest the earlier start stored");
            const std::string line = ss::plan_reuse_line(hit);
            expect(line.find("stored plan reused") != std::string::npos && line.find('\n') == std::string::npos &&
                       line.find("no stored plan") == std::string::npos,
                   "a hit prints one reuse line");
        }
        {
            // The same key with something else moved: the stored bytes are not replayed, the measurement is carried.
            auto tweaked = s;
            tweaked.power_profile = "other-profile";
            expect(ss::static_resolution_key(tweaked) == original, "a power change keeps the key");
            const auto moved = ss::lookup_stored_manifest(index, original, ss::static_input_digests(tweaked));
            expect(moved.outcome == Outcome::carried && moved.manifest == saved &&
                       moved.changed_inputs == std::vector<std::string>{"power_profile"} &&
                       ss::plan_reuse_line(moved).find("changed since it was stored: power_profile") != std::string::npos,
                   "a carry names what moved: " + ss::plan_reuse_line(moved));
        }
        {
            // A different key: the line names the inputs that moved, from this start's digests.
            auto other = s;
            other.power_profile = "other-profile";
            other.model_digest = std::string(64, 'b');
            const auto changed = ss::lookup_stored_manifest(index, ss::static_resolution_key(other),
                                                            ss::static_input_digests(other));
            expect(changed.outcome == Outcome::static_key_changed && changed.inputs_recorded &&
                       changed.changed_inputs == std::vector<std::string>{"model_artifact", "power_profile"},
                   "a changed key names exactly the inputs that moved");
            const std::string line = ss::plan_reuse_line(changed);
            expect(line == "bc-serve: no stored plan reused (static key changed: model_artifact, power_profile); measuring",
                   "a miss prints one line naming the reason: " + line);
            auto other_file = s;
            other_file.file_digests["site"] = std::string(64, 'e');
            other_file.model_digest = std::string(64, 'b');
            const auto added = ss::lookup_stored_manifest(index, ss::static_resolution_key(other_file),
                                                          ss::static_input_digests(other_file));
            expect(added.changed_inputs == std::vector<std::string>{"file:site (new)", "model_artifact"},
                   "a new file input is named by its role");
            const auto unrecorded = ss::lookup_stored_manifest(index, std::string(64, 'a'));
            expect(unrecorded.outcome == Outcome::static_key_changed && !unrecorded.inputs_recorded &&
                       ss::plan_reuse_line(unrecorded).find("predates") != std::string::npos,
                   "a key change without current digests says so and does not invent leaves");
        }
        expect(ss::read_stored_index(index).digest == digest && ss::read_stored_index(index).directory == entry.directory,
               "index must preserve exact original-byte digest and run directory");
        {
            const auto absent = ss::lookup_stored_manifest(
                work_root / "cache" / "named-configs" / "never-written.json", original, now_inputs);
            expect(absent.outcome == Outcome::absent &&
                       ss::plan_reuse_line(absent) == "bc-serve: no stored plan reused (no stored entry); measuring",
                   "no index is absent");
        }
        {
            ss::PlanReuse carried;
            carried.outcome = Outcome::carried;
            const std::string line = ss::plan_reuse_line(carried);
            expect(line.find("bc-serve: stored plan carried") == 0 && line.find('\n') == std::string::npos &&
                       line.find("no stored plan reused") == std::string::npos && line.find("measuring") == std::string::npos,
                   "a carried plan prints one plain line that does not claim a miss: " + line);
            expect(std::string(ss::plan_reuse_outcome_name(Outcome::carried)) == "carried" &&
                       ss::plan_reuse_json(carried).at("outcome") == "carried",
                   "the carry is recorded under its own outcome");
        }
        {
            ss::PlanReuse refused;
            refused.outcome = Outcome::live_admission_refused;
            refused.detail = "not enough room";
            expect(ss::plan_reuse_line(refused) ==
                       "bc-serve: no stored plan reused (live admission refused: not enough room); measuring",
                   "live admission refusal line");
            refused.outcome = Outcome::carried_plan_unusable;
            refused.detail = "plan does not fit";
            expect(ss::plan_reuse_line(refused).find("stored plan unusable: plan does not fit") != std::string::npos,
                   "carried plan line");
            expect(ss::plan_reuse_json(refused).at("outcome") == "carried_plan_unusable", "outcome is recorded by name");
        }

        {   // The store keeps its own copy under the work root: it survives the run directory, one copy per key.
            const fs::path run_dir = t.root / "launcher-run";
            const auto publish = [&](const std::string& attempt, const std::string& text) {
                const fs::path m = run_dir / ("manifest-native-" + attempt + ".json");
                fs::create_directories(run_dir / "measurement-attempts" / attempt / "plan-cache");
                write(m, text);
                write(m.string() + ".s8-evidence.json", "{}");
                write(m.string() + ".replay-index.json", "{}");
                write(run_dir / "measurement-attempts" / attempt / "plan-cache" / "entry.json", "{}");
                ss::StoredManifestIndex mine{original, m.filename().string(), ss::complete_file_identity(m), model_id};
                mine.native_measurement = ss::StoredManifestIndex::NativeMeasurement{attempt, std::string(64, 'c')};
                mine.s8_digest = std::string(64, 'c');
                mine.input_digests = now_inputs;
                const fs::path own = ss::named_store_index(work_root, original);
                ss::publish_stored_measurement(own, mine, m);
                fs::remove_all(run_dir);
                const auto found = ss::lookup_stored_manifest(own, original, now_inputs);
                const fs::path store = own.parent_path() / (original + "." + attempt);
                expect(found.outcome == Outcome::hit && found.manifest == store / ("manifest-native-" + attempt + ".json") &&
                           fs::exists(store / "measurement-attempts" / attempt / "plan-cache" / "entry.json"),
                       "the published copy is reused after the run directory is deleted");
            };
            publish("11111111-2222-3333-4444-555555555555", "first");
            publish("66666666-2222-3333-4444-555555555555", "second");
            size_t directories = 0;
            for (const auto& item : fs::directory_iterator(work_root / "cache" / "named-configs"))
                directories += item.is_directory();
            expect(directories == 1, "one stored copy per key, replaced");
        }

        // A damaged store is a miss, never a refusal to start: the next measured manifest replaces it.
        write(saved, "tampered manifest\n");
        expect(outcome().outcome == Outcome::integrity_mismatch, "changed original bytes are an integrity miss, not a refusal");
        write(saved, "unchanged strict-v2 manifest bytes\n");
        fs::remove(saved);
        expect(outcome().outcome == Outcome::manifest_missing, "a removed run dir is a missing-manifest miss");
        write(saved, "unchanged strict-v2 manifest bytes\n");
        expect(outcome().outcome == Outcome::hit && outcome().manifest == saved, "restoring the bytes restores the hit");
        write(index, "{bad json");
        expect(outcome().outcome == Outcome::index_unreadable, "a corrupt index is an unreadable-entry miss");
        ss::write_stored_index(index, entry);
        ss::StoredManifestIndex relative = entry;
        relative.directory = "relative/run";
        bool relative_refused = false;
        try {
            ss::write_stored_index(index, relative);
        } catch (const std::exception&) {
            relative_refused = true;
        }
        expect(relative_refused, "the stored run directory must be absolute");
        ss::write_stored_index(index, {std::string(64, 'a'), saved.filename().string(), digest});
        expect(outcome().outcome == Outcome::static_key_changed,
               "a newer index replaces the selection without touching the old manifest");
        expect(fs::file_size(saved) == std::string("unchanged strict-v2 manifest bytes\n").size(),
               "index replacement must not modify stored bytes");
        write(index, "{\"version\":1,\"manifest\":\"../escape.json\",\"digest\":\"x\",\"key\":\"x\"}");
        bool refused = false;
        try {
            (void)ss::read_stored_index(index);
        } catch (const std::exception&) {
            refused = true;
        }
        expect(refused, "unsafe cache index must refuse even under root");
        // RED P2-7: a corrupt sparse index must be rejected before allocating
        // its full apparent size. Limit the child virtual address space so the
        // test remains safe even when the original unbounded read regresses.
        fs::resize_file(index, 512ULL * 1024ULL * 1024ULL);
        const pid_t child = ::fork();
        expect(child >= 0, "fork bounded index verifier");
        if (child == 0) {
            // ASan needs a large virtual address space for shadow mappings,
            // so preserve the 64 MiB cap only in the unsanitized regression.
#ifndef BC_TEST_ADDRESS_SANITIZER
            const rlimit budget{64ULL * 1024ULL * 1024ULL, 64ULL * 1024ULL * 1024ULL};
            if (::setrlimit(RLIMIT_AS, &budget) != 0)
                ::_exit(30);
#endif
            try {
                (void)ss::read_stored_index(index);
                ::_exit(31);
            } catch (const std::exception& e) {
                ::_exit(std::string(e.what()).find("exceeds 8 KiB") != std::string::npos ? 0 : 32);
            }
        }
        int exit_status = 0;
        expect(::waitpid(child, &exit_status, 0) == child, "wait on bounded index verifier");
        expect(WIFEXITED(exit_status) && WEXITSTATUS(exit_status) == 0,
               "oversized sparse index must refuse at 8193 bytes, without allocating it");
        std::cout << "RSC12 static manifest reuse/rewrite/refusals passed\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "RSC12 static manifest cache test: " << error.what() << '\n';
        return 1;
    }
}
