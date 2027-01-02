#include "effective.h"
#include "effective_features.h"
#include <stdexcept>

using namespace bc::serving::effective;
static void check(bool ok) {
    if (!ok) throw std::runtime_error("unexpected feature report");
}

// RSC55: the row shows the served length, with where it came from when that is not what was asked.
static void served_length_rows() {
    namespace eff = bc::serving::effective;
    const auto report = [](const char* source, const char* launched, const char* engine_value, int served) {
        Json doc = {{"config", "k"}, {"rows", Json::array({{{"option", "max-model-len"}, {"value", std::stoi(launched)},
                                                              {"source", source}, {"why", "layout"}}})}};
        const Json engine = {{"configuration", Json::array({{{"option", "--max-model-len"}, {"value", engine_value},
                                                             {"source", "default"}}})},
                             {"derived", Json::array()},
                             {"hardware", {{"run", {{"version", "x"}, {"max_model_len", served}}}}}};
        return eff::collect(doc, engine).at("rows").at(0);
    };
    const auto derived = report("derived", "89040", "1048576", 89040);
    check(derived["value"] == "89040" && derived["why"] == "limited by the cache; the model allows 1048576");
    const auto lowered = report("config", "262144", "257808", 257808);
    check(lowered["value"] == "257808" && lowered["asked_for"] == "262144" && lowered["why"] == "lowered from 262144");
    const auto same = report("config", "4096", "4096", 4096);
    check(same["value"] == "4096" && !same.contains("asked_for") && same["source"] != "derived");
}

int main() {
    served_length_rows();
    auto doc = launcher(Json::object(), Json::object(), "");
    const std::string ready = "r3_moe_worker: state prequeue=on lanes=2 wanted=2 reason=ready experts=35 bytes=6000000000\n";
    const std::string off = "r3_moe_worker: state prequeue=off lanes=0 wanted=0 reason=";
    const std::string end = " experts=10 bytes=100\n";
    {   // ENG29: helpers inside the engine share its log; each is read from the lines that name it, once
        const std::string log = "I engine line helper 1 \n"
            "r3_moe_worker: state prequeue=on lanes=2 wanted=2 reason=ready experts=35 bytes=6000000000 helper=1\n"
            "r3_moe_worker: state prequeue=off lanes=0 wanted=0 reason=disabled experts=7 bytes=100 helper=0\n"
            "r3_moe_worker: bootstrap_stage_timing {\"helper\":1,\"layers\":49}\n"
            "r3_moe_worker: warning: helper 0 planned 9 experts, holds 7; excluded layers 3\n"
            "r3_moe_worker: state prequeue=on lanes=1 wanted=1 reason=ready experts=3 bytes=5 helper=11";
        const std::string zero = helper_lines(log, 0), one = helper_lines(log, 1);
        check(helper_state(zero)["experts"] == 7 && helper_state(one)["experts"] == 35);
        check(helper_state(helper_lines(log, 11))["experts"] == 3 && helper_lines(log, 2).empty());
        check(one.find("bootstrap_stage_timing") != std::string::npos && zero.find("bootstrap_stage_timing") == std::string::npos);
        check(one.find("engine line") == std::string::npos);
        auto inside = doc;
        report_features(inside, "", {zero, one});
        check(inside["warnings"].size() == 1 && inside["warnings"][0].get<std::string>().starts_with("Helper 0 holds 7 of 9"));
    }
    auto fused = doc;
    report_features(fused, "bc: pipelined-prefill requested: fused", {});
    check(fused["features"]["pipelined_prefill"]["state"] == "not acting");
    check(fused["warnings"].size() == 1 && summary(fused).find("fused") != std::string::npos);
    auto eligible = doc;
    report_features(eligible, "bc: pipelined-prefill requested: ready", {});
    check(eligible["features"]["pipelined_prefill"]["state"] == "on" && eligible["warnings"].empty());
    auto active = doc;
    active["rows"].push_back({{"option","draft-depth"},{"value","adaptive"},{"source","config"}});
    report_features(active, "speculation: 'secret' proposes 7 token(s) in ONE block pass\nkv tiers: cache method test",
                    {ready, off + "cpu" + end});
    check(!active["features"].contains("pipelined_prefill"));
    check(active["warnings"].empty() && active.dump().find("secret") == std::string::npos);
    check(active["features"]["speculation"]["reason"] == "block, adaptive");
    check(active["features"]["kv_host_tier"]["state"] == "on");
    auto& pq = active["features"]["helper_prequeue"];
    check(pq["state"] == "on" && pq["helpers"][0]["lanes"] == 2 && pq["helpers"][0]["bytes"] == 6000000000ULL);
    check(pq["helpers"][1]["state"] == "does not apply");
    auto mixed = doc;
    report_features(mixed, "speculation: 'mtp' drafts 3 token(s) a step in 3 serial pass(es)", {ready, off+"refused"+end});
    check(mixed["features"]["speculation"]["reason"] == "serial, fixed");
    check(mixed["warnings"].size() == 1 && summary(mixed).find("warning: helper_prequeue") != std::string::npos);
    auto none = doc;
    report_features(none, "speculation: off -- this container carries no draft head\nkv tiers: off (unified memory)", {});
    check(none["warnings"].empty() && none["features"]["expert_workers"]["state"] == "off");
    check(none["features"]["speculation"]["state"] == "does not apply");
    check(helper_state(off+"disabled"+end)["state"] == "off");
    check(helper_state(off+"SECRET"+end).dump().find("SECRET") == std::string::npos);
    doc["rows"].push_back({{"option","num-speculative-tokens"},{"value",3}});
    doc["rows"].push_back({{"option","prefix-cache-mib"},{"value","100"}});
    auto partial = doc;
    report_features(partial, "speculation: 'x' proposes a tree of 7 node(s)\nspeculation: 'x' proposes 7 token(s) in ONE block pass\nkv tiers: cache method x",
                    {"r3_moe_worker: state prequeue=on lanes=1 wanted=2 reason=ready" + end});
    check(partial["features"]["speculation"]["reason"] == "tree");
    check(partial["warnings"].size() == 1 && partial.dump().find("1 of 2 lanes prepared") != std::string::npos);
    for (std::string failure : {"host tier was asked for but is OFF", "the host tier is off", "kv tiers: cache method x"}) {
        auto failed = doc;
        report_features(failed, failure + "\nkv tiers: off (no --prefix-cache-mib)", {});
        check(failed["features"]["kv_host_tier"]["state"] == "not acting");
    }
    report_features(doc, "engine ready", {});
    check(doc["warnings"].size() == 2);
    auto lowered = doc;
    lowered["warnings"] = lowered["warnings"].array();   // only this report's warnings are counted
    const std::string said = "W setting lowered: kv-cache-tokens 9 does not fit; 8 used";
    report_features(lowered, said + "\n" + said + "\nengine ready", {});
    // said twice, listed once, ahead of the features that are not acting
    check(lowered["warnings"][0] == "kv-cache-tokens 9 does not fit; 8 used");
    check(std::count(lowered["warnings"].begin(), lowered["warnings"].end(), lowered["warnings"][0]) == 1);
    auto ownership = doc;
    ownership["warnings"] = nlohmann::json::array();
    ownership["host_weight_bytes"] = 4ull << 30;
    report_features(ownership, "libr3: R3_MOE_WORKER layer 2 has protected experts; kept local",
                    {ready + "\nr3_moe_worker: warning: helper 0 planned 24 experts, holds 14; "
                             "excluded layers 2,7\n"});
    check(ownership["warnings"][0] == "Helper 0 holds 14 of 24 planned experts. Excluded layers 2,7.");
    check(ownership["warnings"][1] == "4.00 GiB of engine expert weights are in RAM on the fullest card. "
                                      "Layers with protected experts must stay on the engine path.");

}
