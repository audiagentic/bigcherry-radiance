#include "effective.h"
#include "effective_features.h"
#include <stdexcept>

using namespace bc::serving::effective;
static void check(bool ok) {
    if (!ok) throw std::runtime_error("unexpected feature report");
}

int main() {
    auto doc = launcher(Json::object(), Json::object(), "");
    const std::string ready = "r3_moe_worker: state prequeue=on lanes=2 wanted=2 reason=ready experts=35 bytes=6000000000\n";
    const std::string off = "r3_moe_worker: state prequeue=off lanes=0 wanted=0 reason=";
    const std::string end = " experts=10 bytes=100\n";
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
}
