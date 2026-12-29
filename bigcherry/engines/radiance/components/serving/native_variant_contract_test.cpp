// Card-free variant contract: the same matched inspector that serves a named native YAML,
// with the typed BigCherry extension. Provenance never alters a parent or resolves inheritance.
#define _GNU_SOURCE 1
#include "native_fleet_config.h"
#include "xbigcherry.h"

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <map>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>

namespace {
using Json = nlohmann::json;
namespace fs = std::filesystem;
using Documents = std::map<std::string, Json>;
using Leaves = std::map<std::string, Json>;

void require(bool ok, const std::string& why) {
    if (!ok) throw std::runtime_error("native variant contract: " + why);
}

std::string read_text(const fs::path& path) {
    std::ifstream in(path, std::ios::binary);
    require(bool(in), "cannot read " + path.filename().string());
    return {std::istreambuf_iterator<char>(in), {}};
}

Json inspect(const std::string& yaml) {
    const int fd = ::memfd_create("bc-variant-contract", MFD_CLOEXEC | MFD_ALLOW_SEALING);
    require(fd >= 3, "cannot create sealed inspection input");
    std::size_t off = 0;
    while (off < yaml.size()) {
        const ssize_t n = ::write(fd, yaml.data() + off, yaml.size() - off);
        require(n > 0, "cannot write inspection input");
        off += static_cast<std::size_t>(n);
    }
    require(::fcntl(fd, F_ADD_SEALS, F_SEAL_WRITE | F_SEAL_GROW | F_SEAL_SHRINK | F_SEAL_SEAL) == 0,
            "cannot seal inspection input");
    const std::string number = std::to_string(fd);
    char program[] = "radiance", command[] = "--bc-inspect-native-config";
    char* argv[] = {program, command, const_cast<char*>(number.c_str()), nullptr};
    std::ostringstream captured;
    std::streambuf* before = std::cout.rdbuf(captured.rdbuf());
    const auto status = bc::serving::inspect_native_fleet_config_command(3, argv);
    std::cout.rdbuf(before);
    ::close(fd);
    require(status && *status == 0, "matched native inspector refused YAML");
    const Json report = Json::parse(captured.str());
    require(report.at("protocol") == "bigcherry.native-fleet-inspect/v4", "inspector protocol changed");
    return report.at("engine");
}

void flatten(const Json& node, const std::string& prefix, Leaves& out) {
    if (node.is_object()) {
        for (auto it = node.begin(); it != node.end(); ++it)
            flatten(it.value(), prefix.empty() ? it.key() : prefix + "." + it.key(), out);
    } else {
        out[prefix] = node; // Arrays are ordered leaves, null is present (not missing).
    }
}

Leaves authored(const Json& doc) {
    Leaves out;
    flatten(doc, "", out);
    out.erase("x-bigcherry.description");
    out.erase("x-bigcherry.recommended");   // a mark for listings (bc-serve init), not a serving difference
    out.erase("x-bigcherry.variant-of");
    out.erase("x-bigcherry.differs");
    out.erase("server.port"); // Intentional endpoint exemption; actual port remains inspected.
    return out;
}

std::set<std::string> changed(const Leaves& a, const Leaves& b) {
    std::set<std::string> result;
    for (const auto& [key, value] : a) {
        auto it = b.find(key);
        if (it == b.end() || it->second != value) result.insert(key);
    }
    for (const auto& [key, value] : b)
        if (!a.contains(key)) result.insert(key);
    return result;
}

void audit(const Documents& docs) {
    for (const auto& [name, doc] : docs) {
        const auto x = bc::serving::decode_x_bigcherry(doc.at("x-bigcherry"));
        if (!x.variant_of) {
            require(x.differs.empty(), name + ": base declares differs");
            continue;
        }
        std::set<std::string> visited{name};
        std::string ancestor = *x.variant_of;
        for (;;) {
            require(visited.insert(ancestor).second, name + ": parent cycle");
            const auto found = docs.find(ancestor);
            require(found != docs.end(), name + ": unknown parent " + ancestor);
            const auto parent = bc::serving::decode_x_bigcherry(found->second.at("x-bigcherry")).variant_of;
            if (!parent) break;
            ancestor = *parent;
        }
        const auto parent = docs.at(*x.variant_of);
        const std::set<std::string> declared(x.differs.begin(), x.differs.end());
        require(declared.size() == x.differs.size(), name + ": duplicate differs path");
        const auto actual = changed(authored(doc), authored(parent));
        require(actual == declared, name + ": authored differences disagree with declaration");
    }
}

// Inspector paths that a *native* models.* declaration is permitted to change. The test
// checks every reported native field; this is not a new parser or a runtime setting map.
std::set<std::string> native_paths(const std::string& path) {
    if (path == "server.kernels") return {"kernels", "options.--kernels"};
    if (!path.starts_with("models.")) return {};
    const auto last = path.rfind('.');
    const std::string key = path.substr(last + 1);
    const std::map<std::string, std::set<std::string>> fields = {
        {"model", {"model"}},
        {"max-model-len", {"max_context"}},
        {"max-num-seqs", {"max_sequences"}},
        {"max-num-batched-tokens", {"settings.max_batched_tokens"}},
        {"kv-cache-dtype", {"settings.kv_dtype"}},
        {"overlap-size", {"settings.overlap_size"}},
        {"kv-cache-method", {"settings.kv_cache_method"}},
        {"rope-scaling", {"settings.rope_scaling"}},
        {"num-speculative-tokens", {"settings.speculative_tokens"}},
        {"kv-cache-tokens", {}},
        {"draft-depth", {}},
        {"draft-depth-load", {}},
        {"draft-verify", {}},
        {"draft-short-from", {}},
        {"prefix-cache-early-publish", {}},
        {"prefill-governor", {"tuning.prefill_governor"}},
        {"prefill-interleave", {"scheduler.interleave_authored", "scheduler.interleave_steps",
                                 "scheduler.interleave_share", "settings.prefill_interleave"}},
    };
    auto found = fields.find(key);
    require(found != fields.end(), "new native differing field needs inspector coverage: " + path);
    auto paths = found->second;
    paths.insert("options.--" + key);
    return paths;
}

// Compare the typed extension, not only authored YAML leaf spelling. The native
// inspector returns the same sealed subtree the owner feeds to this decoder.
Json typed_extension(const bc::serving::XBigcherry& x) {
    Json out = {{"power", x.power}, {"service", x.service}, {"memory", x.memory},
                {"handoff", x.handoff}, {"helper", x.helper}, {"kernels", x.kernels}};
    out["ranks"] = Json::array();
    for (const auto& rank : x.ranks)
        out["ranks"].push_back({{"arch", rank.arch}, {"count", rank.count}});
    out["helpers"] = Json::array();
    for (const auto& helper : x.helpers) {
        Json item = {{"arch", helper.arch}, {"count", helper.count}, {"placement", helper.placement}};
        if (helper.budget_mib) item["budget-mib"] = *helper.budget_mib;
        if (helper.share) item["share"] = *helper.share;
        out["helpers"].push_back(std::move(item));
    }
    return Json{{"x-bigcherry", std::move(out)}};
}

void test_shipped() {
    Documents docs;
    std::map<std::string, Json> inspected;
    for (const auto& item : fs::directory_iterator(BC_CONFIGS_DIR)) {
        if (item.path().extension() != ".yaml") continue;
        const std::string name = item.path().stem().string();
        const auto yaml = read_text(item.path());
        auto [it, inserted] = docs.emplace(name, bc::serving::yaml_document_json(yaml, "native-variant"));
        require(inserted, "duplicate config stem");
        const auto engine = inspect(yaml);
        require(engine.at("x_bigcherry") == it->second.at("x-bigcherry"),
                name + ": inspector and typed YAML subtree disagree");
        const auto x = bc::serving::decode_x_bigcherry(engine.at("x_bigcherry"));
        require(x.rank_count() == engine.at("tp"), name + ": typed ranks disagree with native tp");
        const Json& model = it->second.at("models").begin().value();
        require(engine.at("model") == model.at("model"), name + ": native model path changed");
        if (model.contains("max-model-len"))
            require(engine.at("max_context") == model.at("max-model-len"), name + ": native context changed");
        if (model.contains("max-num-seqs"))
            require(engine.at("max_sequences") == model.at("max-num-seqs"), name + ": native sessions changed");
        if (model.contains("max-num-batched-tokens"))
            require(engine.at("settings").at("max_batched_tokens") == model.at("max-num-batched-tokens"),
                    name + ": native batching changed");
        inspected.emplace(name, engine);
    }
    require(!docs.empty(), "no installed candidate YAMLs");
    audit(docs);

    for (const auto& [name, doc] : docs) {
        const auto x = bc::serving::decode_x_bigcherry(doc.at("x-bigcherry"));
        if (!x.variant_of) continue;
        auto child = inspected.at(name);
        auto parent = inspected.at(*x.variant_of);
        require(child.at("listener").at("port") == doc.at("server").at("port"),
                name + ": inspected endpoint changed");
        // The native inspector reports defaults, authored-vs-omitted status and normalized aliases.
        // Provenance and the intentionally excluded endpoint are not model semantics.
        child.erase("x_bigcherry");
        parent.erase("x_bigcherry");
        child["listener"].erase("port");
        parent["listener"].erase("port");
        Leaves a, b;
        flatten(child, "", a);
        flatten(parent, "", b);
        std::set<std::string> permitted;
        for (const auto& path : x.differs) {
            auto portion = native_paths(path);
            permitted.insert(portion.begin(), portion.end());
        }
        for (const auto& field : changed(a, b))
            require(permitted.contains(field), name + ": undeclared resolved native change in " + field);

        Leaves typed_a, typed_b;
        flatten(typed_extension(x), "", typed_a);
        const auto parent_x = bc::serving::decode_x_bigcherry(docs.at(*x.variant_of).at("x-bigcherry"));
        flatten(typed_extension(parent_x), "", typed_b);
        std::set<std::string> typed_permitted;
        for (const auto& path : x.differs)
            if (path.starts_with("x-bigcherry.")) typed_permitted.insert(path);
        for (const auto& path : changed(typed_a, typed_b))
            require(typed_permitted.contains(path), name + ": undeclared typed extension change in " + path);

        // A true alias with no authored changes must have identical effective native and BC settings.
        if (x.differs.empty())
            require(a == b && typed_a == typed_b, name + ": declared alias is not semantically equal");
    }
}

Json tiny(std::string name, std::string parent = "", Json diffs = Json::array()) {
    Json x = {{"schema", 1}, {"description", name}, {"ranks", Json::array({{{"arch", "gfx1100"}, {"count", 1}}})}};
    if (!parent.empty()) {
        x["variant-of"] = parent;
        x["differs"] = diffs;
    }
    return {{"cards", Json::array({0})}, {"models", {{"tiny", {{"model", "tiny.rad"}}}}},
            {"server", {{"port", 8000}}}, {"x-bigcherry", x}};
}

void refused(const Documents& docs, const std::string& problem) {
    try { audit(docs); } catch (const std::exception& e) {
        require(std::string(e.what()).find(problem) != std::string::npos,
                "wrong refusal: " + std::string(e.what()));
        return;
    }
    throw std::runtime_error("native variant contract: expected " + problem);
}

void test_edges() {
    // Missing and explicit null are *different authored values*, even if an optional
    // field later resolves to its default. A removed leaf is also a declared change.
    auto base = tiny("base");
    auto child = tiny("child", "base", Json::array({"x-bigcherry.helper.combine"}));
    child["x-bigcherry"]["helper"] = {{"combine", nullptr}};
    refused({{"base", base}, {"child", child}}, "must be true or false");
    child["x-bigcherry"]["helper"] = {{"combine", true}};
    audit({{"base", base}, {"child", child}});
    auto lanes = tiny("base");
    lanes["x-bigcherry"]["handoff"] = {{"small-lanes", {4, 32}}};
    audit({{"base", lanes}});
    lanes["x-bigcherry"]["handoff"] = {{"small-lanes", Json::array()}};
    refused({{"base", lanes}}, "nonempty list");
    auto removed = child;
    removed["x-bigcherry"]["helper"].erase("combine");
    removed["x-bigcherry"]["differs"] = Json::array();
    audit({{"base", base}, {"child", removed}});
    base["x-bigcherry"]["helper"] = {{"combine", true}};
    child["x-bigcherry"].erase("helper");
    audit({{"base", base}, {"child", child}}); // removed leaf, declared

    auto bad = tiny("bad", "absent", Json::array());
    refused({{"bad", bad}}, "unknown parent");
    refused({{"a", tiny("a", "a")}}, "parent cycle");
    refused({{"a", tiny("a", "b")}, {"b", tiny("b", "a")}}, "parent cycle");
    bad = tiny("bad", "base", Json::array({"models.tiny.model", "models.tiny.model"}));
    refused({{"base", tiny("base")}, {"bad", bad}}, "duplicate differs");
    bad = tiny("bad", "base", Json::array());
    bad["server"]["port"] = 9000;
    audit({{"base", tiny("base")}, {"bad", bad}}); // endpoint exemption
    bad["models"]["tiny"]["model"] = "different.rad";
    refused({{"base", tiny("base")}, {"bad", bad}}, "authored differences");

    const auto defaulted = inspect("cards: [0]\nmodels:\n  tiny: {model: tiny.rad}\n");
    const auto explicit_default = inspect("cards: [0]\nmodels:\n  tiny: {model: tiny.rad, max-num-batched-tokens: 2048}\n");
    require(defaulted.at("settings").at("max_batched_tokens") ==
            explicit_default.at("settings").at("max_batched_tokens"),
            "native omitted/explicit default changed effective value");
    // Authored absence and authored null must not collapse before decoding.
    const Json null_doc = bc::serving::yaml_document_json(
        "cards: [0]\nmodels:\n  tiny: {model: tiny.rad, max-num-batched-tokens: null}\n", "variant-null");
    const Json absent_doc = bc::serving::yaml_document_json(
        "cards: [0]\nmodels:\n  tiny: {model: tiny.rad}\n", "variant-absent");
    require(null_doc.at("models").at("tiny").contains("max-num-batched-tokens") &&
            null_doc.at("models").at("tiny").at("max-num-batched-tokens").is_null() &&
            !absent_doc.at("models").at("tiny").contains("max-num-batched-tokens"),
            "native YAML null and omitted were merged by parser");
    const auto off = inspect("cards: [0]\nmodels:\n  tiny: {model: tiny.rad, p2p: \"off\"}\n");
    const auto plain = inspect("cards: [0]\nmodels:\n  tiny: {model: tiny.rad, p2p: off}\n");
    require(off.at("tuning").at("p2p") == plain.at("tuning").at("p2p"),
            "quoted/plain off alias did not resolve alike");

    const auto alias = bc::serving::yaml_document_json(
        "x-bigcherry:\n  schema: 1\n  description: &label alias\n  ranks: [{arch: gfx1100, count: 1}]\n"
        "  handoff: {histogram: *label}\n", "variant-alias");
    require(bc::serving::decode_x_bigcherry(alias.at("x-bigcherry")).handoff.at("histogram") == "alias",
            "native YAML alias not resolved by typed extension");
    {   // x-bigcherry.diagnostics: the buffer probe and the log level are typed keys; any other key is refused
        const auto diag = bc::serving::yaml_document_json(
            "x-bigcherry:\n  schema: 1\n  description: d\n  ranks: [{arch: gfx1100, count: 1}]\n"
            "  diagnostics: {probe-buffers: \"pre_attn,post,logits\", log-level: trace}\n", "variant-diagnostics");
        const auto x = bc::serving::decode_x_bigcherry(diag.at("x-bigcherry"));
        require(x.diagnostics.at("probe-buffers") == "pre_attn,post,logits" && x.diagnostics.at("log-level") == "trace",
                "x-bigcherry.diagnostics did not decode");
        const auto oracle = bc::serving::yaml_document_json(
            "x-bigcherry:\n  schema: 1\n  description: d\n  ranks: [{arch: gfx1100, count: 1}]\n"
            "  diagnostics: {op-oracle: \"*\", op-oracle-from: \"120\", op-oracle-max: \"400\"}\n", "variant-oracle");
        require(bc::serving::decode_x_bigcherry(oracle.at("x-bigcherry")).diagnostics.at("op-oracle-max") == "400",
                "x-bigcherry.diagnostics.op-oracle-max did not decode");
        const auto stamped = bc::serving::yaml_document_json(
            "x-bigcherry:\n  schema: 1\n  description: d\n  ranks: [{arch: gfx1100, count: 1}]\n"
            "  diagnostics: {aql-stamp: \"8\", aql-stamp-out: \"/run/stamps.csv\"}\n", "variant-stamp");
        require(bc::serving::decode_x_bigcherry(stamped.at("x-bigcherry")).diagnostics.at("aql-stamp-out") == "/run/stamps.csv",
                "x-bigcherry.diagnostics.aql-stamp-out did not decode");
        const auto stray = bc::serving::yaml_document_json(
            "x-bigcherry:\n  schema: 1\n  description: d\n  ranks: [{arch: gfx1100, count: 1}]\n"
            "  diagnostics: {env: RADIANCE_LOG}\n", "variant-diagnostics-stray");
        bool refused = false;
        try { (void)bc::serving::decode_x_bigcherry(stray.at("x-bigcherry")); } catch (const std::exception&) { refused = true; }
        require(refused, "x-bigcherry.diagnostics accepted a key that is not a typed diagnostic");
    }
    Json list = {{"x-bigcherry", {{"ranks", Json::array({1, 2})}}}};
    Json reversed = {{"x-bigcherry", {{"ranks", Json::array({2, 1})}}}};
    require(changed(authored(list), authored(reversed)).contains("x-bigcherry.ranks"),
            "array ordering was ignored");
}
}  // namespace

void test_native_variant_contract() {
    // The inspect command is deliberately device-free. Hide any devices as the real owner does.
    require(::setenv("ROCR_VISIBLE_DEVICES", "-1", 1) == 0 &&
            ::setenv("HIP_VISIBLE_DEVICES", "-1", 1) == 0, "could not hide GPUs");
    test_edges();
    test_shipped();
}
