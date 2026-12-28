#pragma once
// Test-only fixtures for the engine-free resolver tests. Production reads a config from its native YAML through the engine's
// inspector; a card-free test has no engine, so a test hands the resolver the InspectedConfig directly. A Preset is read at
// run time from the layout of its name in BC_CONFIGS_DIR (test_layouts.cmake), with the component's own YAML reader and
// x-bigcherry decoder: nothing is copied from a layout into this source. A test that needs another shape builds a Preset
// by hand.
#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <map>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <nlohmann/json.hpp>

#include "serving.h"
#include "yaml_reader.h"

#ifndef BC_CONFIGS_DIR
#error "BC_CONFIGS_DIR must name the test layouts folder (test_layouts.cmake)"
#endif

namespace bc::serving::fixture {

struct Preset {
    std::string name, description, model;
    std::optional<std::string> tp_wire;
    std::vector<XRank> ranks;
    std::vector<XHelperGroup> helpers;
    nlohmann::json service = nlohmann::json::object(), memory = nlohmann::json::object(),
                   handoff = nlohmann::json::object(), helper = nlohmann::json::object(),
                   kernels = nlohmann::json::object();
    nlohmann::json calibration = nlohmann::json::array();
    // The YAML's native model options as typed resolver values (service.max_context=..., tuning.tp_ownership=...).
    std::vector<std::pair<std::string, nlohmann::json>> decisions;
};

inline std::filesystem::path preset_file(const std::string& name) {
    return std::filesystem::path(BC_CONFIGS_DIR) / (name + ".yaml");
}

// The native model options bc-serve's resolver reads, by resolver key.
inline const std::map<std::string, std::string>& native_settings() {
    static const std::map<std::string, std::string> keys = {
        {"max-model-len", "service.max_context"},
        {"max-num-seqs", "service.max_sessions"},
        {"max-num-batched-tokens", "engine.max_num_batched_tokens"},
        {"checkpoint-interval", "engine.checkpoint_interval"},
        {"placement", "engine.placement"},
        {"kv-cache-dtype", "engine.kv_cache_dtype"},
        {"ngram-placement", "engine.ngram_placement"},
        {"num-speculative-tokens", "engine.num_speculative_tokens"},
        {"prefix-resume", "engine.prefix_resume"},
        {"rope-scaling", "engine.rope_scaling"},
        {"p2p", "tuning.p2p"},
        {"pipelined-prefill", "tuning.pipelined_prefill"},
        {"pipelined-prefill-min-rows", "tuning.pipelined_prefill_min_rows"},
        {"prefill-governor", "tuning.prefill_governor"},
        {"prefill-interleave", "tuning.prefill_interleave"},
        {"tp-ownership", "tuning.tp_ownership"},
        {"expert-split", "tuning.expert_split"},
        {"expert-split-fit", "tuning.expert_split_fit"},
        {"busy-prefill-chunk", "tuning.busy_prefill_chunk"},
        {"state-cache-dtype", "tuning.state_cache_dtype"},
        {"tp-wire-min-kb", "tuning.tp_wire_min_kb"},
    };
    return keys;
}

inline Preset preset(const std::string& name) {
    std::ifstream in(preset_file(name), std::ios::binary);
    if (!in) throw std::runtime_error("no test layout named " + name + " in " + BC_CONFIGS_DIR);
    std::ostringstream text;
    text << in.rdbuf();
    const nlohmann::json doc = parse_yaml(text.str(), name + ".yaml");
    const nlohmann::json& model = doc.at("models").begin().value();
    const XBigcherry x = decode_x_bigcherry(doc.at("x-bigcherry"));
    Preset p;
    p.name = name;
    p.description = x.description;
    p.model = model.at("model").get<std::string>();
    if (model.contains("tp-wire")) p.tp_wire = model.at("tp-wire").get<std::string>();
    p.ranks = x.ranks;
    p.helpers = x.helpers;
    p.service = x.service;
    p.memory = x.memory;
    p.handoff = x.handoff;
    p.helper = x.helper;
    p.kernels = x.kernels;
    p.calibration = x.calibration;
    for (const auto& [option, key] : native_settings()) {
        if (!model.contains(option)) continue;
        nlohmann::json value = model.at(option);
        // The inspector reports automatic shares only in parsed_scheduler. The resolver setting holds a fixed step count.
        if (option == "prefill-interleave" && value.is_string() && value.get<std::string>().starts_with("auto")) continue;
        // The manifest's busy-chunk field carries native MODE text, also when the YAML states a token limit as an integer.
        if (option == "busy-prefill-chunk" && value.is_number_integer()) value = value.dump();
        p.decisions.emplace_back(key, value);
    }
    for (const auto& [table, section] : {std::pair{"tuning", &x.tuning}, std::pair{"diagnostics", &x.diagnostics}})
        for (const auto& [option, value] : section->items()) {
            std::string key = option;
            std::replace(key.begin(), key.end(), '-', '_');
            p.decisions.emplace_back(std::string(table) + "." + key, value);
        }
    return p;
}

// Whether a layout of this name exists; one that exists and does not read still throws in preset().
inline bool has_preset(const std::string& name) { return std::filesystem::is_regular_file(preset_file(name)); }

// What the inspector would hand the resolver for this preset. `configs` is the directory its YAML would live in (the
// bundle's @layouts/heat/... seeds resolve against it).
inline InspectedConfig inspected(const Preset& p, const std::filesystem::path& configs = "/fixture/configs") {
    InspectedConfig c;
    c.name = p.name;
    c.yaml_path = configs / (p.name + ".yaml");
    c.sha256 = std::string(64, '0');
    c.model = p.model;
    c.tp_wire = p.tp_wire;
    c.x.description = p.description;
    c.x.ranks = p.ranks;
    c.x.helpers = p.helpers;
    c.x.service = p.service;
    c.x.memory = p.memory;
    c.x.handoff = p.handoff;
    c.x.helper = p.helper;
    c.x.kernels = p.kernels;
    c.x.calibration = p.calibration;
    return c;
}

// Selects the preset for the resolver: options.inspected, its model-option settings ahead of the test's own decisions
// (a test's setting overrides), and layout.name.
inline void use(Options& options, const Preset& p, const std::filesystem::path& configs = "/fixture/configs") {
    options.inspected = inspected(p, configs);
    if (options.model_root.empty()) options.model_root = "/fixture/models";   // a preset's model path is relative
    auto sets = p.decisions;
    sets.emplace_back("layout.name", p.name);
    sets.insert(sets.end(), options.decisions.begin(), options.decisions.end());
    options.decisions = std::move(sets);
}
inline void use(Options& options, const std::string& name, const std::filesystem::path& configs = "/fixture/configs") {
    use(options, preset(name), configs);
}

}  // namespace bc::serving::fixture
