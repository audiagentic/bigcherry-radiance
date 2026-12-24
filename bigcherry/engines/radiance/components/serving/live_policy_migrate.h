#pragma once
// Migration of a live-policy calibration store to the one new row form (calibration redesign, slice B): identity is the
// physical layout in plain text (the arch of each engine card and each helper card in role order, plus the model's name), the
// measured values are `costs` and carried workload `priors`, and nothing measured is ever dropped. The converter recognises the
// three old row forms by structure, not by version: rows with `calibration_inputs` (the key's inputs, the declared v2 form and
// the earlier detailed one) and rows with only a `plan_cache_key` hash. It is run explicitly (bc-serve calibration-migrate);
// serving never runs it.
#include <map>
#include <string>
#include <vector>
#include <nlohmann/json.hpp>

namespace bc::serving {

struct MigrateEnv {
    // Container header digest (container_identity) -> model name. A digest that is not here keeps its text as the model and is reported.
    std::map<std::string, std::string> model_names;
    // Configured layout name -> its identity {engine_cards, helper_cards, model}, for rows that carry only a key hash.
    std::map<std::string, nlohmann::json> layout_identities;
    std::string date;   // UTC date of the conversion, YYYY-MM-DD, for the provenance text
};

struct MigrateRow {
    std::string old_key;        // plan_cache_key of the stored row, "(new form)" for a row already converted
    std::string identity;       // "engine arches / helper arches / model"
    std::string placement;      // "active" | "history" | "unchanged"
    bool unmatched_model = false;
    bool unresolved = false;
    size_t values = 0;          // measured values carried (a noise ladder counts as one)
};

struct MigrateResult {
    std::string text;           // the store after conversion; the input when !changed
    bool changed = false;
    std::vector<MigrateRow> rows;
    size_t values_in = 0, values_out = 0;   // every measured value of every stored row, and of the result (history included)
};

// The text of a store holding these records (the one form; the converter and the writer both use it).
std::string live_policy_store_text(const std::vector<nlohmann::json>& records);
// Whether a measured value is a cost of one transaction (`costs`) rather than a workload statistic (`priors`).
bool live_policy_is_cost(const std::string& name);

// Converts the store text. Throws std::runtime_error (the store is left alone by the caller) on text that is not a store, a field
// the converter does not know how to carry, or a result that does not read back to what was intended.
MigrateResult migrate_live_policy_store(const std::string& text, const std::string& where, const MigrateEnv& env);

// The bc-serve command: reads `store`, converts, and unless `dry_run` writes the backup `store.pre-migrate-<date>[-N]` (mode
// 0444, never overwritten) and then the new store (temp file, fsync, rename). Returns the report lines.
std::vector<std::string> migrate_live_policy_file(const std::string& store, const MigrateEnv& env, bool dry_run);

}  // namespace bc::serving
