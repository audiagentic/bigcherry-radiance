#pragma once
#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>
#include <vector>
#include <nlohmann/json.hpp>

namespace bc::serving {

/* The calibration store (RSC01 "calibration cache", RSC03): parameters of the resource plan's derivation rules, each
 * fitted to named measurements. Seeds are read at run time from the release's data/calibration.yaml; a cache file RHP12 writes is layered on
 * top. Lookup picks the most specific matching entry (each of model, layout, objective it names counts one), the cache
 * winning at equal specificity; two entries of one source at the same specificity are an error. A missing entry is an
 * error: there is no built-in default. */
struct CalibrationMatch {
    std::string model, layout, objective;
};

struct Calibrated {
    nlohmann::json value;
    std::string source;     // "seed" or "cache"
    std::string seeded;     // the measurement's date
    std::string evidence;
    nlohmann::json match;
    // The provenance source explain shows: "calibrated (seed: <date>) <key>: <evidence>".
    std::string describe(const std::string& key) const;
};

// A TOML document as JSON (dates and times become null). Throws std::runtime_error with `where` on a parse error.
nlohmann::json toml_text_to_json(const std::string& text, const std::string& where);

class Calibration {
public:
    // `seed` is calibration.yaml (the release's data file); `cache` an optional refit file (TOML, written by the engine).
    static Calibration load(const nlohmann::json& seed, const std::filesystem::path& cache = {});
    // The release's seeds (data/calibration.yaml) plus `cache`.
    static Calibration standard(const std::filesystem::path& cache = {});
    // Adds the values a layout file states for itself (x-bigcherry.calibration, RSC52). Each applies to `layout` only, so it
    // names no layout of its own. It ranks above the release's seed and below the host's refit of equal specificity, and
    // its source reads "seed": it is a seed, kept with the layout.
    void add_layout(const std::string& layout, const nlohmann::json& entries);
    // The selected entry, or nothing when none matches (a parameter an objective does not use, e.g. no KV backing floor
    // for throughput). Ambiguous entries are an error.
    std::optional<Calibrated> find(const std::string& key, const CalibrationMatch& at) const;
    // As find(), but a missing entry is an error: there is no built-in default.
    Calibrated get(const std::string& key, const CalibrationMatch& at) const;
    // The selected entry's value, which must be an integer (the v1 contract has no fractional numbers).
    int64_t integer(const std::string& key, const CalibrationMatch& at) const;
    // What the cache file held that was not used (an unreadable file, a parse error, an invalid entry), one line each; the
    // release's seeds and the cache's good entries still apply. Empty for a clean cache.
    const std::vector<std::string>& problems() const { return problems_; }

private:
    struct Entry {
        std::string key, seeded, evidence, source;
        nlohmann::json match, value;
        int rank = 0;   // at equal specificity: 0 release seed, 1 the layout file's own, 2 the host's refit
    };
    std::vector<Entry> entries_;
    std::vector<std::string> problems_;
    // With `skipped`, an invalid entry is recorded there and left out; without it the first problem throws.
    static void parse(const nlohmann::json& root, const std::string& where, const std::string& source,
                      std::vector<Entry>& into, std::vector<std::string>* skipped = nullptr);
};

}  // namespace bc::serving
