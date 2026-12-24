#pragma once
/* The lab experiment a quality score or foreground serve runs with (`bc-serve quality ... --lab-experiment FILE`): a placement
 * experiment (spec.experiment.placement), or the helper lanes' request trace (spec.experiment.diagnostics.lanes.trace_level,
 * ENG05) and nothing else. The file is the JSON object bc-serve writes into spec.experiment of the lab-profile manifest; it
 * is read once and checked completely before any GPU is touched. */
#include <cstdint>
#include <filesystem>

#include <nlohmann/json.hpp>

namespace bc::serving {

struct LabPlacementExperiment {
    nlohmann::json document;   // the validated spec.experiment object, as the manifest writer takes it
    uint64_t transactions = 0; // placement proposals the schedule issues: steps x repeat
    uint64_t epoch_cycle_s = 0; // a same-placement epoch cycle period (observe mode, no forced schedule); 0: a forced schedule
    int64_t helper_limit = 0;  // highest helper index a `move` destination or an `auto_swap` pair names, plus one
    uint64_t trace_level = 0;  // every Nth helper request is traced (no placement experiment); 0: a placement experiment
};

/* Throws std::runtime_error naming the file and the member when it cannot be read, is not a JSON object holding only
 * `placement` or only the lane trace, or its forced schedule fails the manifest's own placement rules (v2::check_placement_experiment). A
 * schedule is `mode: forced_churn` with `forced`. The one other form is `mode: observe` with `epoch_cycle_s` and no
 * `forced`: the diagnostic same-placement epoch cycle (RHP11 validation), which works with one helper. */
LabPlacementExperiment read_lab_placement_experiment(const std::filesystem::path& file);

/* The schedule against the plan's helpers: a forced schedule needs at least two, and a move's destination is one of
 * them; the lane trace needs one. Throws std::runtime_error. */
void require_experiment_helpers(const LabPlacementExperiment& experiment, size_t helper_count);

}  // namespace bc::serving
