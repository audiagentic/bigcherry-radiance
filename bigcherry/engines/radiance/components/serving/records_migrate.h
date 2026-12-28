#pragma once
// One-time conversion of stored measured manifests written in an older form. Records from before the helper's private GEMV was
// removed (RUM26 S3c) carry spec.handoff.transport.gemv_large_rows, spec.processes.helper_common.gemv and a helper's settings.gemv, and (RUM26 C3) the
// kernel switches native, fp16, ahalf, the diagnostic gemv/probe_mode, and fuseroute and lane_quant of the removed lane front end and gated quantiser; the strict reader refuses the fields. The converter drops them and rebuilds what is derived from the bytes: the manifest's plan cache_key (it covers
// the helpers' settings) and content_digest, the sibling S8 evidence's manifest_digest, and the replay indexes' digest and s8_digest.
// The measurement itself (plan cache entries, owner receipts, the static key) is untouched, so no plan is lost: a start then finds the
// stored plan "carried" (its inputs moved) and seals it again without a card measurement. It is run explicitly (bc-serve
// records-migrate); serving never reads the old form and never runs it. Older records also carry the removed helper settings
// placement.balance, balance_speeds_milli and runtime.queue_warm (dropped), a helper's single plugin_file (listed as plugins) and a heat file without heat_form (declared hot-first, as it was read).
#include <filesystem>
#include <string>
#include <vector>

namespace bc::serving {

struct RecordsMigrateRoot {
    std::filesystem::path root;
    size_t manifests = 0;      // stored manifests found under the root (or named by its indexes)
    size_t current = 0;        // already without the removed fields
    size_t converted = 0;      // converted (apply) or convertible (dry run)
    std::vector<std::string> failed;   // path: why the converted bytes would not pass the strict re-read
};

// Converts the stored manifests under each root (and the run directories its indexes name). With apply false nothing is written, and
// the strict re-read runs on the converted bytes in memory.
std::vector<RecordsMigrateRoot> records_migrate(const std::vector<std::filesystem::path>& roots, bool apply);
std::vector<std::string> records_migrate_report(const std::vector<RecordsMigrateRoot>& roots, bool apply);

}  // namespace bc::serving
