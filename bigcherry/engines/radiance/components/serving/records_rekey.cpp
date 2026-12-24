#include "records_rekey.h"

#include "sha256.h"

#include <sys/stat.h>
#include <unistd.h>

#include <stdexcept>
#include <system_error>

namespace bc::serving::session {
namespace fs = std::filesystem;

std::string stat_model_identity_before_rekey(const fs::path& model) {
    std::error_code error;
    const auto canonical = fs::canonical(model, error);
    struct stat metadata{};
    if (error || ::stat(canonical.c_str(), &metadata) != 0 || !S_ISREG(metadata.st_mode))
        throw std::runtime_error("model artifact must be a stat-able ordinary file " + model.string());
    const int64_t mtime_ns = int64_t(metadata.st_mtim.tv_sec) * 1000000000LL + metadata.st_mtim.tv_nsec;
    return sha256_hex("bigcherry/model-stat-v1\n" + canonical.string() + "\n" +
                      std::to_string(static_cast<uint64_t>(metadata.st_size)) + "\n" + std::to_string(mtime_ns) + "\n");
}

const char* rekey_outcome_name(RekeyOutcome outcome) {
    switch (outcome) {
    case RekeyOutcome::rekeyed: return "re-keyed";
    case RekeyOutcome::would_rekey: return "would re-key";
    case RekeyOutcome::already_new: return "already new";
    case RekeyOutcome::no_stored_plan: return "no stored plan";
    }
    return "?";
}

namespace {
// Removes an entry's index and the store directory it owns (beside the index, named after its key).
void remove_entry(const fs::path& index) {
    fs::path directory;
    std::string key;
    try {
        const auto entry = read_stored_index(index);
        directory = entry.directory;
        key = entry.key;
    } catch (const std::exception&) {
        return;
    }
    std::error_code ignored;
    fs::remove(index, ignored);
    if (directory.parent_path() == fs::absolute(index.parent_path()) && directory.filename().string().starts_with(key + "."))
        fs::remove_all(directory, ignored);
}
}  // namespace

RekeyOutcome rekey_stored_measurement(const fs::path& old_index, const fs::path& new_index, const std::string& new_key,
                                      const std::string& new_model_digest, const std::string& new_model_input,
                                      bool dry_run) {
    std::error_code error;
    if (fs::exists(new_index, error)) {
        // Also the end of an interrupted run: the new entry is written, the old one still there.
        if (!dry_run && old_index != new_index) remove_entry(old_index);
        return RekeyOutcome::already_new;
    }
    if (!fs::exists(old_index, error)) return RekeyOutcome::no_stored_plan;
    StoredManifestIndex entry = read_stored_index(old_index);
    const fs::path source = fs::path(entry.directory);
    const fs::path manifest = source / entry.manifest_filename;
    if (entry.directory.empty() || !entry.native_measurement || !fs::is_regular_file(manifest) ||
        complete_file_identity(manifest) != entry.digest)
        return RekeyOutcome::no_stored_plan;   // a start could not reuse it either
    if (dry_run) return RekeyOutcome::would_rekey;

    // Staged beside the store so that publishing is one copy and one atomic index write.
    const fs::path staged = new_index.parent_path() / ("rekey-" + std::to_string(::getpid()));
    struct Cleanup {
        fs::path path;
        ~Cleanup() { std::error_code ignored; fs::remove_all(path, ignored); }
    } cleanup{staged};
    fs::remove_all(staged);
    fs::copy(source, staged, fs::copy_options::recursive);
    entry.key = new_key;
    entry.model_digest = new_model_digest;
    if (!entry.input_digests.empty()) entry.input_digests["model_artifact"] = new_model_input;
    entry.directory.clear();
    const fs::path staged_manifest = staged / manifest.filename();
    write_stored_index(staged_manifest.string() + ".replay-index.json", entry);
    publish_stored_measurement(new_index, entry, staged_manifest);
    remove_entry(old_index);
    return RekeyOutcome::rekeyed;
}

}  // namespace bc::serving::session
