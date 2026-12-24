#include "calibration_watch.h"
#include "calibration_status.h"
#include "plan_cache.h"

#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <utility>

namespace bc::serving {
namespace {
constexpr const char* kMarker = "RHP16_CALIBRATION_JSON ";
constexpr const char* kUnqualifiedMarker = "RHP16_CALIBRATION_UNQUALIFIED_JSON ";
constexpr const char* kStatusMarker = "RHP16_CALIBRATION_STATUS_JSON ";
} // namespace

CalibrationWatch::CalibrationWatch(std::filesystem::path helper_log, std::filesystem::path store,
                                   LivePolicyTarget target)
    : log_(std::move(helper_log)), store_(std::move(store)), target_(std::move(target)) {}

bool CalibrationWatch::poll() {
    if (state_ != State::waiting) return false;
    std::ifstream in(log_, std::ios::binary);
    if (!in) return false;   // the helper has not created its log yet
    in.seekg(0, std::ios::end);
    const auto size = uint64_t(in.tellg());
    if (size < offset_) {    // truncated or replaced: read it from the start again
        offset_ = 0;
        pending_.clear();
    }
    if (size == offset_) return false;
    in.seekg(std::streamoff(offset_));
    std::string chunk(size - offset_, '\0');
    in.read(chunk.data(), std::streamsize(chunk.size()));
    chunk.resize(size_t(in.gcount()));
    offset_ += chunk.size();
    pending_ += chunk;
    size_t from = 0;
    for (size_t nl; (nl = pending_.find('\n', from)) != std::string::npos; from = nl + 1) {
        if (pending_.compare(from, std::char_traits<char>::length(kStatusMarker), kStatusMarker) == 0) {
            const size_t at = from + std::char_traits<char>::length(kStatusMarker);
            auto parsed = nlohmann::json::parse(pending_.substr(at, nl - at), nullptr, false);
            if (parsed.is_object()) {
                status_ = std::move(parsed);
                ++status_seen_;
            }
            continue;
        }
        if (pending_.compare(from, std::char_traits<char>::length(kUnqualifiedMarker), kUnqualifiedMarker) == 0) {
            const size_t at = from + std::char_traits<char>::length(kUnqualifiedMarker);
            return decide_unqualified(pending_.substr(at, nl - at));
        }
        if (pending_.compare(from, std::char_traits<char>::length(kMarker), kMarker) != 0) continue;
        const size_t begin = from + std::char_traits<char>::length(kMarker);
        return decide(pending_.substr(begin, nl - begin));
    }
    pending_.erase(0, from);   // complete non-marker lines are dropped; only the open tail is kept
    return false;
}

std::string CalibrationWatch::take_status_line() {
    if (!status_.is_object() || status_seen_ == 0) return {};
    const size_t present = calibration_status_present(status_);
    const uint64_t window = status_.contains("drift") && status_.at("drift").is_object() && status_.at("drift").contains("capacity") &&
                                    status_.at("drift").at("capacity").is_number_unsigned()
                                ? status_.at("drift").at("capacity").get<uint64_t>() : 1;
    const bool first = printed_present_ == SIZE_MAX;
    if (!first && present == printed_present_ && status_seen_ < (window ? window : 1)) return {};
    printed_present_ = present;
    status_seen_ = 0;
    return calibration_status_line(status_);
}

bool CalibrationWatch::decide_unqualified(const std::string& payload) {
    using Json = nlohmann::json;
    pending_.clear();
    state_ = State::refused;
    const Json parsed = Json::parse(payload, nullptr, false);
    if (!parsed.is_object() || !parsed.contains("reasons") || !parsed.at("reasons").is_array() || !parsed.contains("row") ||
        !parsed.at("row").is_object()) {
        detail_ = "unqualified calibration report is malformed; nothing written";
        return true;
    }
    const Json& row = parsed.at("row");
    std::string text = "# A calibration record that settled through a timeout. It is NOT in the calibration store and serving never reads it.\n";
    text += "reasons = " + parsed.at("reasons").dump() + "\n";
    for (const char* key : {"layout", "objective", "seeded", "evidence"})
        if (row.contains(key) && row.at(key).is_string()) text += std::string(key) + " = " + row.at(key).dump() + "\n";
    for (const char* table : {"measurements", "absent"}) {
        text += std::string("\n[") + table + "]\n";
        if (row.contains(table) && row.at(table).is_object())
            for (auto it = row.at(table).begin(); it != row.at(table).end(); ++it) text += it.key() + " = " + it.value().dump() + "\n";
    }
    const auto path = unqualified_path();
    std::string why;
    for (const auto& r : parsed.at("reasons")) why += (why.empty() ? "" : "; ") + (r.is_string() ? r.get<std::string>() : r.dump());
    try {
        const auto tmp = std::filesystem::path(path.string() + ".tmp");
        { std::ofstream out(tmp, std::ios::binary | std::ios::trunc); out << text; if (!out) throw std::runtime_error("write failed"); }
        std::filesystem::rename(tmp, path);
        state_ = State::unqualified;
        detail_ = "calibration record is UNQUALIFIED and was not stored (" + why + "); written to " + path.string();
    } catch (const std::exception& e) {
        detail_ = "calibration record is UNQUALIFIED and was not stored (" + why + "); the sidecar " + path.string() + " could not be written: " + e.what();
    }
    return true;
}

bool CalibrationWatch::decide(const std::string& payload) {
    try {
        ingest_live_policy_marker(payload, store_, target_.plan_key, target_.layout, target_.objective,
                                  target_.identity, target_.provenance);
        state_ = State::stored;
        detail_ = "stored the helper's calibration record for " + policy_identity_text(target_.identity);
    } catch (const std::exception& e) {
        state_ = State::refused;
        detail_ = std::string("calibration record not stored: ") + e.what();
    }
    pending_.clear();
    return true;
}

} // namespace bc::serving
