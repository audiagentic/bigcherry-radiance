#pragma once
// What each helper card really has for its expert arena, as the measuring helper reports it
// (r3_moe_worker "card memory: helper I has N bytes free for the expert arena"). The derived budget (serving.cpp) counts only the
// helper's own buffers against the card's reserve-mib; the plugin's scratch and the runtime can take more than that
// reserve. One JSON object under the work root, "<layout>/helper<i>/<arch>/lanes <rows>": bytes. Every measuring start overwrites its
// entries. A missing or unreadable file means nothing is recorded.
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <optional>
#include <string>
#include <system_error>
#include <unistd.h>
#include <nlohmann/json.hpp>

namespace bc::serving::helper_memory {

// The small lanes a helper opens, as "4,32": the room measured with one list is not another's.
inline std::string lane_list(const uint32_t* rows, uint32_t count) {
    std::string list;
    for (uint32_t i = 0; i < count; ++i) list += (i ? "," : "") + std::to_string(rows[i]);
    return list;
}

inline std::string key(const std::string& layout, size_t helper, const std::string& arch, const std::string& lanes) {
    return layout + "/helper" + std::to_string(helper) + "/" + arch + "/lanes " + lanes;
}

inline nlohmann::json read(const std::filesystem::path& file) {
    std::ifstream in(file);
    auto records = in ? nlohmann::json::parse(in, nullptr, false) : nlohmann::json();
    return records.is_object() ? records : nlohmann::json::object();
}

inline std::optional<uint64_t> recorded_room(const std::filesystem::path& file, const std::string& name) {
    const auto records = read(file);
    const auto it = records.find(name);
    if (it == records.end() || !it->is_number_unsigned() || it->get<uint64_t>() == 0) return std::nullopt;
    return it->get<uint64_t>();
}

// The derived budget, no larger than the recorded room.
inline uint64_t capped_mib(uint64_t derived_mib, std::optional<uint64_t> room_bytes) {
    const uint64_t room = room_bytes.value_or(0) >> 20;
    return room && room < derived_mib ? room : derived_mib;
}

// The helper's last report in a log, its own or that of the engine it runs in; nothing when it did not get that far.
inline std::optional<uint64_t> reported(const std::filesystem::path& log, size_t helper) {
    std::ifstream in(log);
    std::optional<uint64_t> room;
    for (std::string line; std::getline(in, line);) {
        size_t who = 0;
        unsigned long long n = 0;
        if (std::sscanf(line.c_str(), "r3_moe_worker: card memory: helper %zu has %llu bytes free for the expert arena", &who, &n) == 2 &&
            who == helper)
            room = n;
    }
    return room;
}

// Best effort: a record that cannot be written is measured again next time.
inline void store(const std::filesystem::path& file, const std::string& name, uint64_t room_bytes) {
    if (file.empty()) return;
    auto records = read(file);
    records[name] = room_bytes;
    std::error_code error;
    std::filesystem::create_directories(file.parent_path(), error);
    const std::filesystem::path next = file.string() + "." + std::to_string(::getpid());
    {
        std::ofstream out(next, std::ios::trunc);
        out << records.dump(2) << '\n';
        if (!out) return;
    }
    std::filesystem::rename(next, file, error);
}

}  // namespace bc::serving::helper_memory
