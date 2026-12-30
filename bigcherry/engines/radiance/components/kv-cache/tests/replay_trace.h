/* The version-1 numbers-only trace emitted by trace_record.cpp. */
#pragma once

#include <charconv>
#include <cstdint>
#include <istream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace bc::kv_cache::test {

struct TraceHeader {
    int64_t block_tokens, entry_bytes, vram_entries, host_mib, max_seqs, step_tokens;
    int64_t interval, quantum, snapshot_slots, copy_limit, copy_beside;
    bool early_publish;
    std::string method, window, state, resume, checkpoint_policy, prefill_governor;
};

struct TraceEvent {
    char kind;
    int64_t time_us, step, request;
    int64_t tokens = 0, resume = 0;
    int64_t tail = 0, status = 0;
};

struct ReplayTrace {
    TraceHeader header{};
    std::vector<int64_t> parents{0};
    std::vector<int64_t> depth{0};
    std::vector<TraceEvent> events;
    int64_t dropped = 0;
    std::string stopped;

    int64_t extend(int64_t parent, int64_t count, int64_t tokens) {
        if (parent < 0 || (uint64_t)parent >= parents.size() || count < 0 ||
            tokens > std::numeric_limits<int32_t>::max() ||
            (uint64_t)count + parents.size() - 1 > (uint64_t)std::numeric_limits<int32_t>::max() ||
            depth[(size_t)parent] > tokens / header.block_tokens ||
            count != tokens / header.block_tokens - depth[(size_t)parent])
            throw std::runtime_error("invalid block chain");
        while (count-- > 0) {
            parents.push_back(parent);
            depth.push_back(depth[(size_t)parent] + 1);
            parent = (int64_t)parents.size() - 1;
        }
        return parent;
    }

    bool shares_prefix(int64_t ancestor, int64_t tail) const {
        while (depth[(size_t)tail] > depth[(size_t)ancestor]) tail = parents[(size_t)tail];
        return tail == ancestor;
    }

    std::vector<int32_t> prompt_tokens(int64_t tail, int64_t count, int64_t request) const {
        if (tail > std::numeric_limits<int32_t>::max() ||
            request > std::numeric_limits<int32_t>::max() ||
            count > std::numeric_limits<int32_t>::max() ||
            depth[(size_t)tail] > count / header.block_tokens)
            throw std::runtime_error("trace exceeds synthetic token bounds");
        // A positive block number identifies the whole block. The incomplete suffix
        // cannot be reused by the block cache, and is unique to this request.
        std::vector<int32_t> tokens((size_t)count, 0);
        size_t pos = (size_t)(depth[(size_t)tail] * header.block_tokens);
        for (size_t i = pos; i < tokens.size(); ++i) tokens[i] = -(int32_t)request;
        while (tail) {
            pos -= (size_t)header.block_tokens;
            tokens[pos] = (int32_t)tail;
            tail = parents[(size_t)tail];
        }
        return tokens;
    }
};

inline int64_t trace_integer(std::string_view text) {
    int64_t value = 0;
    const auto end = text.data() + text.size();
    const auto result = std::from_chars(text.data(), end, value);
    if (result.ec != std::errc{} || result.ptr != end || value < 0)
        throw std::runtime_error("expected a non-negative integer");
    return value;
}

inline std::pair<std::string, std::string> trace_field(const std::string& word) {
    const auto split = word.find('=');
    if (!split || split == std::string::npos || split + 1 == word.size())
        throw std::runtime_error("expected key=value");
    return {word.substr(0, split), word.substr(split + 1)};
}

inline TraceHeader read_trace_header(const std::unordered_map<std::string, std::string>& fields) {
    auto get = [&](const char* key, const char* fallback = nullptr) -> std::string {
        auto field = fields.find(key);
        if (field != fields.end()) return field->second;
        if (fallback) return fallback;
        throw std::runtime_error(std::string("missing header field ") + key);
    };
    TraceHeader h{
        trace_integer(get("block_tokens")), trace_integer(get("entry_bytes")), trace_integer(get("vram_entries")),
        trace_integer(get("host_mib")), trace_integer(get("max_seqs")), trace_integer(get("step_tokens")),
        trace_integer(get("interval")), trace_integer(get("quantum")), trace_integer(get("snapshot_slots")),
        fields.contains("copy_limit") ? trace_integer(get("copy_limit")) : -1,
        fields.contains("copy_beside") ? trace_integer(get("copy_beside")) : -1,
        trace_integer(get("early_publish")) == 1,
        get("method"), get("window"), get("state"), get("resume"), get("checkpoint_policy", "default"),
        get("prefill_governor", ""),
    };
    if (h.block_tokens == 0 || h.entry_bytes == 0 || h.vram_entries == 0 || h.max_seqs == 0 || h.step_tokens == 0 ||
        trace_integer(get("early_publish")) > 1 ||
        (h.copy_beside >= 0 && h.copy_limit >= 0 && h.copy_beside > h.copy_limit) ||
        (h.state != "paged" && h.state != "linear" && h.state != "window") ||
        (h.resume != "exact" && h.resume != "nearest"))
        throw std::runtime_error("invalid header settings");
    return h;
}

inline ReplayTrace read_replay_trace(std::istream& input) {
    ReplayTrace trace;
    std::unordered_map<std::string, std::string> header;
    std::unordered_map<int64_t, TraceEvent> live;
    int64_t step = 0, time_us = 0, line_no = 0, latest_arrival = 0;
    std::string line;
    bool reading_events = false;
    while (std::getline(input, line)) {
        ++line_no;
        std::istringstream record(line);
        auto word = [&]() {
            std::string value;
            if (!(record >> value)) throw std::runtime_error("missing field");
            return value;
        };
        auto number = [&]() { return trace_integer(word()); };
        try {
            const std::string kind = word();
            if (kind == "H" && !reading_events) {
                if (number() != 1) throw std::runtime_error("unknown trace version");
                for (std::string field; record >> field;) {
                    auto kv = trace_field(field);
                    if (!header.emplace(kv).second) throw std::runtime_error("duplicate header key " + kv.first);
                }
                continue;
            }
            if (!reading_events) trace.header = read_trace_header(header);
            reading_events = true;
            const auto at = number();
            if (kind == "D" || kind == "Z") {
                const auto [key, value] = trace_field(word());
                if (kind == "D" && key == "dropped") {
                    auto count = trace_integer(value);
                    if (count > std::numeric_limits<int64_t>::max() - trace.dropped)
                        throw std::runtime_error("dropped count overflow");
                    trace.dropped += count;
                } else if (kind == "Z" && key == "reason" && (value == "size" || value == "io")) {
                    trace.stopped = value;
                } else {
                    throw std::runtime_error("unknown control record");
                }
            } else {
                if (kind.size() != 1 || std::string_view("ALSTF").find(kind[0]) == std::string_view::npos)
                    throw std::runtime_error("unknown trace record");
                TraceEvent e{kind[0], at, number(), number()};
                if (e.request == 0 || e.request > std::numeric_limits<int32_t>::max() ||
                    e.step < step || e.time_us < time_us)
                    throw std::runtime_error("invalid request or event order");
                step = e.step;
                time_us = e.time_us;
                if (e.kind != 'T') e.tokens = number();
                if (e.kind == 'L') {
                    e.resume = number();
                    const auto arrival = live.find(e.request);
                    if (arrival == live.end() || e.tokens > arrival->second.tokens || e.resume > arrival->second.tokens)
                        throw std::runtime_error("invalid admission lengths");
                }
                if (e.kind == 'A' || e.kind == 'F') {
                    if (e.kind == 'F') e.status = number();
                    const auto parent = number();
                    const auto count = number();
                    if (e.kind == 'A') {
                        if (e.request <= latest_arrival) throw std::runtime_error("arrival IDs must increase");
                        latest_arrival = e.request;
                        e.tail = trace.extend(parent, count, e.tokens);
                        live.emplace(e.request, e);
                    } else {
                        auto arrival = live.find(e.request);
                        if (arrival == live.end() || arrival->second.tokens > e.tokens)
                            throw std::runtime_error("invalid release");
                        const auto prefix = arrival->second.tail;
                        if (parent < 0 || (uint64_t)parent >= trace.parents.size() ||
                            !trace.shares_prefix(prefix, parent))
                            throw std::runtime_error("release changes the prompt chain");
                        e.tail = trace.extend(parent, count, e.tokens);
                        live.erase(arrival);
                    }
                } else if (live.find(e.request) == live.end()) {
                    throw std::runtime_error("event without arrival");
                }
                trace.events.push_back(e);
            }
            std::string extra;
            if (record >> extra) throw std::runtime_error("unexpected extra field");
            if (!trace.stopped.empty()) break;
        } catch (const std::runtime_error& error) {
            throw std::runtime_error("trace line " + std::to_string(line_no) + ": " + error.what());
        }
    }
    if (input.bad()) throw std::runtime_error("error reading trace");
    if (!reading_events) trace.header = read_trace_header(header);
    return trace;
}

}  // namespace bc::kv_cache::test
