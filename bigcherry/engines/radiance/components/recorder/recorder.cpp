#include "recorder.h"

#include <algorithm>
#include <charconv>
#include <chrono>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string_view>
#include <utility>

namespace bc::recorder {
namespace {

uint64_t mono_ns() {
    const auto tick = std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
    if (tick < 0) throw std::runtime_error("negative steady clock");
    return static_cast<uint64_t>(tick);
}

bool lower(char c) { return c >= 'a' && c <= 'z'; }
bool upper(char c) { return c >= 'A' && c <= 'Z'; }
bool digit(char c) { return c >= '0' && c <= '9'; }
bool valid_name(std::string_view s) {
    if (s.empty() || !lower(s.front())) return false;
    for (char c : s)
        if (!lower(c) && !digit(c) && c != '_') return false;
    return true;
}
bool valid_namespace(std::string_view s) {
    if (s.empty() || !lower(s.front())) return false;
    for (char c : s)
        if (!lower(c) && !digit(c) && c != '_' && c != '.' && c != '-') return false;
    return true;
}
bool valid_unit(std::string_view s) {
    if (s.empty() || !lower(s.front())) return false;
    for (char c : s)
        if (!lower(c) && !digit(c) && c != '_' && c != '.' && c != '/' &&
            c != '%' && c != '-') return false;
    return true;
}
bool valid_model(std::string_view s) {
    if (s.empty() || (!lower(s.front()) && !upper(s.front()))) return false;
    for (char c : s)
        if (!lower(c) && !upper(c) && !digit(c) && c != '_' && c != '.' && c != '-')
            return false;
    return true;
}

template<class Enum> bool known(Enum) { return false; }
template<> bool known(Type t) {
    return t == Type::I64 || t == Type::U64 || t == Type::F64 || t == Type::Bool || t == Type::Bins1p;
}
template<> bool known(Kind k) { return k == Kind::Counter || k == Kind::Gauge; }
template<> bool known(Phase p) {
    return p == Phase::Prefill || p == Phase::Decode || p == Phase::Other;
}
template<> bool known(Better b) {
    return b == Better::Higher || b == Better::Lower || b == Better::Neutral;
}
template<> bool known(Status s) {
    return s == Status::Ok || s == Status::Unavailable || s == Status::Error ||
           s == Status::Oversize || s == Status::NotReached;
}
template<> bool known(Reason r) {
    return r == Reason::SnapshotError || r == Reason::NotReady ||
           r == Reason::NotRegistered || r == Reason::ProcessExited ||
           r == Reason::Timeout || r == Reason::OverBudget ||
           r == Reason::InvalidPayload || r == Reason::InvalidDeclaration ||
           r == Reason::CounterReset || r == Reason::CaptureIncomplete;
}

std::string_view literal(Type t) {
    switch (t) {
        case Type::I64: return "i64";
        case Type::U64: return "u64";
        case Type::F64: return "f64";
        case Type::Bool: return "bool";
        case Type::Bins1p: return "bins1p";
    }
    throw std::logic_error("unknown type");
}
std::string_view literal(Kind k) {
    switch (k) {
        case Kind::Counter: return "counter";
        case Kind::Gauge: return "gauge";
    }
    throw std::logic_error("unknown kind");
}
std::string_view literal(Phase p) {
    switch (p) {
        case Phase::Prefill: return "prefill";
        case Phase::Decode: return "decode";
        case Phase::Other: return "other";
    }
    throw std::logic_error("unknown phase");
}
std::string_view literal(Better b) {
    switch (b) {
        case Better::Higher: return "higher";
        case Better::Lower: return "lower";
        case Better::Neutral: return "neutral";
    }
    throw std::logic_error("unknown better");
}
std::string_view literal(Status s) {
    switch (s) {
        case Status::Ok: return "ok";
        case Status::Unavailable: return "unavailable";
        case Status::Error: return "error";
        case Status::Oversize: return "oversize";
        case Status::NotReached: return "not_reached";
    }
    throw std::logic_error("unknown status");
}
std::string_view literal(Reason r) {
    switch (r) {
        case Reason::SnapshotError: return "snapshot_error";
        case Reason::NotReady: return "not_ready";
        case Reason::NotRegistered: return "not_registered";
        case Reason::ProcessExited: return "process_exited";
        case Reason::Timeout: return "timeout";
        case Reason::OverBudget: return "over_budget";
        case Reason::InvalidPayload: return "invalid_payload";
        case Reason::InvalidDeclaration: return "invalid_declaration";
        case Reason::CounterReset: return "counter_reset";
        case Reason::CaptureIncomplete: return "capture_incomplete";
    }
    throw std::logic_error("unknown reason");
}

bool matches(Type type, const Value& value) noexcept {
    switch (type) {
        case Type::I64: return std::holds_alternative<int64_t>(value);
        case Type::U64: return std::holds_alternative<uint64_t>(value);
        case Type::F64:
            return std::holds_alternative<double>(value) &&
                   std::isfinite(std::get<double>(value));
        case Type::Bool: return std::holds_alternative<bool>(value);
        case Type::Bins1p: return std::holds_alternative<std::vector<uint64_t>>(value);
    }
    return false;
}

// Every dynamic string in the protocol is validated as safe ASCII on startup.
// Quoting only such strings avoids escape-length ambiguity in the size bound.
void quoted(std::string& out, std::string_view value) {
    out.push_back('"');
    out.append(value);
    out.push_back('"');
}
void add(std::string& out, std::string_view text) { out.append(text); }
void add_uint(std::string& out, uint64_t n) { out += std::to_string(n); }

void add_value(std::string& out, const Value& v) {
    if (const auto* i = std::get_if<int64_t>(&v)) {
        out += std::to_string(*i);
    } else if (const auto* u = std::get_if<uint64_t>(&v)) {
        out += std::to_string(*u);
    } else if (const auto* d = std::get_if<double>(&v)) {
        // 17 significant decimal digits, scientific notation, locale-free.
        // f64's derived max is 24 bytes (sign + 17 digits + dot + e + sign + 3).
        char buf[64];
        auto [last, ec] = std::to_chars(buf, buf + sizeof(buf), *d,
                                       std::chars_format::scientific,
                                       std::numeric_limits<double>::max_digits10 - 1);
        if (ec != std::errc{}) throw std::runtime_error("f64 encoding failure");
        out.append(buf, last);
    } else if (const auto* bins = std::get_if<std::vector<uint64_t>>(&v)) {
        out.push_back('[');
        for (size_t i = 0; i < bins->size(); ++i) {
            if (i) out.push_back(',');
            add_uint(out, (*bins)[i]);
        }
        out.push_back(']');
    } else {
        add(out, std::get<bool>(v) ? "true" : "false");
    }
}

struct RenderedProvider {
    const ProviderDecl* decl;
    Status status;
    Reason reason;
    const std::vector<std::optional<Value>>* values; // null only for bound
};

std::string render(const std::vector<RenderedProvider>& providers,
                   uint64_t engine_instance, uint64_t generation,
                   std::string_view model_instance, uint64_t process_start,
                   uint64_t sequence, uint64_t capture_start,
                   uint64_t capture_end, bool final, bool bound) {
    std::string out;
    add(out, "{\"recorder_schema\":1,\"engine_instance\":");
    add_uint(out, bound ? UINT64_MAX : engine_instance);
    add(out, ",\"process\":{\"start_mono_ns\":");
    add_uint(out, bound ? UINT64_MAX : process_start);
    add(out, ",\"generation\":");
    add_uint(out, bound ? UINT64_MAX : generation);
    add(out, ",\"model_instance\":");
    quoted(out, model_instance);
    add(out, ",\"clock_domain\":\"steady\"},\"capture\":{\"sequence\":");
    add_uint(out, bound ? UINT64_MAX : sequence);
    add(out, ",\"start_mono_ns\":");
    add_uint(out, bound ? UINT64_MAX : capture_start);
    add(out, ",\"end_mono_ns\":");
    add_uint(out, bound ? UINT64_MAX : capture_end);
    add(out, ",\"final\":");
    add(out, (bound || !final) ? "false" : "true");
    add(out, "},\"providers\":[");
    bool complete = true;
    bool first_provider = true;
    for (const auto& entry : providers) {
        if (!first_provider) out.push_back(',');
        first_provider = false;
        const auto& decl = *entry.decl;
        if (entry.status != Status::Ok) complete = false;
        add(out, "{\"namespace\":");
        quoted(out, decl.ns);
        add(out, ",\"data_version\":");
        add_uint(out, bound ? UINT64_MAX : decl.data_version);
        add(out, ",\"status\":");
        quoted(out, bound ? std::string_view("unavailable") : literal(entry.status));
        if (bound || entry.status != Status::Ok) {
            add(out, ",\"reason\":");
            quoted(out, bound ? std::string_view("invalid_declaration") : literal(entry.reason));
        }
        add(out, ",\"fields\":[");
        bool first_field = true;
        for (const auto& field : decl.fields) {
            if (!first_field) out.push_back(',');
            first_field = false;
            add(out, "{\"name\":"); quoted(out, field.name);
            add(out, ",\"type\":"); quoted(out, literal(field.type));
            add(out, ",\"unit\":"); quoted(out, field.unit);
            add(out, ",\"kind\":"); quoted(out, literal(field.kind));
            add(out, ",\"phase\":"); quoted(out, literal(field.phase));
            add(out, ",\"better\":"); quoted(out, literal(field.better));
            add(out, ",\"comparable\":"); add(out, field.comparable ? "true" : "false");
            if (field.type == Type::Bins1p) {
                add(out, ",\"max_items\":"); add_uint(out, field.max_items);
            }
            out.push_back('}');
        }
        add(out, "],\"values\":{");
        if (bound || entry.status == Status::Ok) {
            bool first_value = true;
            for (std::size_t i = 0; i < decl.fields.size(); ++i) {
                const auto& field = decl.fields[i];
                if (!bound && !(*entry.values)[i].has_value()) continue;
                if (!first_value) out.push_back(',');
                first_value = false;
                quoted(out, field.name);
                out.push_back(':');
                if (bound) {
                    switch (field.type) {
                        case Type::I64: add(out, "-9223372036854775808"); break;
                        case Type::U64: add(out, "18446744073709551615"); break;
                        case Type::F64:
                            // Python's worst_case_serialized_size uses 24.
                            add(out, "-1.7976931348623157e+308"); break;
                        case Type::Bool: add(out, "false"); break;
                        case Type::Bins1p:
                            out.push_back('[');
                            for (size_t j = 0; j < field.max_items; ++j) {
                                if (j) out.push_back(',');
                                add(out, "18446744073709551615");
                            }
                            out.push_back(']');
                            break;
                    }
                } else {
                    add_value(out, *(*entry.values)[i]);
                }
            }
        }
        add(out, "}}");
    }
    add(out, "],\"complete\":");
    add(out, (bound || !complete) ? "false}" : "true}");
    return out;
}

} // namespace

SnapshotWriter::SnapshotWriter(const ProviderDecl& declaration)
    : declaration_(declaration), values_(declaration.fields.size()) {}

bool SnapshotWriter::set(std::size_t index, Value value) noexcept {
    if (!valid_) return false;
    if (index >= values_.size() || values_[index].has_value() ||
        !matches(declaration_.fields[index].type, value) ||
        (declaration_.fields[index].type == Type::Bins1p &&
         std::get<std::vector<uint64_t>>(value).size() != declaration_.fields[index].max_items)) {
        valid_ = false;
        return false;
    }
    values_[index] = std::move(value);
    return true;
}

Registry::Registry(uint64_t instance, uint64_t generation,
                   std::string model)
    : engine_instance_(instance), generation_(generation),
      model_instance_(std::move(model)), process_start_ns_(mono_ns()) {
    if (!valid_model(model_instance_))
        throw std::invalid_argument("invalid recorder process identity");
}

void Registry::register_provider(Provider& provider) {
    if (frozen_) throw std::logic_error("recorder registration after freeze");
    ProviderDecl decl = provider.declaration();
    if (!valid_namespace(decl.ns) || decl.data_version == 0)
        throw std::invalid_argument("invalid provider namespace/version");
    for (const auto& other : entries_)
        if (other.declaration.ns == decl.ns)
            throw std::invalid_argument("duplicate provider namespace");
    for (const auto& field : decl.fields) {
        if (!valid_name(field.name) || !valid_unit(field.unit) ||
            !known(field.type) || !known(field.kind) || !known(field.phase) ||
            !known(field.better) ||
            (field.type == Type::Bool && field.kind == Kind::Counter) ||
            (field.type == Type::Bins1p ? field.max_items == 0 : field.max_items != 0))
            throw std::invalid_argument("invalid recorder field declaration");
        for (const auto& prior : decl.fields) {
            if (&prior == &field) break;
            if (prior.name == field.name)
                throw std::invalid_argument("duplicate recorder field declaration");
        }
    }
    entries_.push_back({&provider, std::move(decl)});
}

void Registry::freeze() {
    if (frozen_) throw std::logic_error("recorder already frozen");
    std::vector<RenderedProvider> providers;
    providers.reserve(entries_.size());
    for (const auto& e : entries_)
        providers.push_back({&e.declaration, Status::Ok, Reason::SnapshotError, nullptr});
    maximum_bytes_ = render(providers, engine_instance_, generation_, model_instance_,
                            process_start_ns_, 0, 0, 0, false, true).size();
    frozen_ = true;
}

std::size_t Registry::worst_case_serialized_size() const {
    if (!frozen_) throw std::logic_error("recorder is not frozen");
    return maximum_bytes_;
}

std::string Registry::capture(bool final) const {
    if (!frozen_) throw std::logic_error("recorder is not frozen");
    const uint64_t start = mono_ns();
    const uint64_t seq = sequence_.fetch_add(1, std::memory_order_relaxed) + 1;
    if (seq == 0) throw std::overflow_error("recorder capture sequence overflow");
    std::vector<std::vector<std::optional<Value>>> staged;
    staged.reserve(entries_.size());
    std::vector<RenderedProvider> rendered;
    rendered.reserve(entries_.size());
    for (const auto& e : entries_) {
        SnapshotWriter writer(e.declaration);
        Outcome outcome{};
        try {
            outcome = e.provider->snapshot(writer);
        } catch (...) {
            outcome = {Status::Error, Reason::SnapshotError};
        }
        if (!writer.valid())
            outcome = {Status::Error, Reason::InvalidPayload};
        else if (!known(outcome.status) || (outcome.status != Status::Ok && !known(outcome.reason)))
            outcome = {Status::Error, Reason::InvalidPayload};
        if (outcome.status == Status::Ok)
            staged.push_back(std::move(writer.values_));
        else
            staged.emplace_back();
        rendered.push_back({&e.declaration, outcome.status, outcome.reason, &staged.back()});
    }
    const uint64_t end = mono_ns();
    std::string json = render(rendered, engine_instance_, generation_, model_instance_,
                              process_start_ns_, seq, start, end, final, false);
    if (json.size() > maximum_bytes_)
        throw std::length_error("recorder bound violated");
    return json;
}

} // namespace bc::recorder
