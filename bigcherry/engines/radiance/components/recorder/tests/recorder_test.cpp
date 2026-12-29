#include "recorder.h"

#include <atomic>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

using namespace bc::recorder;

namespace {

void check(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}
template<class Fn> void must_throw(Fn&& fn) {
    bool threw = false;
    try { fn(); } catch (const std::exception&) { threw = true; }
    check(threw, "expected exception");
}
bool contains(const std::string& s, const std::string& needle) {
    return s.find(needle) != std::string::npos;
}

enum class Mode { Good, Throw, WrongType, Duplicate, Missing, Oversize, Unavailable };

struct CounterProvider final : Provider {
    std::atomic<uint64_t> source{0};
    std::atomic<int64_t> optional{0};
    std::atomic<Mode> mode{Mode::Good};
    bool with_optional = false;
    ProviderDecl declaration() const override {
        return {"source.counters", 1, {
            {"count", Type::U64, "entries", Kind::Counter, Phase::Other,
             Better::Neutral, false},
            {"optional", Type::I64, "entries", Kind::Gauge, Phase::Other,
             Better::Neutral, false},
        }};
    }
    Outcome snapshot(SnapshotWriter& out) override {
        const Mode m = mode.load(std::memory_order_relaxed);
        if (m == Mode::Missing) return {};
        out.set(0, Value{source.load(std::memory_order_relaxed)});
        if (m == Mode::Throw) throw std::runtime_error("provider failure text must not leak");
        if (m == Mode::WrongType) out.set(1, Value{true});
        if (m == Mode::Duplicate) out.set(0, Value{uint64_t{99}});
        if (m == Mode::Oversize) return {Status::Oversize, Reason::OverBudget};
        if (m == Mode::Unavailable) return {Status::Unavailable, Reason::NotReady};
        if (with_optional) out.set(1, Value{optional.load(std::memory_order_relaxed)});
        return {};
    }
};

struct SensorProvider final : Provider {
    std::atomic<bool> active{true};
    std::atomic<double> voltage{0.25};
    std::atomic<uint64_t> n{0};
    ProviderDecl declaration() const override {
        return {"unrelated.sensor", 3, {
            {"active", Type::Bool, "flag", Kind::Gauge, Phase::Other,
             Better::Neutral, false},
            {"voltage", Type::F64, "v", Kind::Gauge, Phase::Other,
             Better::Neutral, false},
        }};
    }
    Outcome snapshot(SnapshotWriter& w) override {
        w.set(0, Value{active.load(std::memory_order_relaxed)});
        w.set(1, Value{voltage.load(std::memory_order_relaxed)});
        n.fetch_add(1, std::memory_order_relaxed);
        return {};
    }
};

struct InvalidDecl : Provider {
    ProviderDecl decl;
    explicit InvalidDecl(ProviderDecl p) : decl(std::move(p)) {}
    ProviderDecl declaration() const override { return decl; }
    Outcome snapshot(SnapshotWriter&) override { return {}; }
};

void test_registration_and_validation() {
    CounterProvider c;
    SensorProvider s;
    Registry r(17, 2, "ModelA");
    must_throw([&] { r.capture(); });
    must_throw([&] { r.worst_case_serialized_size(); });
    r.register_provider(c);
    must_throw([&] { r.register_provider(c); }); // duplicate namespace
    r.register_provider(s);
    r.freeze();
    must_throw([&] { r.freeze(); });
    must_throw([&] { r.register_provider(c); }); // frozen, even same provider
    check(r.worst_case_serialized_size() > 0, "bound must be positive");
    const auto first = r.capture();
    check(first.size() <= r.worst_case_serialized_size(), "bound exceeded");
    check(contains(first, "\"complete\":true"), "full snapshot");
    check(contains(first, "\"count\":0"), "zero serialized");
    check(!contains(first, "\"optional\":0"), "missing must remain absent");
    check(contains(first, "\"active\":true"), "bool serialized");
    check(contains(first, "\"voltage\":2.5000000000000000e-01"),
          "f64 precise scientific formatting");

    InvalidDecl bad_name({"Bad.NS", 1, {}});
    InvalidDecl bad_version({"valid.namespace", 0, {}});
    InvalidDecl bad_field({"valid.namespace", 1, {
        {"BAD", Type::U64, "entries", Kind::Counter, Phase::Other, Better::Neutral}}});
    InvalidDecl bad_bool_counter({"valid.namespace", 1, {
        {"flag", Type::Bool, "flag", Kind::Counter, Phase::Other, Better::Neutral}}});
    InvalidDecl bad_fields_dup({"valid.namespace", 1, {
        {"flag", Type::Bool, "flag", Kind::Gauge, Phase::Other, Better::Neutral},
        {"flag", Type::Bool, "flag", Kind::Gauge, Phase::Other, Better::Neutral}}});
    Registry invalid(1, 1, "Valid");
    must_throw([&] { invalid.register_provider(bad_name); });
    must_throw([&] { invalid.register_provider(bad_version); });
    must_throw([&] { invalid.register_provider(bad_field); });
    must_throw([&] { invalid.register_provider(bad_bool_counter); });
    must_throw([&] { invalid.register_provider(bad_fields_dup); });

}

void test_isolation() {
    CounterProvider c;
    SensorProvider s;
    Registry r(17, 2, "ModelA");
    r.register_provider(c);
    r.register_provider(s);
    r.freeze();
    const std::vector<Mode> invalid = {
        Mode::Throw, Mode::WrongType, Mode::Duplicate
    };
    for (Mode mode : invalid) {
        c.mode.store(mode);
        const std::string json = r.capture();
        check(contains(json, "\"complete\":false"), "partial incomplete");
        check(contains(json, "\"status\":\"error\""), "provider error");
        check(contains(json, mode == Mode::Throw
            ? "\"reason\":\"snapshot_error\"" : "\"reason\":\"invalid_payload\""),
            "static provider error reason");
        check(contains(json, "\"values\":{}"), "failed provider published values");
        check(contains(json, "\"voltage\":2.5000000000000000e-01"),
              "unrelated provider survives");
        check(!contains(json, "provider failure text"), "exception detail leaked");
        check(json.size() <= r.worst_case_serialized_size(), "bound with failure");
    }
    c.mode.store(Mode::Oversize);
    auto oversized = r.capture();
    check(contains(oversized, "\"status\":\"oversize\""), "oversize status");
    check(contains(oversized, "\"reason\":\"over_budget\""), "oversize reason");
    check(contains(oversized, "\"values\":{}"), "oversize values discarded");
    check(contains(oversized, "\"voltage\":2.5000000000000000e-01"), "other provider intact");
    c.mode.store(Mode::Good);
    s.voltage.store(std::numeric_limits<double>::quiet_NaN());
    auto bad_sensor = r.capture();
    check(contains(bad_sensor, "\"reason\":\"invalid_payload\""), "NaN rejected in f64 field");
    check(contains(bad_sensor, "\"count\":0"), "good counter survives NaN");
    s.voltage.store(0.25);
    c.mode.store(Mode::Unavailable);
    auto json = r.capture();
    check(contains(json, "\"status\":\"unavailable\""), "explicit unavailable");
    check(contains(json, "\"reason\":\"not_ready\""), "explicit reason");
    c.mode.store(Mode::Good);
    c.with_optional = true;
    json = r.capture();
    check(contains(json, "\"optional\":0"), "present zero kept");
}

void test_concurrent_capture() {
    CounterProvider c;
    SensorProvider s;
    Registry r(1, 1, "ModelA");
    r.register_provider(c);
    r.register_provider(s);
    r.freeze();
    std::atomic<bool> go{false};
    std::thread changing([&] {
        while (!go.load(std::memory_order_acquire)) std::this_thread::yield();
        for (uint64_t i = 1; i <= 12000; ++i)
            c.source.store(i, std::memory_order_release);
    });
    std::vector<std::thread> readers;
    for (int i = 0; i < 4; ++i) {
        readers.emplace_back([&] {
            while (!go.load(std::memory_order_acquire)) std::this_thread::yield();
            for (int k = 0; k < 200; ++k) {
                auto json = r.capture();
                check(contains(json, "\"complete\":true"), "concurrent provider failure");
                check(contains(json, "\"source.counters\""), "first provider lost");
                check(contains(json, "\"unrelated.sensor\""), "second provider lost");
                check(json.size() <= r.worst_case_serialized_size(), "concurrent bound");
            }
        });
    }
    go.store(true, std::memory_order_release);
    changing.join();
    for (auto& t : readers) t.join();
    check(s.n.load() == 800, "one provider call per snapshot");
    check(c.source.load() == 12000, "source increment finished");
}

void emit_snapshots() {
    CounterProvider c;
    SensorProvider s;
    Registry r(17, 2, "ModelA");
    r.register_provider(c);
    r.register_provider(s);
    r.freeze();
    c.source.store(0);
    std::cout << r.capture() << '\n'; // missing optional, present zero
    c.source.store(11);
    c.mode.store(Mode::Throw);
    std::cout << r.capture() << '\n'; // partial after a staged value
    c.mode.store(Mode::WrongType);
    std::cout << r.capture() << '\n'; // type rejection
    c.mode.store(Mode::Good);
    c.with_optional = true;
    std::cout << r.capture(true) << '\n'; // optional present zero
    c.mode.store(Mode::Unavailable);
    std::cout << r.capture() << '\n'; // static reason
    c.mode.store(Mode::Good);
    c.optional.store(std::numeric_limits<int64_t>::min());
    c.source.store(std::numeric_limits<uint64_t>::max());
    s.voltage.store(std::numeric_limits<double>::max());
    std::cout << r.capture() << '\n'; // bit-width and f64 extremes
    std::cerr << "bound=" << r.worst_case_serialized_size() << '\n';
}

} // namespace

int main(int argc, char** argv) {
    try {
        if (argc > 1 && std::string(argv[1]) == "--emit") {
            emit_snapshots();
        } else {
            test_registration_and_validation();
            test_isolation();
            test_concurrent_capture();
            std::cout << "recorder C++ tests PASS\n";
        }
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "recorder C++ tests FAIL: " << e.what() << '\n';
        return 1;
    }
}
