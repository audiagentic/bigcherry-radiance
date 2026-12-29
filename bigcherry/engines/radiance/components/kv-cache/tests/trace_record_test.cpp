/* trace_record_test.cpp -- the KV traffic recorder's file (RSC67): block numbering, the line for each event, what a full
 * queue and the size limit do, and that no token reaches the file. */
#include "trace_record.h"

#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

#define CHECK(x)                                                                     \
    do {                                                                             \
        if (!(x)) { std::fprintf(stderr, "line %d: %s\n", __LINE__, #x); std::exit(1); } \
    } while (0)

using bc::kv_trace::Recorder;

namespace {

/* Each line without its time, which differs run to run. */
std::vector<std::string> lines(const std::string& path) {
    std::ifstream in(path);
    std::vector<std::string> out;
    for (std::string l; std::getline(in, l);) {
        std::istringstream s(l);
        std::string kind, t, rest;
        s >> kind >> t;
        std::getline(s, rest);
        out.push_back(kind == "H" ? l : kind + rest);
    }
    return out;
}

std::vector<int32_t> tokens(int n, int32_t base) {
    std::vector<int32_t> v;
    for (int i = 0; i < n; ++i) v.push_back(base + i);
    return v;
}

Recorder::Options options(const char* dir) {
    Recorder::Options o;
    o.dir = dir;
    o.max_bytes = 1 << 20;
    o.queue_bytes = 1 << 20;
    o.block_tokens = 4;
    o.header = { "block_tokens=4" };
    return o;
}

}  // namespace

int main() {
    const char* tmp = std::getenv("TMPDIR");
    std::string pattern = std::string(tmp && *tmp ? tmp : "/tmp") + "/kv-trace-test-XXXXXX";
    std::vector<char> made(pattern.begin(), pattern.end());
    made.push_back('\0');
    CHECK(mkdtemp(made.data()));
    const std::string where = made.data();
    const std::vector<rad::MMContentKey> none;
    std::string error, path;

    {
        auto r = Recorder::open(options(where.c_str()), &error);
        CHECK(r);
        path = r->path();
        /* Ten tokens: two whole blocks, two tokens over. */
        const std::vector<int32_t> first = tokens(10, 700000);
        r->arrival(0, 900, first, none);
        r->admission(1, 900, 0, 0);
        r->snapshot(1, 900, 8);
        r->first_token(2, 900);
        /* The reply's six tokens finish the third block and fill a fourth. */
        const std::vector<int32_t> reply = tokens(6, 800000);
        r->release(5, 900, reply.data(), reply.size(), 3);
        /* The same conversation again, a turn later: all four blocks are known. */
        std::vector<int32_t> again = first;
        again.insert(again.end(), reply.begin(), reply.end());
        r->arrival(6, 901, again, none);
        r->release(7, 901, nullptr, 0, 3);
        /* It leaves the first conversation after block 1. */
        std::vector<int32_t> branch = tokens(4, 700000);
        const std::vector<int32_t> other = tokens(4, 900000);
        branch.insert(branch.end(), other.begin(), other.end());
        r->arrival(8, 902, branch, none);
        /* A release whose arrival was never seen is left out. */
        r->release(9, 555, nullptr, 0, 3);
        r->flush();
    }
    const std::vector<std::string> got = lines(path);
    const std::vector<std::string> want = {
        "H 1 block_tokens=4",
        "A 0 1 10 0 2",
        "L 1 1 0 0",
        "S 1 1 8",
        "T 2 1",
        "F 5 1 16 3 2 2",
        "A 6 2 16 4 0",
        "F 7 2 16 3 4 0",
        "A 8 3 8 1 1",
    };
    for (size_t i = 0; i < got.size(); ++i) std::fprintf(stderr, "%s\n", got[i].c_str());
    CHECK(got == want);
    struct stat st {};
    CHECK(stat(path.c_str(), &st) == 0 && (st.st_mode & 0777) == 0600);
    std::remove(path.c_str());

    {
        /* The same prompt under another adapter shares nothing. */
        auto r = Recorder::open(options(where.c_str()), &error);
        CHECK(r);
        path = r->path();
        rad::MMContentKey adapter;
        adapter.tok_begin = 0; adapter.tok_end = INT32_MAX; adapter.hash = 42;
        r->arrival(0, 1, tokens(8, 10), none);
        r->arrival(0, 2, tokens(8, 10), { adapter });
        r->flush();
    }
    CHECK(lines(path).back() == "A 0 2 8 0 2");
    std::remove(path.c_str());

    {
        /* A queue with no room drops and says how many. */
        Recorder::Options o = options(where.c_str());
        o.queue_bytes = 1;
        auto r = Recorder::open(o, &error);
        CHECK(r);
        path = r->path();
        r->admission(0, 1, 0, 0);
        r->admission(0, 1, 0, 0);
    }
    {
        const std::vector<std::string> l = lines(path);
        CHECK(l.size() >= 2 && l.back().rfind("D dropped=", 0) == 0);
    }
    std::remove(path.c_str());

    {
        /* At the size limit recording stops with its reason, and nothing more is taken. */
        Recorder::Options o = options(where.c_str());
        o.max_bytes = 200;
        auto r = Recorder::open(o, &error);
        CHECK(r);
        path = r->path();
        for (uint64_t i = 0; i < 20; ++i) r->arrival(0, i, tokens(16, (int32_t)(1000 * (i + 1))), none);
        r->flush();
        CHECK(!r->recording());
        r->arrival(0, 99, tokens(16, 5), none);
    }
    CHECK(lines(path).back() == "Z reason=size");
    std::remove(path.c_str());

    {
        /* Requests whose ends never come count against the limit: 30 arrivals of one known prompt write well under
         * 2000 bytes, and their live entries take it past. */
        Recorder::Options o = options(where.c_str());
        o.max_bytes = 2000;
        auto r = Recorder::open(o, &error);
        CHECK(r);
        path = r->path();
        for (uint64_t i = 0; i < 30; ++i) r->arrival(0, i, tokens(16, 7), none);
        r->flush();
        CHECK(!r->recording());
    }
    CHECK(lines(path).back() == "Z reason=size");
    std::remove(path.c_str());

    Recorder::Options bad = options("/nonexistent/kv-trace");
    CHECK(!Recorder::open(bad, &error) && !error.empty());
    CHECK(rmdir(where.c_str()) == 0);
    std::puts("trace_record_test: OK");
    return 0;
}
