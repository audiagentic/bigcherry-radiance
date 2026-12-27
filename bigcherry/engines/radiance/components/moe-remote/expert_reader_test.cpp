/* RSC63: the read plan covers every plane, and a buffer filled from a file holds the file's bytes. No card. */
#ifdef NDEBUG
#undef NDEBUG
#endif
#include "expert_reader.h"

#include <cassert>
#include <string>

using namespace r3::expert_reader;

int main() {
    /* Unaligned neighbours join, a distant plane stands alone, pieces cut at the limit and cover every extent once. */
    const Plan p = plan_reads({{70000, 100}, {10, 5000}, {5010, 3000}, {70100, 0}}, 4096, 4096, 1u << 20);
    assert(p.extents.size() == 2 && p.extents[0].off == 0 && p.extents[0].len == 8192 && p.extents[0].at == 0);
    assert(p.extents[1].off == 69632 && p.extents[1].len == 4096 && p.extents[1].at == 8192 && p.bytes == 12288);
    assert(p.pieces.size() == 3 && p.pieces[0].len == 4096 && p.pieces[1].off == 4096 && p.pieces[1].at == 4096 &&
           p.pieces[2].off == 69632 && p.pieces[2].at == 8192);
    /* Over the cap: the extent and every later one is left to the old read. */
    const Plan capped = plan_reads({{0, 4096}, {100000, 9000}, {300000, 1}}, 4096, 4096, 8192);
    assert(capped.extents.size() == 1 && capped.bytes == 4096 && capped.pieces.size() == 1 && capped.over_cap && !p.over_cap);

    std::string path = "./expert_reader_test.XXXXXX";   /* the test's build folder: direct I/O works there */
    const int fd = ::mkstemp(&path[0]);
    assert(fd >= 0);
    std::vector<uint8_t> file(3u * kMaxPiece + 777);      /* a last partial block */
    for (size_t i = 0; i < file.size(); ++i) file[i] = uint8_t(i * 131 + (i >> 12));
    assert(::write(fd, file.data(), file.size()) == ssize_t(file.size()));
    {
        LayerBuffer b;
        const std::vector<Range> planes{{100, 2 * kMaxPiece}, {file.size() - 50, 50}, {2 * kMaxPiece + 9000, 33}};
        b.start(fd, 7, planes);
        assert(b.holds(7) && !b.holds(8));
        assert(!b.find(100, 1));                           /* not before wait() */
        b.wait();
        for (const Range& r : planes) {
            const uint8_t* got = b.find(r.off, r.len);
            assert(got && std::memcmp(got, file.data() + r.off, size_t(r.len)) == 0);
        }
        assert(!b.find(2 * kMaxPiece + 200000, 1) && !b.find(file.size() - 10, 11));
        b.start(fd, 8, planes);                            /* a stop in the middle */
        b.cancel();
        assert(!b.holds(8) && !b.find(100, 1));
    }
    ::close(fd);
    ::unlink(path.c_str());
    std::puts("expert_reader_test: ok");
}
