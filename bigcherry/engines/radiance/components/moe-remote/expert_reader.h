#pragma once
/* RSC63: the bootstrap's expert reads. A layer's planes are read in file order with several direct reads in flight,
 * one layer ahead of the upload, into one of two ordinary-memory buffers. Only where the bytes come from changes:
 * what is not in a buffer (no read ahead, over the cap, a failed read) is read as before. */
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>

namespace r3::expert_reader {

struct Range { uint64_t off, len; };                 /* a plane in the file */
struct Extent { uint64_t off, len, at; };            /* aligned file range -> place in the layer buffer */
struct Piece { uint64_t off; uint32_t len; uint64_t at; };

constexpr uint32_t kAlign = 4096, kMaxPiece = 8u << 20, kReaders = 8;
constexpr uint64_t kBufferCap = 1ull << 30;          /* one layer's share of one helper's experts fits well under it */

struct Plan {
    std::vector<Extent> extents;                     /* ascending, disjoint */
    std::vector<Piece> pieces;                       /* the extents cut to at most max_piece */
    uint64_t bytes = 0;                              /* buffer bytes */
    bool over_cap = false;                           /* some extents were left out */
};

/* The planes rounded out to `align`, sorted, neighbours whose rounded ranges touch or overlap joined, then cut. An
 * extent that would take the buffer past `cap` is left out, with every extent after it. */
inline Plan plan_reads(std::vector<Range> planes, uint32_t max_piece, uint32_t align, uint64_t cap) {
    std::sort(planes.begin(), planes.end(), [](const Range& a, const Range& b) { return a.off < b.off; });
    Plan p;
    for (const Range& r : planes) {
        if (!r.len) continue;
        const uint64_t lo = r.off / align * align, hi = (r.off + r.len + align - 1) / align * align;
        if (!p.extents.empty() && lo <= p.extents.back().off + p.extents.back().len) {
            Extent& e = p.extents.back();
            e.len = std::max(e.len, hi - e.off);
        } else {
            p.extents.push_back({lo, hi - lo, 0});
        }
    }
    size_t kept = 0;
    for (; kept < p.extents.size() && p.extents[kept].len <= cap - p.bytes; ++kept) {
        p.extents[kept].at = p.bytes;
        p.bytes += p.extents[kept].len;
    }
    p.over_cap = kept < p.extents.size();
    p.extents.resize(kept);
    for (const Extent& e : p.extents)
        for (uint64_t done = 0; done < e.len; done += max_piece)
            p.pieces.push_back({e.off + done, uint32_t(std::min<uint64_t>(max_piece, e.len - done)), e.at + done});
    return p;
}

/* One layer's buffer and the threads that fill it. start() then wait(); find() is valid from wait() until the next
 * start(). Not thread safe: one caller. */
class LayerBuffer {
public:
    ~LayerBuffer() { cancel(); std::free(data_); }
    LayerBuffer() = default;
    LayerBuffer(const LayerBuffer&) = delete;
    LayerBuffer& operator=(const LayerBuffer&) = delete;

    /* fd: the container, open for buffered reads. */
    void start(int fd, uint32_t layer, std::vector<Range> planes) {
        cancel();
        layer_ = layer;
        plan_ = plan_reads(std::move(planes), kMaxPiece, kAlign, kBufferCap);
        if (plan_.over_cap) {
            static std::atomic<bool> said{false};
            if (!said.exchange(true))
                std::fprintf(stderr, "r3_moe_worker: expert read ahead: layer %u passes the %llu-byte buffer; the rest is read as before\n",
                             layer, static_cast<unsigned long long>(kBufferCap));
        }
        struct stat st{};
        if (!plan_.bytes || ::fstat(fd, &st) != 0) return;
        if (plan_.bytes > capacity_) {
            std::free(data_);
            data_ = static_cast<uint8_t*>(std::aligned_alloc(kAlign, size_t(plan_.bytes)));
            capacity_ = data_ ? plan_.bytes : 0;
        }
        if (!data_) return;                          /* no memory: every plane is read as before */
        size_ = uint64_t(st.st_size);
        fd_ = fd;
        char path[64];
        std::snprintf(path, sizeof(path), "/proc/self/fd/%d", fd);
        direct_ = ::open(path, O_RDONLY | O_DIRECT | O_CLOEXEC);
        if (direct_ < 0) warn("open for direct reads", errno);
        next_ = 0;
        failed_ = stop_ = false;
        for (uint32_t i = 0; i < kReaders && i < plan_.pieces.size(); ++i) threads_.emplace_back([this] { run(); });
        active_ = true;
    }
    void wait() {
        for (auto& t : threads_) t.join();
        threads_.clear();
        if (direct_ >= 0) { ::close(direct_); direct_ = -1; }
    }
    void cancel() {
        stop_ = true;
        wait();
        active_ = false;
    }
    bool holds(uint32_t layer) const { return active_ && layer_ == layer; }
    uint64_t bytes() const { return plan_.bytes; }
    const uint8_t* find(uint64_t off, uint64_t len) const {
        if (!active_ || failed_ || !threads_.empty()) return nullptr;
        auto it = std::upper_bound(plan_.extents.begin(), plan_.extents.end(), off,
                                   [](uint64_t o, const Extent& e) { return o < e.off; });
        if (it == plan_.extents.begin()) return nullptr;
        --it;
        if (off - it->off > it->len || len > it->len - (off - it->off) || off > size_ || len > size_ - off) return nullptr;
        return data_ + it->at + (off - it->off);
    }

private:
    static void warn(const char* what, int err) {
        static std::atomic<bool> said{false};
        if (!said.exchange(true))
            std::fprintf(stderr, "r3_moe_worker: expert read ahead: %s failed (%s); reading buffered\n", what,
                         std::strerror(err));
    }
    /* At least `need` bytes of [off, off + len): the rounded end of the file's last block is past its end. */
    static bool read_at(int fd, uint8_t* dst, uint64_t off, size_t len, size_t need) {
        size_t done = 0;
        while (done < need) {
            const ssize_t got = ::pread(fd, dst + done, len - done, off_t(off + done));
            if (got < 0 && errno == EINTR) continue;
            if (got <= 0) return false;
            done += size_t(got);
        }
        return true;
    }
    void run() {
        for (size_t i; !stop_ && !failed_ && (i = next_++) < plan_.pieces.size();) {
            const Piece& p = plan_.pieces[i];
            const size_t need = size_t(std::min<uint64_t>(p.len, size_ > p.off ? size_ - p.off : 0));
            if (direct_ >= 0 && read_at(direct_, data_ + p.at, p.off, p.len, need)) continue;
            if (direct_ >= 0) warn("a direct read", errno);
            if (!read_at(fd_, data_ + p.at, p.off, need, need)) { failed_ = true; return; }
            (void)::posix_fadvise(fd_, off_t(p.off), off_t(p.len), POSIX_FADV_DONTNEED);
        }
    }

    Plan plan_;
    std::vector<std::thread> threads_;
    std::atomic<size_t> next_{0};
    std::atomic<bool> failed_{false}, stop_{false};
    uint8_t* data_ = nullptr;
    uint64_t capacity_ = 0, size_ = 0;
    uint32_t layer_ = 0;
    int fd_ = -1, direct_ = -1;
    bool active_ = false;
};

}  // namespace r3::expert_reader
