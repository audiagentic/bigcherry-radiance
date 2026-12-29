/* trace_record.cpp -- see trace_record.h. */
#include "trace_record.h"

#include <algorithm>
#include <cerrno>
#include <cstring>
#include <ctime>
#include <fcntl.h>
#include <unistd.h>

namespace bc::kv_trace {
namespace {

int64_t mono_us() {
    timespec t{};
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (int64_t)t.tv_sec * 1000000 + t.tv_nsec / 1000;
}

/* What one numbered block costs the map: the key, the number and the node that holds them. */
constexpr int64_t kNumberBytes = (int64_t)(sizeof(rad::BlockHash) + sizeof(uint64_t) + 2 * sizeof(void*));

uint64_t mix(uint64_t z) {
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    return z ^ (z >> 31);
}

/* Names a block and all before it, for numbering only; it is never written. The recorder has its own because the
 * engine's chain_block_hash is in the prefix cache's object file, and linking it takes the cache, the block manager
 * and the device calls into every binary that holds the scheduler, in place of the scheduler tests' fakes. */
rad::BlockHash block_hash(rad::BlockHash h, const int32_t* tokens, int32_t n,
                          const std::vector<rad::MMContentKey>& keys, int64_t begin) {
    const auto fold = [&h](uint64_t w) {
        h.lo = mix(h.lo + 0x9e3779b97f4a7c15ull + w);
        h.hi = mix(h.hi ^ (h.lo + w));
    };
    fold((uint64_t)begin);
    for (int32_t i = 0; i < n; ++i) fold((uint32_t)tokens[i]);
    /* The images and adapters behind these token positions, as the cache keys on them. */
    for (const rad::MMContentKey& k : keys) {
        if (k.tok_begin >= begin + n || k.tok_end <= begin) continue;
        fold(k.hash);
        fold((uint64_t)(int64_t)k.tok_begin);
        fold((uint64_t)(int64_t)k.tok_end);
    }
    return h;
}

}  // namespace

std::unique_ptr<Recorder> Recorder::open(const Options& options, std::string* error) {
    if (options.dir.empty() || options.block_tokens <= 0 || options.max_bytes <= 0 || options.queue_bytes <= 0) {
        if (error) *error = "a directory, a block size and both limits are needed";
        return nullptr;
    }
    std::unique_ptr<Recorder> r(new Recorder());
    r->options_ = options;
    r->path_ = options.dir + "/kv-trace-" + std::to_string((long long)std::time(nullptr)) + "-" +
               std::to_string((long long)getpid()) + ".txt";
    const int fd = ::open(r->path_.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, 0600);
    r->file_ = fd < 0 ? nullptr : fdopen(fd, "w");
    if (!r->file_) {
        if (error) *error = r->path_ + ": " + std::strerror(errno);
        if (fd >= 0) ::close(fd);
        return nullptr;
    }
    r->start_us_ = mono_us();
    r->on_ = true;
    for (const std::string& h : options.header) r->line("H 1 " + h);
    r->writer_ = std::thread([p = r.get()] { p->run(); });
    return r;
}

Recorder::~Recorder() {
    {
        std::lock_guard<std::mutex> lock(mu_);
        closing_ = true;
    }
    wake_.notify_all();
    if (writer_.joinable()) writer_.join();
    if (file_) std::fclose(file_);
}

int64_t Recorder::now_us() const { return mono_us() - start_us_; }

void Recorder::push(Event&& e) {
    e.t_us = now_us();
    const size_t n = e.bytes();
    {
        std::lock_guard<std::mutex> lock(mu_);
        if (queued_bytes_ + n > (size_t)options_.queue_bytes) {
            ++dropped_;
            return;
        }
        queued_bytes_ += n;
        queue_.push_back(std::move(e));
    }
    wake_.notify_one();
}

void Recorder::arrival(int64_t step, uint64_t id, const std::vector<int32_t>& prompt,
                       const std::vector<rad::MMContentKey>& keys) {
    if (!recording()) return;
    Event e;
    e.kind = 'A'; e.id = id; e.step = step; e.tokens = prompt; e.keys = keys;
    push(std::move(e));
}

void Recorder::admission(int64_t step, uint64_t id, int64_t hit_tokens, int64_t resume_tokens) {
    if (!recording()) return;
    Event e;
    e.kind = 'L'; e.id = id; e.step = step; e.a = hit_tokens; e.b = resume_tokens;
    push(std::move(e));
}

void Recorder::snapshot(int64_t step, uint64_t id, int64_t position) {
    if (!recording()) return;
    Event e;
    e.kind = 'S'; e.id = id; e.step = step; e.a = position;
    push(std::move(e));
}

void Recorder::first_token(int64_t step, uint64_t id) {
    if (!recording()) return;
    Event e;
    e.kind = 'T'; e.id = id; e.step = step;
    push(std::move(e));
}

void Recorder::release(int64_t step, uint64_t id, const int32_t* reply, size_t n_reply, int status) {
    if (!recording()) return;
    Event e;
    e.kind = 'F'; e.id = id; e.step = step; e.a = status;
    if (n_reply) e.tokens.assign(reply, reply + n_reply);
    push(std::move(e));
}

void Recorder::flush() {
    std::unique_lock<std::mutex> lock(mu_);
    drained_.wait(lock, [this] { return queue_.empty() && !busy_; });
}

void Recorder::run() {
    std::vector<Event> batch;
    for (;;) {
        uint64_t dropped = 0;
        {
            std::unique_lock<std::mutex> lock(mu_);
            wake_.wait(lock, [this] { return closing_ || !queue_.empty() || dropped_ > 0; });
            if (queue_.empty() && dropped_ == 0 && closing_) break;
            batch.swap(queue_);
            queued_bytes_ = 0;
            dropped = dropped_;
            dropped_ = 0;
            busy_ = true;
        }
        for (Event& e : batch) write(e);
        batch.clear();
        if (dropped) line("D " + std::to_string(now_us()) + " dropped=" + std::to_string(dropped));
        if (recording() && std::fflush(file_) != 0) stop("io");
        {
            std::lock_guard<std::mutex> lock(mu_);
            busy_ = false;
        }
        drained_.notify_all();
    }
}

void Recorder::line(const std::string& text) {
    if (!recording()) return;
    if (std::fputs(text.c_str(), file_) < 0 || std::fputc('\n', file_) == EOF) {
        stop("io");
        return;
    }
    written_ += (int64_t)text.size() + 1;
}

void Recorder::stop(const char* reason) {
    if (!on_.exchange(false)) return;
    std::fprintf(file_, "Z %lld reason=%s\n", (long long)now_us(), reason);
    std::fflush(file_);
    numbers_.clear();
    live_.clear();
}

std::string Recorder::chain(const std::vector<int32_t>& tokens, int64_t first_token_index,
                            const std::vector<rad::MMContentKey>& keys, rad::BlockHash* tail,
                            uint64_t* tail_number, size_t* used) {
    const int32_t b = options_.block_tokens;
    uint64_t parent = *tail_number;   /* the last block already known on this chain */
    int64_t added = 0;
    size_t at = 0;
    for (; at + (size_t)b <= tokens.size(); at += (size_t)b) {
        *tail = block_hash(*tail, tokens.data() + at, b, keys, first_token_index + (int64_t)at);
        const auto it = numbers_.find(*tail);
        if (it != numbers_.end()) {
            /* A block's hash names all before it, so a known block cannot follow a new one. */
            parent = *tail_number = it->second;
        } else {
            numbers_.emplace(*tail, next_block_);
            *tail_number = next_block_++;
            ++added;
        }
    }
    *used = at;
    return std::to_string(parent) + " " + std::to_string(added);
}

void Recorder::write(Event& e) {
    if (!recording()) return;
    const std::string at = " " + std::to_string(e.t_us) + " " + std::to_string(e.step) + " ";
    if (e.kind == 'A') {
        Live& l = live_[e.id];
        l = Live{};
        l.req = next_req_++;
        l.tokens = (int64_t)e.tokens.size();
        l.keys = std::move(e.keys);
        size_t used = 0;
        const std::string c = chain(e.tokens, 0, l.keys, &l.tail, &l.tail_number, &used);
        l.partial.assign(e.tokens.begin() + (std::ptrdiff_t)used, e.tokens.end());
        live_bytes_ += l.bytes();
        line("A" + at + std::to_string(l.req) + " " + std::to_string(l.tokens) + " " + c);
    } else {
        const auto it = live_.find(e.id);
        if (it == live_.end()) return;   /* its arrival was dropped */
        Live& l = it->second;
        const std::string req = std::to_string(l.req);
        if (e.kind == 'L') {
            line("L" + at + req + " " + std::to_string(e.a) + " " + std::to_string(e.b));
        } else if (e.kind == 'S') {
            line("S" + at + req + " " + std::to_string(e.a));
        } else if (e.kind == 'T') {
            line("T" + at + req);
        } else {
            live_bytes_ -= l.bytes();   /* before partial is moved from */
            const int64_t total = l.tokens + (int64_t)e.tokens.size();
            const int64_t first = l.tokens - (int64_t)l.partial.size();
            std::vector<int32_t> rest = std::move(l.partial);
            rest.insert(rest.end(), e.tokens.begin(), e.tokens.end());
            size_t used = 0;
            const std::string c = chain(rest, first, l.keys, &l.tail, &l.tail_number, &used);
            line("F" + at + req + " " + std::to_string(total) + " " + std::to_string(e.a) + " " + c);
            live_.erase(it);
        }
    }
    if (recording() && written_ + (int64_t)numbers_.size() * kNumberBytes + live_bytes_ > options_.max_bytes)
        stop("size");
}

}  // namespace bc::kv_trace
