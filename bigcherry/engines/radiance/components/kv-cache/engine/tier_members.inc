/* BigCherry kv-cache component: the IdleTiers members our patch adds (rad0082), included as the last line of the
 * class (core/mem/kvtier.h). Defined in tier_bc.cpp. Ends in the private section. */
public:
    void configure_window(const bc::kv_cache::Window& window, int64_t paged, int64_t reserve);
    struct WindowStats {
        int64_t entries = 0, bytes = 0, waits = 0, wait_ns = 0;
    };
    WindowStats window_stats() const { std::lock_guard lk(mu_); return window_; }
    void note_reclaim_wait(int64_t ns) {
        std::lock_guard lk(mu_);
        ++window_.waits;
        window_.wait_ns += ns;
    }
private:
    WindowStats window_;
public:
    /* Never null: a tier that is off, or not yet configured, has the default method. */
    bc::kv_cache::CacheMethod& method() const { return *method_; }
    /* The contract test puts a scripted method in (components/kv-cache/tests). */
    friend struct CacheMethodTestAccess;
    /* ---------------- an exclusive method (CacheMethod::exclusive) ----------------
     *
     * The host holds an entry once, apart from surplus. Copies are planned by the cache from the front of its eviction
     * list (PrefixCache::plan_writeback) rather than from a publication queue, and the host list runs in the order
     * entries left VRAM. A resident entry used again, or restored, keeps its copy as surplus, which the cache gives
     * back first when a copy finds no free slot (PrefixCache::surplus_). */
    bool exclusive() const { return method_->exclusive(); }
    /* In VRAM with no host copy and no job out. */
    bool front_waiting(const BlockHash& key, bc::kv_cache::EntryValue* value) const;
    /* A write-back job and its host slot for each key in order, as many as there are slots for (slot runs, so each run
     * crosses the link as one copy). Every key is one front_waiting() accepted. */
    void start_copies(const std::vector<BlockHash>& keys, std::vector<TierJob>* out);
    /* A resident entry's landed copy goes back to the arena; none while a copy is out. */
    bool release_replica(const BlockHash& key);
    /* A resident entry with a landed host copy or one on its way. */
    bool has_copy(const BlockHash& key) const;
    int64_t free_slots() const;
    int64_t host_capacity() const;
    int64_t host_only_entries() const;
    /* Held only by the host, with no job out. */
    bool host_only(const BlockHash& key) const;
    /* A host-only entry the cache is about to remove to keep the host's permanent part in its size. */
    void note_host_drop() { std::lock_guard lk(mu_); ++stats_.host_drops; }
    /* A reclaim found the entry next to leave VRAM with its copy landed, or not. */
    void note_front(bool clean) { std::lock_guard lk(mu_); ++(clean ? stats_.front_clean : stats_.front_unclean); }
    /* A copy batch landed on every rank `ns` after it was issued. */
    void note_copy(int64_t ns, int64_t entries) {
        std::lock_guard lk(mu_);
        ++stats_.copy_batches;
        stats_.copy_ns += ns;
        if (ns > stats_.copy_ns_max) stats_.copy_ns_max = ns;
        stats_.copy_bytes += entries * cfg_.entry_bytes;
    }
    /* A write-back is out for the key: it reads the entry's VRAM blocks until it reports. */
    bool copy_out(const BlockHash& key) const;
    /* Called when the write-back of a record forgotten while it was out reports, on every rank: the GPU blocks the
     * copy read from may be reused from then on (PrefixCache keeps them until this). Set by PrefixCache::set_tiers;
     * like the drop sink it runs under this object's lock and must not call back into it. */
    void set_source_sink(std::function<void(const BlockHash&)> f) { on_source_ = std::move(f); }
    void note_paced()             { std::lock_guard lk(mu_); ++stats_.paced; }
    static constexpr int kIssuedFlush = 4;
    void note_issued(int by, int64_t entries) { std::lock_guard lk(mu_); stats_.issued[(size_t)by] += entries; }

private:
    /* Slots for write-back jobs built from their records; the first `return value` of them are out. */
    size_t place_copies(std::vector<TierJob>& jobs, std::vector<TierJob>* out);
    uint64_t left_seq_ = 0;
    std::unique_ptr<bc::kv_cache::CacheMethod> method_ = bc::kv_cache::make_cache_method({});
    /* The method's two cursors (kvtier.cpp) and the answer, reused from plan to plan. */
    struct WaitingWalk;
    struct HostWalk;
    bc::kv_cache::WritebackPlan plan_;
    std::function<void(const BlockHash&)> on_source_;
    /* The values of the copies retried for room since the last plan(), in the method's order. */
    std::vector<bc::kv_cache::EntryValue> bc_room_;
    /* Our versions of the policies upstream's functions return to (tier_bc.cpp, RUM74 step 3). */
    void bc_plan_writeback(int64_t max_entries, std::vector<TierJob>* out);
    void bc_plan(int budget, std::vector<TierJob>* out);
