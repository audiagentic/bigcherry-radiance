/* BigCherry kv-cache component: the PrefixCache members our patches add (rad0082, rad0083), included as the last
 * line of the class (core/mem/prefix.h). Defined in prefix_bc.cpp. Ends in the private section. */
public:
    void configure_window(IdleTiers& tier, const bc::kv_cache::Window& window, int64_t tokens);
    /* A request adopted the entries covering tokens [from, upto): each counts one reuse. Adopted
     * entries a still-running request published early are counted too (Stats::early_*). */
    void note_adopted(const std::vector<int32_t>& tokens, const std::vector<MMContentKey>& mm, int64_t from,
                      int64_t upto);

    /* ---------------- early publication (--prefix-cache-early-publish) ----------------
     * A request still prefilling indexes the whole entries [from, upto) of its prompt, so another
     * request can adopt them before this one closes. Only up to a committed, valid checkpoint at
     * upto * block_size() where the model has recurrent state: an entry below no snapshot saves no
     * work. O(upto - from): the chain is hashed on from `parent` (the entry at from - 1, or none at
     * 0, with its generation), and nothing else is touched. Existing entries are kept as they are
     * (never rebound or overwritten); an entry off the card or not this content ends the append.
     * No tier note, session or reuse count: the close's insert() does those once, and the entries stay off the LRU
     * until then (Entry::unlisted). `tables[i]` is the block table of cached_groups()[i], read in place. Positions
     * are in tokens, whole entries (from, upto, indexed). */
    struct Appended {
        int64_t indexed = 0;         /* tokens of the prompt now indexed in a row from the start */
        int64_t added = 0;           /* of them, entries this call made */
        BlockHash tail;              /* the entry at indexed - 1 */
        uint64_t tail_gen = 0;
    };
    int append_prompt(uint64_t session, const int32_t* tokens, int64_t n_tokens,
                      const std::vector<MMContentKey>& mm, const std::vector<const std::vector<int32_t>*>& tables,
                      int64_t from_tokens, int64_t upto_tokens, const BlockHash& parent, uint64_t parent_gen,
                      Appended* out);

    /* Entries the tiers dropped (drop_offdevice) go from the index here, with their subtrees. The drop sink runs
     * under the tiers' lock and so only records them; the engine calls this under the scheduler's lock, after a
     * capacity pass's reports and after a restore's rebinds, so a descendant a restore brought back is rebound first
     * and then released once, by the cache. Returns the entries removed. */
    int64_t settle();
    /* A restore's entry could not be rebound: it leaves the index with its subtree at the next settle(), as a failed
     * promotion does. The caller has released the job's reservation. */
    void abandon(const BlockHash& key);
    /* GPU blocks kept for a write-back still reading them (remove_subtree), not yet given back. */
    size_t quarantined() const { return quarantine_.size(); }
    /* Drops recorded and not yet settled. */
    size_t unsettled() const { return orphans_.size(); }
    /* The scheduler's reserve for a cached group, in free blocks (IPrefixCache::note_reserve); reserve_entries() is
     * the most over the groups, in entries. */
    void note_reserve(int32_t group, int64_t blocks);
    int64_t reserve_entries() const;
    /* ---------------- copies to the host ----------------
     *
     * What the engine asks each tier tick, and in the bounded flush. With a method that is not exclusive these are the
     * tiers' publication queue (IdleTiers::plan_writeback). With an exclusive one the candidates are this cache's: the
     * entries from the front of the eviction list that have no host copy yet; a surplus copy's slot counts as free. */
    bool writeback_waiting();
    /* A graceful stop, exclusive methods only. The host keeps the entries the method saves first
     * (CacheMethod::saved_before), as many as it has places: the others give up their host copies, and the next batch
     * of kept entries that live only in VRAM is copied. Empty when there is nothing left to do. */
    void plan_save_copies(int64_t max_entries, std::vector<TierJob>* out);
    /* `beside_decode_only`: the step the planned copies will run beside carries only decode rows
     * (Scheduler::beside_decode_only). Its copies slow decode, so only copies the front needs go then: to the demand,
     * or with an exclusive method to the overlap; with a method that copies on publication, none. */
    void plan_writeback(int64_t max_entries, std::vector<TierJob>* out, bool beside_decode_only = false);
    /* Entries a caller making room needs clean at the front of the eviction list: while set, an exclusive method
     * copies no further than that. 0 ends it. For a restore no host-only entry is removed to make room. */
    void set_demand(int64_t entries, bool restore) { demand_ = entries; demand_restore_ = restore && entries > 0; }
    /* Consecutive entries with a landed host copy from the front of the eviction list (exclusive methods). */
    int64_t clean_front();

    /* The key is in the cache index (in VRAM or only off the card). */
    bool indexed(const BlockHash& key) const { return map_.count(key) > 0; }
    /* The run that was publishing early ended (a preemption): its entries join the list whether or
     * not anything was published for it. */
    void end_append(uint64_t session) {
        if (!early_owned_.empty() || !early_live_.empty()) early_join(session);
    }

private:
    /* Leaving VRAM. The cache walks its candidates (the cursors in prefix.cpp), the cache method
     * says which are demoted and which are evicted, and apply_reclaim() checks and does it. */
    struct ResidentWalk;
    struct CleanWalk;
    struct StragglerWalk;
    friend struct CacheMethodTestAccess;
    bc::kv_cache::CacheMethod& method();
    int64_t reclaim(bc::kv_cache::ReclaimRequest& request, const std::vector<BlockHash>& yielded,
                    const std::vector<char>& clean);
    std::unique_ptr<bc::kv_cache::CacheMethod> own_method_;   /* with no tiers attached */
    bc::kv_cache::ReclaimPlan reclaim_;
    bc::kv_cache::WritebackPlan plan_;
    /* ---- the eviction list ----
     * lru_ changes only through these, which keep the clean front: the entries before cursor_ all have a landed host
     * copy and number clean_front_. The cursor moves forward over copies as they land (clean_front), so each change
     * costs a constant. */
    void lru_push(const BlockHash& k, Entry& e) const;
    void lru_leave_front(Entry& e) const;
    void lru_remove(Entry& e) const;
    /* To the back of the list. With an exclusive method an entry in use again keeps its host copy as surplus. */
    void lru_to_back(Entry& e) const;
    mutable std::list<BlockHash>::iterator cursor_;
    mutable int64_t clean_front_ = 0;
    mutable uint64_t lru_seq_ = 0;
    /* ---- an exclusive method's surplus copies ----
     * A resident entry behind the clean front whose host copy is kept (or still on its way) because the entry was
     * used again or restored. It is neither overlap nor history: it holds a slot only until a copy needs one, and is
     * the first thing freed for it, latest-used first (free_surplus). In LRU order, since an entry joins at the
     * moment it goes to the LRU's back; it leaves when the cursor passes it, when it leaves VRAM, or when it is
     * found with no copy. */
    /* Requests that published early and are still running: from their first append_prompt to their
     * insert() or release() (a close or a preemption). */
    std::unordered_map<uint64_t, uint32_t> early_live_;   /* request -> the epoch of its current run */
    uint32_t early_epoch_ = 0;
    /* Each running publisher's unlisted entries, in chain order, by key and generation: a key removed since,
     * even one another publisher has made again, is skipped. */
    std::unordered_map<uint64_t, std::vector<std::pair<BlockHash, uint64_t>>> early_owned_;
    mutable int64_t unlisted_ = 0;
    /* The request's early entries join the LRU (deepest first, as insert() orders a chain) and its run ends. */
    /* Out of memory in here ends the process: a join half done would leave an entry off the list for good, or listed
     * with no tier record, which stops an exclusive method's copies at it. noexcept keeps a caller that catches
     * exceptions, as the HTTP threads do, from serving on in that state. */
    void early_join(uint64_t session) noexcept;
    mutable std::list<BlockHash> surplus_;
    void surplus_join(const BlockHash& k, Entry& e) const;
    void surplus_leave(Entry& e) const;
    /* Surplus copies a copy may take a slot from: no more than the front lacks, to the demand or the overlap, beyond
     * `free` slots. */
    int64_t surplus_usable(int64_t clean, int64_t free);
    /* Slots for take[from..] in order, each a surplus copy of an entry later in the LRU than the one it is for,
     * latest first; the number freed. */
    int64_t free_surplus(const std::vector<BlockHash>& take, int64_t from);
    int64_t demand_ = 0;
    bool demand_restore_ = false;
    /* The cursor of an exclusive method's copy candidates (prefix.cpp). */
    struct FrontWalk;
    struct HostLeaves;
    int64_t overlap_target();
    bool front_short();
    /* The least valuable host-only leaf that nothing waiting or restoring holds. */
    bool oldest_host_leaf(BlockHash* key) const;

    /* An exclusive method's host-only entries by return protection, last use and reverse depth: those without a child, where the search above
     * looks, and those with one. An entry's node is taken when it leaves and moves between the two as its first child
     * comes and its last goes, which allocates nothing. */
    // One-off and returned ends occupy disjoint ranges. Sequence breaks exact ties.
    using HostRank = std::tuple<bool, uint64_t, int64_t, uint64_t>;
    HostRank host_rank(const Entry& e) const {
        return {e.returned_until > (uint64_t)admitted_, e.host_used_ns, -int64_t(e.depth), e.host_left};
    }
    mutable std::map<HostRank, BlockHash> host_leaves_, host_inner_;
    mutable std::map<std::pair<uint64_t, uint64_t>, BlockHash> expirations_;
    void advance_host_clock();
    uint64_t left_seq_ = 0;
    void host_index(const BlockHash& k, Entry& e);
    void host_unindex(Entry& e) const;
    void host_move(const Entry& e, bool leaf);
    /* A leaf's or a subtree's removal for room in the host's permanent part, remembered in ghost_. */
    int64_t discard(const BlockHash& k, int64_t* resident);
    /* Whether the entry leaving VRAM keeps its place on the host. False: it was removed, `*freed` entries of VRAM
     * with it. */
    bool admit(const BlockHash& k, Entry& e, int64_t* freed);
    uint32_t reuse_epoch() const;
    uint32_t reuse_of(const Entry& e) const;
    void set_reuse(Entry& e, uint32_t count);
    bc::kv_cache::EntryValue value_of(const Entry& e) const { return { e.used_ns, e.depth, uint32_t(e.returned_until > (uint64_t)admitted_) }; }
    int64_t admitted_ = 0;                                 /* departures from VRAM, including refused entries */
    /* The reuse counts of keys removed for room, with the epoch each was read in, as many as the host holds (the
     * oldest goes first): a key published again counts, aged for the time it was gone. */
    struct Ghost {
        uint8_t reuse = 0;
        uint32_t epoch = 0;
        size_t at = 0;                  /* its place in ghost_ring_ */
    };
    std::unordered_map<BlockHash, Ghost, BlockHashHash> ghost_;
    std::vector<BlockHash> ghost_ring_;
    size_t ghost_at_ = 0;
    void remember(const BlockHash& k, uint32_t reuse);
    uint32_t aged(uint8_t count, uint32_t epoch) const;

    /* ---- prefix closure ---- */
    Entry& bc_new_entry(const std::vector<BlockHash>& hs, int64_t b, Entry e, int64_t counted_tokens);
    void link(const BlockHash& h, Entry& e, const BlockHash& parent);
    void unlink(const BlockHash& h, Entry& e);
    /* A descendant of `h` that discretionary removal must not take: held by a waiting request (wherever it is),
     * sharing a block with a live sequence, spared by the restore asking for room, or holding a snapshot a pass reads
     * or writes. A protected entry marks its ancestral path for the current epoch, so later questions about entries
     * on it cost nothing. */
    bool entry_protected(const BlockHash& k, const Entry& e) const;
    bool descendant_protected(const BlockHash& h);
    uint64_t prot_epoch_ = 0;
    const std::unordered_set<BlockHash, BlockHashHash>* reclaim_spare_ = nullptr;
    /* One entry out of the index, without its subtree (remove_subtree and clear). */
    void reserve_removal(const BlockHash& k, const Entry& e);
    /* Fills walk_ with the subtree at `h`, parents first, and allocates what removing it needs. */
    void prepare_removal(const BlockHash& h);
    /* For settle() to remove. Allocates nothing: bc_new_entry keeps a place for every entry not yet recorded. */
    void orphan(const BlockHash& k, Entry& e) {
        if (e.dropped) return;
        e.dropped = true;
        orphans_.emplace_back(k, e.gen);
    }
    void drop_entry(const BlockHash& k, Entry& e, int64_t* resident, int64_t* host, int64_t* snapshots);
    void release_source(const BlockHash& key);
    std::unordered_map<BlockHash, std::vector<std::vector<int32_t>>, BlockHashHash> quarantine_;
    /* Takes `h` and every descendant out of the index: VRAM blocks back to the pool, the tier records forgotten
     * (a record with a job out stays doomed until the job reports), snapshots retired unless handed out or reserved
     * (then ck_orphans_). Returns the entries removed; `*resident` gets how many were in VRAM. */
    int64_t remove_subtree(const BlockHash& h, int64_t* resident = nullptr, int64_t* snapshots = nullptr,
                           int64_t* host = nullptr);
    std::vector<BlockHash> walk_;                          /* remove_subtree's scratch */
    std::vector<BlockHash> append_keys_;                   /* append_prompt's scratch */
    std::vector<int64_t> reserve_;                         /* note_reserve, per cached group (groups_ order) */
    std::vector<std::pair<BlockHash, uint64_t>> orphans_;  /* drop_offdevice -> settle, with the gen dropped */
    std::vector<BlockHash> ck_orphans_;                    /* snapshots whose prefix went while they were in use */
    uint64_t gen_ = 0;
    bool retain_tables(const std::vector<const std::vector<int32_t>*>& tables, int64_t b, std::vector<int32_t>* out);
    /* Our versions of the policies upstream's functions return to (prefix_bc.cpp, RUM74 step 3). */
    int64_t bc_evict_lru(int64_t n);
    int64_t bc_trim_sparing(int64_t n_entries, const std::unordered_set<BlockHash, BlockHashHash>* spare,
                            bc::kv_cache::ReclaimReason reason);
    int64_t bc_drop_clean(int64_t loan_goal);
    int64_t bc_drop_stragglers(int64_t loan_goal, bool recheck);
    void bc_clear();
    void bc_drop_offdevice(const BlockHash& key);
