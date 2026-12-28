/* BigCherry kv-cache component: our fields of PrefixCache::Entry (rad0082, rad0083), included as the last line of
 * the struct (core/mem/prefix.h). */
        bool in_front = false;          /* before cursor_: counted in clean_front_ */
        bool in_surplus = false;        /* on surplus_; `surplus` is valid only then */
        /* Requests that published this entry again, or one that had removed it (ghost_): halved for each epoch
         * since reuse_epoch, when read (reuse_of). */
        uint8_t reuse = 0;
        uint32_t reuse_epoch = 0;
        /* The cache index as a tree, from the chained hashes at publication: the entry before this one in its
         * chain (invalid for a chain's first block) and this entry's children as an intrusive list. Every entry's
         * parent is indexed too (prefix closure): removing an entry for good removes its subtree (remove_subtree). */
        BlockHash parent, first_child, next_sibling, prev_sibling;
        int64_t depth = 0;              /* block index in its chain */
        uint64_t gen = 0;               /* which publication of this key; a removed and republished key differs */
        bool dropped = false;           /* in orphans_ */
        uint64_t returned_until = 0;    /* VRAM departures, refreshed only by a return */
        uint64_t host_used_ns = 0;      /* saved key: a restore stamps used_ns before lru_push */
        uint64_t host_left = 0;         /* its key in host_leaves_ or host_inner_; 0: in neither */
        uint64_t clear_epoch = 0;       /* no protected descendants in this reclaim epoch */
        uint64_t prot_epoch = 0;        /* protected during the reclaim of this epoch (descendant_protected's memo) */
        uint64_t lru_seq = 0;           /* when it last went to the LRU's back: larger is later in the list */
        uint64_t early_from = 0;        /* the request that published it early (append_prompt), or 0 */
        uint32_t early_epoch = 0;       /* which of that request's runs (early_live_) */
        /* Published early by a request still running: resident and found by lookup, but on no list, so eviction,
         * demotion and the copy front never reach it while its publisher's sequence holds it. It joins the LRU when
         * that request publishes or is released (early_join). */
        bool unlisted = false;
        std::list<BlockHash>::iterator surplus;
