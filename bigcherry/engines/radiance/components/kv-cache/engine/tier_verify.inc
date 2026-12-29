/* BC_RSC26_TIER_VERIFY_SUM: eight bytes a step (byte-wise FNV runs at about a byte a cycle,
 * too slow for a long conversation on the restore path), the tail byte-wise. */
static uint64_t tier_sum_from(uint64_t h, const char* p, int64_t n) {
    int64_t i = 0;
    for (; i + 8 <= n; i += 8) {
        uint64_t w;
        std::memcpy(&w, p + i, 8);
        h = (h ^ w) * 0x9E3779B97F4A7C15ull;
        h ^= h >> 29;
    }
    return fnv1a64(p + i, (size_t)(n - i), h);
}

/* The part of the slot this rank wrote: the leader's is the replicated window and its own, a
 * follower's its own. */
uint64_t TierExec::entry_sum(const char* slot) const {
    const uint64_t h = leader_ ? tier_sum_from(1469598103934665603ull, slot, rep_bytes_)
                               : 1469598103934665603ull;
    return tier_sum_from(h, slot + slot_off_, own_bytes_);
}

void TierExec::set_verify(int every) {
    verify_every_ = every > 0 ? every : 0;
    verify_ = verify_every_ > 0;
    verify_rep_ = verify_ && !leader_ && rep_bytes_ > 0;
    /* configure() has already allocated the buffers: a follower's scratch for the replicated
     * groups is made here, or those groups are never compared. */
    if (verify_rep_ && stage_ && !vrep_) {
        (void)rad_dev_set(device_);
        vrep_ = (char*)rad_dev_alloc(copy_idx_ * rep_bytes_, RAD_MEM_HOST_PINNED);
        if (!vrep_) {
            RAD_WARN("kv tiers: --kv-tier-verify: no pinned host memory (%s) for this rank's copy of "
                     "the replicated groups, so they are not compared",
                     humanb(copy_idx_ * rep_bytes_).c_str());
            verify_rep_ = false;
        }
    }
    slot_sum_.assign(verify_ && tiers_ ? (size_t)tiers_->arena().capacity() : 0, SlotSum{});
}

bool TierExec::verify_wants(int32_t host_slot) const {
    return verify_ && host_slot >= 0 && (size_t)host_slot < slot_sum_.size() &&
           host_slot % verify_every_ == 0;
}

void TierExec::verify_note(const BlockHash& key, int32_t host_slot) {
    if (!verify_wants(host_slot)) return;
    const char* slot = (const char*)tiers_->arena().at(host_slot);
    SlotSum& s = slot_sum_[(size_t)host_slot];
    s.set = slot != nullptr;
    if (!slot) return;
    s.key = key;
    s.sum = entry_sum(slot);
}

/* False only when the slot holds a sum for this entry and the bytes no longer match it. */
bool TierExec::verify_check(const BlockHash& key, int32_t host_slot) {
    if (!verify_wants(host_slot)) return true;
    const SlotSum& s = slot_sum_[(size_t)host_slot];
    if (!s.set || !(s.key == key)) return true;     /* not copied out through this process */
    const char* slot = (const char*)tiers_->arena().at(host_slot);
    if (!slot) return true;
    ++st_.verify_checked;
    const uint64_t back = entry_sum(slot);
    if (back == s.sum) return true;
    ++st_.verify_failed;
    RAD_ERR("kv tiers: the part of host slot %d (%s) written from device %d changed after its copy "
            "out landed (%016llx, now %016llx). The entry is dropped and the request recomputes it.",
            (int)host_slot, key.str().c_str(), device_, (unsigned long long)s.sum,
            (unsigned long long)back);
    return false;
}

// Keep failed jobs in the reservation order across ranks. Only their results are rejected.
std::vector<char> TierExec::check_restore(const std::vector<TierJob>& jobs, size_t m, bool local) {
    if (!verify_ || !local) return {};
    std::vector<char> bad(m);
    for (size_t i = 0; i < m; ++i) bad[i] = !verify_check(jobs[i].key, jobs[i].host_slot);
    return bad;
}

void TierExec::finish_restore(const std::vector<char>& bad, size_t done, std::vector<char>& ok) {
    for (size_t i = 0; i < done; ++i) ok[i] = bad.empty() || !bad[i];
    if (!bad.empty()) {
        int64_t failed = 0;
        for (char b : bad) failed += b;
        tiers_->note_verify(st_.verify_checked - verify_seen_, failed);
        verify_seen_ = st_.verify_checked;
    }
}
