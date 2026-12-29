/* What the exchange libraries add to the all-reduce rendezvous of kernelcommon/rad_ar_entry.h. Upstream's code stays; the hooks
 * of rad_ar_entry.h.rw call these. Included at file scope; the templates take upstream's own types. */
#pragma once

#include <chrono>
#include <cstdio>
#include <cstring>
#include <mutex>

#include <dlfcn.h>
#include <hip/hip_runtime.h>

#include "core/plugin/bc_shared_slot.h"

/* One rendezvous per tensor-parallel group for the whole process: kernel libraries are dlopened RTLD_LOCAL, and a
 * group's ranks may run different libraries. Null when the host has no shared-slot service (standalone tools),
 * which keeps upstream's per-library rendezvous. A refused slot gives a failed rendezvous, never a private one. */
template <class Rv>
Rv* bc_ar_shared_rv(long long group) {
    using SlotFn = int (*)(const char*, size_t, size_t, void (*)(void*), void**, char*, size_t);
    using OwnerFn = int (*)();
    static const auto slot = reinterpret_cast<SlotFn>(dlsym(RTLD_DEFAULT, "rad_bc_shared_slot"));
    static const auto current_owner = reinterpret_cast<OwnerFn>(dlsym(RTLD_DEFAULT, "rad_bc_rendezvous_owner"));
    if (!slot && !current_owner) return nullptr;
    char why[320] = "the host exports only half of the service";
    if (slot && current_owner) {
        char key[96];
        std::snprintf(key, sizeof key, BC_EXCHANGE_KEY "%lld", group);
        void* storage = nullptr;
        if (slot(key, sizeof(Rv), alignof(Rv), [](void* p) { new (p) Rv(); }, &storage, why, sizeof why) == RAD_OK &&
            storage) {
            Rv& rv = *static_cast<Rv*>(storage);
            const int owner = current_owner();
            std::lock_guard<std::mutex> lk(rv.m);
            if (rv.owner != owner) { /* a group's slot is claimed again by a later engine */
                rv.owner = owner;
                rv.failed = 0;
                rv.arrived_mask = 0;
                rv.epoch = 0;
                rv.failed_epoch = -1;
                std::memset(rv.scratch, 0, sizeof rv.scratch);
                std::memset(rv.flags, 0, sizeof rv.flags);
                std::memset(rv.seq, 0, sizeof rv.seq);
                std::memset(rv.dev, 0, sizeof rv.dev);
            }
            return &rv;
        }
    }
    std::fprintf(stderr, "[r4d] shared all-reduce group %lld: %s\n", group, why);
    static Rv refused;
    refused.failed = 1;
    return &refused;
}

/* The barrier's wait: a failed rank wakes its peers, and in an engine's group a timeout fails the group. */
template <class Rv>
int bc_ar_rv_wait(Rv& rv, std::unique_lock<std::mutex>& lk, int epoch, int world, uint32_t bit) {
    const bool ok = rv.cv.wait_for(lk, std::chrono::seconds(60), [&] { return rv.epoch != epoch || rv.failed; });
    /* failed_epoch: the last rank arrived with a failure and released this epoch (upstream clears `failed` then). */
    if (rv.failed || rv.failed_epoch == epoch) return RAD_E_STATE;
    if (ok) return RAD_OK;
    rv.arrived_mask &= ~bit;
    if (rv.owner != 0) {
        std::fprintf(stderr, "[r4d] all-reduce group timed out at %d of %d ranks\n", __builtin_popcount(rv.arrived_mask) + 1, world);
        rv.failed = 1;
        rv.cv.notify_all();
    }
    return RAD_E_STATE;
}

/* A rank that has published its buffers may have them mapped by peers. In an engine's group their cleanup is handed
 * to the engine before they are published, and taken back once the build succeeds. */
template <class Inst>
struct BcArPending {
    void* rv;
    Inst* in;
    int   dev;
    void (*free)(Inst*);
};

template <class Inst>
BcArPending<Inst>*& bc_ar_pending() {
    static thread_local BcArPending<Inst>* p = nullptr;
    return p;
}

template <class Inst>
void bc_ar_free_pending(void* p) {
    auto* pending = static_cast<BcArPending<Inst>*>(p);
    int previous = 0;
    const bool restore = hipGetDevice(&previous) == hipSuccess && previous != pending->dev;
    if (hipSetDevice(pending->dev) != hipSuccess)
        std::fprintf(stderr, "[r4d] could not bind device %d for failed all-reduce cleanup\n", pending->dev);
    pending->free(pending->in);
    delete pending->in;
    delete pending;
    if (restore && hipSetDevice(previous) != hipSuccess)
        std::fprintf(stderr, "[r4d] could not restore device %d after all-reduce cleanup\n", previous);
}

/* Called with rv.m held. */
template <class Rv, class Inst>
int bc_ar_before_publish(Rv& rv, Inst* in, int dev, void (*free_fn)(Inst*)) {
    if (rv.failed) return RAD_E_STATE;
    if (rv.owner == 0) return RAD_OK;
    using DeferFn = int (*)(void*, void*, void (*)(void*));
    static const auto defer = reinterpret_cast<DeferFn>(dlsym(RTLD_DEFAULT, "rad_bc_defer_rank_cleanup"));
    static const auto forget = dlsym(RTLD_DEFAULT, "rad_bc_forget_rank_cleanup");
    auto* pending = new (std::nothrow) BcArPending<Inst>{&rv, in, dev, free_fn};
    int rc = !pending ? RAD_E_NOMEM : defer && forget ? defer(&rv, pending, bc_ar_free_pending<Inst>) : RAD_E_STATE;
    if (rc != RAD_OK) {
        delete pending;
        rv.failed = 1;
        rv.cv.notify_all();
        return rc;
    }
    bc_ar_pending<Inst>() = pending;
    return RAD_OK;
}

/* The end of a rank's build: a failure wakes the peers, and buffers handed to the engine stay with it. */
template <class Rv, class Inst>
int bc_ar_build_failed(Rv& rv, Inst* in, int rc, void (*free_fn)(Inst*)) {
    {
        std::lock_guard<std::mutex> lk(rv.m);
        rv.failed = 1;
        rv.cv.notify_all();
    }
    if (!bc_ar_pending<Inst>()) {
        free_fn(in);
        delete in;
    }
    bc_ar_pending<Inst>() = nullptr;
    return rc;
}

template <class Inst>
void bc_ar_build_done() {
    BcArPending<Inst>*& pending = bc_ar_pending<Inst>();
    if (!pending) return;
    using ForgetFn = void (*)(void*, void*);
    static const auto forget = reinterpret_cast<ForgetFn>(dlsym(RTLD_DEFAULT, "rad_bc_forget_rank_cleanup"));
    forget(pending->rv, pending);
    delete pending;
    pending = nullptr;
}
