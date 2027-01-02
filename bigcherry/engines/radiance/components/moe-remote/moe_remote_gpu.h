#pragma once
#include "helper_plugin_set.h"

#include "moe_lane_common.h"
#include "moe_lane_front.h"
#include "moe_lane_reduce.h"
#include "moe_lane_host.h"
#include "weight_footprint.h"
#include "worker_replay_memory.h"
#include "worker_footprint.h"
#include "worker_slot_pool.h"
#include "worker_move_slots.h"
#include "worker_generation_tables.h"
#include "worker_bootstrap_timing.h"
#include "expert_reader.h"
#include <chrono>
#include <memory>
#include <mutex>
#include <deque>
#include "rad_abi_layout.h"
#include "native_helper_executor.h"
#include "native_prequeue_contract.h"
#include "lane_reload.h"
#include <algorithm>
#include <atomic>
#include <map>
#include <string>

/* rad0138 (serving-core); absent in a build without it, hence weak. */
extern "C" int rad_stream_reload(hipStream_t st) __attribute__((weak));
extern "C" int rad_stream_reload_stalled(hipStream_t st, uint64_t sampled) __attribute__((weak));
extern "C" int rad_stream_progress(hipStream_t st, uint64_t* written, uint64_t* read) __attribute__((weak));

namespace r3_moe_gpu {

/* R3_MOE_WORKER_TRACE: host time one native request spent in each part of its submission, in microseconds. prep:
 * checks and the route tables; rebind: the lane's weight tables; stage: the activation staging launch; copy: the id and
 * weight uploads; step: the expert program's encode and launch; tail: the result copy, counts copy and publish launch;
 * drain: submission done until the lane's stream was synchronised (device work still running, and the CPU combine). */
struct HostStages {
    uint32_t sequence = 0;
    double prep_us = 0, rebind_us = 0, stage_us = 0, copy_us = 0, step_us = 0, tail_us = 0, drain_us = 0;
};

class Runner : public r3::worker_moves::Operations {
public:
    explicit Runner(const Container& model) : model_(model) {}
    bool native_prequeue(uint32_t lane) const {
#if R3MOE_NATIVE_PREQUEUE
        return lane < native_lanes_.size() && bool(native_lanes_[lane].prequeue);
#else
        (void)lane;
        return false;
#endif
    }
#if R3MOE_NATIVE_PREQUEUE
    /* How many lanes prepare_prequeue will be asked for, so the room report and the start check count their tables. */
    void expect_prequeue(uint32_t lanes) {
        prequeue_table_bytes_ = lanes * r3::worker_footprint::prequeue_table_bytes(footprint_shape());
    }
    r3::native_prequeue::Prepared prepare_prequeue(void *map, const std::vector<bool> &served, uint32_t &lanes_on, uint32_t &wanted) {
        using r3::native_prequeue::Prepared;
        using namespace r3::moe_shm;
        const auto say = [](const char *step) { std::fprintf(stderr, "r3_moe_worker: native prequeue: %s\n", step); };
        for (uint32_t lane = 0; lane < lane_.size(); ++lane)
            if (served[lane] && lane_is_small(lane, lane_shape_.slots)) ++wanted;
        /* Before the first claim: nothing is owned, every lane stays on the stock path. */
        const auto none = [&](const char *step) { say(step); return Prepared::NotUsed; };
        PlacementControl c{};
        if (!placement_snapshot(map, &c) || !r3::worker_tables::valid_generation(c.active_slot) ||
            !c.active_epoch || c.fault_code)
            return none("placement state");
        const Expert *inert = prequeue_inert(c.active_slot);
        if (!inert)
            return none("no live expert");
        size_t bytes = 0;

        for (uint32_t lane = 0; lane < lane_.size(); ++lane) {
            if (!served[lane] || !lane_is_small(lane, lane_shape_.slots))
                continue;
            auto &n = native_lanes_[lane];
            const auto refused = [&](const char *step) {
                std::fprintf(stderr, "r3_moe_worker: native prequeue not used on lane %u: %s; it takes the stock path\n", lane, step);
            };
            const auto failed = [&](const char *step) { say(step); return r3::native_prequeue::prepared(true, lanes_on); };
            auto &w = lane_[lane];
            if (!n.executor || !w.cap_rows) {
                refused("lane without an executor");
                continue;
            }
            const auto in = n.executor->pair_inputs();
            if (!in.ids || !in.weights || !in.codes || !in.scales) {
                refused("no pair inputs");
                continue;
            }
            if (n.executor->rebind([&](const rad::WeightInfo &, int, bool down, bool scale) -> void * {
                    const auto &v = down ? inert->dn : inert->gu;
                    return scale ? v.scale : v.code;
                }) != RAD_OK) {
                refused("binding the inert weights");
                continue;
            }
            const uint32_t rows = w.cap_rows;
            if (!hip_ok(hipMemsetAsync(in.ids, 0xff, rows * shape_.top_k * sizeof(int32_t), w.stream),
                        "warm ids") ||
                !hip_ok(hipMemsetAsync(in.weights, 0, rows * shape_.top_k * sizeof(float), w.stream),
                        "warm weights") ||
                !hip_ok(hipMemsetAsync(in.codes, 0, rows * shape_.hidden, w.stream), "warm codes") ||
                !hip_ok(hipMemsetAsync(in.scales, 0, rows * (shape_.hidden / shape_.act_group) * sizeof(float),
                                       w.stream),
                        "warm scales") ||
                !launch_sort(n, w, in.ids, rows * shape_.top_k) ||
                n.executor->issue_prepared(rows, 1) != RAD_OK || !sync_lane(lane)) {
                refused("warm step");
                continue;
            }
            std::vector<rad::Ctx::DeviceWeightTable> tables;
            if (const int claimed = n.executor->claim_device_weight_tables(tables); claimed != RAD_OK) {
                std::fprintf(stderr, "r3_moe_worker: claiming the weight tables returned %d\n", claimed);
                refused("weight table claim");
                continue;
            }
            auto q = std::make_unique<Prequeue>();
            q->bank = c.active_slot;
            q->epoch = c.active_epoch;
            if (!q->claim.arm(q->bank, q->epoch, true, r3::worker_tables::valid_generation(q->bank)))
                return failed("claim arm");
            std::vector<void **> dst;
            std::vector<std::pair<uint32_t, uint32_t>> indices;
            for (const auto &tab : tables)
                for (int64_t i = 0; i < tab.n; ++i) {
                    uint32_t e = 0, p = 0;
                    if (!n.executor->expert_plane(tab.first + i, e, p))
                        return failed("a table entry that is no expert plane");
                    dst.push_back(tab.dst + i);
                    indices.emplace_back(e, p);
                }
            std::vector<void *> values;
            std::vector<uint8_t> live;
            if (!prequeue_values(q->bank, inert, indices, values, live))
                return failed("source pointers");
            q->indices = indices;
            const auto upload = [](Buffer &b, const auto &v) { return upload_prequeue_buffer(b, v); };
            if (!upload(q->dst, dst) || !upload(q->src, values) || !upload(q->live, live) ||
                !q->state.ensure(sizeof(uint32_t)))
                return failed("table upload");
            q->entries = static_cast<uint32_t>(dst.size());
            // Mapped cancellation word avoids a synchronous device copy while waits are armed.
            if (!hip_ok(hipHostMalloc(reinterpret_cast<void **>(&q->limit), sizeof(uint32_t), hipHostMallocMapped),
                        "native cancel word"))
                return failed("cancel word");
            *q->limit = UINT32_MAX;
            if (!hip_ok(hipHostGetDevicePointer(reinterpret_cast<void **>(&q->dev_limit), q->limit, 0),
                        "map native cancel word"))
                return failed("cancel word mapping");
            if (!hip_ok(hipHostMalloc(reinterpret_cast<void **>(&q->started), 2 * sizeof(uint64_t), hipHostMallocMapped),
                        "front start words") ||
                !hip_ok(hipHostGetDevicePointer(reinterpret_cast<void **>(&q->dev_started), q->started, 0), "map front start words"))
                return failed("front start words");
            q->started[0] = q->started[1] = 0;
            const size_t tables_bytes = q->dst.bytes + q->src.bytes + q->live.bytes + q->state.bytes;
            if (tables_bytes > r3::worker_footprint::prequeue_table_bytes(footprint_shape()))
                std::fprintf(stderr, "r3_moe_worker: lane %u pre-queue tables take %zu bytes, more than worker_footprint.h counts\n",
                             lane, tables_bytes);
            bytes += tables_bytes;
            n.prequeue = std::move(q);
            ++lanes_on;
            std::fprintf(stderr, "r3_moe_worker: native prequeue lane %u rows %u entries %u epoch %llu\n", lane,
                         rows, n.prequeue->entries, (unsigned long long)c.active_epoch);
        }
        std::fprintf(stderr, "r3_moe_worker: native prequeue static tables %zu device bytes (experimental)\n",
                     bytes);
        return r3::native_prequeue::prepared(false, lanes_on);
    }
    /* A live view of the generation, whose weights stand in for every unrouted expert (an inert pointer is never read). */
    const Expert *prequeue_inert(uint32_t bank) const {
        for (uint32_t l = 0; l < model_.layers; ++l)
            for (const auto &v : native_views_[r3::worker_tables::table_index(bank, l, model_.layers)])
                if (v.live)
                    return &v;
        return nullptr;
    }
    /* The claimed tables' source pointers and live flags for one resident generation, in the order of `indices`. */
    bool prequeue_values(uint32_t bank, const Expert *inert, const std::vector<std::pair<uint32_t, uint32_t>> &indices,
                         std::vector<void *> &values, std::vector<uint8_t> &live) const {
        values.clear();
        live.clear();
        for (uint32_t l = 0; l < model_.layers; ++l) {
            const auto &views = native_views_[r3::worker_tables::table_index(bank, l, model_.layers)];
            /* A layer the engine never declared (a draft layer with speculation off) has no views and gets no request:
             * nothing of it is live, and its entries borrow the inert expert like any unrouted one. */
            const bool undeclared = views.empty() && !layer_loaded_[l];
            if (!undeclared && views.size() != experts())
                return false;
            for (uint32_t e = 0; e < experts(); ++e)
                live.push_back(!undeclared && views[e].live);
            for (auto [e, p] : indices) {
                const auto &v = !undeclared && views[e].live ? views[e] : *inert;
                void *data = p == 0 ? v.gu.code : p == 1 ? v.gu.scale : p == 2 ? v.dn.code : v.dn.scale;
                if (!data)
                    return false;
                values.push_back(data);
            }
        }
        return true;
    }
    template <class V> static bool upload_prequeue_buffer(Buffer &b, const V &v) {
        const size_t bytes = v.size() * sizeof(v[0]);
        return b.ensure(bytes) && hip_ok(hipMemcpy(b.p, v.data(), bytes, hipMemcpyHostToDevice),
                                         "native prequeue table upload");
    }
    /* RHP11: a committed move. Every prequeue lane is parked and drained (the helper acknowledged the drain before the
     * commit), so each claim is idle; rebuild its source tables for the new resident generation and move the claim to
     * it. A claim that refuses (a wait still queued, a stale epoch, an incomplete generation) fails the commit: the
     * helper must not acknowledge COMMITTED with tables that name the previous generation. */
    bool retarget_prequeue(uint32_t bank, uint64_t epoch) {
        const Expert *inert = prequeue_inert(bank);
        for (uint32_t lane = 0; lane < native_lanes_.size(); ++lane) {
            if (!native_prequeue(lane))
                continue;
            auto &q = *native_lanes_[lane].prequeue;
            if (!inert || !sync_lane(lane))
                return false;
            std::vector<void *> values;
            std::vector<uint8_t> live;
            if (!prequeue_values(bank, inert, q.indices, values, live) ||
                !upload_prequeue_buffer(q.src, values) || !upload_prequeue_buffer(q.live, live) ||
                !q.claim.retarget(bank, epoch, true, r3::worker_tables::valid_generation(bank)))
                return false;
            q.bank = bank;
            q.epoch = epoch;
        }
        return true;
    }
    int enqueue_prequeue(void *host_map, void *device_map, uint32_t lane, uint32_t seq, uint32_t rows) {
        using namespace r3::moe_shm;
        auto *h = static_cast<Header *>(host_map);
        const uint32_t slot = lane % lane_shape_.slots;
        auto &w = lane_[lane];
        auto &n = native_lanes_[lane];
        auto &q = *n.prequeue;
        if (!q.claim.enqueue(seq))
            return -EINVAL;
        const auto in = n.executor->pair_inputs();
        if (!in.ids || !in.weights || !in.codes || !in.scales)
            return -EINVAL;
        const auto sort = n.executor->sort_outputs();   /* experts 0: the block sorts the routes itself */
        auto dev_at = [&](const void *p) {
            return static_cast<uint8_t *>(device_map) +
                   (static_cast<const uint8_t *>(p) - static_cast<const uint8_t *>(host_map));
        };
        auto *dq = reinterpret_cast<Request *>(dev_at(lane_request(host_map, lane, seq)));
        auto *out =
            ptr<uint16_t>(host_map, h->result_offset[result_index(slot, slot_consumer(slot, h->rank_count))]);
        hipLaunchKernelGGL(
            native_dynamic_front, dim3(1), dim3(256), 0, w.stream, dq,
            reinterpret_cast<const uint32_t *>(dev_at(&h->lane[lane].request_sequence)),
            reinterpret_cast<const Route *>(dev_at(ptr<Route>(host_map, h->route_offset[slot]))),
            reinterpret_cast<const uint4 *>(
                dev_at(ptr<uint8_t>(host_map, h->activation_offset[slot] + seg_activation_q_off(h)))),
            reinterpret_cast<const uint4 *>(
                dev_at(ptr<float>(host_map, h->activation_offset[slot] + seg_activation_scale_off(h)))),
            static_cast<uint4 *>(in.codes), reinterpret_cast<uint4 *>(in.scales), in.ids, in.weights,
            static_cast<void ***>(q.dst.p), static_cast<void **>(q.src.p), static_cast<const uint8_t *>(q.live.p),
            q.entries, model_.layers, slot, lane, seq, rows, q.bank, q.epoch, h->route_offset[slot],
            h->activation_offset[slot], lane_shape_, static_cast<uint32_t *>(q.state.p), q.dev_limit,
            reinterpret_cast<const uint32_t *>(dev_at(&h->burst)),
            reinterpret_cast<uint32_t *>(dev_at(&h->helper_fault)), static_cast<uint64_t *>(w.d_stats.p),
            sort.sorted, sort.offsets, sort.counts, sort.experts, q.generation, q.dev_started);
        if (!hip_ok(hipGetLastError(), "native prequeue front"))
            return -EIO;
        if (n.executor->issue_prepared(rows, seq) != RAD_OK)
            return -EIO;
        hipLaunchKernelGGL(native_dynamic_finish, dim3(1), dim3(256), 0, w.stream, dq,
                           reinterpret_cast<uint32_t *>(dev_at(&h->lane[lane].done_sequence)),
                           static_cast<const uint32_t *>(q.state.p), reinterpret_cast<const uint4*>(n.executor->result_rows()),
                           reinterpret_cast<uint4 *>(dev_at(out)), seq, shape_.hidden);
        return hip_ok(hipGetLastError(), "native prequeue done") ? 0 : -EIO;
    }

#endif

    /* Routed experts per layer, from the container; and the thread count of the one-block routing kernels: a power of two, at least
     * kFuseMaxRoutes and the expert count (0 when the count is beyond what one block can scan). */
    uint32_t experts() const { return model_.experts; }
    uint32_t layers() const { return model_.layers; }
    uint32_t weight_format() const { return weight_format_; }
    /* The shape the kernels run with: hidden width, routes a token, activation group (RCS09-06). Checked against the capacities the
     * kernels are built for (per-token scratch, whole 16-byte activation pieces) and copied to the device. */
    r3::moe_shm::LayoutShape shape_{};
    LaneShape lane_shape_{};              /* what the lane kernels are launched with (RCS05: an argument, not a device global) */
    /* The expert weight format the worker serves (the backend contract's MOE_FMT_*). W4NL64 is what open() prepared. */
    /* The formats whose engine publishes its int8 activation pair (codes and group scales) rather than BF16 rows. */
    bool int8_pair() const { return weight_format_ == MOE_FMT_IQ8R || weight_format_ == MOE_FMT_IQR; }
    bool set_weight_format(uint32_t fmt) {
        /* The row parameters depend on the format (int8_pair() adds `a_group`), so it is in force while its rows are
         * selected; a refused format leaves the previous one. */
        const uint32_t previous = weight_format_;
        weight_format_ = fmt;
        if (select_weight_format(fmt)) return true;
        weight_format_ = previous;
        return false;
    }
    bool select_weight_format(uint32_t fmt) {
        if (fmt == MOE_FMT_MXFP4_UP) {
#ifndef BC_NCK_MX
            std::fprintf(stderr, "r3_moe_worker: MXFP4 up requires the Nano latent publication experiment\n");
            return false;
#else
            // The native lane checks all required device bands in declare().
            dtype_ = "mxfp4a8";
            return true;
#endif
        }
        if (fmt == MOE_FMT_IQ2_XXS) {
            if (!moe_ggml_) {
                std::fprintf(stderr, "r3_moe_worker: no IQ2 layout provider: %s\n", moe_ggml_why_.c_str());
                return false;
            }
            return true;
        }
        if (fmt == MOE_FMT_W4NL64) {
            if (!select_w4_rows()) return false;
            return true;
        }
        if (fmt == MOE_FMT_IQ8R) return select_int8_pair_rows("IQ8R");
        if (fmt == MOE_FMT_IQR) return select_int8_pair_rows("IQR");
        std::fprintf(stderr, "r3_moe_worker: no kernels for weight format %u\n", fmt);
        return false;
    }
    /* IQ8R and IQR read the same activation pair (dtype i8a8h, group 128), and libraries list their rows in different orders
     * (libr4d the IQ8R row first, libr3d-bc the IQR row first), so the registry's order alone is not enough: a row is taken only
     * if the weight planner accepts the container's own experts with its layout hook, for the gate/up and the down shapes,
     * which must resolve to one launchable row. */
    bool select_int8_pair_rows(const char* form) {
        const RadFileEntry* gu_entry = nullptr; const RadFileEntry* dn_entry = nullptr;
        for (uint32_t l = 0; l < model_.layers && !gu_entry; ++l)
            for (uint32_t e = 0; e < experts(); ++e) {
                gu_entry = model_.weight(l, e, 0); dn_entry = model_.weight(l, e, 1);
                if (gu_entry && dn_entry) break;
                gu_entry = dn_entry = nullptr;
            }
        if (!gu_entry || !dn_entry) {
            std::fprintf(stderr, "r3_moe_worker: the %s container has no expert to select kernels for\n", form);
            return false;
        }
        dtype_ = "i8a8h";
        const uint32_t rows = r3::moe_shm::kMaxRows;
        auto accept_for = [&](const RadFileEntry* entry, bool gate_up) {
            return rad::Registry::RowFilter([this, entry, gate_up](const rad::KernelRow& row, const rad::Geometry&) -> std::string {
                const RadKernelInfo* const selected = moe_;
                moe_ = row.info;
                WeightPlan probe;
                const bool ok = row.info->layout && plan_weight(entry, gate_up, &probe);
                moe_ = selected;
                return ok ? std::string() : "its layout hook does not take the expert's planes";
            });
        };
        const auto gu_accept = accept_for(gu_entry, true), dn_accept = accept_for(dn_entry, false);
        const RadKernelInfo* gu = select_row("moe_gemm_q", gemm_params(rows, 2 * mid_w(), shape_.hidden, 2, "token"), &gu_accept);
        const RadKernelInfo* dn = select_row("moe_gemm_q", gemm_params(rows, shape_.hidden, mid_w(), 1, "sorted"), &dn_accept);
        if (!gu || gu != dn || !gu->launch) {
            std::fprintf(stderr, "r3_moe_worker: the %s gate/up and down shapes do not resolve to one launchable row\n", form);
            return false;
        }
        moe_ = gu;
        return true;
    }
    /* IQR-V4's operand planes: codes, trellis table and its mad plane (the weight operand), row scale and column scale (the scale). */
    bool iqr_planes(const RadFileEntry* e, WeightPlan* out) const {
        if (!e || e->enc >= model_.h->enc_count) return false;
        const RadEncoding* enc = model_.encoding(e);
        if (!enc || !rad_enc_valid(enc) || enc->n_planes != 5) return false;
        static const char* const kCode[3] = {"codes", "trellis", "trellis.mad"};
        static const char* const kScale[2] = {"scale", "scale.col"};
        int64_t rows = 1, cols = 1;
        rad_enc_view(e->rank, e->shape, &rows, &cols);
        out->native_sel.clear(); out->native_planes.clear(); out->native_scale_sel.clear(); out->native_scale_planes.clear();
        auto take = [&](const char* role, std::vector<int>* sel, std::vector<RadTensor>* planes) {
            const int ix = rad_enc_find(enc, role);
            if (ix < 0) return false;
            int64_t pr = 0, pc = 0;
            rad_enc_plane_dims(&enc->plane[ix], rows, cols, &pr, &pc);
            sel->push_back(ix);
            planes->push_back(tensor(nullptr, enc->plane[ix].dtype, {pr, pc}));
            return true;
        };
        for (const char* role : kCode) if (!take(role, &out->native_sel, &out->native_planes)) return false;
        for (const char* role : kScale) if (!take(role, &out->native_scale_sel, &out->native_scale_planes)) return false;
        return true;
    }
    /* The engine width of the segment this runner serves (Header::rank_count), checked on every request at the lane boundary. */
    bool set_engine_world(uint32_t world, uint32_t helpers) {
        r3::moe_shm::v26::Counts counts{};
        if (r3::moe_shm::v26::counts_for({helpers, world}, &counts) != r3::moe_shm::Refusal::None) return false;
        lane_shape_.world = world;
        lane_shape_.slots = counts.slots;
        lane_.resize(counts.lanes);
        native_lanes_.resize(counts.lanes);
        return true;
    }
    bool set_shape(const r3::moe_shm::LayoutShape& s) {
        if (!s.hidden || !s.intermediate || !s.top_k ||
            s.top_k > r3::moe_shm::kMaxTopK ||
            s.act_group != kGroup ||
            s.hidden % 16u || s.intermediate % 16u ||
            s.hidden % s.act_group || s.intermediate % s.act_group) {
            std::fprintf(stderr, "r3_moe_worker: invalid stage widths gate/up K=%u down K=%u group=%u\n",
                         s.hidden, s.intermediate, s.act_group);
            return false;
        }
        shape_ = s;
        lane_shape_ = LaneShape{s.hidden, s.top_k, s.act_group, s.experts, lane_shape_.world, lane_shape_.slots};
        return true;
    }
    uint32_t route_block() const {
        uint32_t n = kFuseMaxRoutes;
        while (n < model_.experts) n <<= 1;
        return n <= 1024 ? n : 0u;
    }
    ~Runner() {
        for (auto& n : native_lanes_) if (n.executor) {
            const int rc = rad_stream_sync(n.executor->stream());
#if R3MOE_NATIVE_PREQUEUE
            if (n.prequeue && rc == RAD_OK) {
                n.prequeue->claim.stream_drained();
                (void)n.prequeue->claim.release();
            }
#else
            (void)rc;
#endif
        }
        native_lanes_.clear();   /* the native programs borrow the lane streams destroyed below */
        if (copy_event_) (void)hipEventDestroy(copy_event_);
        if (copy_stream_) {
            // Pinned H2D source and resident arena must outlive any queued
            // private-stream read, even if shutdown interrupted a proposal.
            (void)hipStreamSynchronize(copy_stream_);
            (void)hipStreamDestroy(copy_stream_);
        }
        if (move_host_) (void)hipHostFree(move_host_);
        for (auto& l : lane_) {
            for (auto e : {l.sample_start, l.sample_stop, l.done_event})
                if (e) rad_event_destroy(reinterpret_cast<RadEvent>(e));
            if (l.stream) rad_stream_destroy(reinterpret_cast<RadStream>(l.stream));
        }
        for (void* p : persistent_) if (p) (void)hipFree(p);
    }

    /* HIP keeps the current card per thread: each thread that uses this runner's card selects it first. */
    bool use_device() const { return hip_ok(hipSetDevice(device_), "hipSetDevice"); }

    bool open() {
        MoeShape cs{};
        if (!bc::experts::container_shape(model_, &cs)) return false;
        const auto& conf = r3_serving::settings();
        // Former R3_MOE_WORKER_POISON: only experiment.helper.poison in the manifest.
        poison_ = conf.poison == "zero" ? 2u : conf.poison == "0" ? 0u : 1u;
        if (!use_device()) return false;
        hipDeviceProp_t prop{};
        if (!hip_ok(hipGetDeviceProperties(&prop, device_), "hipGetDeviceProperties")) return false;
        arch_ = prop.gcnArchName;
        const size_t colon = arch_.find(':');
        if (colon != std::string::npos) arch_.resize(colon);
        if (!load_plugin()) return false;
        experts_.resize((size_t)model_.layers * experts());
        tables_.resize(size_t(r3::worker_tables::kGenerations) * model_.layers);
        native_views_.resize(tables_.size());
        initial_locals_.assign(size_t(model_.layers)*experts(),-1);
        fixed_locals_.assign(size_t(model_.layers)*experts(),-1);
        /* hidden width and expert count are the container's; row capacity and group are the protocol's until negotiated */
        return set_shape(r3::moe_shm::LayoutShape{model_.hidden, cs.top_k, model_.experts, r3::moe_shm::kMaxRows,
                                                  r3::moe_shm::kActGroup, model_.intermediate});
    }

    const std::string& arch() const { return arch_; }

    int64_t expert_bytes(uint32_t layer, uint32_t expert) {
        const RadFileEntry* gu = model_.weight(layer, expert, 0);
        const RadFileEntry* dn = model_.weight(layer, expert, 1);
        if (!gu || !dn) return -1;
        WeightPlan pg, pd;
        if (!plan_weight(gu, true, &pg) || !plan_weight(dn, false, &pd)) return -1;
        return pg.code.bytes + pg.scale.bytes + pd.code.bytes + pd.scale.bytes;
    }

    struct SlotPlan {
        uint64_t stride = 0, lanes = 0, tables = 0, slot_map = 0;
        uint32_t expert_capacity = 0;
    };
    // The configured budget is for expert weights ONLY. Prepared lane
    // allocations, the two pointer banks, frozen map and one incoming slot
    // are card-memory requirements and never reduce ownership selection.
    bool slot_plan(uint64_t budget, SlotPlan* out) const {
        if (!out) return false;
        uint64_t largest = 0;
        for (uint32_t l = 0; l < model_.layers; ++l)
            for (uint32_t e = 0; e < experts(); ++e)
                if (model_.weight(l, e, 0) && model_.weight(l, e, 1)) {
                    const uint64_t n = slot_cost(l, e);
                    if (!n) return false;
                    largest = std::max(largest, n);
                }
        const uint64_t n = uint64_t(model_.layers) * experts();
        static_assert(sizeof(DeviceLayerTables) == r3::worker_footprint::kDeviceLayerTablesBytes,
                      "worker_footprint.h counts the pointer banks with this table size");
        const uint64_t tables = r3::worker_footprint::pointer_bank_bytes(footprint_shape());
        uint64_t lanes = 0;
        for (const LaneWork& w : lane_) lanes += lane_bytes(w);
        lanes = std::max(lanes, prepared_lane_bytes_);
        const auto plan = r3::worker_slots::budget_plan(budget, largest, n);
        *out = {largest, lanes, tables, r3::worker_footprint::slot_map_bytes(footprint_shape()), plan.expert_slots};
        return largest && plan.expert_slots > 0;
    }

    bool allocate(const std::vector<std::pair<uint32_t, uint32_t>>& owned, uint64_t budget,
                  bool replay = false) {
        constexpr size_t kLoadBounceBytes = 64ull * 1024ull * 1024ull;
        if (!load_bounce_.ensure(kLoadBounceBytes) || !budget) return false;
        SlotPlan plan{};
        if (!slot_plan(budget, &plan) || owned.size() > plan.expert_capacity ||
            owned.size() > UINT32_MAX || uint64_t(owned.size()) > UINT64_MAX / plan.stride) {
            std::fprintf(stderr, "r3_moe_worker: selected expert weights exceed expert budget\n");
            return false;
        }
        if (replay) {
            // The manifest budget is an upper bound, not a reason to reserve
            // thousands of empty expert slots during a captured replay.
            uint64_t actual_budget = 0;
            if (!r3::replay::expert_budget(plan.stride, owned.size(), budget, &actual_budget))
                return false;
            budget = actual_budget;
            plan.expert_capacity = uint32_t(owned.size());
        }
        const r3::worker_slots::DeviceMemory memory{
            plan.lanes, plan.tables, plan.slot_map, plan.stride,
            uint64_t(plan.expert_capacity) * plan.stride,
            prequeue_table_bytes_
        };
        size_t free_now = 0, total_now = 0;
        if (!lane_free_sampled_ ||
            !hip_ok(hipMemGetInfo(&free_now, &total_now), "hipMemGetInfo before expert arena"))
            return false;
        if (!replay)
            std::fprintf(stderr, "r3_moe_worker: card memory: helper %u has %llu bytes free for the expert arena\n",
                         r3_serving::settings().helper.index,
                         (unsigned long long)r3::worker_slots::arena_room(memory, free_before_lanes_, free_now));
        const auto fit = r3::worker_slots::check_device_memory(memory, free_before_lanes_, free_now);
        if (!fit.fits) {
            std::fprintf(stderr, "r3_moe_worker: insufficient free VRAM for unchanged expert selection: "
                         "shortfall %llu bytes, required %llu (arena %llu + lanes %llu + "
                         "pointer banks %llu + slot map %llu + incoming %llu), "
                         "free before lanes %llu, free now %zu, future need %llu\n",
                         (unsigned long long)fit.shortfall, (unsigned long long)fit.total,
                         (unsigned long long)memory.arena, (unsigned long long)memory.lanes,
                         (unsigned long long)memory.tables, (unsigned long long)memory.slot_map,
                         (unsigned long long)memory.staging, (unsigned long long)free_before_lanes_,
                         free_now, (unsigned long long)fit.future);
            return false;
        }
        slots_ = std::make_unique<r3::worker_slots::Pool<HipSlotAllocator>>(
            budget, plan.stride, plan.expert_capacity, slot_allocator_);
        if (!slots_->prepare()) return false;
        const size_t slot_map_bytes = size_t(plan.slot_map);
        const size_t table_bytes = size_t(model_.layers) * sizeof(DeviceLayerTables);
        layer_loaded_.assign(model_.layers, 0);
        return d_expert_slot_.ensure(slot_map_bytes) &&
               d_layer_tables_.ensure(r3::worker_tables::kGenerations * table_bytes) &&
               hip_ok(hipMemset(d_expert_slot_.p, 0xff, slot_map_bytes), "initialize expert slot map") &&
               hip_ok(hipMemset(d_layer_tables_.p, 0,
                                r3::worker_tables::kGenerations * table_bytes),
                      "initialize generation layer tables");
    }

    /* Startup-only stage timing (worker_bootstrap_timing.h): set by the helper for the duration of its bootstrap and
     * cleared after; null, so untimed, for live moves. The timer outlives every call made while it is set. */
    void set_bootstrap_timer(r3::bootstrap_timing::Timer* t) { boot_timer_ = t; }

    /* RSC63: start reading the planes of this helper's experts of `layer` into the buffer the last started layer does
     * not use, unless one already holds it. end_read_ahead() frees both after the bootstrap. */
    void read_ahead(uint32_t layer, const std::vector<std::pair<uint32_t, uint32_t>>& owned) {
        for (const auto& b : ahead_) if (b && b->holds(layer)) return;
        std::vector<r3::expert_reader::Range> planes;
        for (auto [l, e] : owned) {
            if (l != layer) continue;
            for (int side = 0; side < 2; ++side) {
                const RadFileEntry* w = model_.weight(l, e, side);
                WeightPlan p;
                if (!w || !plan_weight(w, side == 0, &p)) continue;   /* upload_weight says why */
                auto take = [&](int sel) {
                    if (sel < 0 || uint32_t(sel) >= w->n_planes) return;
                    const RadFilePlane* fp = model_.plane(w, sel);
                    planes.push_back({fp->offset, fp->bytes});
                };
                if (weight_format_ == MOE_FMT_IQ2_XXS) {
                    for (size_t i = 0; i < p.native_planes.size(); ++i) take(int(i));
                } else if (weight_format_ == MOE_FMT_IQR) {
                    for (int sel : p.native_sel) take(sel);
                    for (int sel : p.native_scale_sel) take(sel);
                } else {
                    const int n = weight_format_ == MOE_FMT_IQ8R || weight_format_ == MOE_FMT_MXFP4_UP ? 1 : 2;
                    for (int i = 0; i < n; ++i) { take(p.code_sel[i]); take(p.scale_sel[i]); }
                }
            }
        }
        last_ahead_ ^= 1;
        auto& b = ahead_[last_ahead_];
        if (!b) b = std::make_unique<r3::expert_reader::LayerBuffer>();
        b->start(model_.fd, layer, std::move(planes));
    }
    void end_read_ahead() { for (auto& b : ahead_) b.reset(); }

    bool load_layer(uint32_t layer,
                    const std::vector<std::pair<uint32_t, uint32_t>>& owned,
                    const int32_t* slot_of_expert) {
        using namespace r3::moe_shm;
        if (layer >= model_.layers || !slot_of_expert || layer_loaded_.empty()) return false;
        if (layer_loaded_[layer]) return true;
        if (boot_timer_) boot_timer_->set_layer(layer);
        r3::bootstrap_timing::Scope layer_span(boot_timer_, r3::bootstrap_timing::Stage::LayerLoad);
        for (auto& b : ahead_)
            if (b && b->holds(layer)) {
                r3::bootstrap_timing::Scope wait_span(boot_timer_, r3::bootstrap_timing::Stage::Read, 0);
                b->wait();
            }

        std::vector<uint8_t> seen(experts(), 0);
        uint32_t nreg = 0;
        for (uint32_t e = 0; e < experts(); ++e) {
            const int32_t es = slot_of_expert[e];
            if (es < 0) continue;
            if (es >= (int32_t)experts() || seen[(uint32_t)es]) return false;
            seen[(uint32_t)es] = 1;
            nreg = std::max(nreg, (uint32_t)es + 1u);
        }
        for (uint32_t es = 0; es < nreg; ++es) if (!seen[es]) return false;

        for (uint32_t e=0;e<experts();++e)
            fixed_locals_[size_t(layer)*experts()+e]=slot_of_expert[e];
        for (auto [l, e] : owned) {
            if (l != layer || slot_of_expert[e] < 0) continue;
            initial_locals_[size_t(l)*experts()+e] = slot_of_expert[e];
            const uint32_t es = (uint32_t)slot_of_expert[e];
            Expert& x = experts_[(size_t)l * experts() + e];
            uint32_t id = 0;
            const uint64_t bytes = slot_cost(l, e);
            if (!slots_ || !bytes ||
                slots_->bootstrap(uint32_t(size_t(l) * experts() + e), bytes, 1, &id) !=
                    r3::residency::Result::OK) {
                std::fprintf(stderr, "r3_moe_worker: expert slot capacity refused layer %u expert %u\n", l, e);
                return false;
            }
            loading_base_ = static_cast<uint8_t*>(slots_->address(id));
            loading_size_ = bytes;
            loading_used_ = 0;
            if (!upload_weight(model_.weight(l, e, 0), true, &x.gu) ||
                !upload_weight(model_.weight(l, e, 1), false, &x.dn) ||
                loading_used_ != loading_size_) return false;
            loading_base_ = nullptr;
            loading_size_ = loading_used_ = 0;
            x.live = true;
        }
        {
            r3::bootstrap_timing::Scope table_span(boot_timer_, r3::bootstrap_timing::Stage::Table);
            for (uint32_t generation = 0; generation < r3::worker_tables::kGenerations; ++generation)
                if (!build_layer_table(layer, slot_of_expert, generation)) return false;
        }
        layer_loaded_[layer] = 1;
        return true;
    }

    /* Replay admission uses the same bootstrapped physical residency ledger
     * and full-width weight bindings that serving will read. */
    bool compare_resident(uint32_t layer, uint32_t expert, uint32_t local) const {
        if (layer >= model_.layers || expert >= experts() || !slots_) return false;
        const size_t key = size_t(layer) * experts() + expert;
        const Expert& x = experts_[key];
        if (!x.live || initial_locals_[key] != int32_t(local) ||
            !x.gu.code || (x.gu.scale_bytes && !x.gu.scale) ||
            !x.dn.code || (x.dn.scale_bytes && !x.dn.scale)) return false;
        for (const auto& s : slots_->ledger().slots())
            if (s.expert == key && s.state == r3::residency::State::ACTIVE &&
                s.completed_planes == 15 && s.bytes == slots_->stride())
                return true;
        return false;
    }

    /* What the helper launches its expert GEMMs with, for the row check (native_iqr_worker_test): the row selected for the
     * stored format, the loaded libraries, and an uploaded expert's buffers (null when this helper does not hold it). */
    const RadKernelInfo* gemm_row() const { return moe_; }
    const rad::Registry& kernel_registry() const { return native_registry_; }
    const Expert* resident(uint32_t layer, uint32_t expert) const {
        return owns(layer, expert) ? &experts_[size_t(layer) * experts() + expert] : nullptr;
    }

    r3::residency::Ledger* move_ledger() {
        return slots_ ? &slots_->ledger() : nullptr;
    }
    const std::vector<int32_t>& initial_locals() const { return initial_locals_; }
    uint64_t expert_stride() const { return slots_ ? slots_->stride() : 0; }
    uint64_t move_bytes_staged() const { return move_bytes_staged_; }
    int32_t preferred_local(uint32_t expert) const override {
        return expert<fixed_locals_.size() ? fixed_locals_[expert] : -1;
    }
    void activate_bank(uint32_t slot) override { active_generation_=slot; }
    bool retarget_bank(uint32_t slot, uint64_t epoch) override {
#if R3MOE_NATIVE_PREQUEUE
        return retarget_prequeue(slot, epoch);
#else
        (void)slot; (void)epoch;
        return true;
#endif
    }
    bool start_upload(uint32_t expert, uint32_t physical, uint32_t local) override {
        if (!slots_ || copy_pending_ || staging_upload_ || expert>=experts_.size() ||
            local>=experts() || preferred_local(expert)!=int32_t(local) ||
            !slots_->address(physical) ||
            experts_[expert].live) return false;
        if (!copy_stream_ &&
            !hip_ok(hipStreamCreateWithFlags(&copy_stream_,hipStreamNonBlocking),
                    "create expert copy stream")) return false;
        if (!move_host_ &&
            !hip_ok(hipHostMalloc(reinterpret_cast<void**>(&move_host_),
                                  size_t(slots_->stride()),hipHostMallocDefault),
                    "pin incoming expert host staging")) return false;
        const uint32_t l=expert/experts(), e=expert%experts();
        const uint64_t bytes=slot_cost(l,e);
        if (!bytes || bytes>slots_->stride()) return false;
        loading_base_=static_cast<uint8_t*>(slots_->address(physical));
        loading_size_=bytes; loading_used_=0; staging_upload_=true;
        std::memset(move_host_,0,size_t(slots_->stride()));
        Expert& x=experts_[expert];
        const bool encoded=
            upload_weight(model_.weight(l,e,0),true,&x.gu) &&
            upload_weight(model_.weight(l,e,1),false,&x.dn) &&
            loading_used_==bytes;
        staging_upload_=false; loading_base_=nullptr;
        loading_size_=loading_used_=0;
        if (!encoded) { x={}; return false; }
        if (!hip_ok(hipEventCreateWithFlags(&copy_event_,hipEventDisableTiming),
                    "create per-expert copy event")) { x={}; return false; }
        if (!hip_ok(hipMemcpyAsync(slots_->address(physical),move_host_,
                                   size_t(bytes),hipMemcpyHostToDevice,copy_stream_),
                    "upload incoming expert on private stream") ||
            !hip_ok(hipEventRecord(copy_event_,copy_stream_),
                    "record expert copy completion")) {
            (void)hipStreamSynchronize(copy_stream_);
            (void)hipEventDestroy(copy_event_); copy_event_=nullptr; x={}; return false;
        }
        move_expert_=expert; copy_pending_=true;
        move_bytes_staged_ += bytes; // successfully staged on the private stream, never per-request
        return true;
    }
    r3::worker_moves::Event upload_event() override {
        using r3::worker_moves::Event;
        if (!copy_pending_ || !copy_event_) return Event::FAILED;
        const hipError_t status=hipEventQuery(copy_event_);
        if (status==hipErrorNotReady) return Event::PENDING;
        if (status!=hipSuccess) return Event::FAILED;
        (void)hipEventDestroy(copy_event_); copy_event_=nullptr;
        experts_[move_expert_].live=true;
        move_expert_=UINT32_MAX; copy_pending_=false;
        return Event::COMPLETE;
    }
    bool build_bank(uint32_t generation,const std::vector<int32_t>& locals) override {
        if (!slots_ || generation>1 || generation==active_generation_ ||
            copy_pending_ || locals.size()!=size_t(model_.layers)*experts())
            return false; // the active pointer bank is never writable
        for (uint32_t layer=0; layer<model_.layers; ++layer)
            if (!build_layer_table(layer,locals.data()+size_t(layer)*experts(),generation))
                return false;
        return true;
    }
    bool drain_upload() override {
        if (copy_stream_ && !hip_ok(hipStreamSynchronize(copy_stream_),
                                   "drain precommit expert copy")) return false;
        if (copy_event_) { (void)hipEventDestroy(copy_event_); copy_event_=nullptr; }
        move_expert_=UINT32_MAX; copy_pending_=false; staging_upload_=false;
        return true;
    }
    void forget(uint32_t expert) override {
        if (expert<experts_.size()) experts_[expert]={};
    }

    // Resolve the actual plugin weight dtypes before sizing per-lane scratch.
    // A later upload must agree with these types (upload_weight checks it).
    bool prime_weight_layout() {
        for (uint32_t l = 0; l < model_.layers; ++l)
            for (uint32_t e = 0; e < experts(); ++e) {
                const auto* gu_entry = model_.weight(l, e, 0);
                const auto* dn_entry = model_.weight(l, e, 1);
                if (!gu_entry || !dn_entry) continue;
                WeightPlan gu{}, dn{};
                if (!plan_weight(gu_entry, true, &gu) || !plan_weight(dn_entry, false, &dn)) {
                    std::fprintf(stderr, "r3_moe_worker: the selected row does not take the planes of expert (%u,%u)\n", l, e);
                    return false;
                }
                gu_code_dtype_ = gu.code.dtype; gu_scale_dtype_ = gu.scale.dtype;
                dn_code_dtype_ = dn.code.dtype; dn_scale_dtype_ = dn.scale.dtype;
                /* The resident sizes are the selected row's layout answers for the container's one expert shape (the row the
                 * format selected: moe_, or the IQ2 provider); slot_cost and the loader read them, nothing recomputes them. */
                r3::weight_footprint::Matrix m[2];
                const RadFileEntry* entry[2] = {gu_entry, dn_entry};
                const WeightPlan* plan[2] = {&gu, &dn};
                for (int i = 0; i < 2; ++i) {
                    rad_enc_view(entry[i]->rank, entry[i]->shape, &m[i].rows, &m[i].cols);
                    m[i].code = plan[i]->code.bytes;
                    m[i].scale = plan[i]->scale.bytes;
                }
                const int64_t hidden = shape_.hidden, mid = mid_w();
                if (m[0].rows != (weight_format_ == MOE_FMT_MXFP4_UP ? mid : 2 * mid) || m[0].cols != hidden || m[1].rows != hidden || m[1].cols != mid) {
                    std::fprintf(stderr, "r3_moe_worker: the container's expert matrices are not the negotiated shape\n");
                    return false;
                }
                if (!footprint_.prime(m[0], m[1])) {
                    std::fprintf(stderr, "r3_moe_worker: the selected row's layout gives no resident size for the expert\n");
                    return false;
                }
                return true;
            }
        return false;
    }

    /* Small lanes are sized to their class's rows and pre-queued; the large lane to large_rows, launched per request.
     * `count` small classes are enabled (ascending `sizes`); the other small lanes are left unprepared (cap_rows 0). */
    /* Before a layer's experts load: take the form the engine's block declared. The native lanes, prepared at start so
     * the arena accounts for them, are declared again with it (same shapes); the other formats' kernels compute only the
     * plain SiLU gate and refuse anything else. */
    bool adopt_expert_form(const r3::moe_shm::ExpertForm& form, uint32_t forms) {
        if (!forms) return true;
        if (forms != 1u) {
            std::fprintf(stderr, "r3_moe_worker: refused: the engine's layers declare different experts; the native "
                         "helper block serves one form\n");
            return false;
        }
        if (weight_format_ == MOE_FMT_MXFP4_UP &&
            (form.format != r3::stored_expert_form(weight_format_) ||
             form.flags != r3::moe_shm::kExpertUngated || form.swiglu_limit != 16.0)) {
            std::fprintf(stderr, "r3_moe_worker: unsupported ungated MXFP4 expert math\n");
            return false;
        }
        if (form_adopted_) return true;
        form_ = form;
        form_adopted_ = true;
        std::fprintf(stderr, "r3_moe_worker: native experts as the engine declares them: format 0x%x, clamp %g, "
                     "alpha %g, caps %g/%g, flags %u\n", form.format, form.swiglu_limit, form.swiglu_alpha,
                     form.situ_gate_cap, form.situ_up_cap, form.flags);
        /* The lanes already hold this form. Declaring them again would allocate after the expert arena was fitted to the
         * card, which a card filled to its measured room cannot serve. */
        if (r3::is_stored_form(form, weight_format_)) return true;
        for (uint32_t lane = 0; lane < lane_.size(); ++lane) {
            if (!native_lanes_[lane].executor) continue;
            if (!sync_lane(lane)) return false;
            native_lanes_[lane].executor.reset();
            if (!prepare_native_lane(lane)) return false;
        }
        return true;
    }

    bool prepare_lanes(const std::array<uint32_t, r3::moe_shm::kSmallClasses>& sizes, uint32_t count, uint32_t large_rows,
                       const std::vector<bool>& open,
                       uint32_t dense_route_slots = 0) {
        using namespace r3::moe_shm;
        if (count == 0 || count > kSmallClasses || large_rows == 0 || large_rows > kMaxRows || !gu_code_dtype_)
            return false;
        for (uint32_t c = 0; c < count; ++c)
            if (sizes[c] == 0 || sizes[c] > kMaxRows || sizes[c] > large_rows || (c && sizes[c] <= sizes[c - 1]))
                return false;
        size_t free_bytes = 0, total_bytes = 0;
        if (!hip_ok(hipMemGetInfo(&free_bytes, &total_bytes), "hipMemGetInfo before lane preparation"))
            return false;
        free_before_lanes_ = free_bytes;
        lane_free_sampled_ = true;
        if (open.size() != lane_.size()) return false;
        class_count_ = count;
        class_rows_ = sizes;
        large_rows_ = large_rows;
        for (uint32_t lane = 0; lane < lane_.size(); ++lane) {
            const uint32_t cls = lane_class(lane, lane_shape_.slots);
            LaneWork& w = lane_[lane];
            /* `open`: lanes that get a stream (a hardware queue); buffers only for an open lane of an enabled class. */
            if (open[lane] && !w.stream) {
                /* the native program runs on Radiance's own stream, which it borrows */
                RadStream native_stream = nullptr;
                if (rad_stream_create(&native_stream, /*high_priority=*/0) != RAD_OK) return false;
                w.stream = reinterpret_cast<hipStream_t>(native_stream);
                for (auto* event : {&w.sample_start, &w.sample_stop, &w.done_event}) {
                    RadEvent native = nullptr;
                    if (rad_event_create(&native) != RAD_OK) return false;
                    *event = reinterpret_cast<hipEvent_t>(native);
                }
            }
            if (!open[lane] || (cls < kSmallClasses && cls >= class_count_)) {   /* not ours or disabled: no buffers, no worker */
                w.cap_rows = 0;
                continue;
            }
            const uint32_t cap = cls < kSmallClasses ? class_rows_[cls] : large_rows_;
            // The lane's sorted index space is dense cap * top_k, even if
            // the capture publishes fewer routes. Compare reserves that
            // request-sized bound, not the manifest's 4096-row serving bound.
            if (dense_route_slots && dense_route_slots > uint64_t(cap) * shape_.top_k)
                return false;
            w.cap_rows = cap;
            if (!r3::worker_footprint::ensure_lane_buffers(w, footprint_shape(), cap, cls == kSmallClasses) ||
                !hip_ok(hipMemset(w.d_publish_limit.p, 0xff, sizeof(uint32_t)), "lane publish limit"))
                return false;
            if (!prepare_native_lane(lane) ||
                !hip_ok(hipMemset(w.d_stats.p, 0, 3 * sizeof(uint64_t)), "zero lane stats"))
                return false;
        }
        /* The serving lanes are exactly the shared footprint (worker_footprint.h), the one bc-serve derives an omitted
         * budget-mib with; a drift here would let the planner fill an arena the card cannot hold. Compare re-plans per capture
         * (dense route slots) and is not a serving footprint. */
        if (!dense_route_slots) {
            r3::worker_footprint::Lanes plan{};
            plan.small_rows = sizes; plan.small_count = count; plan.large_rows = large_rows; plan.open = open;
            uint64_t prepared = 0;
            for (const LaneWork& w : lane_) prepared += lane_bytes(w) - w.scratch.bytes;
            const uint64_t want = r3::worker_footprint::lanes_bytes(footprint_shape(), plan);
            if (prepared != want) {
                std::fprintf(stderr, "r3_moe_worker: prepared lanes take %llu bytes, the shared footprint says %llu "
                             "(worker_footprint.h out of step with the lane buffers)\n",
                             (unsigned long long)prepared, (unsigned long long)want);
                return false;
            }
        }
        if (!hip_ok(hipMemGetInfo(&free_bytes, &total_bytes), "hipMemGetInfo after lane preparation")) return false;
        prepared_lane_bytes_ = free_before_lanes_ > free_bytes ? free_before_lanes_ - free_bytes : 0;
        return true;
    }
    r3::worker_footprint::Shape footprint_shape() const {
        return {model_.layers, experts(), shape_.hidden, shape_.intermediate, shape_.top_k, (uint64_t)kGroup};
    }

    bool release_compare_lanes() {
        // No request may still reference a buffer when it is freed.
        for (LaneWork& w : lane_)
            if (w.stream && !hip_ok(hipStreamSynchronize(w.stream), "sync compare lane"))
                return false;
        bool ok = true;
        for (LaneWork& w : lane_)
            if (!w.release_allocations()) ok = false;
        return ok;
    }

    bool stage_compare_activation(void* host_map, uint32_t lane,
                                  const uint16_t* activation, uint32_t rows) {
        using namespace r3::moe_shm;
        if (!host_map || !activation || lane >= lane_.size() || rows == 0 || rows > lane_[lane].cap_rows)
            return false;
        if (weight_format_ == MOE_FMT_IQ2_XXS || weight_format_ == MOE_FMT_MXFP4_UP) return true; // the harness already published native BF16
        const uint32_t rank = lane % lane_shape_.slots;
        LaneWork& w = lane_[lane];
        const size_t xbytes = (size_t)rows * shape_.hidden * sizeof(uint16_t);
        if (!hip_ok(hipMemcpyAsync(w.d_act.p, activation, xbytes,
                                   hipMemcpyHostToDevice, w.stream),
                    "--compare upload BF16 activation"))
            return false;
        std::vector<RadParam> aqp = {
            pi("M", rows), pi("n", shape_.hidden), pi("group", kGroup), ps("dtype", "bf16")
        };
        /* By op, as every row is: the row's name differs per card. */
        const RadKernelInfo* compare_quant = int8_pair() ? select_row("had_quant_act_i8g", aqp) : had_quant_;
        if (!compare_quant || launch_on(compare_quant,
                      { tensor(w.d_act.p, RAD_BF16, {rows, shape_.hidden}),
                        tensor(w.d_aq.p, int8_pair() ? RAD_I8 : RAD_F8E4M3, {rows, shape_.hidden}),
                        tensor(w.d_as.p, RAD_F32, {rows, shape_.hidden / kGroup}) },
                      aqp, w.stream, w.scratch) < 0)
            return false;
        Header* h = static_cast<Header*>(host_map);
        auto* hq = ptr<uint8_t>(host_map, h->activation_offset[rank] + seg_activation_q_off(h));
        auto* hs = ptr<float>(host_map,
            h->activation_offset[rank] + seg_activation_scale_off(h));
        if (!hip_ok(hipMemcpyAsync(hq, w.d_aq.p, (size_t)rows * shape_.hidden,
                                   hipMemcpyDeviceToHost, w.stream),
                    "--compare stage exact q") ||
            !hip_ok(hipMemcpyAsync(hs, w.d_as.p,
                                   (size_t)rows * (shape_.hidden / kGroup) * sizeof(float),
                                   hipMemcpyDeviceToHost, w.stream),
                    "--compare stage exact scales"))
            return false;
        return hip_ok(hipStreamSynchronize(w.stream), "--compare stage q/s sync");
    }

    /* rows: the fixed small-lane size (pre-queued), or the request's own row count on a large lane. */
    int enqueue_lane(void* host_map, void* device_map, uint32_t lane, uint32_t sequence,
                     uint32_t rows, bool sample) {
        using namespace r3::moe_shm;
        if (!host_map || !device_map || lane >= lane_.size() || sequence == 0 || rows == 0 ||
            rows > lane_[lane].cap_rows)
            return -EINVAL;
#if R3MOE_NATIVE_PREQUEUE
        if (native_prequeue(lane)) return enqueue_prequeue(host_map, device_map, lane, sequence, rows);
#endif
        return enqueue_native(host_map, device_map, lane, sequence, rows, sample);
    }

    bool collect_lane_timing(uint32_t lane, uint32_t done_sequence,
                             double* sampled_us, uint64_t* samples) {
        if (lane >= lane_.size() || !sampled_us || !samples) return false;
        LaneWork& w = lane_[lane];
        if (!w.sample_pending || r3::moe_shm::seq_after(w.sample_sequence, done_sequence))
            return true;
        float ms = 0.0f;
        if (!hip_ok(lane_event_elapsed(&ms, w.sample_start, w.sample_stop),
                    "lane timing elapsed"))
            return false;
        *sampled_us += (double)ms * 1000.0;
        ++*samples;
        w.sample_pending = false;
        /* The sampled request's per-expert row counts (d_counts; this lane has synced): the run-length histogram the
         * grouped GEMM's tile choice depends on. Sampled requests only, so the copy is off the hot path. */
        std::vector<uint32_t> counts(experts());
        if (hipMemcpy(counts.data(), w.d_counts.p, counts.size() * sizeof(uint32_t), hipMemcpyDeviceToHost) == hipSuccess) {
            uint64_t routed_rows = 0;
            for (uint32_t e = 0; e < experts(); ++e) {
                const uint32_t c = counts[e];
                routed_rows += c;
                if (!c) continue;
                const int b = c == 1 ? 0 : c == 2 ? 1 : c <= 4 ? 2 : c <= 8 ? 3 : c <= 16 ? 4 : c <= 32 ? 5 : c <= 64 ? 6 : 7;
                ++w.run_hist[b];
            }
        }
        return true;
    }

    /* Sampled requests: the experts a request routes, by rows. */
    void stage_report(uint32_t lane, uint64_t samples) const {
        if (lane >= lane_.size() || !samples) return;
        const LaneWork& w = lane_[lane];
        uint64_t runs = 0;
        for (uint64_t h : w.run_hist) runs += h;
        if (runs)
            std::fprintf(stderr, "r3_moe_worker: lane %u experts a request by rows: 1 %.1f, 2 %.1f, 3-4 %.1f, 5-8 %.1f, "
                         "9-16 %.1f, 17-32 %.1f, 33-64 %.1f, 65+ %.1f\n", lane,
                         (double)w.run_hist[0] / samples, (double)w.run_hist[1] / samples, (double)w.run_hist[2] / samples,
                         (double)w.run_hist[3] / samples, (double)w.run_hist[4] / samples, (double)w.run_hist[5] / samples,
                         (double)w.run_hist[6] / samples, (double)w.run_hist[7] / samples);
    }

    /* The lane's stream without waiting for it: hipSuccess (drained), hipErrorNotReady (running) or its error. */
    hipError_t query_lane(uint32_t lane) const {
        if (lane >= lane_.size()) return hipErrorInvalidValue;
        /* A native lane's stream is Radiance's: the HIP runtime cannot take it. enqueue_native ends a large request with
         * an event in done_event. */
        const int done = rad_event_query(reinterpret_cast<RadEvent>(lane_[lane].done_event));
        return done > 0 ? hipSuccess : done == 0 ? hipErrorNotReady : hipErrorUnknown;
    }
    bool sync_lane(uint32_t lane) {
        if (lane >= lane_.size() ||
            !hip_ok(hipStreamSynchronize(lane_[lane].stream), "lane stream sync")) return false;
        if (lane < native_lanes_.size() && native_lanes_[lane].draining) {
            auto& n = native_lanes_[lane];
            n.host.drain_us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - n.submitted).count();
            n.draining = false;
        }
#if R3MOE_NATIVE_PREQUEUE
        if (native_prequeue(lane)) native_lanes_[lane].prequeue->claim.stream_drained();
#endif
        return true;
    }

    /* The host stages of this lane's request `sequence`, when it took the native path and is the lane's latest. */
    const HostStages* host_stages(uint32_t lane, uint32_t sequence) const {
        if (lane >= native_lanes_.size()) return nullptr;
        const HostStages& s = native_lanes_[lane].host;
        return sequence && s.sequence == sequence ? &s : nullptr;
    }

    /* RAD20: a sample recorded on a pre-queued wait released at burst end timed no request; forget it. */
    void drop_lane_sample(uint32_t lane) {
        if (lane < lane_.size()) lane_[lane].sample_pending = false;
    }

    /* RAD20 park: lane_publish_done publishes no sequence above `limit` (the engine's last request) while the lane's
     * unconsumed waits are released; UINT32_MAX again once drained. Device memory, so the check costs no PCIe read. */
    /* R3_MOE_WORKER_COMBINE (RAD42): this helper's index; its large lane then publishes Header::chunks.seq[k]. */
    void set_chunk_helper(uint32_t k) { chunk_helper_ = k; }
    /* RSC57: the lane queues its requests anew. */
    void arm_lane(uint32_t lane) {
#if R3MOE_NATIVE_PREQUEUE
        if (lane < native_lanes_.size() && native_lanes_[lane].prequeue) ++native_lanes_[lane].prequeue->generation;
#endif
    }
    /* Whether the front of `seq` of this arm has not begun (word 0) or not been released (word 1); false for a lane
     * without pre-queued fronts. */
    bool front_behind(uint32_t lane, uint32_t word, uint32_t seq) const {
#if R3MOE_NATIVE_PREQUEUE
        if (lane < native_lanes_.size() && native_lanes_[lane].prequeue) {
            const auto& q = *native_lanes_[lane].prequeue;
            return r3::lane_reload::behind(__atomic_load_n(q.started + word, __ATOMIC_ACQUIRE), q.generation, seq);
        }
#endif
        return false;
    }
    /* What a reload call did. NotHere: no such call in this build, or a card with MES. There is no busy result: the
     * call waits for the stream's lock. */
    enum class Reload { Done, NotHere, Failed };
    /* RSC57: the driver reloads this lane's queue (rad0138; does nothing without it or on a card with MES). From any
     * thread: the core call takes the stream's lock. */
    Reload reload_lane(uint32_t lane, const char* why) {
        if (!rad_stream_reload || lane >= lane_.size()) return Reload::NotHere;
        const auto t0 = std::chrono::steady_clock::now();
        const int rc = rad_stream_reload(lane_[lane].stream);
        if (rc == 1) return Reload::NotHere;
        const uint64_t us = std::max<uint64_t>(1, std::chrono::duration_cast<std::chrono::microseconds>(
            std::chrono::steady_clock::now() - t0).count());
        if (rc != 0) {
            std::fprintf(stderr, "r3_moe_worker: queue reload of lane %u (%s): status %d\n", lane, why, rc);
            return Reload::Failed;
        }
        for (uint64_t seen = slowest_reload_us_.load(); seen < us && !slowest_reload_us_.compare_exchange_weak(seen, us);) {}
        reloads_.fetch_add(1);
        std::lock_guard<std::mutex> lock(reload_count_mu_);
        ++reload_counts_[{lane, why}];
        return Reload::Done;
    }
    /* One line at the helper's stop: how often each lane was reloaded, and why. */
    void reload_report() const {
        std::lock_guard<std::mutex> lock(reload_count_mu_);
        if (reload_counts_.empty()) return;
        std::string line;
        for (const auto& [key, n] : reload_counts_)
            line += " lane " + std::to_string(key.first) + " " + key.second + " " + std::to_string(n) + ";";
        std::fprintf(stderr, "r3_moe_worker: queue reloads:%s\n", line.c_str());
    }
    mutable std::mutex reload_count_mu_;
    std::map<std::pair<uint32_t, std::string>, uint64_t> reload_counts_;
    /* RSC57: a watchdog's reload from another thread, of a queue seen standing at `sampled` with packets pending. False
     * when the stream's lock was busy: try again. */
    bool reload_stalled(uint32_t lane, uint64_t sampled) {
        if (!rad_stream_reload_stalled || lane >= lane_.size()) return true;
        const int rc = rad_stream_reload_stalled(lane_[lane].stream, sampled);
        if (rc == 3) return false;
        if (rc == 0) {
            std::lock_guard<std::mutex> lock(reload_count_mu_);
            ++reload_counts_[{lane, "stall"}];
        }
        return true;
    }
    uint64_t slowest_reload_us() const { return slowest_reload_us_.load(); }
    uint64_t reloads() const { return reloads_.load(); }
    /* The lane queue's packets written and read, for a stall report. */
    bool lane_queue_state(uint32_t lane, uint64_t* written, uint64_t* read) const {
        return rad_stream_progress && lane < lane_.size() && rad_stream_progress(lane_[lane].stream, written, read) == 0;
    }
    std::atomic<uint64_t> slowest_reload_us_{0}, reloads_{0};
    bool set_publish_limit(uint32_t lane, uint32_t limit) {
#if R3MOE_NATIVE_PREQUEUE
        if (native_prequeue(lane)) {
            auto& q = *native_lanes_[lane].prequeue;
            if (limit == UINT32_MAX) {
                if (!q.claim.resume()) return false;
            } else if (!q.claim.cancel(limit)) return false;
            __atomic_store_n(q.limit, limit, __ATOMIC_RELEASE);
            return true;
        }
#endif
        return lane < lane_.size() && lane_[lane].d_publish_limit.p &&
               hip_ok(hipMemcpy(lane_[lane].d_publish_limit.p, &limit, sizeof(limit), hipMemcpyHostToDevice),
                      "lane publish limit");
    }

    bool lane_stats(uint32_t lane, uint64_t out[3]) {
        if (lane >= lane_.size() || !out) return false;
        if (!native_prequeue(lane)) {
            if (lane >= native_lanes_.size()) return false;
            std::copy_n(native_lanes_[lane].stats, 3, out);
            return true;
        }
        return hip_ok(hipMemcpy(out, lane_[lane].d_stats.p, 3 * sizeof(uint64_t),
                                hipMemcpyDeviceToHost), "read lane stats");
    }

private:
    hipError_t lane_event_elapsed(float* ms, hipEvent_t start, hipEvent_t stop) const {
        return rad_event_elapsed_ms(reinterpret_cast<RadEvent>(start), reinterpret_cast<RadEvent>(stop), ms) == RAD_OK
                   ? hipSuccess : hipErrorUnknown;
    }
    /* The engine's declared experts (adopt_expert_form); before any engine (replay and compare) the container's own
     * stored form, plain gate. */
    void apply_expert_form(rad::arch::MoeQ::Config& config) const {
        using namespace r3::moe_shm;
        r3::set_expert_form(config, form_adopted_ ? form_.format : r3::stored_expert_form(weight_format_));
        if (!form_adopted_) {
            // Size lanes before the first engine publishes its form. Adoption
            // validates the same clamp before any expert can be served.
            if (weight_format_ == MOE_FMT_MXFP4_UP) {
                config.ungated = 1;
                config.relu2_limit = 16.0;
            }
            return;
        }
        r3::set_expert_math(config, form_);
    }
    bool prepare_native_lane(uint32_t lane) {
        auto& n = native_lanes_[lane];
        auto& w = lane_[lane];
        n.executor = std::make_unique<r3::NativeHelperExecutor>(r3_serving::runner().slot);
        /* The id and weight uploads read pinned memory: from pageable memory the copy blocks the lane thread until the
         * work ahead of it on the stream has run, GPU wake-up included. */
        const size_t entries = size_t(w.cap_rows) * shape_.top_k;
        void* pinned = nullptr;
        if (!hip_ok(hipHostMalloc(&pinned, entries * sizeof(int32_t), hipHostMallocDefault), "native lane ids")) return false;
        n.ids.reset(static_cast<int32_t*>(pinned));
        if (!hip_ok(hipHostMalloc(&pinned, entries * sizeof(float), hipHostMallocDefault), "native lane weights"))
            return false;
        n.weights.reset(static_cast<float*>(pinned));
        rad::arch::Geom g{};
        g.n_layer = 1; g.n_embd = shape_.hidden; g.n_ff = g.n_ff_all = shape_.intermediate;
        g.max_tok = g.max_seqs = w.cap_rows; g.max_ctx = 1;
        g.dtype = "bf16"; g.act_dtype = RAD_BF16; g.world = 1;
        rad::arch::MoeQ::Config config{};
        config.n_expert = config.n_expert_all = experts(); config.top_k = shape_.top_k;
        config.n_ff_exp = shape_.intermediate; config.rows = w.cap_rows;
        apply_expert_form(config);
        // Nano has dense and recurrent layers before its first routed layer.
        const RadFileEntry* sample[2]{};
        for (uint32_t l = 0; l < model_.layers && !sample[0]; ++l)
            for (uint32_t e = 0; e < experts(); ++e)
                if (model_.weight(l, e, 0) && model_.weight(l, e, 1)) {
                    sample[0] = model_.weight(l, e, 0);
                    sample[1] = model_.weight(l, e, 1);
                    break;
                }
        int rc = n.executor->declare(native_registry_, g, config,
            [&](const std::string& name, const rad::Program&, rad::WeightSource* source) {
                const bool down = name.find("down") != std::string::npos;
                const auto* e = sample[down ? 1 : 0];
                if (!e) return RAD_E_INVAL;
                source->rank = e->rank;
                for (uint32_t i = 0; i < e->rank; ++i) source->shape[i] = e->shape[i];
                source->enc = *model_.encoding(e);
                return RAD_OK;
            });
        for (const auto& error : n.executor->errors()) std::fprintf(stderr, "r3_moe_worker: native declare: %s\n", error.c_str());
        if (rc == RAD_OK && weight_format_ == MOE_FMT_W4NL64) {
            for (const auto& op : n.executor->program().ops) {
                if (op.op != "silu_mul") continue;
                static std::once_flag warned;
                std::call_once(warned, [] {
                    std::fprintf(stderr, "r3_moe_worker: W4 lane uses separate silu_mul and quantization. "
                                         "Load a provider for gated_had_quant_fp8 to fuse them.\n");
                });
                break;
            }
        }
#if R3MOE_NATIVE_PREQUEUE
        n.executor->sort_launcher = [stream = w.stream](const int32_t* ids, const r3::NativeHelperExecutor::SortOutputs& out, uint32_t slots) {
            hipLaunchKernelGGL(native_sort_kernel, dim3(1), dim3(256), 0, stream, ids, out.sorted, out.offsets, out.counts, slots, out.experts);
            return hipGetLastError() == hipSuccess ? RAD_OK : RAD_E_INVAL;
        };
#endif
        return rc == RAD_OK && n.executor->prepare(reinterpret_cast<RadStream>(w.stream), device_,
                lane_is_small(lane, lane_shape_.slots)) == RAD_OK;
    }

    /* The routing sort the block would otherwise run as its own dispatch (see NativeHelperExecutor::ext_scatter). */
    template <class N, class W>
    bool launch_sort(N& n, W& w, const int32_t* ids, uint32_t slots) {
#if R3MOE_NATIVE_PREQUEUE
        if (!n.executor->ext_scatter()) return true;
        return n.executor->sort_launcher(ids, n.executor->sort_outputs(), slots) == RAD_OK && hip_ok(hipGetLastError(), "native sort");
#else
        (void)n; (void)w; (void)ids; (void)slots;
        return true;
#endif
    }

    int enqueue_native(void* host_map, void* device_map, uint32_t lane, uint32_t sequence,
                       uint32_t rows, bool sample) {
        using namespace r3::moe_shm;
        auto* h = static_cast<Header*>(host_map);
        auto* q = lane_request(host_map, lane, sequence);
        if (seq_after(sequence, load(&h->lane[lane].request_sequence))) return -EAGAIN;   /* issued on publication only */
        if (!q || q->sequence != sequence || !q->rows || q->rows > rows || q->lane != lane ||
            q->layer >= model_.layers || !request_lane_identity_valid(q->slot, q->world, q->layer,
                lane % lane_shape_.slots, lane_shape_.world, lane_shape_.slots) ||
            !q->placement_epoch || !r3::worker_tables::valid_generation(q->generation_slot) ||
            !q->route_count || q->route_count > q->rows * shape_.top_k) return -EINVAL;
        using Clock = std::chrono::steady_clock;
        const auto us = [](Clock::time_point a, Clock::time_point b) {
            return std::chrono::duration<double, std::micro>(b - a).count();
        };
        const auto t_begin = Clock::now();
        rows = q->rows;
        const bool pair = int8_pair() || weight_format_ == MOE_FMT_W4NL64;   /* the engine publishes a coded pair, else BF16 rows */
        const uint32_t slot = lane % lane_shape_.slots;
        const auto* generation = generation_header(host_map, q->generation_slot);
        if (!generation || generation->epoch != q->placement_epoch || q->hidden != shape_.hidden ||
            (!pair && q->activation_stride != shape_.hidden * sizeof(uint16_t)) ||
            q->route_offset != h->route_offset[slot] || q->activation_offset != h->activation_offset[slot])
            return -EINVAL;
        const auto ix = r3::worker_tables::table_index(q->generation_slot, q->layer, model_.layers);
        if (ix >= native_views_.size() || native_views_[ix].size() != experts()) return -EINVAL;
        const auto& views = native_views_[ix];
        auto& n = native_lanes_[lane];
        auto& w = lane_[lane];
        if (!n.executor) return -EINVAL;
        const auto inert = std::find_if(views.begin(), views.end(), [](const Expert& e) { return e.live; });
        if (inert == views.end()) return -EINVAL;
        /* The lane's previous request has drained, so its uploads are done with these. */
        std::fill_n(n.ids.get(), size_t(rows) * shape_.top_k, -1);
        std::fill_n(n.weights.get(), size_t(rows) * shape_.top_k, 0.0f);
        const auto* routes = ptr<Route>(host_map, q->route_offset);
        for (uint32_t i = 0; i < q->route_count; ++i) {
            const auto& route = routes[i];
            if (uint32_t(route.token) >= rows || route.slot >= shape_.top_k || uint32_t(route.expert) >= experts() || !views[size_t(route.expert)].live) return -EINVAL;
            const size_t j = size_t(route.token) * shape_.top_k + route.slot;
            if (n.ids.get()[j] != -1) return -EINVAL;
            n.ids.get()[j] = route.expert; n.weights.get()[j] = route.weight;
        }
        const auto t_prep = Clock::now();
        // Native tables validate every entry, including experts with no route here: those borrow another expert's
        // views of the same geometry. The route check above forbids selecting them.
        const int bound = n.executor->rebind([&](const rad::WeightInfo& wi, int e, bool down, bool scale) -> void* {
            const auto& view = views[size_t(e)].live ? views[size_t(e)] : *inert;
            const auto& weight = down ? view.dn : view.gu;
            if (scale) return weight.scale;
            return pair || wi.stored_bytes == weight.code_bytes ? weight.code : nullptr;
        });
        if (bound != RAD_OK) return -EIO;
        const auto t_rebind = Clock::now();
        auto* output = ptr<uint16_t>(host_map,
            h->result_offset[result_index(slot, slot_consumer(slot, h->rank_count))]);
        if (sample && !w.sample_pending) {
            if (!(rad_event_record(reinterpret_cast<RadEvent>(w.sample_start), n.executor->stream()) == RAD_OK)) return -EIO;
            w.sample_sequence = sequence; w.sample_pending = true;
        }
        /* A large lane moves only the rows the request's routes name, in and out, as the private lanes do: a helper with few
         * of the step's experts has no route in most rows, and copying them all over its link was most of its time. */
        const bool large = !lane_is_small(lane, lane_shape_.slots);
        const bool sparse = large && r3_serving::settings().sparse_act;
        r3::NativeHelperExecutor::Request request{int(rows), sequence, n.ids.get(), n.weights.get(), nullptr,
                                                  nullptr, large ? nullptr : output};
        auto dev_at = [&](const void* p) { return static_cast<uint8_t*>(device_map) +
            (static_cast<const uint8_t*>(p) - static_cast<const uint8_t*>(host_map)); };
        if (large) {
            if (!hip_ok(hipMemsetAsync(w.d_rowmask.p, sparse ? 0 : 1, rows, w.stream), "native row mask")) return -EIO;
            if (sparse)
                hipLaunchKernelGGL(lane_mark_rows, dim3((rows * shape_.top_k + 255) / 256), dim3(256), 0, w.stream,
                    reinterpret_cast<const Route*>(dev_at(routes)), reinterpret_cast<Request*>(dev_at(q)),
                    static_cast<uint8_t*>(w.d_rowmask.p), slot, sequence, rows, model_.layers, lane_shape_);
        }
        const dim3 pair_grid((uint64_t(rows) * shape_.hidden / 16 + 255) / 256);
        if (pair && sparse) {
            hipLaunchKernelGGL(lane_prepare_activation_sparse, pair_grid, dim3(256), 0, w.stream,
                reinterpret_cast<Request*>(dev_at(q)), static_cast<const uint8_t*>(w.d_rowmask.p),
                reinterpret_cast<const uint4*>(dev_at(ptr<uint8_t>(host_map, h->activation_offset[slot] + seg_activation_q_off(h)))),
                reinterpret_cast<const uint4*>(dev_at(ptr<float>(host_map, h->activation_offset[slot] + seg_activation_scale_off(h)))),
                static_cast<uint4*>(w.d_aq.p), static_cast<uint4*>(w.d_as.p),
                slot, sequence, rows, model_.layers, static_cast<uint64_t*>(w.d_stats.p), lane_shape_);
        } else if (pair) {
            /* The pair is staged into device memory by the lanes' copy-and-account kernel; the program reads it there. */
            hipLaunchKernelGGL(lane_prepare_activation_v,
                pair_grid, dim3(256), 0, w.stream,
                reinterpret_cast<Request*>(dev_at(q)),
                reinterpret_cast<const uint4*>(dev_at(ptr<uint8_t>(host_map, h->activation_offset[slot] + seg_activation_q_off(h)))),
                reinterpret_cast<const uint4*>(dev_at(ptr<float>(host_map, h->activation_offset[slot] + seg_activation_scale_off(h)))),
                static_cast<uint4*>(w.d_aq.p), static_cast<uint4*>(w.d_as.p),
                slot, sequence, rows, model_.layers, static_cast<uint64_t*>(w.d_stats.p), lane_shape_);
        }
        if (pair) {
            if (!hip_ok(hipGetLastError(), "native lane input")) return -EIO;
            request.activations = w.d_aq.p;
            request.scales = static_cast<const float*>(w.d_as.p);
        } else {
            request.activations = ptr<uint16_t>(host_map, q->activation_offset);
        }
        auto* dq = reinterpret_cast<Request*>(dev_at(q));
        if (trace_) hipLaunchKernelGGL(lane_stage_stamp, dim3(1), dim3(1), 0, w.stream, dq, 0u);   /* activations ready */
        const auto t_stage = Clock::now();
        Clock::time_point marks[2];
        if (n.executor->enqueue(request, marks) != RAD_OK) return -EIO;
        if (trace_) hipLaunchKernelGGL(lane_stage_stamp, dim3(1), dim3(1), 0, w.stream, dq, 1u);   /* expert done */
        /* The lane kernels count on the device; here the request, its rows and routes are already on the CPU. */
        n.stats[0] += 1; n.stats[1] += rows; n.stats[2] += q->route_count;
        /* Per-expert row counts for the sampled-request report, as the lane kernels leave them. */
        if (!hip_ok(hipMemcpyAsync(w.d_counts.p, n.executor->counts(), experts() * sizeof(uint32_t),
                                   hipMemcpyDeviceToDevice, w.stream), "native counts")) return -EIO;
        if (sample && w.sample_pending && w.sample_sequence == sequence &&
            !(rad_event_record(reinterpret_cast<RadEvent>(w.sample_stop), n.executor->stream()) == RAD_OK)) return -EIO;
        /* Every large request publishes its chunks, as the lane kernels' reduce does: the engine sets combine_generation
         * on helper 0's request only, and helper 0 waits for the others' marks. */
        if (large) {
            LaneChunks chunks{nullptr, nullptr, 0u};
            if (chunk_helper_ < kCombineMaskBits) {
                if (!hip_ok(hipMemsetAsync(w.d_chunk_cnt.p, 0, r3::worker_footprint::chunk_counter_bytes(w.cap_rows), w.stream),
                            "native chunk counters")) return -EIO;
                chunks = LaneChunks{static_cast<uint32_t*>(w.d_chunk_cnt.p),
                    reinterpret_cast<uint32_t*>(dev_at(&h->chunks[slot_consumer(slot, h->rank_count)].seq[chunk_helper_][0])),
                    sequence};
            }
            hipLaunchKernelGGL(lane_native_rows, dim3(rows), dim3(256), 0, w.stream, reinterpret_cast<const uint4*>(n.executor->result_rows()),
                static_cast<const uint8_t*>(w.d_rowmask.p), reinterpret_cast<uint4*>(dev_at(output)), rows,
                shape_.hidden / 8, chunks);
        }
        auto* done = reinterpret_cast<uint32_t*>(dev_at(&h->lane[lane].done_sequence));
        hipLaunchKernelGGL(lane_publish_done, dim3(1), dim3(1), 0, w.stream,
            dq, done, sequence, static_cast<const uint32_t*>(w.d_publish_limit.p));
        if (!hip_ok(hipGetLastError(), "native completion")) return -EIO;
        if (rad_event_record(reinterpret_cast<RadEvent>(w.done_event), reinterpret_cast<RadStream>(w.stream)) != RAD_OK)
            return -EIO;   /* query_lane's: everything above has run once it completes */
        n.submitted = Clock::now();
        n.host = {sequence, us(t_begin, t_prep), us(t_prep, t_rebind), us(t_rebind, t_stage), us(t_stage, marks[0]),
                  us(marks[0], marks[1]), us(marks[1], n.submitted), 0};
        n.draining = true;
        return 0;
    }
#if R3MOE_NATIVE_PREQUEUE
    struct Prequeue {
        Buffer dst, src, live, state;
        std::vector<std::pair<uint32_t, uint32_t>> indices;   /* (expert, plane) of each claimed table entry */
        r3::native_prequeue::Claim claim;
        uint32_t entries = 0, bank = 0;
        uint64_t epoch = 0;
        uint32_t* limit = nullptr;
        uint32_t* dev_limit = nullptr;
        uint64_t* started = nullptr;     /* RSC57: [0] the last front begun, [1] the last released (lane_reload.h) */
        uint64_t* dev_started = nullptr;
        uint32_t generation = 0;        /* one an arm: a released front of the arm before reads as older */
        ~Prequeue() { if (limit) (void)hipHostFree(limit); if (started) (void)hipHostFree(started); }
    };
#endif
    struct NativeLane {
#if R3MOE_NATIVE_PREQUEUE
        std::unique_ptr<Prequeue> prequeue;
#endif
        std::unique_ptr<r3::NativeHelperExecutor> executor;
        struct PinnedFree { void operator()(void* p) const { (void)hipHostFree(p); } };
        std::unique_ptr<int32_t, PinnedFree> ids;
        std::unique_ptr<float, PinnedFree> weights;
        uint64_t stats[3]{};   /* requests, rows, routes: what lane_stats reports for a native lane */
        HostStages host;
        std::chrono::steady_clock::time_point submitted{};
        bool draining = false;
    };
    rad::Registry native_registry_;
    std::vector<NativeLane> native_lanes_;
    r3::moe_shm::ExpertForm form_{};
    bool form_adopted_ = false;
    std::vector<std::vector<Expert>> native_views_;   /* per generation and layer: the owned experts' views */
    const RadKernelInfo* moe_ggml_ = nullptr;   /* the first provider's moe_gemm_ggml row, with its layout/relayout callbacks */
    std::string moe_ggml_why_;
    const Container& model_;
    std::string arch_;
    std::deque<LaneWork> lane_;
    r3::weight_footprint::Footprint footprint_;   /* the resident expert sizes, primed from the selected row's layout */
    uint32_t gu_code_dtype_ = 0, gu_scale_dtype_ = 0;
    uint32_t dn_code_dtype_ = 0, dn_scale_dtype_ = 0;
    const RadKernelInfo* moe_ = nullptr;
    const RadKernelInfo* had_quant_ = nullptr;
    uint32_t weight_format_ = MOE_FMT_W4NL64;
    const char* dtype_ = kDtype;
    std::vector<Expert> experts_;
    std::vector<LayerTables> tables_;
    std::vector<uint8_t> layer_loaded_;
    std::vector<void*> persistent_;
    static uint64_t lane_bytes(const LaneWork& w) {
        const Buffer* b[] = {&w.d_counts, &w.d_rowmask, &w.d_act, &w.d_aq, &w.d_as, &w.d_stats,
            &w.scratch, &w.d_chunk_cnt, &w.d_publish_limit};
        uint64_t n = 0;
        for (const Buffer* p : b) n += p->bytes;
        return n;
    }

    struct HipSlotAllocator {
        bool allocate(uint64_t bytes, void** out) {
            return bytes <= SIZE_MAX && hip_ok(hipMalloc(out, size_t(bytes)), "hipMalloc expert slot");
        }
        void release(void* p) { (void)hipFree(p); }
    } slot_allocator_;
    std::unique_ptr<r3::worker_slots::Pool<HipSlotAllocator>> slots_;
    uint64_t free_before_lanes_ = 0, prepared_lane_bytes_ = 0, prequeue_table_bytes_ = 0;
    bool lane_free_sampled_ = false;
    std::vector<int32_t> initial_locals_; // bootstrap's retained per-layer logical index
    std::vector<int32_t> fixed_locals_; // engine's immutable per-layer expert map
    uint8_t* move_host_ = nullptr; // pinned mirror of one physical staging stride
    hipStream_t copy_stream_ = nullptr; // never used by serving streams
    hipEvent_t copy_event_ = nullptr; // a fresh event for each gained expert
    uint32_t move_expert_ = UINT32_MAX;
    bool staging_upload_ = false, copy_pending_ = false;
    uint64_t move_bytes_staged_ = 0;
    uint32_t active_generation_ = 0;
    r3::bootstrap_timing::Timer* boot_timer_ = nullptr;   /* startup-only; see set_bootstrap_timer */
    uint8_t* loading_base_ = nullptr;
    uint64_t loading_size_ = 0, loading_used_ = 0;

    HostBounce load_bounce_;
    std::unique_ptr<r3::expert_reader::LayerBuffer> ahead_[2];   /* RSC63: the bootstrap's read ahead */
    int last_ahead_ = 0;
    Buffer d_layer_tables_, d_expert_slot_;
    std::array<uint32_t, r3::moe_shm::kSmallClasses> class_rows_{};   /* enabled small-lane (pre-queued) step sizes */
    uint32_t class_count_ = 0;
    /* FULL WIDTH (RAD49, for every engine width): the helper stores each expert whole (one copy, the relayout's own form)
     * and runs one GEMM chain at the full intermediate width; behind TP the layer's consumer rank adds that row once. */
    int64_t mid_w() const { return (int64_t)shape_.intermediate; }
    uint32_t large_rows_ = 0;   /* large-lane capacity */
    uint32_t poison_ = 0;
    uint32_t chunk_helper_ = UINT32_MAX;   /* R3_MOE_WORKER_COMBINE: this helper's index for the chunk words (RAD42) */
    const int device_ = r3_serving::runner().device;
    bool trace_ = r3_serving::settings().trace > 0;   /* RAD40 stage stamps */

    // Both the plugin files and installation root are manifest-validated. The kernel libraries in selection order: the first
    // with a matching row supplies it, so an override library is listed ahead of the card's own. A lab override names one path.
    std::vector<std::string> plugin_paths() const {
        const auto& conf = r3_serving::settings();
        if (!conf.plugin.empty()) return {conf.plugin};
        std::vector<std::string> out;
        for (size_t at = 0; at < conf.plugins.size();) {
            const size_t comma = std::min(conf.plugins.find(',', at), conf.plugins.size());
            out.push_back(conf.radiance_home + "/kernels/" + conf.plugins.substr(at, comma - at));
            at = comma + 1;
        }
        return out;
    }

    /* The row the registry's ordinary selection picks for `op` at this geometry: libraries in order, then priority,
     * then each row's own constraints. Null on a miss, with the refusing constraint printed. */
    const RadKernelInfo* select_row(const char* op, const std::vector<RadParam>& params, const rad::Registry::RowFilter* accept = nullptr) {
        rad::Geometry geometry;
        for (const auto& p : params) {
            if (p.kind == RAD_P_INT) geometry.set_i(p.key, p.ival);
            else geometry.set_s(p.key, p.sval);
        }
        rad::SelectionTrace why;
        const rad::KernelRow* row = native_registry_.select(op, geometry, RAD_DOMAIN_DEVICE, &why, true, accept);
        if (!row) {
            std::fprintf(stderr, "r3_moe_worker: no %s row for %s: %s\n", op, geometry.str().c_str(), why.reason.c_str());
            return nullptr;
        }
        std::fprintf(stderr, "r3_moe_worker: %s -> %s (%s)\n", op, row->info->name, row->plugin.c_str());
        return row->info;
    }

    /* Bootstrap the common weight layout and the comparison quantizer. The
     * native lane declares its own gated operation at each execution band. */
    bool select_w4_rows() {
        const uint32_t rows = r3::moe_shm::kMaxRows;
        const std::vector<RadParam> aq = { pi("M", rows), pi("n", shape_.hidden), pi("group", kGroup), ps("dtype", "bf16") };
        const RadKernelInfo* gu = select_row("moe_gemm_q", gemm_params(rows, 2 * mid_w(), shape_.hidden, 2, "token"));
        const RadKernelInfo* dn = select_row("moe_gemm_q", gemm_params(rows, shape_.hidden, mid_w(), 1, "sorted"));
        if (gu != dn) {
            std::fprintf(stderr, "r3_moe_worker: the gate/up and down shapes resolve to different rows\n");
            return false;
        }
        moe_ = gu;
        had_quant_ = select_row("had_quant_act_fp8", aq);
        if (!moe_ || !moe_->layout || !moe_->relayout || !had_quant_) {
            std::fprintf(stderr, "r3_moe_worker: the kernel library lacks required MoE/quant rows\n");
            return false;
        }
        return true;
    }

    /* The libraries as one ordered registry set (helper_plugin_set.h): the registry loads, orders, checks and opens them, takes the
     * generic build by its marker, and closes them on any refusal. */
    bool load_plugin() {
        const auto& conf = r3_serving::settings();
        r3_serving::HelperPluginPlan plan;
        std::string why;
        if (!r3_serving::plan_helper_plugins(conf.plugin, conf.plugins, conf.radiance_home, &plan, &why) ||
            !r3_serving::load_helper_plugins(native_registry_, plan, device_, arch_, &why)) {
            std::fprintf(stderr, "r3_moe_worker: %s\n", why.c_str());
            return false;
        }
        const rad::KernelRow* ggml = r3_serving::first_layout_row(native_registry_, "moe_gemm_ggml", &moe_ggml_why_);
        moe_ggml_ = ggml ? ggml->info : nullptr;
        /* RUM26: the grouped MoE unit's launch pins are gone; the two settings stay accepted for stored manifests. */
        if (conf.moe_form != 0 || conf.handoff.moe_down_tile != 1)
            std::fprintf(stderr, "r3_moe_worker: moe_form and moe_down_tile are no longer used (stated %u and %u)\n",
                         conf.moe_form, conf.handoff.moe_down_tile);
        return true;
    }

    static size_t arena_round(int64_t n) { return r3::weight_footprint::arena_round(n); }

    /* The resident bytes of an expert matrix: the layout's answer taken once by prime_weight_layout (which runs before any slot is
     * costed, planned or loaded); refused before that and for a matrix of another shape. */
    bool stored_bytes(const RadFileEntry* e, bool gate_up, int64_t* code, int64_t* scale) const {
        if (!e) return false;
        int64_t nr = 1, nc = 1;
        rad_enc_view(e->rank, e->shape, &nr, &nc);
        return footprint_.sizes(gate_up, nr, nc, code, scale);
    }

    uint64_t slot_cost(uint32_t l, uint32_t e) const {
        int64_t cb[2] = {0, 0}, sb[2] = {0, 0};
        for (uint32_t weight = 0; weight < 2; ++weight)
            if (!stored_bytes(model_.weight(l, e, weight), weight == 0, &cb[weight], &sb[weight]) || cb[weight] <= 0 || sb[weight] < 0)
                return 0;
        return r3::weight_footprint::Footprint::slot_bytes(cb[0], sb[0], cb[1], sb[1]);
    }
    void* arena_take(size_t n) {
        const size_t r = arena_round((int64_t)n);
        if (!loading_base_ || loading_used_ > loading_size_ ||
            r > loading_size_ - loading_used_) {
            std::fprintf(stderr, "r3_moe_worker: resident expert slot overflow\n");
            return nullptr;
        }
        void* p = loading_base_ + loading_used_;
        loading_used_ += r;
        return p;
    }

    void* alloc_persistent(size_t n) {
        void* p = nullptr;
        if (!hip_ok(hipMalloc(&p, n ? n : 16), "hipMalloc resident expert")) return nullptr;
        persistent_.push_back(p);
        return p;
    }

    bool canonical_pair(const RadFileEntry* e, const char* role0, int level0,
                        const char* role1, int level1,
                        std::array<int,2>* sel, std::array<RadTensor,2>* out) const {
        const RadEncoding* enc = model_.encoding(e);
        int s[2] = {-1, -1};
        s[0] = level0 >= 0 ? rad_enc_find_level(enc, role0, level0) : rad_enc_find(enc, role0);
        s[1] = level1 >= 0 ? rad_enc_find_level(enc, role1, level1) : rad_enc_find(enc, role1);
        if (s[0] < 0 || s[1] < 0) return false;
        int64_t rows = 1, cols = 1;
        rad_enc_view(e->rank, e->shape, &rows, &cols);
        for (int i = 0; i < 2; ++i) {
            const RadEncPlane& ep = enc->plane[s[i]];
            int64_t pr = 0, pc = 0;
            rad_enc_plane_dims(&ep, rows, cols, &pr, &pc);
            const RadFilePlane* fp = model_.plane(e, s[i]);
            (*sel)[i] = s[i];
            (*out)[i] = tensor(nullptr, ep.dtype, {pr, pc});
        }
        return true;
    }

    std::vector<RadParam> layout_params(const RadFileEntry* e, bool gate_up) const {
        int64_t nr = 1, nc = 1;
        rad_enc_view(e->rank, e->shape, &nr, &nc);
        return layout_row_params(row_shape(), nr, nc, gate_up);
    }
    /* The negotiated shape and the form the registry is asked about (moe_row_params.h). */
    RowShape row_shape() const { return {shape_, kGroup, dtype_, int8_pair()}; }

    bool plan_weight(const RadFileEntry* e, bool gate_up, WeightPlan* out) {
        if (!e || !out || e->enc >= model_.h->enc_count) return false;
        const RadEncoding* enc = model_.encoding(e);
        if (!enc || !rad_enc_valid(enc)) return false;
        if (weight_format_ == MOE_FMT_MXFP4_UP) {
            MoeExpertDesc desc{};
            if (!bc::experts::describe_expert(model_, e->layer, e->expert, &desc) ||
                desc.weight.format != weight_format_ || e->slot != (gate_up ? 0 : 1)) return false;
            const auto nr = e->shape[0], nc = e->shape[1];
            out->code_sel = {0, -1};
            out->scale_sel = {1, -1};
            out->code_planes[0] = tensor(nullptr, RAD_FP4E2M1, {nr, nc});
            out->scale_planes[0] = tensor(nullptr, RAD_E8M0, {nr, nc/32});
            out->code.bytes = model_.plane(e, 0)->bytes;
            out->scale.bytes = model_.plane(e, 1)->bytes;
            out->code.dtype = RAD_FP4E2M1;
            out->scale.dtype = RAD_E8M0;
            return true;
        }
        out->params = layout_params(e, gate_up);
        if (weight_format_ == MOE_FMT_IQ2_XXS) {
            out->params.push_back(ps("type", ""));
            // Exact type comes from the descriptor, not a codes-width heuristic.
            MoeExpertDesc desc{};
            if (!bc::experts::describe_expert(model_, e->layer, e->expert, &desc)) return false;
            out->params.back() = ps("type", "iq2_xxs");
            for (uint32_t i = 0; i < enc->n_planes; ++i) {
                out->native_sel.push_back(int(i));
                RadTensor t{};
                int64_t nr = 0, nc = 0, pr = 0, pc = 0;
                rad_enc_view(e->rank, e->shape, &nr, &nc);
                rad_enc_plane_dims(&enc->plane[i], nr, nc, &pr, &pc);
                t = tensor(nullptr, enc->plane[i].dtype, {pr, pc});
                out->native_planes.push_back(t);
            }
            return moe_ggml_->layout(out->params.data(), int(out->params.size()), 1, enc,
                out->native_sel.data(), out->native_planes.data(), int(enc->n_planes), &out->code) == RAD_OK;
        }
        if (weight_format_ == MOE_FMT_IQR) {
            if (!iqr_planes(e, out)) return false;
            const int f0 = moe_->layout(out->params.data(), (int)out->params.size(), 2, enc, out->native_sel.data(),
                                        out->native_planes.data(), (int)out->native_sel.size(), &out->code);
            const int f1 = moe_->layout(out->params.data(), (int)out->params.size(), 3, enc, out->native_scale_sel.data(),
                                        out->native_scale_planes.data(), (int)out->native_scale_sel.size(), &out->scale);
            return f0 == RAD_OK && f1 == RAD_OK && out->code.bytes > 0 && out->scale.bytes > 0;
        }
        if (weight_format_ == MOE_FMT_IQ8R) {   // Native identity planes and one bf16 scale plane, in the layout the kernel reads
            const int c = rad_enc_find(enc, "codes"), sc = rad_enc_find_level(enc, "scale", 0);
            if (c < 0 || sc < 0) return false;
            /* the identity layout is right only if the planes ARE the kernel's: int8 codes one byte a weight, a bf16 scale a 128 columns,
             * the fwht128 transform, nothing else (no zero point, table or second scale level) */
            if (enc->n_planes != 2 || enc->plane[c].dtype != RAD_I8 || enc->plane[c].block[0] != 1 ||
                enc->plane[c].block[1] != 1 || enc->plane[sc].dtype != RAD_BF16 ||
                enc->plane[sc].kind != RAD_PLANE_TILED || enc->plane[sc].block[0] != 1 ||
                enc->plane[sc].block[1] != 128 || std::strcmp(enc->transform, "fwht128") != 0) return false;
            int64_t rows = 1, cols = 1;
            rad_enc_view(e->rank, e->shape, &rows, &cols);
            int64_t pr = 0, pc = 0;
            rad_enc_plane_dims(&enc->plane[c], rows, cols, &pr, &pc);
            out->code_sel = {c, -1};
            out->code_planes[0] = tensor(nullptr, enc->plane[c].dtype, {pr, pc});
            rad_enc_plane_dims(&enc->plane[sc], rows, cols, &pr, &pc);
            out->scale_sel = {sc, -1};
            out->scale_planes[0] = tensor(nullptr, enc->plane[sc].dtype, {pr, pc});
            /* The row-major hook checks the planes and then answers RAD_E_UNSUPPORTED on purpose: the kernel reads the
             * checkpoint's own bytes, so there is no layout to compute. Any other answer is a refusal. */
            const int f0 = moe_->layout(out->params.data(), (int)out->params.size(), 2, enc, out->code_sel.data(),
                                        out->code_planes.data(), 1, &out->code);
            const int f1 = moe_->layout(out->params.data(), (int)out->params.size(), 3, enc, out->scale_sel.data(),
                                        out->scale_planes.data(), 1, &out->scale);
            if ((f0 != RAD_OK && f0 != RAD_E_UNSUPPORTED) || (f1 != RAD_OK && f1 != RAD_E_UNSUPPORTED)) return false;
            auto as_stored = [&](RadLayout* l, const RadTensor& pl) {
                std::memset(l, 0, sizeof *l);
                l->dtype = pl.dtype;
                l->rank = 2;
                l->shape[0] = pl.shape[0];
                l->shape[1] = pl.shape[1];
                l->align = 16;
                l->bytes = pl.shape[0] * rad_enc_row_bytes(pl.dtype, pl.shape[1]);
            };
            if (f0 == RAD_E_UNSUPPORTED) as_stored(&out->code, out->code_planes[0]);
            if (f1 == RAD_E_UNSUPPORTED) as_stored(&out->scale, out->scale_planes[0]);
            return out->code.bytes > 0 && out->scale.bytes > 0;
        }
        if (!canonical_pair(e, "codes", -1, "table", -1, &out->code_sel, &out->code_planes) ||
            !canonical_pair(e, "scale", 0, "scale", 1, &out->scale_sel, &out->scale_planes))
            return false;
        const int rc0 = moe_->layout(out->params.data(), (int)out->params.size(), 2, enc,
                                     out->code_sel.data(), out->code_planes.data(), 2, &out->code);
        const int rc1 = moe_->layout(out->params.data(), (int)out->params.size(), 3, enc,
                                     out->scale_sel.data(), out->scale_planes.data(), 2, &out->scale);
        return rc0 == RAD_OK && rc1 == RAD_OK && out->code.bytes > 0 && out->scale.bytes > 0;
    }

    bool load_plane_data(const RadFileEntry* e, int sel, RadTensor* t, std::vector<uint8_t>* out) {
        if (!e || !t || !out || sel < 0 || (uint32_t)sel >= e->n_planes) return false;
        const RadFilePlane* fp = model_.plane(e, sel);
        out->resize((size_t)fp->bytes);
        r3::bootstrap_timing::Scope read_span(boot_timer_, r3::bootstrap_timing::Stage::Read, fp->bytes);
        for (const auto& b : ahead_)
            if (const uint8_t* got = b ? b->find(fp->offset, fp->bytes) : nullptr) {
                std::memcpy(out->data(), got, out->size());
                t->data = out->data();
                return true;
            }
        size_t done = 0;
        while (done < out->size()) {
            const size_t n = std::min(load_bounce_.bytes, out->size() - done);
            if (!model_.pread_full(fp->offset + done, load_bounce_.p, n)) return false;
            std::memcpy(out->data() + done, load_bounce_.p, n);
            done += n;
        }
        t->data = out->data();
        return true;
    }

    bool transfer_plane(void* dst, const void* src, size_t bytes, const char* label) {
        if (!staging_upload_) {
            r3::bootstrap_timing::Scope h2d_span(boot_timer_, r3::bootstrap_timing::Stage::H2D, bytes);
            return hip_ok(hipMemcpy(dst, src, bytes, hipMemcpyHostToDevice),label);
        }
        // Device pointers are opaque host addresses. Compare integer offsets,
        // not C++ pointers from unrelated virtual address spaces.
        const uintptr_t base=reinterpret_cast<uintptr_t>(loading_base_);
        const uintptr_t address=reinterpret_cast<uintptr_t>(dst);
        if (!move_host_ || !loading_base_ || address<base ||
            address-base>loading_size_ ||
            bytes>loading_size_-(address-base)) return false;
        std::memcpy(move_host_+(address-base),src,bytes);
        return true;
    }
    bool upload_weight(const RadFileEntry* e, bool gate_up, StoredWeight* out) {
        WeightPlan p;
        if (!plan_weight(e, gate_up, &p)) {
            std::fprintf(stderr, "r3_moe_worker: expert weight is not %s-compatible\n", dtype_);
            return false;
        }
        int64_t nr = 1, nc = 1;
        rad_enc_view(e->rank, e->shape, &nr, &nc);
        if (weight_format_ == MOE_FMT_IQ2_XXS) {
            std::vector<std::vector<uint8_t>> storage(p.native_planes.size());
            for (size_t i = 0; i < storage.size(); ++i)
                if (!load_plane_data(e, int(i), &p.native_planes[i], &storage[i])) return false;
            std::vector<uint8_t> packed(size_t(p.code.bytes));
            if (moe_ggml_->relayout(p.params.data(), int(p.params.size()), 1, model_.encoding(e),
                    p.native_sel.data(), p.native_planes.data(), int(p.native_planes.size()),
                    packed.data(), p.code.bytes) != RAD_OK) return false;
            out->code = arena_take(packed.size());
            out->scale = nullptr;
            out->code_dtype = p.code.dtype;
            out->scale_dtype = 0;
            out->code_bytes = p.code.bytes;
            out->scale_bytes = 0;
            return out->code && transfer_plane(out->code, packed.data(), packed.size(), "upload native expert blocks");
        }
        if (weight_format_ == MOE_FMT_IQR) {
            /* The row's own relayout builds both operands from the container's planes; their sizes are the row's layout bytes. */
            std::vector<std::vector<uint8_t>> code_src(p.native_planes.size()), scale_src(p.native_scale_planes.size());
            for (size_t i = 0; i < code_src.size(); ++i)
                if (!load_plane_data(e, p.native_sel[i], &p.native_planes[i], &code_src[i])) {
                    std::fprintf(stderr, "r3_moe_worker: pread expert plane failed\n");
                    return false;
                }
            for (size_t i = 0; i < scale_src.size(); ++i)
                if (!load_plane_data(e, p.native_scale_sel[i], &p.native_scale_planes[i], &scale_src[i])) {
                    std::fprintf(stderr, "r3_moe_worker: pread expert plane failed\n");
                    return false;
                }
            int64_t cb = 0, sb = 0;
            if (!stored_bytes(e, gate_up, &cb, &sb) || p.code.bytes != cb || p.scale.bytes != sb) {
                std::fprintf(stderr, "r3_moe_worker: unexpected IQR layout bytes for %s\n", gate_up ? "gate/up" : "down");
                return false;
            }
            std::vector<uint8_t> code((size_t)cb), scale((size_t)sb);
            bool relaid;
            {
                r3::bootstrap_timing::Scope relayout_span(boot_timer_, r3::bootstrap_timing::Stage::Relayout, uint64_t(cb) + uint64_t(sb));
                relaid = moe_->relayout(p.params.data(), (int)p.params.size(), 2, model_.encoding(e), p.native_sel.data(),
                                        p.native_planes.data(), (int)p.native_sel.size(), code.data(), cb) == RAD_OK &&
                         moe_->relayout(p.params.data(), (int)p.params.size(), 3, model_.encoding(e), p.native_scale_sel.data(),
                                        p.native_scale_planes.data(), (int)p.native_scale_sel.size(), scale.data(), sb) == RAD_OK;
            }
            if (!relaid) {
                std::fprintf(stderr, "r3_moe_worker: the IQR row refused expert relayout\n");
                return false;
            }
            StoredWeight& w = *out;
            w.code = arena_take(code.size());
            w.scale = arena_take(scale.size());
            if (!w.code || !w.scale ||
                !transfer_plane(w.code, code.data(), code.size(), "upload expert codes") ||
                !transfer_plane(w.scale, scale.data(), scale.size(), "upload expert scales"))
                return false;
            w.code_dtype = p.code.dtype;
            w.scale_dtype = p.scale.dtype;
            w.code_bytes = cb;
            w.scale_bytes = sb;
            uint32_t& cd = gate_up ? gu_code_dtype_ : dn_code_dtype_;
            uint32_t& sd = gate_up ? gu_scale_dtype_ : dn_scale_dtype_;
            if ((cd && cd != w.code_dtype) || (sd && sd != w.scale_dtype)) {
                std::fprintf(stderr, "r3_moe_worker: owned expert stored layouts disagree\n");
                return false;
            }
            cd = w.code_dtype;
            sd = w.scale_dtype;
            return true;
        }
        if (weight_format_ == MOE_FMT_IQ8R || weight_format_ == MOE_FMT_MXFP4_UP) {
            /* The scales are uploaded as stored. So are the codes where the row's hook answers row-major (no layout tag); a row
             * with a stored form of its own (libr3d-bc's tiled codes) places them first. */
            std::vector<uint8_t> code, scale;
            RadTensor ct = p.code_planes[0], st = p.scale_planes[0];
            if (!load_plane_data(e, p.code_sel[0], &ct, &code) || !load_plane_data(e, p.scale_sel[0], &st, &scale)) {
                std::fprintf(stderr, "r3_moe_worker: pread expert plane failed\n");
                return false;
            }
            if (p.code.tag) {
                std::vector<uint8_t> placed((size_t)p.code.bytes);
                if (!moe_->relayout ||
                    moe_->relayout(p.params.data(), (int)p.params.size(), 2, model_.encoding(e), p.code_sel.data(), &ct, 1,
                                   placed.data(), p.code.bytes) != RAD_OK) {
                    std::fprintf(stderr, "r3_moe_worker: the IQ8R row refused expert relayout\n");
                    return false;
                }
                code.swap(placed);
            }
            int64_t cb = 0, sb = 0;
            if (!stored_bytes(e, gate_up, &cb, &sb) || (int64_t)code.size() != cb || (int64_t)scale.size() != sb ||
                p.code.bytes != cb || p.scale.bytes != sb) {
                std::fprintf(stderr, "r3_moe_worker: unexpected native plane geometry for %s\n", gate_up ? "gate/up" : "down");
                return false;
            }
            StoredWeight& w = *out;
            w.code = arena_take(code.size());
            w.scale = arena_take(scale.size());
            if (!w.code || !w.scale ||
                !transfer_plane(w.code, code.data(), code.size(), "upload expert codes") ||
                !transfer_plane(w.scale, scale.data(), scale.size(), "upload expert scales"))
                return false;
            w.code_dtype = p.code.dtype;
            w.scale_dtype = p.scale.dtype;
            w.code_bytes = cb;
            w.scale_bytes = sb;
            uint32_t& cd = gate_up ? gu_code_dtype_ : dn_code_dtype_;
            uint32_t& sd = gate_up ? gu_scale_dtype_ : dn_scale_dtype_;
            if ((cd && cd != w.code_dtype) || (sd && sd != w.scale_dtype)) {
                std::fprintf(stderr, "r3_moe_worker: owned expert stored layouts disagree\n");
                return false;
            }
            cd = w.code_dtype;
            sd = w.scale_dtype;
            return true;
        }
        if (p.code.bytes != nr * nc / 2 || p.scale.bytes != nr * (nc / 64)) {
            std::fprintf(stderr, "r3_moe_worker: unexpected %s relayout geometry\n",
                         gate_up ? "gate/up" : "down");
            return false;
        }

        std::array<std::vector<uint8_t>, 2> code_src, scale_src;
        auto code_planes = p.code_planes;
        auto scale_planes = p.scale_planes;
        for (int i = 0; i < 2; ++i) {
            if (!load_plane_data(e, p.code_sel[i], &code_planes[i], &code_src[i]) ||
                !load_plane_data(e, p.scale_sel[i], &scale_planes[i], &scale_src[i])) {
                std::fprintf(stderr, "r3_moe_worker: pread expert plane failed\n");
                return false;
            }
        }
        const RadEncoding* enc = model_.encoding(e);
        std::vector<uint8_t> full_code((size_t)p.code.bytes);
        std::vector<uint8_t> full_scale((size_t)p.scale.bytes);
        bool relaid;
        {
            r3::bootstrap_timing::Scope relayout_span(boot_timer_, r3::bootstrap_timing::Stage::Relayout,
                                                      uint64_t(p.code.bytes) + uint64_t(p.scale.bytes));
            relaid = moe_->relayout(p.params.data(), (int)p.params.size(), 2, enc,
                                    p.code_sel.data(), code_planes.data(), 2,
                                    full_code.data(), p.code.bytes) == RAD_OK &&
                     moe_->relayout(p.params.data(), (int)p.params.size(), 3, enc,
                                    p.scale_sel.data(), scale_planes.data(), 2,
                                    full_scale.data(), p.scale.bytes) == RAD_OK;
        }
        if (!relaid) {
            std::fprintf(stderr, "r3_moe_worker: libr4d refused expert relayout\n");
            return false;
        }

        /* The relayout's own form IS the stored form: full width (RAD49), no TP slice is cut out of it. */
        int64_t cb = 0, sb = 0;
        if (!stored_bytes(e, gate_up, &cb, &sb) || (int64_t)full_code.size() != cb || (int64_t)full_scale.size() != sb)
            return false;
        StoredWeight& w = *out;
        w.code = arena_take(full_code.size());
        w.scale = arena_take(full_scale.size());
        if (!w.code || !w.scale ||
            !transfer_plane(w.code, full_code.data(), full_code.size(), "upload expert codes") ||
            !transfer_plane(w.scale, full_scale.data(), full_scale.size(), "upload expert scales"))
            return false;
        w.code_dtype = p.code.dtype;
        w.scale_dtype = p.scale.dtype;
        w.code_bytes = cb;
        w.scale_bytes = sb;
        uint32_t& cd = gate_up ? gu_code_dtype_ : dn_code_dtype_;
        uint32_t& sd = gate_up ? gu_scale_dtype_ : dn_scale_dtype_;
        if ((cd && cd != w.code_dtype) || (sd && sd != w.scale_dtype)) {
            std::fprintf(stderr, "r3_moe_worker: owned expert stored layouts disagree\n");
            return false;
        }
        cd = w.code_dtype;
        sd = w.scale_dtype;
        return true;
    }

    bool build_one_table(const std::vector<void*>& host, void** dev) {
        if (!*dev) *dev = alloc_persistent(host.size() * sizeof(void*));
        return *dev && hip_ok(hipMemcpy(*dev, host.data(), host.size() * sizeof(void*),
                                        hipMemcpyHostToDevice), "upload expert pointer table");
    }

    bool build_layer_table(uint32_t l, const int32_t* slot_of_expert, uint32_t generation) {
        using namespace r3::moe_shm;
        if (l >= model_.layers || !slot_of_expert ||
            generation >= r3::worker_tables::kGenerations) return false;
        const size_t nclass = experts() / 2;
        std::vector<uint16_t> slot_map(experts(), 0);
        std::fill(slot_map.begin(), slot_map.end(), (uint16_t)0xffffu);
        for (uint32_t e = 0; e < experts(); ++e) {
            const int32_t es = slot_of_expert[e];
            if (es >= 0) slot_map[e] = (uint16_t)es;
        }

        auto& views = native_views_[r3::worker_tables::table_index(generation,l,model_.layers)];
        views.assign(experts(), Expert{});
        for (uint32_t e = 0; e < experts(); ++e)
            if (slot_of_expert[e] >= 0) views[e] = experts_[size_t(l) * experts() + e];
        LayerTables& lt = tables_[r3::worker_tables::table_index(generation,l,model_.layers)];
        lt.gu_code_dtype = gu_code_dtype_; lt.gu_scale_dtype = gu_scale_dtype_;
        lt.dn_code_dtype = dn_code_dtype_; lt.dn_scale_dtype = dn_scale_dtype_;
        for (uint32_t parity = 0; parity < 2; ++parity) {
            std::vector<void*> guc(nclass, nullptr), gus(nclass, nullptr);
            std::vector<void*> dnc(nclass, nullptr), dns(nclass, nullptr);
            for (uint32_t e = 0; e < experts(); ++e) {
                const int32_t es = slot_of_expert[e];
                if (es < 0 || ((uint32_t)es & 1u) != parity) continue;
                const Expert& x = experts_[(size_t)l * experts() + e];
                if (!x.live) continue;
                const size_t ix = (size_t)es / 2;
                guc[ix] = x.gu.code; gus[ix] = x.gu.scale;
                dnc[ix] = x.dn.code; dns[ix] = x.dn.scale;
            }
            if (!build_one_table(guc, &lt.gu_code[parity]) ||
                !build_one_table(gus, &lt.gu_scale[parity]) ||
                !build_one_table(dnc, &lt.dn_code[parity]) ||
                !build_one_table(dns, &lt.dn_scale[parity]))
                return false;
        }

        const size_t slot_off = (size_t)l * experts() * sizeof(uint16_t);
        if (generation==0 && !layer_loaded_[l] &&
            !hip_ok(hipMemcpy(static_cast<uint8_t*>(d_expert_slot_.p) + slot_off,
                              slot_map.data(),slot_map.size()*sizeof(uint16_t),
                              hipMemcpyHostToDevice),
                    "upload immutable runtime expert slot map"))
            return false;

        DeviceLayerTables dt{};
        for (uint32_t parity = 0; parity < 2; ++parity) {
            dt.gu_code[parity] = lt.gu_code[parity];
            dt.gu_scale[parity] = lt.gu_scale[parity];
            dt.dn_code[parity] = lt.dn_code[parity];
            dt.dn_scale[parity] = lt.dn_scale[parity];
        }
        dt.expert_slot = static_cast<const uint16_t*>(d_expert_slot_.p) +
            size_t(l)*experts();
        return hip_ok(hipMemcpy(static_cast<uint8_t*>(d_layer_tables_.p) +
                                    r3::worker_tables::table_index(generation, l, model_.layers) *
                                        sizeof(DeviceLayerTables),
                                &dt, sizeof(dt), hipMemcpyHostToDevice),
                      "upload immutable generation layer table");
    }

    bool owns(uint32_t layer, uint32_t expert) const {
        return layer < model_.layers && expert < experts() &&
               experts_[(size_t)layer * experts() + expert].live;
    }

    /* The scale table of a weight of logical dims [n, k]: W4 has one E4M3 scale per 64 columns of every row. */
    RadTensor table_scale_tensor(void* table, uint32_t dtype, int64_t n, int64_t k) const {
        return table_tensor(table, dtype, n, k / 64);
    }
    RadTensor table_tensor(void* table, uint32_t dtype, int64_t n, int64_t k) const {
        RadTensor t = tensor(table, dtype, {experts() / 2, n, k});
        t.stride[0] = 0; /* ABI table form: data points to a device array of per-entry pointers. */
        return t;
    }

    std::vector<RadParam> gemm_params(uint32_t rows, int64_t n, int64_t k,
                                      int64_t parts, const char* order,
                                      int64_t n_odd = -1, int64_t k_odd = -1) const {
        return gemm_row_params(row_shape(), rows, n, k, parts, order, n_odd, k_odd);
    }

    int launch_on(const RadKernelInfo* r, std::vector<RadTensor> ts, std::vector<RadParam> ps,
                  hipStream_t stream, Buffer& scratch) {
        if (!r || !r->launch) return RAD_E_UNSUPPORTED;
        RadArgs a{};
        a.t = ts.data(); a.n_t = (int)ts.size();
        a.p = ps.data(); a.n_p = (int)ps.size();
        a.rank = 0; a.world_size = 1;
        if (r->scratch) {
            const int64_t need = r->scratch(&a);
            if (need < 0 || !scratch.ensure((size_t)std::max<int64_t>(need, 1))) return RAD_E_STATE;
            a.scratch = scratch.p; a.scratch_bytes = (int64_t)scratch.bytes;
        }
        const int rc = r->launch(&a, (RadStream)stream);
        if (rc != RAD_OK)
            std::fprintf(stderr, "r3_moe_worker: libr4d %s launch rc=%d\n", r->name, rc);
        return rc;
    }

};

} // namespace r3_moe_gpu
