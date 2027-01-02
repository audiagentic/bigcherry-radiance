#pragma once
#include "build/rad_build.h"
#include "runtime/ctx.h"
#include "runtime/residency.h"
#include <arch/rad_block_moe_q.h>
#include "moe_backend.h"
#include "moe_remote_shm.h"
#include <chrono>
#include <functional>

namespace r3 {
/* The expert form (one bit per MoeQ::Config expert_* flag, in the order of moe_shm::ExpertFormat) a helper runs a stored weight
 * format with before any engine has declared its own: the container's stored form, plain gate. The int8 forms are rotated
 * (the block refuses an unrotated int8 or IQR expert). */
inline uint32_t stored_expert_form(uint32_t weight_format) {
    using namespace r3::moe_shm;
    if (weight_format == MOE_FMT_MXFP4_UP) return (1u << kExpertMx) | (1u << kExpertMxfp4);
    return weight_format == MOE_FMT_W4NL64 ? (1u << kExpertW4) | (1u << kExpertRot) | (1u << kExpertNl) | (1u << kExpertG64)
         : weight_format == MOE_FMT_IQ8R ? (1u << kExpertI8) | (1u << kExpertRot)
         : weight_format == MOE_FMT_IQR ? (1u << kExpertIqr) | (1u << kExpertRot)
         : 1u << kExpertGgml;
}
/* Set the config's expert_* flags from a form's format bits. */
inline void set_expert_form(rad::arch::MoeQ::Config& config, uint32_t format) {
    using namespace r3::moe_shm;
    int* const field[] = { &config.expert_w4, &config.expert_mx, &config.expert_rot, &config.expert_nl,
                           &config.expert_g64, &config.expert_w5, &config.expert_w6, &config.expert_i8,
                           &config.expert_iqr, &config.expert_bf16, &config.expert_ggml,
                           &config.expert_f32_scale, &config.allow_mxfp4 };
    for (uint32_t i = 0; i < sizeof(field) / sizeof(field[0]); ++i) *field[i] = (format >> i) & 1u;
    /* expert_g64 is a count, scale groups per 128 of K, and the form carries only that there is one: every codebook format a
     * helper serves is the 64 one. */
    if (config.expert_g64) config.expert_g64 = 2;
}
/* Set what the config computes per expert between its two GEMMs from the engine's declared form. */
inline void set_expert_math(rad::arch::MoeQ::Config& config, const moe_shm::ExpertForm& form) {
    using namespace r3::moe_shm;
    const bool mx_up = (form.flags & kExpertUngated) && (form.format & (1u << kExpertMx));
    config.swiglu_limit = mx_up ? 0.0 : form.swiglu_limit;
    config.relu2_limit = mx_up ? form.swiglu_limit : 0.0;
    config.swiglu_alpha = form.swiglu_alpha;
    config.situ_gate_cap = form.situ_gate_cap;
    config.situ_up_cap = form.situ_up_cap;
    config.swiglu_step = (form.flags & kExpertStep) ? 1 : 0;
    config.situ = (form.flags & kExpertSitu) ? 1 : 0;
    config.ungated = (form.flags & kExpertUngated) ? 1 : 0;
    config.swiglu_quant = (form.flags & kExpertQuant) ? 1 : 0;
}
/* Whether a declared form is the container's stored one with the plain gate: what the lanes are prepared with before any
 * engine is up (stored_expert_form), so adopting it changes nothing. */
inline bool is_stored_form(const moe_shm::ExpertForm& form, uint32_t weight_format) {
    return form.format == stored_expert_form(weight_format) && !form.flags && form.swiglu_limit == 0 &&
           form.swiglu_alpha == 0 && form.situ_gate_cap == 0 && form.situ_up_cap == 0;
}
/* Whether a form reads the engine's int8 activation pair (codes and group scales) rather than BF16 rows: the int8 forms and IQR. */
inline bool reads_int8_pair(const rad::arch::MoeQ::Config& config) { return config.expert_i8 != 0 || config.expert_iqr != 0; }
/* Whether a form reads the engine's rotated E4M3 pair: the rotated four-bit forms. */
inline bool reads_fp8_pair(const rad::arch::MoeQ::Config& config) { return config.expert_rot != 0 && !reads_int8_pair(config); }

/* rad0111's opt-out of the block's end-of-pass routing report, where the tree has it: a config without the field leaves it alone. */
template <class C> inline auto set_report_routes(C& config, int on, int) -> decltype(config.report_routes = on, void()) { config.report_routes = on; }
template <class C> inline void set_report_routes(C&, int, long) {}

// Request-bound native expert program. Weight storage belongs to the helper;
// this object owns only its declared scratch and stream context.
class NativeHelperExecutor : public rad::Ctx, private rad::ResidencyTable {
public:
    explicit NativeHelperExecutor(int instance_slot = 0) : slot(instance_slot) {}
    ~NativeHelperExecutor() { shutdown(); }
    const int slot;   // the runner's instance slot: two runners in one process must not share per-slot state
    int declare(rad::Registry& registry, const rad::arch::Geom& geometry,
                rad::arch::MoeQ::Config config, rad::WeightSourceFn sources) {
        /* Int8 and IQR expert weights are fed the engine's rotated int8 pair, the rotated four-bit forms its rotated E4M3
         * pair; every other form reads BF16 rows. */
        pair_ = reads_int8_pair(config);
        coded_ = reads_fp8_pair(config);
        using namespace rad;
        using namespace rad::arch;
        auto g = geometry;
        const bool mx = config.expert_mx && config.ungated;
        if (config.expert_mx && (!mx || pair_ || coded_ || !config.allow_mxfp4 ||
            !(config.relu2_limit > 0) || !config.relu2_round)) return RAD_E_UNSUPPORTED;
        g.w_bf16 = !pair_ && !coded_ && !mx;
        config.ext_router = 1;
        /* The helper's per-expert counts are the lane's own (the registered route table below), and no heat engine reads the core's host bank
         * for this block: the end-of-step report would only add a copy to that bank and an event behind every request. */
        set_report_routes(config, 0, 0);
        config.n_ff_shared = 0;
        RadModelMeta meta{};
        meta.arch_id = "native_helper";
        meta.name = "native_helper";
        meta.n_layers = 1;
        meta.n_embd = g.n_embd;
        meta.n_expert = config.n_expert;
        RadBuildCtx desc{};
        desc.rank = g.rank;
        desc.world_size = g.world;
        desc.max_tok = g.max_tok;
        desc.max_seqs = g.max_seqs;
        desc.max_ctx = g.max_ctx;
        desc.scope = "";
        desc.slot_base = slot;
        Builder b(registry, meta, desc);
        b.set_sources(std::move(sources));
        Names nm;
        auto buffer = [&](const char* name, uint32_t type,
                          std::initializer_list<int64_t> shape) {
            return decl_b(&b, nm.f("helper.%s", name), type, shape, RAD_BUF_PERSIST);
        };
        const int64_t m = g.max_tok, n = config.rows, k = config.top_k;
        const int64_t d = g.n_embd, f = config.n_ff_exp, e = config.n_expert;
        MoeQ::Wire w{};
        w.h.x = buffer("result", RAD_BF16, {m, d});
        if (mx) {
            if (d % RAD_MX_GROUP || f % RAD_MX_GROUP) return RAD_E_SHAPE;
            w.h.q = buffer("latent.q", RAD_F8E4M3, {m, d});
            w.h.s = buffer("latent.s", RAD_F32, {m, d / RAD_MX_GROUP});
            w.h.group = RAD_MX_GROUP;
            w.h.ue8m0 = true;
            RAD_ARCH_TRY(latent_.declare(&b, g, w.h, d));
        }
        if (pair_) {   /* the engine publishes this native pair without conversion */
            w.h.q = buffer("input.q", RAD_F8E4M3, {m, d});
            w.h.s = buffer("input.s", RAD_F32, {m, d / RAD_SCALE_GROUP});
            w.hr.q8 = buffer("input.i8", RAD_I8, {m, d});
            w.hr.s8 = w.h.s;
            w.hr.q8_fed = w.hr.q8_rot = true;
            block_.hr_in = true;
        }
        if (coded_) {
            /* The rotated pair is the one the engine publishes, so it is also the block's own: only the routed gate_up reads it. */
            w.h.q = w.hr.q = buffer("input.q", RAD_F8E4M3, {m, d});
            w.h.s = w.hr.s = buffer("input.s", RAD_F32, {m, d / RAD_SCALE_GROUP});
            block_.hr_in = true;
        }
        w.ids = buffer("ids", RAD_I32, {m, k});
        w.ew = buffer("weights", RAD_F32, {m, k});
        w.eoff = buffer("offsets", RAD_I32, {e + 1});
        /* The core's routing table (rad_route_table), one row for this block's one layer: the block's counts are then the core's row and
         * its end-of-pass routing report copies nothing. Without it the report is a recorded copy dispatch every request. */
        w.ecnt = buffer("counts", RAD_I32, {1, e});
        w.ecnt_pitch = e;
        if (int rt = rad_route_table(&b, w.ecnt); rt != RAD_OK) return rt;
        w.sorted = buffer("sorted", RAD_I32, {n * k});
        w.egu = buffer("gate_up", RAD_BF16, {n * k, config.ungated ? f : 2 * f});
        w.eff.x = buffer("gated", RAD_BF16, {n * k, f});
        if (mx) {
            w.eff.q = buffer("relu2.q", RAD_F8E4M3, {n * k, f});
            w.eff.s = buffer("relu2.s", RAD_F32, {n * k, f / RAD_MX_GROUP});
            w.eff.group = RAD_MX_GROUP;
            w.eff.ue8m0 = true;
        }
        if (pair_) {
            w.eff.q8 = buffer("gated.q", RAD_I8, {n * k, f});
            w.eff.s8 = buffer("gated.s", RAD_F32, {n * k, f / RAD_SCALE_GROUP});
            w.eff.q8_fed = w.eff.q8_rot = true;
        }
        if (coded_) {
            w.eff.q = buffer("gated.q", RAD_F8E4M3, {n * k, f});
            w.eff.s = buffer("gated.s", RAD_F32, {n * k, f / RAD_SCALE_GROUP});
        }
        w.edn = buffer("down", RAD_BF16, {n * k, d});
        MoeQ::Src src{};
        src.cfg = config;
        src.experts = "helper";
        int rc = block_.declare(&b, nm, g, 0, w, src, false, false, kArNone, false);
        if (rc == RAD_OK) rc = b.finish();
        for (const auto& error : b.errors()) errors_.push_back(error);
        if (rc != RAD_OK) return rc;
        /* One workgroup's sort serves the small lanes: no protected experts, no inverse table, the experts and slots it holds. */
#if R3MOE_NATIVE_PREQUEUE
        ext_scatter_ = block_.prot.empty() && !block_.scatter_inv && config.n_expert <= 512 &&
                       int64_t(config.rows) * config.top_k <= 256;
#endif
        n_expert_ = int(config.n_expert);
        // A host row is not an executable device declaration. Refuse before
        // reserving the native arena if any required band lacks a device row.
        for (size_t op = 1; op < b.program().ops.size(); ++op) {
            const auto& info = b.program().ops[op];
            for (const auto& band : info.bands) {
                const auto& row = band.dom[RAD_DOMAIN_DEVICE];
                if (!row.row || !row.row->info)
                    errors_.push_back(info.op + " M<=" + std::to_string(band.hi) + ": " +
                                      band.miss[RAD_DOMAIN_DEVICE]);
            }
        }
        if (!errors_.empty()) return RAD_E_NOKERNEL;
        program_ = std::move(b.program());
        registry_ = &registry;
        return RAD_OK;
    }
    // Reserve the native arena and pointer tables before expert selection.
    // Residency supplies weight views only when a request binds its generation.
    int prepare(RadStream stream, int device, bool small_lane) {
        rad::CtxDesc d{};
        d.program = &program_;
        d.registry = registry_;
        d.stream = stream;
        d.device = device;
        d.slot = slot;
        d.arch_step = step;
        d.residency = this;
#if R3MOE_NATIVE_PREQUEUE
        // Shape-keyed native graph passes permit the queued M16 row class.
        d.record_passes = (pair_ || coded_) && small_lane;
#else
        d.record_passes = false;
        (void)small_lane;
#endif

        slots_.resize(program_.weights.size());
        int rc = rad::Ctx::init(d);
        for (size_t op = 1; rc == RAD_OK && op < program_.ops.size(); ++op)
            rc = set_op_domain((rad_op)op, RAD_DOMAIN_DEVICE);
        return rc;
    }
    struct Request {
        int rows;
        uint64_t sequence;
        const int32_t* ids;
        const float* weights;
        const void* activations;   /* BF16 rows, or a pair's codes */
        const float* scales;       /* a pair's scales; otherwise null */
        uint16_t* result;          /* null: the caller takes result_rows() itself */
    };
#if R3MOE_NATIVE_PREQUEUE
    // Device-side mailbox staging writes the native MoeQ inputs directly;
    // expert arithmetic and shape selection still use the native registry.
    struct PairInputs { int32_t* ids; float* weights; void* codes; float* scales; };
    PairInputs pair_inputs() {
        if (!pair_ && !coded_) return {};
        const auto& w = block_.w;
        /* The int8 and the E4M3 pair have one layout: a byte a column and a F32 scale a group. */
        return {static_cast<int32_t*>(buf_ptr(w.ids)), static_cast<float*>(buf_ptr(w.ew)),
                buf_ptr(pair_ ? w.hr.q8 : w.hr.q), static_cast<float*>(buf_ptr(pair_ ? w.hr.s8 : w.hr.s))};
    }
    int issue_prepared(int rows, uint64_t sequence) {
        const int threaded = bind_thread();
        if (threaded != RAD_OK) return threaded;
        if ((!pair_ && !coded_) || rows <= 0 || rows > block_.g.max_tok || !sequence) return RAD_E_INVAL;
        RadBatch batch{};
        batch.n_tok = rows;
        batch.n_seq = 1;
        batch.step = sequence;
        batch.phase = rows == 1 ? RAD_PHASE_DECODE : RAD_PHASE_PREFILL;
        return run_step(&batch);
    }
    bool expert_plane(rad_weight handle, uint32_t& expert, uint32_t& plane) const {
        for (int i = 0; i < block_.c.n_expert; ++i) {
            const rad_weight weights[] = {block_.w_gu[i], block_.w_gus[i], block_.w_dn[i], block_.w_dns[i]};
            for (uint32_t j = 0; j < 4; ++j)
                if (weights[j] && weights[j] == handle) {
                    expert = uint32_t(i);
                    plane = j;
                    return true;
                }
        }
        return false;
    }
#endif
    /* Where the block reads its routing sort from when ext_scatter(): null otherwise. */
    struct SortOutputs { int32_t* sorted; int32_t* offsets; int32_t* counts; uint32_t experts; };
    bool ext_scatter() const { return ext_scatter_; }
    SortOutputs sort_outputs() {
        if (!ext_scatter_) return {};
        const auto& w = block_.w;
        return {static_cast<int32_t*>(buf_ptr(w.sorted)), static_cast<int32_t*>(buf_ptr(w.eoff)),
                static_cast<int32_t*>(buf_ptr(w.ecnt)), uint32_t(n_expert_)};
    }
    /* Launches the sort for a request whose ids the caller copied in (the unqueued path): set where the lane's kernels are visible. */
    std::function<int(const int32_t* ids, const SortOutputs& out, uint32_t slots)> sort_launcher;
    /* The program's output rows, device memory. */
    const uint16_t* result_rows() { return static_cast<const uint16_t*>(buf_ptr(block_.w.h.x)); }
    // Enqueue native copies and expert work on the native stream. Request
    // storage and borrowed weights live through the stream completion event.
    // marks, when given, takes the host time after the input copies were queued and after the step was encoded.
    int enqueue(const Request& request, std::chrono::steady_clock::time_point* marks = nullptr) {
        const int threaded = bind_thread();
        if (threaded != RAD_OK) return threaded;
        const auto& w = block_.w;
        if (request.rows <= 0 || request.rows > block_.g.max_tok ||
            !request.ids || !request.weights || !request.activations ||
            ((pair_ || coded_) && !request.scales)) return RAD_E_INVAL;
        auto copy = [&](rad_buf b, const void* src, int64_t bytes) {
            return rad_memcpy_async(buf_ptr(b), src, bytes, stream());
        };
        const int64_t m = request.rows, d = block_.g.n_embd;
        int rc = copy(w.ids, request.ids, m * block_.c.top_k * sizeof(int32_t));
        if (rc == RAD_OK) rc = copy(w.ew, request.weights, m * block_.c.top_k * sizeof(float));
        if (rc == RAD_OK && pair_) rc = copy(w.hr.q8, request.activations, m * d);
        if (rc == RAD_OK && pair_)
            rc = copy(w.hr.s8, request.scales, m * (d / rad::arch::RAD_SCALE_GROUP) * sizeof(float));
        if (rc == RAD_OK && coded_) rc = copy(w.hr.q, request.activations, m * d);
        if (rc == RAD_OK && coded_)
            rc = copy(w.hr.s, request.scales, m * (d / rad::arch::RAD_SCALE_GROUP) * sizeof(float));
        if (rc == RAD_OK && !pair_ && !coded_) rc = copy(w.h.x, request.activations, m * d * sizeof(uint16_t));
        if (rc != RAD_OK) return rc;
        if (marks) marks[0] = std::chrono::steady_clock::now();
        RadBatch batch{};
        batch.n_tok = request.rows;
        batch.n_seq = 1;
        batch.step = request.sequence;
        batch.phase = request.rows == 1 ? RAD_PHASE_DECODE : RAD_PHASE_PREFILL;
        if (ext_scatter_) {
            if (!sort_launcher) return RAD_E_INVAL;
            rc = sort_launcher(static_cast<const int32_t*>(buf_ptr(w.ids)), sort_outputs(), uint32_t(request.rows) * block_.c.top_k);
            if (rc != RAD_OK) return rc;
        }
        rc = run_step(&batch);
        if (rc != RAD_OK) return rc;
        if (marks) marks[1] = std::chrono::steady_clock::now();
        return request.result ? rad_memcpy_async(request.result, buf_ptr(w.h.x), m * d * sizeof(uint16_t), stream()) : RAD_OK;
    }
    // Called only after this lane's preceding request completed. The native residency seam patches its existing
    // tables; it never reloads a weight. view(info, expert, down, scale) is each declared expert weight's data.
    int rebind(const std::function<void*(const rad::WeightInfo&, int, bool, bool)>& view) {
#if R3MOE_NATIVE_PREQUEUE
        if (device_weight_tables_owned()) return RAD_E_STATE;
#endif
        for (int e = 0; e < block_.c.n_expert; ++e)
            for (int down = 0; down < 2; ++down)
                for (int scale = 0; scale < 2; ++scale) {
                    const rad_weight w = down ? (scale ? block_.w_dns[e] : block_.w_dn[e])
                                              : (scale ? block_.w_gus[e] : block_.w_gu[e]);
                    if (!w) continue;   /* this form has no such plane */
                    void* p = view(program_.weights[w], e, down != 0, scale != 0);
                    if (!p) return RAD_E_INVAL;
                    if (slots_[w].ptr != p) {
                        slots_[w] = {p, nullptr, uint32_t(++epoch_)};
                        changes_.push_back(w);
                    }
                }
        return RAD_OK;
    }
    /* The block's per-expert row counts of the last request (device memory). */
    void* counts() { return buf_ptr(block_.w.ecnt); }
    const rad::Program& program() const { return program_; }
    const std::vector<std::string>& errors() const { return errors_; }
private:
    const rad::WeightSlot* lookup(rad_weight w) const override {
        return w < slots_.size() && slots_[w].ptr ? &slots_[w] : nullptr;
    }
    uint64_t epoch() const override { return epoch_; }
    const std::vector<rad_weight>& changes() const override { return changes_; }
    void clear_changes() override { changes_.clear(); }
    std::vector<rad::WeightSlot> slots_;
    std::vector<rad_weight> changes_;
    uint64_t epoch_ = 0;
    bool pair_ = false;    /* reads the int8 pair */
    bool coded_ = false;   /* reads the rotated E4M3 pair */
    int n_expert_ = 0;
    bool ext_scatter_ = false;   /* the caller writes sorted, offsets and counts before every step (see sort_outputs) */
    static void step(RadCtx* c, const RadBatch* batch) {
        auto* self = static_cast<NativeHelperExecutor*>(static_cast<rad::Ctx*>(c));
        if (self->latent_.op) self->latent_.step(c, batch->n_tok);
        self->block_.step(c, batch, self->ext_scatter_);
    }
    rad::Registry* registry_ = nullptr;
    rad::arch::QuantAct latent_;
    rad::arch::MoeQ block_;
    rad::Program program_;
    std::vector<std::string> errors_;
};
}
