/* bc_moe_remote_block.h -- the MoE block's side of the BigCherry remote-expert extension point
 * (abi/bc_moe_remote.h). MoeQ holds one BcMoeRemote and calls it at four places; HyperConn asks
 * bc_moe_remote_hc_open. Everything else (what is handed off, when, and how the helper's rows rejoin the block's
 * output) is decided here, in the engine's C ABI and in the libr3moe plugin.
 *
 * Hand-off of a step: the routed ids are published to the helper (the publish op masks the helper-owned routes
 * out of the sort in place), the scatter is re-run so the local grouped GEMMs skip them, and the helper rows
 * rejoin the block:
 *  - on a step that fuses (bc_moe_remote_fuses: the write behind the block takes the gather, a TP engine's fused
 *    MoE gather + reducing hc write, and the step is at most one sequence's decode or verify step),
 *    moe_mailbox_inject gives each helper row a spare sorted row of that gather, with weight 1, on the layer's
 *    consumer rank (RAD49; the other ranks add nothing for it), and the block gathers nothing;
 *  - otherwise moe_mailbox_add replaces moe_gather: it sums the local rows and the helper's rows in slot order
 *    into the block's output; a HyperConn write behind it then leaves the reduction to the block's own all-reduce
 *    and writes plainly (the v25 path), and a norm-fused consumer keeps its fold.
 * With the mailbox ops absent or the step excluded, no call changes anything. */
#ifndef BC_MOE_REMOTE_BLOCK_H
#define BC_MOE_REMOTE_BLOCK_H

#include "rad_linear.h"
#include "bc_moe_remote.h"

#include <cstdint>
#include <cstdio>
#include <vector>

namespace rad {
namespace arch {

/* RADIANCE_DEBUG_ROUTING's print (rad_block_moe_q.h, defined after this header is included): the inject calls it first
 * on a fused step, while the router weights are still the router's, which also spends the layer's one print. */
inline void moe_debug_weights(RadCtx* c_, int layer, int64_t top_k, rad_buf ids, rad_buf ew, bool f32);

/* RAD49 per-step choice between the two ways a handed-off step's helper rows rejoin a TP engine's MoE-fed HyperConn
 * write (DESIGN: runs/rad49-fuse-ab measured the fused form -4.3% ms/step at one stream's MTP step, 4 rows, and +4.9%
 * at six streams, 24 rows; doc prefill flat):
 *  - fused: moe_mailbox_inject + the write's fused MoE gather + reducing write (ar_gather_hc_write);
 *  - unfused: moe_mailbox_add, the block's own standalone all-reduce, then the plain hc write (the v25 path).
 * A step fuses up to one sequence's decode or verify step (1 + max_spec rows, the geometry's own bound, which is where
 * it measured faster) and where the write takes the gather (gather_taken). The block and HyperConn ask the same
 * function of the same T and bounds, so they agree, as every rank does. Mask-only (diagnostic) never fuses: it restores
 * the local rows for the add. */
inline int64_t bc_moe_remote_fuse_rows(const Geom& g) { return 1 + (g.max_spec > 0 ? g.max_spec : 0); }
inline bool bc_moe_remote_fuses(const Geom& g, int64_t T, int64_t gather_rows, int64_t gather_rows6) {
    return !bc_moe_remote_mask_only(g.bc_remote) && T <= bc_moe_remote_fuse_rows(g) && gather_taken(g, T, gather_rows, gather_rows6);
}
/* HyperConn::takes_ar: the connection fed by a MoE gather source (top_k > 0) leaves the reduction to the block on a
 * handed-off step that does not fuse; attention and delta-net connections keep their fused writes. */
inline bool bc_moe_remote_hc_open(int64_t moe_top_k, bool bc_remote_layer, const Geom& g, int64_t T, int64_t gather_rows, int64_t gather_rows6) {
    return moe_top_k > 0 && bc_remote_layer && bc_moe_remote_wanted(g.bc_remote, T) && !bc_moe_remote_shadow(g.bc_remote) &&
           !bc_moe_remote_fuses(g, T, gather_rows, gather_rows6);
}

struct BcMoeRemote {
    /* The engine's generation (Geom::bc_remote, found by the build slot when geom_from ran); null: no hand-off. Non-owning:
     * the engine closes the generation only after its ranks (and so this block) are gone. */
    BcMoeRemoteGeneration* gen = nullptr;
    /* publish_fused: the same op for a step whose helper rows join the fused gather (param fused = 1: no combine) */
    rad_op publish = 0, publish_fused = 0, add = 0, inject = 0;
    rad_op quantize = 0;
    /* The plugin's read-only route observer of a layer it does not retain (abi/bc_moe_remote.h), or 0. */
    rad_op observe = 0;
    rad_buf aq = 0, as = 0;

    /* The step `T` is handed off (shadow keeps the local path and only publishes). */
    bool policy(int64_t T) const { return publish && add && bc_moe_remote_wanted(gen, T); }
    bool active(int64_t T) const { return policy(T) && !bc_moe_remote_shadow(gen); }
    /* A handed-off step whose helper rows join the fused MoE gather + reducing hc write: exactly the predicate
     * HyperConn asks (bc_moe_remote_fuses, through bc_moe_remote_hc_open), on the same T and bounds, so the block and
     * the write always agree. It depends on T and declared bounds only, so every rank and every pass of the step agree;
     * after_route and merge both ask it. */
    template <class Moe>
    bool fused(const Moe& m, int64_t T) const {
        return active(T) && bc_moe_remote_fuses(m.g, T, m.gather_out_rows, m.gather_out_rows6);
    }
    /* A fused step on a block with a separate FP32 combine: its routed rows go to `moe` for the combine, which the fused
     * write never reads, so the step cannot be served exactly once. Upstream never declares the fused gather behind such
     * a block; if one is, merge fails the step (fail closed) rather than let the write read un-added rows. */
    template <class Moe>
    bool refuses(const Moe& m, int64_t T) const { return m.op_combine && fused(m, T); }
    /* MoeQ::issues_ar: a handed-off step that does not fuse, behind a HyperConn write (which then leaves the
     * reduction, bc_moe_remote_hc_open), runs the block's own all-reduce. A norm-fused consumer keeps its fold. */
    template <class Moe>
    bool forces_ar(const Moe& m, int64_t T) const {
        return m.ar_out_take != kArOutNorm && active(T) && !fused(m, T);
    }

    // A latent MX pair has E8M0 scales every 32 columns, incompatible with
    // the mailbox's group-128 pair. Publish the pre-quantization latent.
    template <class Moe>
    static bool publish_bf16(const Moe& m) {
        return m.act_bf16() || (m.c.expert_mx && m.c.ungated);
    }

    /* Preserve the native group-128 activation pair. E4M3-only graphs materialize it
     * beside publication; IQ8R and IQR publish the existing rotated signed INT8 pair. */
    template <class Moe>
    int declare_publish(RadBuilder* b, const Moe& m, int layer, Names* materialize = nullptr) {
        const auto& c = m.c;
        const auto& g = m.g;
        const auto& w = m.w;
        gen = g.bc_remote;
        if (bc_moe_remote_wanted_upto(gen, g.max_tok) && !bc_moe_remote_layer_needed(gen, layer)) {
            if (const char* name = bc_moe_remote_route_observer(gen, layer)) {
                observe = RAD_OP(b, name,
                                 RAD_PARAMS(RAD_INT("owner", bc_moe_remote_owner(gen)), RAD_INT("layer", layer),
                                            RAD_RANGE("M", 1, c.rows), RAD_INT("top_k", c.top_k),
                                            RAD_INT("expert_base", c.expert_base), RAD_INT("n_expert", c.n_expert)),
                                 RAD_NOWEIGHTS);
                if (!observe) return RAD_E_INVAL;
                const rad_buf rd[1] = { w.ids };
                rad_op_reads(b, observe, rd, 1);
            }
            return RAD_OK;
        }
        if (!bc_moe_remote_wanted_upto(gen, g.max_tok)) return RAD_OK;
        const bool native_i8 = (c.expert_i8 || c.expert_iqr) && c.expert_rot;
        aq = native_i8 ? m.gin_q : (c.expert_rot ? w.hr.q : w.h.q);
        as = native_i8 ? m.gin_s : (c.expert_rot ? w.hr.s : w.h.s);
        if (publish_bf16(m)) aq = as = w.h.x;
        if (materialize && !publish_bf16(m) && !native_i8) {
            aq = decl_b(b, materialize->f("blk.%d.moe_mailbox.q", layer), RAD_F8E4M3, {g.max_tok, g.n_embd});
            as = decl_b(b, materialize->f("blk.%d.moe_mailbox.s", layer), RAD_F32,
                        {g.max_tok, g.n_embd / RAD_SCALE_GROUP});
            if (aq && as && g.n_embd % RAD_SCALE_GROUP == 0)
                quantize = rw(b, RAD_OP(b, c.expert_rot ? "had_quant_act_fp8" : "quant_act_fp8",
                               RAD_PARAMS(RAD_RANGE("M", 1, c.rows), RAD_INT("n", g.n_embd),
                                          RAD_INT("group", RAD_SCALE_GROUP), RAD_STR("dtype", g.dtype)),
                               RAD_NOWEIGHTS),
                              {w.h.x}, {aq, as});
        }
        if (!aq || !as || (materialize && !publish_bf16(m) && !native_i8 && !quantize)) {
            std::fprintf(stderr, "radiance: MoE remote hand-off is missing the required activation "
                         "planes or quantizer at layer %d\n", layer);
            return RAD_E_INVAL;
        }
        for (int f = 0; f < 2; ++f)
            (f ? publish_fused : publish) =
                rw(b, RAD_OP(b, "moe_mailbox_publish",
                             RAD_PARAMS(RAD_INT("owner", bc_moe_remote_owner(gen)), RAD_INT("layer", layer), RAD_RANGE("M", 1, c.rows),
                                        RAD_INT("n", g.n_embd), RAD_INT("top_k", c.top_k),
                                        RAD_INT("expert_base", c.expert_base),
                                        RAD_INT("n_expert", c.n_expert), RAD_INT("fused", f),
                                        RAD_INT("bf16_input", publish_bf16(m) ? 1 : 0)),
                             RAD_NOWEIGHTS),
                   {w.ids, w.ew, w.h.x, aq, as}, {w.ids});
        return publish && publish_fused ? RAD_OK : RAD_E_INVAL;
    }

    /* Publish the final runtime slot map and declare merge operators. Legacy graphs without
     * independent int8 input planes declare their publish operators here as well. */
    template <class Moe>
    int declare(RadBuilder* b, const Moe& m, const std::vector<int64_t>& reg, int layer) {
        const auto& c = m.c;
        const auto& g = m.g;
        const auto& w = m.w;
        const int64_t ne = c.n_expert;
        std::vector<int32_t> slot((size_t)ne, -1);
        for (size_t s = 0; s < reg.size(); ++s)
            if (reg[s] >= 0 && reg[s] < ne) slot[(size_t)reg[s]] = (int32_t)s;
        gen = g.bc_remote;
        if (c.expert_ids && bc_moe_remote_wanted_upto(gen, g.max_tok)) {
            std::fprintf(stderr, "radiance: the MoE remote hand-off cannot serve this layout: layer %d's experts are "
                         "numbered by a list, not as one range of the model's\n", layer);
            return RAD_E_UNSUPPORTED;
        }
        if ((m.w_gu_bias || m.w_dn_bias) && bc_moe_remote_wanted_upto(gen, g.max_tok)) {
            std::fprintf(stderr, "radiance: the MoE remote hand-off cannot serve this layout: layer %d's experts have "
                         "biases, which a helper does not apply\n", layer);
            return RAD_E_UNSUPPORTED;
        }
        const int64_t all = c.n_expert_all > 0 ? c.n_expert_all : c.expert_base + ne;
        const int bits[] = { c.expert_w4, c.expert_mx, c.expert_rot, c.expert_nl, c.expert_g64, c.expert_w5, c.expert_w6,
                             c.expert_i8, c.expert_iqr, c.expert_bf16, c.expert_ggml, c.expert_f32_scale,
                             c.allow_mxfp4 };
        BcMoeRemoteExpert expert{};
        expert.swiglu_limit = c.ungated && c.expert_mx ? c.relu2_limit : c.swiglu_limit;
        expert.swiglu_alpha = c.swiglu_alpha;
        expert.situ_gate_cap = c.situ_gate_cap;
        expert.situ_up_cap = c.situ_up_cap;
        expert.flags = (c.swiglu_step ? 1u : 0u) | (c.situ ? 2u : 0u) | (c.ungated ? 4u : 0u)
                     | (c.swiglu_quant ? 8u : 0u);
        for (int i = 0; i < (int)(sizeof(bits) / sizeof(bits[0])); ++i)
            if (bits[i]) expert.format |= 1u << i;
        if (bc_moe_remote_layer_map(gen, g.rank, layer, (int)all, (int)c.expert_base, (int)ne, slot.data(), &expert) < 0)
            return RAD_E_UNSUPPORTED;

        if (!bc_moe_remote_wanted_upto(gen, g.max_tok) || !bc_moe_remote_layer_needed(gen, layer)) return RAD_OK;
        if (!publish && declare_publish(b, m, layer) < 0) return RAD_E_INVAL;
        add = RAD_OP(b, "moe_mailbox_add",
                     RAD_PARAMS(RAD_INT("owner", bc_moe_remote_owner(gen)), RAD_RANGE("M", 1, c.rows), RAD_INT("n", g.n_embd), RAD_INT("top_k", c.top_k),
                                RAD_INT("gate_sigmoid", c.shared_ungated ? 0 : 1)),
                     RAD_NOWEIGHTS);
        if (add) {
            const rad_buf rd[5] = { w.sorted, w.edn, w.ew, w.sout, w.sgate };
            const rad_buf wr[1] = { w.h.x };
            rad_op_reads(b, add, rd, m.gfold ? 5 : 3);
            rad_op_writes(b, add, wr, 1);
        }
        inject = RAD_OP(b, "moe_mailbox_inject",
                        RAD_PARAMS(RAD_INT("owner", bc_moe_remote_owner(gen)), RAD_INT("layer", layer), RAD_RANGE("M", 1, c.rows), RAD_INT("n", g.n_embd),
                                   RAD_INT("top_k", c.top_k), RAD_INT("n_expert", c.n_expert)),
                        RAD_NOWEIGHTS);
        if (inject) {
            const rad_buf rd[4] = { w.sorted, w.edn, w.ew, w.eoff };
            const rad_buf wr[3] = { w.sorted, w.edn, w.ew };
            rad_op_reads(b, inject, rd, 4);
            rad_op_writes(b, inject, wr, 3);
        }
        if (!publish || !publish_fused || !add || !inject) {
            std::fprintf(stderr, "radiance: MoE remote hand-off is on but its mailbox ops are not declared at layer "
                         "%d (publish %d/%d merge %d inject %d; q %d s %d rot %d); is the mailbox library of every engine card in server.kernels?\n", layer,
                         publish != 0, publish_fused != 0, add != 0, inject != 0, aq != 0, as != 0, (int)c.expert_rot);
            return RAD_E_INVAL;
        }
        return RAD_OK;
    }

    /* After the router and scatter of a pass, before the grouped GEMMs: publish the routes and re-scatter, so
     * the helper-owned routes are masked out of the local sort. In mask-only (diagnostic) the publish comes
     * later, from the diagnostic hook. */
    template <class Moe>
    void after_route(RadCtx* c_, const Moe& m, int64_t T, int64_t r0, int64_t rows, const RadOperand& ecnt,
                     const RadOperand& inv = RAD_NONE) const {
        if (observe)
            RAD_ISSUE_N(c_, observe, rows, brow_slice(m.w.ids, r0, rows, m.c.top_k));
        if (!policy(T) || bc_moe_remote_mask_only(gen)) return;
        const auto& c = m.c;
        const auto& g = m.g;
        const auto& w = m.w;
        const int64_t k = c.top_k;
        if (quantize)
            RAD_ISSUE_N(c_, quantize, rows, brow_slice(w.h.x, r0, rows, g.n_embd),
                        brow_slice(aq, r0, rows, g.n_embd),
                        brow_slice(as, r0, rows, g.n_embd / RAD_SCALE_GROUP));
        RAD_ISSUE_N(c_, fused(m, T) ? publish_fused : publish, rows,
                    brow_slice(w.ids, r0, rows, k),
                    brow_slice(w.ew, r0, rows, k),
                    brow_slice(w.h.x, r0, rows, g.n_embd),
                    brow_slice(aq, r0, rows, g.n_embd),
                    brow_slice(as, r0, rows, publish_bf16(m) ? g.n_embd : g.n_embd / RAD_SCALE_GROUP),
                    brows(aq, T));
        if (!active(T)) return;
        if (inv.kind != RAD_OPK_NONE)
            RAD_ISSUE_N(c_, m.op_scatter, rows, brow_slice(w.ids, r0, rows, k),
                        brows(w.sorted, rows * k), brows(w.eoff, c.n_expert + 1), ecnt, inv);
        else
            RAD_ISSUE_N(c_, m.op_scatter, rows, brow_slice(w.ids, r0, rows, k),
                        brows(w.sorted, rows * k), brows(w.eoff, c.n_expert + 1), ecnt);
    }

    /* In place of the gather. When the write behind the block takes the gather this step (the fused MoE gather +
     * reducing hc write of a TP engine; the same gather_taken the block asks), the helper rows join that gather:
     * moe_mailbox_inject on the layer's consumer rank, nothing on the others, and the block gathers nothing.
     * The inject overwrites the injected slots' router weights with 1, so the routing print is taken before it.
     * Otherwise one slot-order merge of the local rows and the helper's rows (and the shared arm when folded) into
     * the gather's output (`moe` when a separate FP32 combine follows). Returns whether it ran; false leaves the
     * normal gather. Every rank takes the same branch (it depends on T and the declared bounds only). */
    template <class Moe>
    bool merge(RadCtx* c_, const Moe& m, int64_t T, int64_t r0, int64_t rows) const {
        if (!active(T)) return false;
        const auto& c = m.c;
        const auto& g = m.g;
        const auto& w = m.w;
        const int64_t k = c.top_k;
        if (refuses(m, T)) {
            rad_step_fail(c_, "radiance: MoE remote hand-off: a fused MoE gather behind a block with a separate FP32 "
                              "combine cannot take the helper rows exactly once");
            return true;
        }
        if (fused(m, T)) {
            moe_debug_weights(c_, m.layer, k, w.ids, w.ew, c.sigmoid_router != 0);   /* off: one static check */
            RAD_ISSUE_N(c_, inject, rows,
                        brows(w.sorted, rows * k), brows(w.edn, rows * k),
                        brow_slice(w.ew, r0, rows, k), brows(w.eoff, c.n_expert + 1));
            return true;
        }
        RAD_ISSUE_N(c_, add, rows,
                    brows(w.sorted, rows * k), brows(w.edn, rows * k),
                    brow_slice(w.ew, r0, rows, k),
                    m.gfold ? brow_slice(w.sout, r0, rows, g.n_embd) : RAD_NONE,
                    m.gfold ? brow_slice(w.sgate, r0, rows, 1) : RAD_NONE,
                    brow_slice(m.op_combine ? w.moe : w.h.x, r0, rows, g.n_embd));
        return true;
    }
};

}  /* namespace arch */
}  /* namespace rad */

#endif /* BC_MOE_REMOTE_BLOCK_H */
