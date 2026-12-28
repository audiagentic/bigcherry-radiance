/* BC_GLM10_PIPELINE_IMPLEMENTATION
 *
 * Included inside namespace museglimmer, after Model and declare.
 *
 * The schedule follows qwen35_fp8::step_pipelined. Each attention and FFN body
 * runs as two pieces on lane 0. Lane 1 reduces one piece, applies its post-norm
 * and residual add, then produces the following block's normalized int8 pair
 * while lane 0 computes the other piece. The embedding follows the same rule.
 * The final boundary drains before the output head.
 *
 * A split sequence uses its KV group's table-relative context end, not token
 * positions. Piece B's cache store follows piece A's attention on lane 0, so
 * a sliding-window slot cannot be overwritten before piece A has read it.
 */

template <class F>
static void pipe_on1(RadCtx* c, const F& issue) {
    rad_lane(c, 1);
    rad_lane_join(c, 0, 1);
    issue();
    rad_lane(c, 0);
}

static void pipe_wait1(RadCtx* c) { rad_lane_join(c, 1, 0); }

static void pipe_after_attn(RadCtx* c, const Model& m, int64_t li,
                            int64_t T, int64_t r0, int64_t n) {
    const Layer& l = m.layers[(size_t)li];
    const int64_t E = m.g.n_embd;
    RAD_ISSUE_N(c, l.op_ar_ov, n * E, brow_slice(m.b_h, r0, n, E), RAD_NONE);
    RAD_ISSUE_N(c, l.op_post, n, brow_slice(m.b_h, r0, n, E), RAD_W(l.w_post),
                brow_slice(m.b_h, r0, n, E));
    RAD_ISSUE_N(c, l.op_add, n, brow_slice(m.b_x, r0, n, E), brow_slice(m.b_h, r0, n, E),
                brow_slice(m.b_x, r0, n, E));
    l.nq_ffn.step_plain(c, T, r0, n);
}

static void pipe_after_ffn(RadCtx* c, const Model& m, int64_t li,
                           int64_t T, int64_t r0, int64_t n) {
    const Layer& l = m.layers[(size_t)li];
    const int64_t E = m.g.n_embd;
    RAD_ISSUE_N(c, l.op_far_ov, n * E, brow_slice(m.b_h, r0, n, E), RAD_NONE);
    RAD_ISSUE_N(c, l.op_fpost, n, brow_slice(m.b_h, r0, n, E), RAD_W(l.w_fpost),
                brow_slice(m.b_h, r0, n, E));
    RAD_ISSUE_N(c, l.op_fadd, n, brow_slice(m.b_x, r0, n, E), brow_slice(m.b_h, r0, n, E),
                brow_slice(m.b_x, r0, n, E));
    if (li + 1 < (int64_t)m.layers.size())
        m.layers[(size_t)li + 1].nq_attn.step_plain(c, T, r0, n);
    else
        RAD_ISSUE_N(c, m.op_final_norm, n, brow_slice(m.b_x, r0, n, E), RAD_W(m.w_out_norm),
                    brow_slice(m.b_h, r0, n, E));
}

/* Taps stay on lane 0, after that piece's FFN boundary and before its residual
 * is changed by the next layer. */
static void pipe_taps(RadCtx* c, const Model& m, int64_t li, int64_t r0, int64_t n) {
    if (!m.taps.op) return;
    const int64_t E = m.g.n_embd;
    for (int t = 0; t < m.taps.n; ++t) {
        if (m.taps.layer[t] != (int)li) continue;
        RAD_ISSUE_N(c, m.taps.op, n, brow_slice(m.b_x, r0, n, E),
                    bcol_at(m.taps.src, r0, (int64_t)m.taps.n * E, (int64_t)t * E, E, n));
    }
}

struct PipeStep {
    const int32_t* cu = nullptr; /* decode bounds followed by R,T, on the card */
    int64_t R = 0;
    int64_t seq_cut = 0;         /* >0: cut between whole sequences */
};

static void pipe_attn(RadCtx* c, const RadBatch* batch, const Model& m, int64_t li,
                      const PipeStep& s, int p) {
    const Layer& l = m.layers[(size_t)li];
    const Geom& g = m.g;
    const int64_t T = batch->n_tok;
    const int64_t r0 = p == 0 ? 0 : s.R;
    const int64_t n = p == 0 ? s.R : T - s.R;
    const int64_t qw = g.q_dim(), kvw = g.kv_dim();
    const rad_kvgroup kg = l.full ? m.kv_full : m.kv_win;
    const RadKVGroupBatch* kvb = kv_batch(batch, kg);

    l.rq.step(c, m.a_h, m.b_q, T, r0, n);
    l.rgate.step(c, m.a_h, m.b_gate, T, r0, n);
    l.rk.step(c, m.a_h, m.b_k, T, r0, n);
    l.rv.step(c, m.a_h, m.b_v, T, r0, n);
    // Declaration chooses each fusion independently. Both pieces use the
    // same handles as the serial trunk, with piece-local row and KV offsets.
    if (l.op_qkv_store) {
        RAD_ISSUE_N(c, l.op_qkv_store, n,
                    brow_slice(m.b_q, r0, n, qw), brow_slice(m.b_k, r0, n, kvw),
                    brow_slice(m.b_v, r0, n, kvw),
                    l.rope ? praw(batch->positions + r0, RAD_I32, n) : RAD_NONE,
                    RAD_NONE, RAD_NONE, praw(kvb->slot_mapping + r0, RAD_I32, n),
                    kv_cache(kg, (int)li));
    } else {
        RAD_ISSUE_N(c, l.op_qn, n * g.n_head, brow_slice(m.b_q, r0, n, qw), RAD_NONE,
                    brow_slice(m.b_q, r0, n, qw));
        RAD_ISSUE_N(c, l.op_kn, n * g.n_head_kv, brow_slice(m.b_k, r0, n, kvw), RAD_NONE,
                    brow_slice(m.b_k, r0, n, kvw));
        if (l.rope) {
            RAD_ISSUE_N(c, l.op_rq, n, brow_slice(m.b_q, r0, n, qw),
                        praw(batch->positions + r0, RAD_I32, n));
            RAD_ISSUE_N(c, l.op_rk, n, brow_slice(m.b_k, r0, n, kvw),
                        praw(batch->positions + r0, RAD_I32, n));
        }
        RAD_ISSUE_N(c, l.op_kv, n, brow_slice(m.b_k, r0, n, kvw), brow_slice(m.b_v, r0, n, kvw),
                    praw(kvb->slot_mapping + r0, RAD_I32, n), kv_cache(kg, (int)li));
    }

    const int32_t* table = kvb->block_table;
    const int32_t* used = kvb->seqused;
    const int64_t pitch = kvb->block_table_pitch;
    if (s.seq_cut > 0) {
        const int64_t s0 = p == 0 ? 0 : s.seq_cut;
        const int64_t ns = p == 0 ? s.seq_cut : batch->n_seq - s.seq_cut;
        RAD_ISSUE_N(c, l.op_attn, batch->max_q_len,
                    brows(m.b_q, T), kv_cache(kg, (int)li),
                    praw2(table + s0 * pitch, RAD_I32, ns, pitch), praw(used + s0, RAD_I32, ns),
                    RAD_NONE, RAD_NONE, praw(batch->cu_seqlens + s0, RAD_I32, ns + 1),
                    brows(m.b_attn, T));
    } else {
        /* Decode and the first prefill piece launch together, at the serial
         * step's band. The second launch reads the split sequence alone.
         *
         * cu is [decode bounds..., R, T]. R is at n_seq, whereas the
         * prefill sequence's table row is n_seq-1: these offsets differ. */
        const int64_t s0 = p == 0 ? 0 : batch->n_seq - 1;
        const int64_t ns = p == 0 ? batch->n_seq : 1;
        RAD_ISSUE_N(c, l.op_attn, batch->max_q_len,
                    brows(m.b_q, T), kv_cache(kg, (int)li),
                    praw2(table + s0 * pitch, RAD_I32, ns, pitch),
                    p == 0 ? brows(m.b_pipe_used[l.full ? 1 : 0], ns)
                           : praw(used + s0, RAD_I32, ns),
                    RAD_NONE, RAD_NONE,
                    praw(s.cu + (p == 0 ? 0 : batch->n_seq), RAD_I32, ns + 1),
                    brows(m.b_attn, T));
    }

    if (l.op_gate_hq) {
        // Only the layer's copy of a_attn is q8_fed. Use the allocated INT8
        // scale pitch here. Calibration (the optional BF16 output) runs serially.
        RAD_ISSUE_N(c, l.op_gate_hq, n, brow_slice(m.b_gate, r0, n, qw),
                    brow_slice(m.b_attn, r0, n, qw), brow_slice(m.a_attn.q8, r0, n, qw),
                    brow_slice(m.a_attn.s8, r0, n, qw / m.a_attn.g8), RAD_NONE);
    } else if (l.op_gate_mul) {
        RAD_ISSUE_N(c, l.op_gate_mul, n, brow_slice(m.b_gate, r0, n, qw),
                    brow_slice(m.b_attn, r0, n, qw), brow_slice(m.b_attn, r0, n, qw));
    } else {
        RAD_ISSUE_N(c, l.op_sig, n * g.n_head, brow_slice(m.b_gate, r0, n, qw),
                    brow_slice(m.b_gate, r0, n, qw));
        RAD_ISSUE_N(c, l.op_mul, n, brow_slice(m.b_attn, r0, n, qw), brow_slice(m.b_gate, r0, n, qw),
                    brow_slice(m.b_attn, r0, n, qw));
    }
    l.ro.step(c, m.a_attn, m.b_h, T, r0, n);
}

static void pipe_ffn(RadCtx* c, const Model& m, int64_t li,
                     int64_t T, int64_t r0, int64_t n) {
    const Layer& l = m.layers[(size_t)li];
    l.rgu.step(c, m.a_h, m.b_gu, T, r0, n);
    if (l.gq_ffn.op)
        l.gq_ffn.step(c, m.b_gu, T, r0, n);
    else
        RAD_ISSUE_N(c, l.op_act, n, brow_slice(m.b_gu, r0, n, 2 * m.g.n_ff),
                    brow_slice(m.b_ffn, r0, n, m.g.n_ff));
    l.rdown.step(c, m.a_ffn, m.b_h, T, r0, n);
}

/* All eligibility decisions depend on shared batch/graph facts, so ranks cut
 * alike. Allocation/copy failure fails the step instead of falling back on
 * just one rank after the others have selected collectives. */
static bool pipe_ready(RadCtx* c, const RadBatch* batch, Model& m, PipeStep* s, bool* failed) {
    const int64_t T = batch->n_tok;
    if (!m.pipe_on || !m.b_pipe_cu || T < m.pipe_min_rows || T > m.g.max_tok ||
        (batch->phase != RAD_PHASE_PREFILL && batch->phase != RAD_PHASE_MIXED))
        return false;
    auto serial = [&](const char* why) -> bool {
        if (!m.pipe_serial_noted && m.g.rank == 0)
            fprintf(stderr, "radiance: museglimmer: a %lld-row prefill step runs serially: %s\n",
                    (long long)T, why);
        m.pipe_serial_noted = true;
        return false;
    };
    if (!batch->cu_seqlens || batch->n_seq < 1 || batch->n_seq > m.g.max_seqs)
        return serial("no query bounds");
    if (batch->control_vector) return serial("a control vector is active");
    if (batch->n_spec > 0) return serial("speculative rows in the step");

    int64_t dS = 0, dT = 0;
    batch_split(batch, &dS, &dT);
    int64_t seq_cut = 0, R = pipe_rows(T);
    if (batch->phase == RAD_PHASE_MIXED && dS < 1) return false;
    const bool mix1 = batch->phase == RAD_PHASE_MIXED && batch->n_seq - dS == 1;
    if (mix1) {
        R = dT + pipe_rows(T - dT);
    } else if (batch->n_seq > 1) {
        const int32_t* hc = batch->cu_seqlens_h;
        if (!hc) return serial("more than one sequence and no host bounds");
        int64_t best = -1;
        for (int64_t i = dS + 1; i < batch->n_seq; ++i) {
            const int64_t delta = 2 * (int64_t)hc[i] - T;
            const int64_t distance = delta < 0 ? -delta : delta;
            if (best < 0 || distance < best) { best = distance; seq_cut = i; }
        }
        if (seq_cut == 0) return serial("no sequence boundary to cut at");
        R = hc[seq_cut];
    }
    /* Validate actual pieces even when a configured floor admits a short tail. */
    if (R < 64 || T - R < 64 || (mix1 && R - dT < 64))
        return serial("a piece is narrower than a compute band");
    if (batch->ckpt_cut > 0) return serial("checkpoint inside this step");
    if (!batch->positions) return serial("no positions");
    if (rope_mixed(batch) || (m.g.rope_mc && batch->rope_pos) || batch->n_mm_rows > 0)
        return serial("media rows in the step");
    for (rad_kvgroup kg : {m.kv_win, m.kv_full}) {
        const RadKVGroupBatch* kvb = kv_batch(batch, kg);
        if (!kvb || kvb->stream || !kvb->slot_mapping || !kvb->block_table || !kvb->seqused)
            return serial("a KV group has no paged bindings");
    }
    for (const Layer& l : m.layers)
        if (!l.nq_attn.op || !l.nq_ffn.op || !l.op_ar_ov || !l.op_far_ov)
            return serial("a block declares no pipeline boundary");

    s->R = R;
    s->seq_cut = seq_cut;
    if (seq_cut > 0) return true;

    int32_t* d = (int32_t*)rad_buf_ptr(c, m.b_pipe_cu);
    if (!m.pipe_tbl) {
        m.pipe_tbl = (int32_t*)rad_dev_alloc((m.g.max_tok + 1) * (int64_t)sizeof(int32_t),
                                            RAD_MEM_HOST_PINNED);
        if (m.pipe_tbl)
            for (int64_t i = 0; i <= m.g.max_tok; ++i) m.pipe_tbl[i] = (int32_t)i;
    }
    /* Immutable pinned integers are safe for asynchronous copies and recorded
     * passes. Preserve the batch's decode bounds, then append R,T. */
    const int64_t S = batch->n_seq;
    if (!d || !m.pipe_tbl ||
        rad_memcpy_async(d, batch->cu_seqlens, S * (int64_t)sizeof(int32_t), rad_stream(c)) != RAD_OK ||
        rad_memcpy_async(d + S, m.pipe_tbl + R, sizeof(int32_t), rad_stream(c)) != RAD_OK ||
        rad_memcpy_async(d + S + 1, m.pipe_tbl + T, sizeof(int32_t), rad_stream(c)) != RAD_OK) {
        rad_step_fail(c, "museglimmer: could not copy pipelined prefill bounds");
        *failed = true;
        return false;
    }
    s->cu = d;
    return true;
}

static void step_pipelined(RadCtx* c, const RadBatch* batch, Model& m, const PipeStep& s) {
    const int64_t T = batch->n_tok, R = s.R;
    const int64_t L = (int64_t)m.layers.size();
    if (!m.pipe_noted) {
        m.pipe_noted = true;
        if (m.g.rank == 0)
            fprintf(stderr, "radiance: museglimmer: prefill steps from %lld rows are pipelined: "
                            "two pieces, block boundaries on the second lane\n",
                    (long long)m.pipe_min_rows);
    }
    const int64_t E = m.g.n_embd;
    auto embed = [&](int64_t r0, int64_t n) {
        RAD_ISSUE_N(c, m.op_embed, n, praw(batch->token_ids + r0, RAD_I32, n),
                    RAD_W(m.w_tok), brow_slice(m.b_x, r0, n, E));
    };
    auto after_embed = [&](int64_t r0, int64_t n) {
        RAD_ISSUE_N(c, m.op_embed_ar_ov, n * E, brow_slice(m.b_x, r0, n, E), RAD_NONE);
        RAD_ISSUE_N(c, m.op_embed_norm, n, brow_slice(m.b_x, r0, n, E), RAD_NONE,
                    brow_slice(m.b_x, r0, n, E));
        m.layers[0].nq_attn.step_plain(c, T, r0, n);
    };
    embed(0, R);
    pipe_on1(c, [&] { after_embed(0, R); });
    embed(R, T - R);
    pipe_wait1(c);
    pipe_on1(c, [&] { after_embed(R, T - R); });

    if (s.seq_cut == 0) {
        /* Decode contexts are unchanged. Only the final prefill sequence is
         * trimmed, separately for window and full KV groups. */
        const int64_t D = batch->n_seq - 1;
        for (int i = 0; i < 2; ++i) {
            const RadKVGroupBatch* kvb = kv_batch(batch, i ? m.kv_full : m.kv_win);
            if (D > 0 &&
                rad_memcpy_async(rad_buf_ptr(c, m.b_pipe_used[i]), kvb->seqused,
                                 D * (int64_t)sizeof(int32_t), rad_stream(c)) != RAD_OK) {
                pipe_wait1(c);
                rad_step_fail(c, "museglimmer: could not copy decode context lengths");
                return;
            }
            RAD_ISSUE_N(c, m.op_pipe_used[i], T - R, praw(kvb->seqused + D, RAD_I32, 1),
                        praw(batch->positions + R, RAD_I32, T - R),
                        brow_slice(m.b_pipe_used[i], D, 1, 1));
        }
    }

    for (int64_t li = 0; li < L; ++li) {
        pipe_attn(c, batch, m, li, s, 0);
        pipe_wait1(c);
        if (li > 0) pipe_taps(c, m, li - 1, R, T - R);
        pipe_on1(c, [&] { pipe_after_attn(c, m, li, T, 0, R); });
        pipe_attn(c, batch, m, li, s, 1);
        pipe_wait1(c);
        pipe_on1(c, [&] { pipe_after_attn(c, m, li, T, R, T - R); });
        pipe_ffn(c, m, li, T, 0, R);
        pipe_wait1(c);
        pipe_on1(c, [&] { pipe_after_ffn(c, m, li, T, 0, R); });
        pipe_ffn(c, m, li, T, R, T - R);
        pipe_wait1(c);
        pipe_taps(c, m, li, 0, R);
        pipe_on1(c, [&] { pipe_after_ffn(c, m, li, T, R, T - R); });
    }
    pipe_wait1(c);
    pipe_taps(c, m, L - 1, R, T - R);
    m.calib.after_step(c, T);

    if (batch->n_out > 0) {
        RAD_ISSUE_N(c, m.op_gather, batch->n_out,
                    brows(m.b_h, T), praw(batch->out_ids, RAD_I32, batch->n_out),
                    brows(m.b_hout, batch->n_out));
        RAD_ISSUE_N(c, m.op_logits, batch->n_out,
                    brows(m.b_hout, batch->n_out), RAD_W(m.w_lm_head),
                    brows(m.b_logits, batch->n_out));
        if (m.op_cap)
            RAD_ISSUE_N(c, m.op_cap, batch->n_out, brows(m.b_logits, batch->n_out),
                        brows(m.b_logits, batch->n_out));
    }
}
