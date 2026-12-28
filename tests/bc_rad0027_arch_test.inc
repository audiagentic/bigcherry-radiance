/* BC_VTP31_MX1_TEST (rad0027): at two ranks a mixed step with one prefill sequence is cut inside it: each layer issues
 * its decode launches and then the sequence's two pieces, collectives on the second lane. A prefill under 128 rows stays
 * serial, with nothing on the second lane. */
TEST(a_mixed_step_with_one_prefill_sequence_is_cut_inside_it) {
    MetaKV mk = q35fp8_meta();
    for (int rank = 0; rank < 2; ++rank)
        for (int prefill : { 2048, 96 }) {
            RadBuilder b;
            RadBuildCtx ctx = spec_ctx(rank, 2, 3);
            ctx.max_tok = 4096;
            REQUIRE_EQ(stderr_of_rc([&] { return qwen35_fp8::declare(&b, mk.meta(), &ctx); }), RAD_OK);
            const qwen35_fp8::Model& m = qwen35_fp8::g_model[rank];
            REQUIRE(m.pipe_on);
            const auto mixed = kit(b, { 1, 1, 1 }, { prefill });
            const auto v = run_passes(b, qwen35_fp8::step, { mixed.get() }, rank, 2);
            CHECK_PASSES(b, v);
            const RadCtx& c = *v[0];
            CHECK(c.step_fail.empty());
            int lane1 = 0, attn = 0, conv = 0, gdn = 0;
            for (const auto& l : m.layers) gdn += !l.full;
            const int full = (int)m.layers.size() - gdn;
            for (const RecIssue& i : c.issues) {
                lane1 += i.lane == 1;
                const RecOp* o = b.op_of(i.op);
                if (!o) continue;
                attn += o->op == "attn_paged";
                conv += o->op == "gdn_conv_prep";
            }
            if (prefill < 128) {
                CHECK_EQ(lane1, 0);
            } else {
                CHECK(lane1 > 0);
                CHECK_EQ(attn, 3 * full);
                CHECK_EQ(conv, 2 * gdn);   /* the prefill sequence in two pieces; its decode rows take the decode ops */
            }
        }
}
