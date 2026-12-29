/* BC_VTP31_RCD_TEST (rad0028): with two ranks the DFlash2 proposal is the all-gather of every rank's draft tokens (rank
 * 0's first), in whole 16-byte words; with one rank there is no gather and the proposal is the tokens themselves. */
TEST(two_rank_block_drafts_are_proposed_from_the_gathered_tokens) {
    for (const ArchCase& ac : arch_cases().list) {
        const bool two = ac.name == "qwen35_w8a8 + DFlash2, two ranks";
        if (!two && ac.name != "qwen35_w8a8 + DFlash2") continue;
        RadBuilder b;
        REQUIRE_EQ(stderr_of_rc([&] { return ac.declare(&b); }), RAD_OK);
        auto name = [&](rad_buf h) { return h && h <= b.bufs.size() ? b.bufs[h - 1].name : std::string(); };
        int gathers = 0;
        for (const auto& o : b.ops) {
            if (o.op != "all_gather" || o.writes.size() != 1 || name(o.writes[0]) != "dflash_tokens_ranks") continue;
            ++gathers;
            REQUIRE_EQ(o.reads.size(), (size_t)1);
            CHECK_EQ(name(o.reads[0]), std::string("dflash_tokens"));
            CHECK_EQ(pint(&o, "world_size"), 2);
            CHECK_EQ(pint(&o, "numel") % 4, 0);
        }
        CHECK_EQ(gathers, two ? 1 : 0);
        CHECK_EQ(name(b.drafter.proposal), std::string(two ? "dflash_tokens_ranks" : "dflash_tokens"));
    }
}
