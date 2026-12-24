// gemm_nt_q_multi at IQ8R's scale group (RAD-IQ8R multi): libr4d's r4d_rad_gemm_i8a8_multi runs only the 128-wide group. The K-parallel body
// is already instantiated at SB = 256 by the single-linear entry (R4D_I8K_KW(256u)); this entry is the multi entry with the scale block as a
// template argument, so each slice's bytes are the single linear's own at group 256. Included into libr3d-exp's i8a8 unit after
// r4d_gemm_i8a8.hip, whose file-local kernels, slice struct and operand check it uses.
extern "C" int bc_rad_gemm_iq8r_multi(const RadArgs* a, RadStream stream) {
    static const char* const kN[kI8MultiMax]   = { "N0", "N1", "N2", "N3", "N4" };
    static const char* const kSrc[kI8MultiMax] = { "src0", "src1", "src2", "src3", "src4" };
    constexpr uint32_t kWide = 256u;
    if (!a || !a->t) return R4D_NO(RAD_E_INVAL);
    if (r4d_geti_or(a, "group", 0) != (long long)kWide) return R4D_NO(RAD_E_SHAPE);
    I8KparSlices S{};
    long long M = -1, K = -1;
    uint32_t blocks = 0;
    for (uint32_t i = 0; i < kI8MultiMax; ++i) {
        const long long Ni = r4d_geti_or(a, kN[i], 0);
        if (Ni <= 0) break;
        const long long src = r4d_geti_or(a, kSrc[i], 0);
        if (src < 0 || src >= QM_NIN) return R4D_NO(RAD_E_SHAPE);
        const int at[5] = { QM_A + 2 * (int)src, QM_A + 2 * (int)src + 1, QM_B + 2 * (int)i,
                            QM_B + 2 * (int)i + 1, QM_Y + (int)i };
        RadTensor t[5];
        for (int k = 0; k < 5; ++k) {
            const RadTensor* x = r4d_opt(a, at[k]);
            if (!x) return R4D_NO(RAD_E_INVAL);
            t[k] = *x;
        }
        RadArgs sub = *a;
        sub.t = t;
        sub.n_t = 5;
        I8GemmOps g;
        const int rc = i8_gemm_ops_checked(&sub, &g);
        if (rc != RAD_OK) return rc;
        if (g.group != (int)kWide) return R4D_NO(RAD_E_SHAPE);
        if (g.N != Ni || g.N % 16 || g.K % (long long)kWide) return R4D_NO(RAD_E_SHAPE);
        if ((M >= 0 && g.M != M) || (K >= 0 && g.K != K)) return R4D_NO(RAD_E_SHAPE);
        if (((uintptr_t)g.y->data) & 15u) return R4D_NO(RAD_E_ALIGN);
        M = g.M;
        K = g.K;
        S.w[i]  = (const uint8_t*)g.b->data;
        S.ws[i] = (const uint16_t*)g.bscale->data;
        S.a[i]  = (const int8_t*)g.a->data;
        S.as[i] = (const float*)g.ascale->data;
        S.c[i]  = (uint16_t*)g.y->data;
        S.rows[i]  = (uint32_t)g.N;
        S.a_ld[i]  = (uint32_t)g.a_ld;
        S.sa_ld[i] = (uint32_t)g.sa_ld;
        blocks += (uint32_t)(g.N / 16);
        S.end[i] = blocks;
        S.n = i + 1;
    }
    if (S.n == 0) return R4D_NO(RAD_E_SHAPE);
    if (M < 1 || M > 16) return R4D_NO(RAD_E_SHAPE);
    const bool chain = r4d_geti_or(a, "chain", 0) != 0;
    const uint32_t ngrp = (uint32_t)(K / (long long)kWide);
    int rc = RAD_OK;
#define BC_I8M_E(kw_, ch_)                                                                     \
    rc = R4D_EMIT(stream, (gemm_i8_kpar_multi_kernel<kw_, kWide, 1u, false, ch_>), dim3(blocks),     \
                  dim3(kw_ * kWave), 0, S, (uint32_t)K, (uint32_t)M)
#define BC_I8M(kw_)                                                                            \
    do { if (chain) BC_I8M_E(kw_, r4dchain); else BC_I8M_E(kw_, R4dUnchained); } while (0)
    if (ngrp >= 4u)      BC_I8M(4u);
    else if (ngrp >= 2u) BC_I8M(2u);
    else                 BC_I8M(1u);
#undef BC_I8M
#undef BC_I8M_E
    return rc == RAD_OK && hipGetLastError() == hipSuccess ? RAD_OK : RAD_E_SHAPE;
}
