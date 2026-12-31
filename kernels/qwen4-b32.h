// Track E / E5: Unified Block-32 Exact Contract (Super-Block-256 Linear / Block-32 Integer Dot)
// Included by qwen4-forward.hip -> compiled into qwen4-forward, qwen4-batch, qwen4-mtp for all 5 ISAs.
// 100% 0-bit exact parity across M=1 Decode, M=2..8 Verify/MTP, valid=1..4 MoE small tiles,
// arbitrary-M tail fallback, and full-16-element INT8 WMMA Prefill (marlin_rdna3_q4k.hip).
//
// Track E5 architecture:
//   - Zero cross-block __shfl, zero lane-0/thread-0 serial FMA bottlenecks, zero LDS in Q8/Q5K/Q6K/IQ4XS K-loops.
//   - Token-parallel lane mapping across M=1,2,3,4,8: shared L1 weight broadcasts, all tokens accumulate in parallel.
//   - Full Block-32 fused Phase 20/24 kernels: hc_up_mix_{q6,q8}_wide, gdn_conv_silu_l2_ba_lazy,
//     router_shared_gu_m{2,3,4,8}, moe_down_shared_{q4k,iq4xs,iq3s}_m{2,3,4,8}, decode_ba, route_shared, hc_down_m1.

__device__ static __forceinline__ uint16_t load_u16_align2(const uint8_t* p) {
    uint16_t v;
    __builtin_memcpy(&v, p, sizeof(v));
    return v;
}

// ============================================================================
// Core Block-32 Helpers (Q4_K/Q5_K, Q8_0, Q6_K)
// ============================================================================

// 8-lane (col=0..7, 1 sudot4/lane, 32B coalesced loads) single super-block accumulation for Q4_K / Q5_K.
// Canonical formula:
//   sb_acc = 0.0f;
//   for g=0..7: sb_acc = fmaf(a.d, fmaf(bd*sv, float(dot32), (-bm*mv)*float(a.sum_qs)), sb_acc);
template<bool Five>
__device__ static __forceinline__ float q4_b32_k_sb_8lane(
        const uint8_t* __restrict__ blk, const Q8ActBlock* __restrict__ x_sb, int col) {
    const uint8_t* sc = blk + 4;
    const float bd = load_f16_align2(blk);
    const float bm = load_f16_align2(blk + 2);
    const uint32_t qh = Five ? load_u32_unaligned(blk + 16 + 4 * col) : 0u;
    float sb_acc = 0.0f;

    #pragma unroll
    for (int pair = 0; pair < 4; ++pair) {
        const uint32_t ql = load_u32_unaligned(blk + (Five ? 48 : 16) + pair * 32 + 4 * col);
        #pragma unroll
        for (int parity = 0; parity < 2; ++parity) {
            const int g = pair * 2 + parity;
            const int sv = g < 4 ? (sc[g] & 63) : ((sc[4 + g] & 15) | ((sc[g - 4] >> 6) << 4));
            const int mv = g < 4 ? (sc[g + 4] & 63) : ((sc[4 + g] >> 4) | ((sc[g] >> 6) << 4));
            const float hd = bd * float(sv);
            const float hm = -bm * float(mv);
            uint32_t v = (ql >> (parity * 4)) & 0x0f0f0f0fu;
            if (Five) v |= ((qh >> g) & 0x01010101u) << 4;
            const Q8ActBlock& a = x_sb[g];
            int dot = __builtin_amdgcn_sudot4(false, v, true, a.qs[col], 0, false);
            dot += __shfl_xor(dot, 1, 32);
            dot += __shfl_xor(dot, 2, 32);
            dot += __shfl_xor(dot, 4, 32);
            if (col == 0) {
                sb_acc = fmaf(a.d, fmaf(hd, float(dot), hm * float(a.sum_qs)), sb_acc);
            }
        }
    }
    return sb_acc;
}

// 4-lane (col=0..3, 2 sudot4/lane) single super-block accumulation for Q4_K / Q5_K (M=8 token-parallel).
template<bool Five>
__device__ static __forceinline__ float q4_b32_k_sb_4lane(
        const uint8_t* __restrict__ blk, const Q8ActBlock* __restrict__ x_sb, int col) {
    const uint8_t* sc = blk + 4;
    const float bd = load_f16_align2(blk);
    const float bm = load_f16_align2(blk + 2);
    const uint32_t qh0 = Five ? load_u32_unaligned(blk + 16 + 4 * col) : 0u;
    const uint32_t qh1 = Five ? load_u32_unaligned(blk + 32 + 4 * col) : 0u;
    float sb_acc = 0.0f;

    #pragma unroll
    for (int pair = 0; pair < 4; ++pair) {
        const uint8_t* ql_base = blk + (Five ? 48 : 16) + pair * 32 + 4 * col;
        const uint32_t ql0 = load_u32_unaligned(ql_base);
        const uint32_t ql1 = load_u32_unaligned(ql_base + 16);
        #pragma unroll
        for (int parity = 0; parity < 2; ++parity) {
            const int g = pair * 2 + parity;
            const int sv = g < 4 ? (sc[g] & 63) : ((sc[4 + g] & 15) | ((sc[g - 4] >> 6) << 4));
            const int mv = g < 4 ? (sc[g + 4] & 63) : ((sc[4 + g] >> 4) | ((sc[g] >> 6) << 4));
            const float hd = bd * float(sv);
            const float hm = -bm * float(mv);
            uint32_t v0 = (ql0 >> (parity * 4)) & 0x0f0f0f0fu;
            uint32_t v1 = (ql1 >> (parity * 4)) & 0x0f0f0f0fu;
            if (Five) {
                v0 |= ((qh0 >> g) & 0x01010101u) << 4;
                v1 |= ((qh1 >> g) & 0x01010101u) << 4;
            }
            const Q8ActBlock& a = x_sb[g];
            int dot = __builtin_amdgcn_sudot4(false, v0, true, a.qs[col], 0, false);
            dot = __builtin_amdgcn_sudot4(false, v1, true, a.qs[col + 4], dot, false);
            dot += __shfl_xor(dot, 1, 32);
            dot += __shfl_xor(dot, 2, 32);
            if (col == 0) {
                sb_acc = fmaf(a.d, fmaf(hd, float(dot), hm * float(a.sum_qs)), sb_acc);
            }
        }
    }
    return sb_acc;
}

// 4-lane multi-slot super-block accumulation for Q4_K / Q5_K (used by MoE down K=512).
template<bool Five, int M>
__device__ static __forceinline__ void q4_b32_k_sb_mN(
        const uint8_t* __restrict__ blk, const Q8ActBlock* __restrict__ x_sb,
        int x_tok_stride, int col, float sb_acc[M]) {
    const uint8_t* sc = blk + 4;
    const float bd = load_f16_align2(blk);
    const float bm = load_f16_align2(blk + 2);
    #pragma unroll
    for (int t = 0; t < M; ++t) sb_acc[t] = 0.0f;

    const uint32_t qh0 = Five ? load_u32_unaligned(blk + 16 + 4 * col) : 0u;
    const uint32_t qh1 = Five ? load_u32_unaligned(blk + 32 + 4 * col) : 0u;
    #pragma unroll
    for (int pair = 0; pair < 4; ++pair) {
        const uint8_t* ql_base = blk + (Five ? 48 : 16) + pair * 32 + 4 * col;
        const uint32_t ql0 = load_u32_unaligned(ql_base);
        const uint32_t ql1 = load_u32_unaligned(ql_base + 16);
        #pragma unroll
        for (int parity = 0; parity < 2; ++parity) {
            const int g = pair * 2 + parity;
            const int sv = g < 4 ? (sc[g] & 63) : ((sc[4 + g] & 15) | ((sc[g - 4] >> 6) << 4));
            const int mv = g < 4 ? (sc[g + 4] & 63) : ((sc[4 + g] >> 4) | ((sc[g] >> 6) << 4));
            const float hd = bd * float(sv);
            const float hm = -bm * float(mv);
            uint32_t v0 = (ql0 >> (parity * 4)) & 0x0f0f0f0fu;
            uint32_t v1 = (ql1 >> (parity * 4)) & 0x0f0f0f0fu;
            if (Five) {
                v0 |= ((qh0 >> g) & 0x01010101u) << 4;
                v1 |= ((qh1 >> g) & 0x01010101u) << 4;
            }
            #pragma unroll
            for (int t = 0; t < M; ++t) {
                const Q8ActBlock& a = x_sb[size_t(t) * x_tok_stride + g];
                int dot = __builtin_amdgcn_sudot4(false, v0, true, a.qs[col], 0, false);
                dot = __builtin_amdgcn_sudot4(false, v1, true, a.qs[col + 4], dot, false);
                dot += __shfl_xor(dot, 1, 32);
                dot += __shfl_xor(dot, 2, 32);
                if (col == 0) {
                    sb_acc[t] = fmaf(a.d, fmaf(hd, float(dot), hm * float(a.sum_qs)), sb_acc[t]);
                }
            }
        }
    }
}

// 8-lane Block-32 Q8_0 range accumulation [b_start, b_end) with 4-block MLP prefetch.
// Canonical formula: acc = fmaf(load_f16(w[b].d) * a[b].d, float(dot32), acc) in exact ascending b.
__device__ static __forceinline__ float q4_b32_q8_range_8lane(
        const uint8_t* __restrict__ wr, const Q8ActBlock* __restrict__ xp,
        int b_start, int b_end, int col) {
    float acc = 0.0f;
    int b = b_start;
    for (; b + 3 < b_end; b += 4) {
        const uint8_t* p0 = wr + size_t(b + 0) * 34;
        const uint8_t* p1 = wr + size_t(b + 1) * 34;
        const uint8_t* p2 = wr + size_t(b + 2) * 34;
        const uint8_t* p3 = wr + size_t(b + 3) * 34;
        const uint32_t w0 = load_u32_align2(p0 + 2 + 4 * col);
        const uint32_t w1 = load_u32_align2(p1 + 2 + 4 * col);
        const uint32_t w2 = load_u32_align2(p2 + 2 + 4 * col);
        const uint32_t w3 = load_u32_align2(p3 + 2 + 4 * col);
        const Q8ActBlock& a0 = xp[b + 0];
        const Q8ActBlock& a1 = xp[b + 1];
        const Q8ActBlock& a2 = xp[b + 2];
        const Q8ActBlock& a3 = xp[b + 3];
        int d0 = __builtin_amdgcn_sudot4(true, w0, true, a0.qs[col], 0, false);
        int d1 = __builtin_amdgcn_sudot4(true, w1, true, a1.qs[col], 0, false);
        int d2 = __builtin_amdgcn_sudot4(true, w2, true, a2.qs[col], 0, false);
        int d3 = __builtin_amdgcn_sudot4(true, w3, true, a3.qs[col], 0, false);
        d0 += __shfl_xor(d0, 1, 32); d0 += __shfl_xor(d0, 2, 32); d0 += __shfl_xor(d0, 4, 32);
        d1 += __shfl_xor(d1, 1, 32); d1 += __shfl_xor(d1, 2, 32); d1 += __shfl_xor(d1, 4, 32);
        d2 += __shfl_xor(d2, 1, 32); d2 += __shfl_xor(d2, 2, 32); d2 += __shfl_xor(d2, 4, 32);
        d3 += __shfl_xor(d3, 1, 32); d3 += __shfl_xor(d3, 2, 32); d3 += __shfl_xor(d3, 4, 32);
        if (col == 0) {
            acc = fmaf(load_f16_align2(p0) * a0.d, float(d0), acc);
            acc = fmaf(load_f16_align2(p1) * a1.d, float(d1), acc);
            acc = fmaf(load_f16_align2(p2) * a2.d, float(d2), acc);
            acc = fmaf(load_f16_align2(p3) * a3.d, float(d3), acc);
        }
    }
    for (; b < b_end; ++b) {
        const uint8_t* p = wr + size_t(b) * 34;
        const Q8ActBlock& a = xp[b];
        int d = __builtin_amdgcn_sudot4(true, load_u32_align2(p + 2 + 4 * col), true, a.qs[col], 0, false);
        d += __shfl_xor(d, 1, 32); d += __shfl_xor(d, 2, 32); d += __shfl_xor(d, 4, 32);
        if (col == 0) acc = fmaf(load_f16_align2(p) * a.d, float(d), acc);
    }
    return acc;
}

// 4-lane Block-32 Q8_0 range accumulation [b_start, b_end) with 4-block MLP prefetch (M=8 token-parallel).
__device__ static __forceinline__ float q4_b32_q8_range_4lane(
        const uint8_t* __restrict__ wr, const Q8ActBlock* __restrict__ xp,
        int b_start, int b_end, int col) {
    const int j = 2 * col;
    float acc = 0.0f;
    int b = b_start;
    for (; b + 3 < b_end; b += 4) {
        const uint8_t* p0 = wr + size_t(b + 0) * 34;
        const uint8_t* p1 = wr + size_t(b + 1) * 34;
        const uint8_t* p2 = wr + size_t(b + 2) * 34;
        const uint8_t* p3 = wr + size_t(b + 3) * 34;
        const uint32_t w0a = load_u32_align2(p0 + 2 + 4 * j), w0b = load_u32_align2(p0 + 6 + 4 * j);
        const uint32_t w1a = load_u32_align2(p1 + 2 + 4 * j), w1b = load_u32_align2(p1 + 6 + 4 * j);
        const uint32_t w2a = load_u32_align2(p2 + 2 + 4 * j), w2b = load_u32_align2(p2 + 6 + 4 * j);
        const uint32_t w3a = load_u32_align2(p3 + 2 + 4 * j), w3b = load_u32_align2(p3 + 6 + 4 * j);
        const Q8ActBlock& a0 = xp[b + 0];
        const Q8ActBlock& a1 = xp[b + 1];
        const Q8ActBlock& a2 = xp[b + 2];
        const Q8ActBlock& a3 = xp[b + 3];
        int d0 = __builtin_amdgcn_sudot4(true, w0a, true, a0.qs[j], 0, false);
        d0 = __builtin_amdgcn_sudot4(true, w0b, true, a0.qs[j + 1], d0, false);
        int d1 = __builtin_amdgcn_sudot4(true, w1a, true, a1.qs[j], 0, false);
        d1 = __builtin_amdgcn_sudot4(true, w1b, true, a1.qs[j + 1], d1, false);
        int d2 = __builtin_amdgcn_sudot4(true, w2a, true, a2.qs[j], 0, false);
        d2 = __builtin_amdgcn_sudot4(true, w2b, true, a2.qs[j + 1], d2, false);
        int d3 = __builtin_amdgcn_sudot4(true, w3a, true, a3.qs[j], 0, false);
        d3 = __builtin_amdgcn_sudot4(true, w3b, true, a3.qs[j + 1], d3, false);
        d0 += __shfl_xor(d0, 1, 32); d0 += __shfl_xor(d0, 2, 32);
        d1 += __shfl_xor(d1, 1, 32); d1 += __shfl_xor(d1, 2, 32);
        d2 += __shfl_xor(d2, 1, 32); d2 += __shfl_xor(d2, 2, 32);
        d3 += __shfl_xor(d3, 1, 32); d3 += __shfl_xor(d3, 2, 32);
        if (col == 0) {
            acc = fmaf(load_f16_align2(p0) * a0.d, float(d0), acc);
            acc = fmaf(load_f16_align2(p1) * a1.d, float(d1), acc);
            acc = fmaf(load_f16_align2(p2) * a2.d, float(d2), acc);
            acc = fmaf(load_f16_align2(p3) * a3.d, float(d3), acc);
        }
    }
    for (; b < b_end; ++b) {
        const uint8_t* p = wr + size_t(b) * 34;
        const Q8ActBlock& a = xp[b];
        int d = __builtin_amdgcn_sudot4(true, load_u32_align2(p + 2 + 4 * j), true, a.qs[j], 0, false);
        d = __builtin_amdgcn_sudot4(true, load_u32_align2(p + 6 + 4 * j), true, a.qs[j + 1], d, false);
        d += __shfl_xor(d, 1, 32); d += __shfl_xor(d, 2, 32);
        if (col == 0) acc = fmaf(load_f16_align2(p) * a.d, float(d), acc);
    }
    return acc;
}

__device__ static __forceinline__ float q4_b32_q8_dot_row_8lane(
        const uint8_t* __restrict__ w, int row, const Q8ActBlock* __restrict__ xp,
        int cols, int col) {
    const int nb = cols >> 5;
    return q4_b32_q8_range_8lane(w + size_t(row) * nb * 34, xp, 0, nb, col);
}

// 8-lane (col=0..7, 1 sudot4/lane, 3 dword loads per half) single Q6_K super-block accumulation.
__device__ static __forceinline__ float q4_b32_q6_sb_8lane(
        const uint8_t* __restrict__ blk, const Q8ActBlock* __restrict__ x_sb, int col, float acc) {
    const float bd = load_f16_align2(blk + 208);
    #pragma unroll
    for (int half = 0; half < 2; ++half) {
        const uint8_t* ql_h = blk + half * 64;
        const uint8_t* qh_h = blk + 128 + half * 32;
        const int8_t* sc_h = reinterpret_cast<const int8_t*>(blk + 192 + half * 8);
        const uint32_t ql0 = load_u32_unaligned(ql_h + 4 * col);
        const uint32_t ql1 = load_u32_unaligned(ql_h + 32 + 4 * col);
        const uint32_t qh  = load_u32_unaligned(qh_h + 4 * col);
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            const uint32_t ql_src = (q & 1) ? ql1 : ql0;
            const uint32_t ql4 = (ql_src >> ((q >> 1) * 4)) & 0x0f0f0f0fu;
            const uint32_t qh4 = ((qh >> (q * 2)) & 0x03030303u) << 4;
            const uint32_t w0 = ((ql4 | qh4) + 0x60606060u) ^ 0x80808080u;
            const Q8ActBlock& a = x_sb[4 * half + q];
            int d16 = __builtin_amdgcn_sudot4(true, w0, true, a.qs[col], 0, false);
            d16 += __shfl_xor(d16, 1, 32);
            d16 += __shfl_xor(d16, 2, 32);
            const int d_hi = __shfl_xor(d16, 4, 32);
            if (col == 0) {
                const int wsum = int(sc_h[2 * q]) * d16 + int(sc_h[2 * q + 1]) * d_hi;
                acc = fmaf(bd * a.d, float(wsum), acc);
            }
        }
    }
    return acc;
}

// 4-lane (col=0..3, 2 sudot4/lane, 6 dword loads per half) single Q6_K super-block accumulation (M=8).
__device__ static __forceinline__ float q4_b32_q6_sb_4lane(
        const uint8_t* __restrict__ blk, const Q8ActBlock* __restrict__ x_sb, int col, float acc) {
    const float bd = load_f16_align2(blk + 208);
    const int off = 8 * col;
    #pragma unroll
    for (int half = 0; half < 2; ++half) {
        const uint8_t* ql_h = blk + half * 64;
        const uint8_t* qh_h = blk + 128 + half * 32;
        const int8_t* sc_h = reinterpret_cast<const int8_t*>(blk + 192 + half * 8);
        const uint32_t ql0_a = load_u32_unaligned(ql_h + off);
        const uint32_t ql0_b = load_u32_unaligned(ql_h + off + 4);
        const uint32_t ql1_a = load_u32_unaligned(ql_h + 32 + off);
        const uint32_t ql1_b = load_u32_unaligned(ql_h + 32 + off + 4);
        const uint32_t qh_a  = load_u32_unaligned(qh_h + off);
        const uint32_t qh_b  = load_u32_unaligned(qh_h + off + 4);
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            const uint32_t qa_s = (q & 1) ? ql1_a : ql0_a;
            const uint32_t qb_s = (q & 1) ? ql1_b : ql0_b;
            const uint32_t w0 = ((((qa_s >> ((q >> 1) * 4)) & 0x0f0f0f0fu) | (((qh_a >> (q * 2)) & 0x03030303u) << 4)) + 0x60606060u) ^ 0x80808080u;
            const uint32_t w1 = ((((qb_s >> ((q >> 1) * 4)) & 0x0f0f0f0fu) | (((qh_b >> (q * 2)) & 0x03030303u) << 4)) + 0x60606060u) ^ 0x80808080u;
            const Q8ActBlock& a = x_sb[4 * half + q];
            int d16 = __builtin_amdgcn_sudot4(true, w0, true, a.qs[2 * col], 0, false);
            d16 = __builtin_amdgcn_sudot4(true, w1, true, a.qs[2 * col + 1], d16, false);
            d16 += __shfl_xor(d16, 1, 32);
            const int d_hi = __shfl_xor(d16, 2, 32);
            if (col == 0) {
                const int wsum = int(sc_h[2 * q]) * d16 + int(sc_h[2 * q + 1]) * d_hi;
                acc = fmaf(bd * a.d, float(wsum), acc);
            }
        }
    }
    return acc;
}

// ============================================================================
// E1/E5-v2: Dense Q5_K / Q4_K M=1..8 (1-lane = 1 full 32-elem sub-block,
// 4 SBs x 8 sub-blocks/wave = 32 lanes, ZERO dot32 __shfl_xor, 128B coalesced!)
// Grid: (ceil(rows/4), 1, 1), Block: 128 (4 rows/WG) for ALL M=1,2,3,4,8!
// ============================================================================
template<bool Five, int M>
__device__ static __forceinline__ void q4_b32_k_1lane_mN(
        const uint8_t* __restrict__ w, const Q8ActBlock* __restrict__ x,
        float* __restrict__ out, int cols, int rows) {
    constexpr int P = (M == 8) ? 9 : M; // pad M=8 to 9 to eliminate LDS bank conflicts
    __shared__ float2 sh_p[4][4][8][P];
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int u = lane >> 3;  // 0..3 (4 SBs in parallel)
    const int g = lane & 7;   // 0..7 (all 8 sub-blocks of SB in parallel)
    const int pair = g >> 1;
    const int parity = g & 1;
    const int row = int(blockIdx.x) * 4 + warp;
    if (row >= rows) return;
    const int nb = cols >> 5;
    const int blocks = cols >> 8;
    const int sb_bytes = Five ? 176 : 144;
    const uint8_t* wr = w + size_t(row) * blocks * sb_bytes;

    float total = 0.0f;
    for (int sb_base = 0; sb_base < blocks; sb_base += 4) {
        const int sb = sb_base + u;
        if (sb < blocks) {
            const uint8_t* blk = wr + size_t(sb) * sb_bytes;
            const uint8_t* sc = blk + 4;
            const float bd = load_f16_align2(blk);
            const float bm = load_f16_align2(blk + 2);
            const int sv = g < 4 ? (sc[g] & 63) : ((sc[4 + g] & 15) | ((sc[g - 4] >> 6) << 4));
            const int mv = g < 4 ? (sc[g + 4] & 63) : ((sc[4 + g] >> 4) | ((sc[g] >> 6) << 4));
            const float hd = bd * float(sv);
            const float hm = -bm * float(mv);
            const uint8_t* ql_base = blk + (Five ? 48 : 16) + pair * 32;
            uint32_t v[8];
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                uint32_t vv = (load_u32_unaligned(ql_base + 4 * j) >> (parity * 4)) & 0x0f0f0f0fu;
                if (Five) vv |= ((load_u32_unaligned(blk + 16 + 4 * j) >> g) & 0x01010101u) << 4;
                v[j] = vv;
            }
            #pragma unroll
            for (int t = 0; t < M; ++t) {
                const Q8ActBlock& a = x[size_t(t) * nb + 8 * sb + g];
                int dot = 0;
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    dot = __builtin_amdgcn_sudot4(false, v[j], true, a.qs[j], dot, false);
                }
                sh_p[warp][u][g][t] = make_float2(a.d, fmaf(hd, float(dot), hm * float(a.sum_qs)));
            }
        }
        __builtin_amdgcn_wave_barrier();
        float sb_acc = 0.0f;
        const int tok = g; // lane & 7: 0..7 -> all M tokens x 4 SBs reduce in parallel!
        if (tok < M && (sb_base + u) < blocks) {
            #pragma unroll
            for (int gg = 0; gg < 8; ++gg) {
                const float2 p = sh_p[warp][u][gg][tok];
                sb_acc = fmaf(p.x, p.y, sb_acc);
            }
        }
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            const float sv_s = __shfl(sb_acc, 8 * s + tok, 32);
            if (u == 0 && tok < M && (sb_base + s) < blocks) {
                total += sv_s;
            }
        }
        if (sb_base + 4 < blocks) __builtin_amdgcn_wave_barrier();
    }
    if (u == 0 && g < M) {
        out[size_t(g) * rows + row] = total;
    }
}

extern "C" __global__ __launch_bounds__(128) void q4_b32_q5k_wave1(
        const uint8_t* __restrict__ w, const Q8ActBlock* __restrict__ x, float* __restrict__ out, int cols, int rows) {
    q4_b32_k_1lane_mN<true, 1>(w, x, out, cols, rows);
}
extern "C" __global__ __launch_bounds__(128) void q4_b32_q4k_wave1(
        const uint8_t* __restrict__ w, const Q8ActBlock* __restrict__ x, float* __restrict__ out, int cols, int rows) {
    q4_b32_k_1lane_mN<false, 1>(w, x, out, cols, rows);
}
extern "C" __global__ __launch_bounds__(128) void q4_b32_q5k_m2(
        const uint8_t* __restrict__ w, const Q8ActBlock* __restrict__ x, float* __restrict__ out, int cols, int rows) {
    q4_b32_k_1lane_mN<true, 2>(w, x, out, cols, rows);
}
extern "C" __global__ __launch_bounds__(128) void q4_b32_q5k_m3(
        const uint8_t* __restrict__ w, const Q8ActBlock* __restrict__ x, float* __restrict__ out, int cols, int rows) {
    q4_b32_k_1lane_mN<true, 3>(w, x, out, cols, rows);
}
extern "C" __global__ __launch_bounds__(128) void q4_b32_q5k_m4(
        const uint8_t* __restrict__ w, const Q8ActBlock* __restrict__ x, float* __restrict__ out, int cols, int rows) {
    q4_b32_k_1lane_mN<true, 4>(w, x, out, cols, rows);
}
extern "C" __global__ __launch_bounds__(128) void q4_b32_q5k_m8(
        const uint8_t* __restrict__ w, const Q8ActBlock* __restrict__ x, float* __restrict__ out, int cols, int rows) {
    q4_b32_k_1lane_mN<true, 8>(w, x, out, cols, rows);
}
extern "C" __global__ __launch_bounds__(128) void q4_b32_q5k_lds_m3(
        const uint8_t* __restrict__ w, const Q8ActBlock* __restrict__ x, float* __restrict__ out, int cols, int rows) {
    q4_b32_k_1lane_mN<true, 3>(w, x, out, cols, rows);
}
extern "C" __global__ __launch_bounds__(128) void q4_b32_q5k_lds_m4(
        const uint8_t* __restrict__ w, const Q8ActBlock* __restrict__ x, float* __restrict__ out, int cols, int rows) {
    q4_b32_k_1lane_mN<true, 4>(w, x, out, cols, rows);
}
extern "C" __global__ __launch_bounds__(128) void q4_b32_q5k_lds_m8(
        const uint8_t* __restrict__ w, const Q8ActBlock* __restrict__ x, float* __restrict__ out, int cols, int rows) {
    q4_b32_k_1lane_mN<true, 8>(w, x, out, cols, rows);
}

// Arbitrary-M tail/fallback for Q5_K & Q4_K: grid=(ceil(n/4), m, 1), block=128
template<bool Five>
__device__ static __forceinline__ void q4_b32_dense_any_k_impl(
        const uint8_t* __restrict__ w, const Q8ActBlock* __restrict__ x,
        float* __restrict__ out, int cols, int rows, int m) {
    const int tok = int(blockIdx.y);
    if (tok >= m) return;
    const int nb = cols >> 5;
    q4_b32_k_1lane_mN<Five, 1>(w, x + size_t(tok) * nb, out + size_t(tok) * rows, cols, rows);
}

extern "C" __global__ __launch_bounds__(128) void q4_b32_dense_any_q5k(
        const uint8_t* __restrict__ w, const Q8ActBlock* __restrict__ x,
        float* __restrict__ out, int cols, int rows, int m) {
    q4_b32_dense_any_k_impl<true>(w, x, out, cols, rows, m);
}
extern "C" __global__ __launch_bounds__(128) void q4_b32_dense_any_q4k(
        const uint8_t* __restrict__ w, const Q8ActBlock* __restrict__ x,
        float* __restrict__ out, int cols, int rows, int m) {
    q4_b32_dense_any_k_impl<false>(w, x, out, cols, rows, m);
}

// ============================================================================
// E1/E5-2: MoE Down Q4_K / Q5_K (K=512 -> blocks=2 -> 8 lanes/row, 16 rows/WG)
// ============================================================================
template<bool Five>
__device__ static __forceinline__ float q4_b32_k_sub8_k512(
        const uint8_t* __restrict__ wr, const Q8ActBlock* __restrict__ xp, int sub) {
    const int sb = sub >> 2;
    const int col = sub & 3;
    const int sb_bytes = Five ? 176 : 144;
    const float sb_acc = q4_b32_k_sb_4lane<Five>(wr + size_t(sb) * sb_bytes, xp + 8 * sb, col);
    const float sb1 = __shfl_xor(sb_acc, 4, 32);
    return (0.0f + sb_acc) + sb1;
}

extern "C" __global__ __launch_bounds__(128) void q4_b32_moe_down_q4k(
        const uint8_t* __restrict__ w, const Q8ActBlock* __restrict__ x,
        float* __restrict__ y, int cols, int rows, const int* __restrict__ ids,
        int stride, int top) {
    (void)cols;
    const int slot = blockIdx.z;
    const int row = int(blockIdx.x) * 16 + (threadIdx.x >> 3);
    if (row >= rows) return;
    const int sub = threadIdx.x & 7;
    const int e = ids[slot];
    const int slot_stride = (slot / top) * (top + 1) + (slot % top);
    const float val = q4_b32_k_sub8_k512<false>(
        w + size_t(e) * stride + size_t(row) * 288,
        x + size_t(slot_stride) * 16, sub);
    if (!sub) y[size_t(slot_stride) * rows + row] = val;
}

extern "C" __global__ __launch_bounds__(128) void q4_b32_moe_down_q5k(
        const uint8_t* __restrict__ w, const Q8ActBlock* __restrict__ x,
        float* __restrict__ y, int cols, int rows, const int* __restrict__ ids,
        int stride, int top) {
    (void)cols;
    const int slot = blockIdx.z;
    const int row = int(blockIdx.x) * 16 + (threadIdx.x >> 3);
    if (row >= rows) return;
    const int sub = threadIdx.x & 7;
    const int e = ids[slot];
    const int slot_stride = (slot / top) * (top + 1) + (slot % top);
    const float val = q4_b32_k_sub8_k512<true>(
        w + size_t(e) * stride + size_t(row) * 352,
        x + size_t(slot_stride) * 16, sub);
    if (!sub) y[size_t(slot_stride) * rows + row] = val;
}

// Track E6: 1-lane-per-subblock (g=tid&7, ALL 8 sub-blocks of SB in parallel, 0 dot32 __shfl_xor, 2 loops only!)
template<int C>
__device__ static __forceinline__ void q4_b32_moe_down_q4k_c(
        const uint8_t* __restrict__ w, const Q8ActBlock* __restrict__ x,
        float* __restrict__ y, int cols, int rows, int e, uint32_t packed_slots,
        int stride, int top) {
    (void)cols;
    const int row = int(blockIdx.x) * 16 + (threadIdx.x >> 3);
    if (row >= rows) return;
    const int g = threadIdx.x & 7;
    const int pair = g >> 1;
    const int parity = g & 1;
    const int base = (threadIdx.x & 31) & ~7;
    const uint8_t* wr = w + size_t(e) * stride + size_t(row) * 288;

    int slot_strides[C];
    float total[C];
    #pragma unroll
    for (int c = 0; c < C; ++c) {
        const int s = int((packed_slots >> (8 * c)) & 0xffu);
        slot_strides[c] = (s / top) * (top + 1) + (s % top);
        total[c] = 0.0f;
    }

    #pragma unroll
    for (int sb = 0; sb < 2; ++sb) {
        const uint8_t* blk = wr + size_t(sb) * 144;
        const uint8_t* sc = blk + 4;
        const float bd = load_f16_align2(blk);
        const float bm = load_f16_align2(blk + 2);
        const int sv = g < 4 ? (sc[g] & 63) : ((sc[4 + g] & 15) | ((sc[g - 4] >> 6) << 4));
        const int mv = g < 4 ? (sc[g + 4] & 63) : ((sc[4 + g] >> 4) | ((sc[g] >> 6) << 4));
        const float hd = bd * float(sv);
        const float hm = -bm * float(mv);
        const uint8_t* ql_base = blk + 16 + pair * 32;
        uint32_t v[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            v[j] = (load_u32_unaligned(ql_base + 4 * j) >> (parity * 4)) & 0x0f0f0f0fu;
        }
        #pragma unroll
        for (int c = 0; c < C; ++c) {
            const Q8ActBlock& a = x[size_t(slot_strides[c]) * 16 + 8 * sb + g];
            int dot = 0;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                dot = __builtin_amdgcn_sudot4(false, v[j], true, a.qs[j], dot, false);
            }
            const float ad = a.d;
            const float inner = fmaf(hd, float(dot), hm * float(a.sum_qs));
            float sb_acc = 0.0f;
            #pragma unroll
            for (int gg = 0; gg < 8; ++gg) {
                const float ad_g = __shfl(ad, base + gg, 32);
                const float in_g = __shfl(inner, base + gg, 32);
                if (g == 0) sb_acc = fmaf(ad_g, in_g, sb_acc);
            }
            if (g == 0) total[c] += sb_acc;
        }
    }
    if (g == 0) {
        #pragma unroll
        for (int c = 0; c < C; ++c) y[size_t(slot_strides[c]) * rows + row] = total[c];
    }
}

extern "C" __global__ __launch_bounds__(128) void q4_b32_moe_down_q4k_dedup(
        const uint8_t* __restrict__ w, const Q8ActBlock* __restrict__ x,
        float* __restrict__ y, int cols, int rows, const uint32_t* __restrict__ meta,
        int stride, int top) {
    const int grp = int(blockIdx.z);
    if (grp >= int(meta[0])) return;
    const uint32_t w0 = meta[1 + 2 * grp];
    const uint32_t w1 = meta[1 + 2 * grp + 1];
    const int e = int(w0 & 0xffffu);
    const int cnt = int(w0 >> 16);
    if (cnt == 1) q4_b32_moe_down_q4k_c<1>(w, x, y, cols, rows, e, w1, stride, top);
    else if (cnt == 2) q4_b32_moe_down_q4k_c<2>(w, x, y, cols, rows, e, w1, stride, top);
    else if (cnt == 3) q4_b32_moe_down_q4k_c<3>(w, x, y, cols, rows, e, w1, stride, top);
    else q4_b32_moe_down_q4k_c<4>(w, x, y, cols, rows, e, w1, stride, top);
}

#if defined(Q4_MULTI) && defined(Q4_JOURNAL)
// Track E5: Token-parallel Block-32 Q8_0 Shared Down branch fused into Routed MoE Down.
template<int M>
__device__ static __forceinline__ void q4_b32_sd_q8_branch(
        const uint8_t* __restrict__ sd_w, const Q8ActBlock* __restrict__ x, float* __restrict__ y,
        int cols, int rows, int top, int slots) {
    const int sd_bx = (int(blockIdx.z) - slots) * int(gridDim.x) + int(blockIdx.x);
    const int row = sd_bx * 4 + (threadIdx.x >> 5);
    if (row >= rows) return;
    const int lane = threadIdx.x & 31;
    const int nb = cols >> 5;
    const int x_stride = (top + 1) * nb;
    const int y_stride = (top + 1) * rows;
    const Q8ActBlock* sx = x + size_t(top) * nb;
    float* sy = y + size_t(top) * rows;
    const uint8_t* wr = sd_w + size_t(row) * nb * 34;

    if constexpr (M == 8) {
        const int tok = lane >> 2;
        const int col = lane & 3;
        const float acc = q4_b32_q8_range_4lane(wr, sx + size_t(tok) * x_stride, 0, nb, col);
        if (col == 0) sy[size_t(tok) * y_stride + row] = acc;
    } else {
        const int tok = lane >> 3;
        if (tok >= M) return;
        const int col = lane & 7;
        const float acc = q4_b32_q8_range_8lane(wr, sx + size_t(tok) * x_stride, 0, nb, col);
        if (col == 0) sy[size_t(tok) * y_stride + row] = acc;
    }
}

template<int Fmt, int M>
__device__ static __forceinline__ void q4_b32_moe_down_shared_impl(
        const uint8_t* __restrict__ w, const uint8_t* __restrict__ sd_w,
        const Q8ActBlock* __restrict__ x, float* __restrict__ y,
        int cols, int rows, const uint32_t* __restrict__ meta, int stride, int top, int slots) {
    const int grp = int(blockIdx.z);
    if (grp >= slots) {
        q4_b32_sd_q8_branch<M>(sd_w, x, y, cols, rows, top, slots);
        return;
    }
    if (grp >= int(meta[0])) return;
    const uint32_t w0 = meta[1 + 2 * grp];
    const uint32_t w1 = meta[1 + 2 * grp + 1];
    const int e = int(w0 & 0xffffu);
    const int cnt = int(w0 >> 16);
    if constexpr (Fmt == 23) {
        if (cnt == 1) q4_bw_moe_down_iq4xs_c<1>(w, x, y, cols, rows, e, w1, stride, top);
        else if (cnt == 2) q4_bw_moe_down_iq4xs_c<2>(w, x, y, cols, rows, e, w1, stride, top);
        else if (cnt == 3) q4_bw_moe_down_iq4xs_c<3>(w, x, y, cols, rows, e, w1, stride, top);
        else q4_bw_moe_down_iq4xs_c<4>(w, x, y, cols, rows, e, w1, stride, top);
    } else if constexpr (Fmt == 21) {
        if (cnt == 1) q4_bw_moe_down_iq3s_c<1>(w, x, y, cols, rows, e, w1, stride, top);
        else if (cnt == 2) q4_bw_moe_down_iq3s_c<2>(w, x, y, cols, rows, e, w1, stride, top);
        else if (cnt == 3) q4_bw_moe_down_iq3s_c<3>(w, x, y, cols, rows, e, w1, stride, top);
        else q4_bw_moe_down_iq3s_c<4>(w, x, y, cols, rows, e, w1, stride, top);
    } else {
        if (cnt == 1) q4_b32_moe_down_q4k_c<1>(w, x, y, cols, rows, e, w1, stride, top);
        else if (cnt == 2) q4_b32_moe_down_q4k_c<2>(w, x, y, cols, rows, e, w1, stride, top);
        else if (cnt == 3) q4_b32_moe_down_q4k_c<3>(w, x, y, cols, rows, e, w1, stride, top);
        else q4_b32_moe_down_q4k_c<4>(w, x, y, cols, rows, e, w1, stride, top);
    }
}

#define Q4_B32_DEFINE_DOWN_SHARED(TAG, FMT) \
extern "C" __global__ __launch_bounds__(128) void q4_b32_moe_down_shared_##TAG##_m2( \
        const uint8_t* __restrict__ w, const uint8_t* __restrict__ sd_w, const Q8ActBlock* __restrict__ x, float* __restrict__ y, \
        int cols, int rows, const uint32_t* __restrict__ meta, int stride, int top, int slots) { \
    q4_b32_moe_down_shared_impl<FMT, 2>(w, sd_w, x, y, cols, rows, meta, stride, top, slots); } \
extern "C" __global__ __launch_bounds__(128) void q4_b32_moe_down_shared_##TAG##_m3( \
        const uint8_t* __restrict__ w, const uint8_t* __restrict__ sd_w, const Q8ActBlock* __restrict__ x, float* __restrict__ y, \
        int cols, int rows, const uint32_t* __restrict__ meta, int stride, int top, int slots) { \
    q4_b32_moe_down_shared_impl<FMT, 3>(w, sd_w, x, y, cols, rows, meta, stride, top, slots); } \
extern "C" __global__ __launch_bounds__(128) void q4_b32_moe_down_shared_##TAG##_m4( \
        const uint8_t* __restrict__ w, const uint8_t* __restrict__ sd_w, const Q8ActBlock* __restrict__ x, float* __restrict__ y, \
        int cols, int rows, const uint32_t* __restrict__ meta, int stride, int top, int slots) { \
    q4_b32_moe_down_shared_impl<FMT, 4>(w, sd_w, x, y, cols, rows, meta, stride, top, slots); } \
extern "C" __global__ __launch_bounds__(128) void q4_b32_moe_down_shared_##TAG##_m8( \
        const uint8_t* __restrict__ w, const uint8_t* __restrict__ sd_w, const Q8ActBlock* __restrict__ x, float* __restrict__ y, \
        int cols, int rows, const uint32_t* __restrict__ meta, int stride, int top, int slots) { \
    q4_b32_moe_down_shared_impl<FMT, 8>(w, sd_w, x, y, cols, rows, meta, stride, top, slots); }

Q4_B32_DEFINE_DOWN_SHARED(q4k, 12)
Q4_B32_DEFINE_DOWN_SHARED(iq4xs, 23)
Q4_B32_DEFINE_DOWN_SHARED(iq3s, 21)
#undef Q4_B32_DEFINE_DOWN_SHARED
#endif

// ============================================================================
// E1/E5-3: MoE small tiles (valid=1..4) & batch_pair for Q4_K (12) / Q5_K (13)
// Grid: (ceil(rows/4), 1, max_small), Block: 128 (4 rows/WG, token-parallel)
// ============================================================================
template<bool Five, int Valid>
__device__ static __forceinline__ void q4_b32_moe_small_k_impl(
        const uint8_t* __restrict__ w, const Q8ActBlock* __restrict__ in,
        float* __restrict__ out, int cols, int rows) {
    const int row = int(blockIdx.x) * 4 + (threadIdx.x >> 5);
    if (row >= rows) return;
    const int lane = threadIdx.x & 31;
    const int tok = lane >> 3;
    if (tok >= Valid) return;
    const int col = lane & 7;
    const int nb = cols >> 5;
    const int blocks = cols >> 8;
    const int sb_bytes = Five ? 176 : 144;
    const uint8_t* wr = w + size_t(row) * blocks * sb_bytes;
    const Q8ActBlock* xp = in + size_t(tok) * nb;

    float total = 0.0f;
    for (int sb = 0; sb < blocks; ++sb) {
        const float sb_acc = q4_b32_k_sb_8lane<Five>(wr + size_t(sb) * sb_bytes, xp + 8 * sb, col);
        if (col == 0) total += sb_acc;
    }
    if (col == 0) out[size_t(tok) * rows + row] = total;
}

extern "C" __global__ __launch_bounds__(128) void q4_b32_moe_project_small_k(
        const uint8_t* __restrict__ w, int fmt, const Q8ActBlock* __restrict__ in,
        float* __restrict__ out, int cols, int rows, const int* __restrict__ map,
        int stride, int slots) {
    const int p = blockIdx.z;
    if (p >= map[4 * slots + 1]) return;
    const int desc = map[slots - 1 - p];
    const int start = (desc >> 8) & 65535;
    const int alloc = desc >> 24;
    w += size_t(desc & 255) * stride;
    in += size_t(start) * (cols >> 5);
    out += size_t(start) * rows;
    if (fmt == 13) {
        if (alloc == 4) q4_b32_moe_small_k_impl<true, 4>(w, in, out, cols, rows);
        else q4_b32_moe_small_k_impl<true, 2>(w, in, out, cols, rows);
    } else {
        if (alloc == 4) q4_b32_moe_small_k_impl<false, 4>(w, in, out, cols, rows);
        else q4_b32_moe_small_k_impl<false, 2>(w, in, out, cols, rows);
    }
}

extern "C" __global__ __launch_bounds__(128) void q4_b32_batch_pair_k(
        const uint8_t* __restrict__ w, int fmt, const Q8ActBlock* __restrict__ in,
        float* __restrict__ out, int cols, int rows, const int* __restrict__ pairs,
        int stride, int slots) {
    const int p = blockIdx.z;
    if (p >= pairs[3 * slots]) return;
    w += size_t(pairs[3 * p]) * stride;
    in += size_t(p) * 2 * (cols >> 5);
    out += size_t(p) * 2 * rows;
    if (fmt == 13) q4_b32_moe_small_k_impl<true, 2>(w, in, out, cols, rows);
    else q4_b32_moe_small_k_impl<false, 2>(w, in, out, cols, rows);
}

// ============================================================================
// E2/E5-v2: Unified Block-32 Exact Contract for Q8_0 (fmt=8)
// M=1 wave1 / dense_any: 1-lane = 1 full 32-elem Q8_0 block (32 blocks/wave,
//   0 __shfl_xor, 1 KiB LDS, block=128 -> 2,048 waves on N=2048!)
// M=2,3,4,8: token-parallel 0-LDS (already 1.67x faster than B32=0!)
// ============================================================================

__device__ static __forceinline__ int q4_b32_q8_dot32_1lane(
        const uint8_t* __restrict__ p, const Q8ActBlock& a) {
    int d = 0;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        d = __builtin_amdgcn_sudot4(true, load_u32_align2(p + 2 + 4 * j), true, a.qs[j], d, false);
    }
    return d;
}

// Track E6: Coalesced 4-lane Q8_0 with wave-local LDS (0 cross-wave s_barrier stalls!)
template<int M>
__device__ static __forceinline__ void q4_b32_q8_coal_mN(
        const uint8_t* __restrict__ w, const Q8ActBlock* __restrict__ x,
        float* __restrict__ out, int cols, int rows, int x_stride, int y_stride, int tok_base) {
    constexpr int P = (M > 1) ? 33 : 32;
    __shared__ float2 sh[4][M][P];
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2;   // 0..7 (8 consecutive Q8_0 blocks = 272B coalesced!)
    const int col = lane & 3;  // 0..3 (4 lanes/block)
    const int j = 2 * col;
    const int row = int(blockIdx.x) * 4 + warp;
    if (row >= rows) return;
    const int nb = cols >> 5;
    const uint8_t* wr = w + size_t(row) * nb * 34;
    const Q8ActBlock* xb = x + size_t(tok_base) * x_stride;

    float acc = 0.0f;
    for (int b_base = 0; b_base < nb; b_base += 32) {
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int b = b_base + 8 * k + g;
            if (b < nb) {
                const uint8_t* p = wr + size_t(b) * 34;
                const uint32_t w0 = load_u32_align2(p + 2 + 4 * j);
                const uint32_t w1 = load_u32_align2(p + 6 + 4 * j);
                const float wd = load_f16_align2(p);
                #pragma unroll
                for (int t = 0; t < M; ++t) {
                    const Q8ActBlock& a = xb[size_t(t) * x_stride + b];
                    int d = __builtin_amdgcn_sudot4(true, w0, true, a.qs[j], 0, false);
                    d = __builtin_amdgcn_sudot4(true, w1, true, a.qs[j + 1], d, false);
                    d += __shfl_xor(d, 1, 32);
                    d += __shfl_xor(d, 2, 32);
                    if (col == 0) sh[warp][t][8 * k + g] = make_float2(wd * a.d, float(d));
                }
            }
        }
        __builtin_amdgcn_wave_barrier();
        if (lane < M) {
            const int lim = (b_base + 32 < nb) ? 32 : (nb - b_base);
            const float2* sp = sh[warp][lane];
            #pragma unroll
            for (int s = 0; s < lim; ++s) {
                acc = fmaf(sp[s].x, sp[s].y, acc);
            }
        }
        if (b_base + 32 < nb) __builtin_amdgcn_wave_barrier();
    }
    if (lane < M) out[size_t(tok_base + lane) * y_stride + row] = acc;
}

// grid=(ceil(rows/4), z, 1), block=128 (4 waves = 4 rows/WG)
extern "C" __global__ __launch_bounds__(128) void q4_b32_q8_wave1(
        const uint8_t* __restrict__ w, const Q8ActBlock* __restrict__ x,
        float* __restrict__ out, int cols, int rows, int x_stride, int y_stride) {
    q4_b32_q8_coal_mN<1>(w, x, out, cols, rows, x_stride, y_stride, int(blockIdx.y));
}

// grid=(ceil(rows/4), m, 1), block=128
extern "C" __global__ __launch_bounds__(128) void q4_b32_dense_any_q8(
        const uint8_t* __restrict__ w, const Q8ActBlock* __restrict__ x,
        float* __restrict__ out, int cols, int rows, int m) {
    const int tok = int(blockIdx.y);
    if (tok >= m) return;
    q4_b32_q8_coal_mN<1>(w, x, out, cols, rows, cols >> 5, rows, tok);
}

extern "C" __global__ __launch_bounds__(128) void q4_b32_q8_m2(
        const uint8_t* __restrict__ w, const Q8ActBlock* __restrict__ x,
        float* __restrict__ out, int cols, int rows, int x_stride, int y_stride) {
    q4_b32_q8_coal_mN<2>(w, x, out, cols, rows, x_stride, y_stride, 0);
}
extern "C" __global__ __launch_bounds__(128) void q4_b32_q8_m3(
        const uint8_t* __restrict__ w, const Q8ActBlock* __restrict__ x,
        float* __restrict__ out, int cols, int rows, int x_stride, int y_stride) {
    q4_b32_q8_coal_mN<3>(w, x, out, cols, rows, x_stride, y_stride, 0);
}
extern "C" __global__ __launch_bounds__(128) void q4_b32_q8_m4(
        const uint8_t* __restrict__ w, const Q8ActBlock* __restrict__ x,
        float* __restrict__ out, int cols, int rows, int x_stride, int y_stride) {
    q4_b32_q8_coal_mN<4>(w, x, out, cols, rows, x_stride, y_stride, 0);
}
extern "C" __global__ __launch_bounds__(128) void q4_b32_q8_m8(
        const uint8_t* __restrict__ w, const Q8ActBlock* __restrict__ x,
        float* __restrict__ out, int cols, int rows, int x_stride, int y_stride) {
    // Zero-LDS, zero-barrier 4-block MLP token-parallel M=8 (beats B32=0 on delta_proj_out & q_proj!)
    const int row = int(blockIdx.x) * 4 + (threadIdx.x >> 5);
    if (row >= rows) return;
    const int lane = threadIdx.x & 31;
    const int tok = lane >> 2;
    const int col = lane & 3;
    const int nb = cols >> 5;
    const float acc = q4_b32_q8_range_4lane(
        w + size_t(row) * nb * 34, x + size_t(tok) * x_stride, 0, nb, col);
    if (col == 0) out[size_t(tok) * y_stride + row] = acc;
}

// Track E5-v3: Coalesced Q8_0 Pair: grid=(rows, 2, z), block=256 (ALL 64 blocks of K=2048 in 1 pass, 4 lanes/block!)
template<int M>
__device__ static __forceinline__ void q4_b32_q8_pair_coal_mN(
        const uint8_t* __restrict__ left, const uint8_t* __restrict__ right,
        const Q8ActBlock* __restrict__ x, float* __restrict__ y0, float* __restrict__ y1,
        int cols, int rows, int y_stride, int y_offset, int tok_base) {
    (void)rows;
    constexpr int P = (M > 1) ? 65 : 64;
    __shared__ float2 sh[M][P];
    const int row = int(blockIdx.x);
    const bool is_right = blockIdx.y != 0;
    const int tid = threadIdx.x;
    const int g = tid >> 2;   // 0..63 (all 64 blocks in 1 pass for K=2048!)
    const int col = tid & 3;  // 0..3 (4 lanes/block = 100% coalesced!)
    const int j = 2 * col;
    const int nb = cols >> 5;
    const uint8_t* wr = (is_right ? right : left) + size_t(row) * nb * 34;
    const Q8ActBlock* xb = x + size_t(tok_base) * nb;
    float* dst = is_right ? y1 : y0;

    float acc = 0.0f;
    for (int b_base = 0; b_base < nb; b_base += 64) {
        const int b = b_base + g;
        if (b < nb) {
            const uint8_t* p = wr + size_t(b) * 34;
            const uint32_t w0 = load_u32_align2(p + 2 + 4 * j);
            const uint32_t w1 = load_u32_align2(p + 6 + 4 * j);
            const float wd = load_f16_align2(p);
            #pragma unroll
            for (int t = 0; t < M; ++t) {
                const Q8ActBlock& a = xb[size_t(t) * nb + b];
                int d = __builtin_amdgcn_sudot4(true, w0, true, a.qs[j], 0, false);
                d = __builtin_amdgcn_sudot4(true, w1, true, a.qs[j + 1], d, false);
                d += __shfl_xor(d, 1, 32);
                d += __shfl_xor(d, 2, 32);
                if (col == 0) sh[t][g] = make_float2(wd * a.d, float(d));
            }
        }
        __syncthreads();
        if (tid < M) {
            const int lim = (b_base + 64 < nb) ? 64 : (nb - b_base);
            const float2* sp = sh[tid];
            #pragma unroll
            for (int s = 0; s < lim; ++s) {
                acc = fmaf(sp[s].x, sp[s].y, acc);
            }
        }
        if (b_base + 64 < nb) __syncthreads();
    }
    if (tid < M) dst[size_t(tok_base + tid) * y_stride + y_offset + row] = acc;
}

extern "C" __global__ __launch_bounds__(256) void q4_b32_q8_pair_cta256(
        const uint8_t* __restrict__ left, const uint8_t* __restrict__ right,
        const Q8ActBlock* __restrict__ x, float* __restrict__ y0, float* __restrict__ y1,
        int cols, int rows, int y_stride, int y_offset) {
    q4_b32_q8_pair_coal_mN<1>(left, right, x, y0, y1, cols, rows, y_stride, y_offset, int(blockIdx.z));
}
extern "C" __global__ __launch_bounds__(256) void q4_b32_q8_pair_m2(
        const uint8_t* __restrict__ left, const uint8_t* __restrict__ right,
        const Q8ActBlock* __restrict__ x, float* __restrict__ y0, float* __restrict__ y1,
        int cols, int rows, int y_stride, int y_offset) {
    q4_b32_q8_pair_coal_mN<2>(left, right, x, y0, y1, cols, rows, y_stride, y_offset, 0);
}
extern "C" __global__ __launch_bounds__(256) void q4_b32_q8_pair_m3(
        const uint8_t* __restrict__ left, const uint8_t* __restrict__ right,
        const Q8ActBlock* __restrict__ x, float* __restrict__ y0, float* __restrict__ y1,
        int cols, int rows, int y_stride, int y_offset) {
    q4_b32_q8_pair_coal_mN<3>(left, right, x, y0, y1, cols, rows, y_stride, y_offset, 0);
}
extern "C" __global__ __launch_bounds__(256) void q4_b32_q8_pair_m4(
        const uint8_t* __restrict__ left, const uint8_t* __restrict__ right,
        const Q8ActBlock* __restrict__ x, float* __restrict__ y0, float* __restrict__ y1,
        int cols, int rows, int y_stride, int y_offset) {
    q4_b32_q8_pair_coal_mN<4>(left, right, x, y0, y1, cols, rows, y_stride, y_offset, 0);
}
extern "C" __global__ __launch_bounds__(256) void q4_b32_q8_pair_m8(
        const uint8_t* __restrict__ left, const uint8_t* __restrict__ right,
        const Q8ActBlock* __restrict__ x, float* __restrict__ y0, float* __restrict__ y1,
        int cols, int rows, int y_stride, int y_offset) {
    q4_b32_q8_pair_coal_mN<8>(left, right, x, y0, y1, cols, rows, y_stride, y_offset, 0);
}

// ============================================================================
// E2/E5-5: 4-Split Block-32 Exact HC Down (K=8192, N=260 or head N=256)
// ============================================================================
__device__ static __forceinline__ void q4_b32_hc_store(
        float* __restrict__ low, int m, int tok, int row, int rank, int hc, float sum) {
    const float v = sum / float(hc);
    const float sig = 1.0f / (1.0f + expf(-v));
    if (row < rank) {
        low[size_t(tok) * rank + row] = v * sig;
    } else {
        low[size_t(m) * rank + size_t(tok) * hc + (row - rank)] = 2.0f * sig;
    }
}

// M=1 high-occupancy split-K: grid=(rows, 4, z), block=32 (0 LDS, 0 barriers, 1,040 WGs on N=260!)
extern "C" __global__ __launch_bounds__(32) void q4_b32_hc_down_split4(
        const uint8_t* __restrict__ w, const Q8ActBlock* __restrict__ x,
        float* __restrict__ partials, int cols, int rows) {
    const int lane = threadIdx.x;
    if (lane >= 8) return;
    const int row = int(blockIdx.x);
    const int sp = int(blockIdx.y);
    const int tok = int(blockIdx.z);
    const int nb = cols >> 5;
    const int b_per = nb >> 2;
    const int b0 = sp * b_per;
    const float acc = q4_b32_q8_range_8lane(
        w + size_t(row) * nb * 34, x + size_t(tok) * nb, b0, b0 + b_per, lane);
    if (lane == 0) partials[(size_t(tok) * rows + row) * 4 + sp] = acc;
}

// Grid=(ceil(rows/32), 1, z), block=32 (all 32 lanes active)
extern "C" __global__ __launch_bounds__(32) void q4_b32_hc_down_reduce(
        const float* __restrict__ partials, float* __restrict__ low,
        int rows, int rank, int hc) {
    const int row = int(blockIdx.x) * 32 + threadIdx.x;
    if (row >= rows) return;
    const int tok = int(blockIdx.z);
    const float* p = partials + (size_t(tok) * rows + row) * 4;
    const float sum = ((p[0] + p[1]) + p[2]) + p[3];
    q4_b32_hc_store(low, int(gridDim.z), tok, row, rank, hc, sum);
}

// Single-launch M=1 4-split Block-32 HC Down: grid=(rows, 1, 1), block=256 (2,080 waves on N=260!)
// Track E5-v3: 4-lane coalesced (16 consecutive blocks/iter per split, 100% coalesced 272B/wave, 1 barrier, 0 bank conflicts!)
extern "C" __global__ __launch_bounds__(256) void q4_b32_hc_down_m1(
        const uint8_t* __restrict__ w, const Q8ActBlock* __restrict__ x,
        float* __restrict__ low, int cols, int rank, int hc) {
    __shared__ float2 sh[4][65];
    const int row = int(blockIdx.x);
    const int tid = threadIdx.x;
    const int sp = tid >> 6;          // 0..3 (4 splits)
    const int l64 = tid & 63;
    const int g = l64 >> 2;           // 0..15 (16 consecutive blocks)
    const int col = l64 & 3;          // 0..3 (4 lanes/block)
    const int j = 2 * col;
    const int nb = cols >> 5;
    const uint8_t* wr = w + size_t(row) * nb * 34;

    if (nb == 256) {
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int b = sp * 64 + 16 * k + g;
            const uint8_t* p = wr + size_t(b) * 34;
            const Q8ActBlock& a = x[b];
            int d = __builtin_amdgcn_sudot4(true, load_u32_align2(p + 2 + 4 * j), true, a.qs[j], 0, false);
            d = __builtin_amdgcn_sudot4(true, load_u32_align2(p + 6 + 4 * j), true, a.qs[j + 1], d, false);
            d += __shfl_xor(d, 1, 32);
            d += __shfl_xor(d, 2, 32);
            if (col == 0) sh[sp][16 * k + g] = make_float2(load_f16_align2(p) * a.d, float(d));
        }
        __syncthreads();
        if (tid < 32) {
            float acc = 0.0f;
            if (tid < 4) {
                const float2* sp_p = sh[tid];
                #pragma unroll
                for (int s = 0; s < 64; ++s) acc = fmaf(sp_p[s].x, sp_p[s].y, acc);
            }
            const float p1 = __shfl(acc, 1, 32);
            const float p2 = __shfl(acc, 2, 32);
            const float p3 = __shfl(acc, 3, 32);
            if (tid == 0) {
                const float sum = ((acc + p1) + p2) + p3;
                q4_b32_hc_store(low, 1, 0, row, rank, hc, sum);
            }
        }
        return;
    }
    const int b_per = nb >> 2;
    float sp_acc = 0.0f;
    for (int off = 0; off < b_per; off += 64) {
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int idx = off + 16 * k + g;
            if (idx < b_per) {
                const int b = sp * b_per + idx;
                const uint8_t* p = wr + size_t(b) * 34;
                const Q8ActBlock& a = x[b];
                int d = __builtin_amdgcn_sudot4(true, load_u32_align2(p + 2 + 4 * j), true, a.qs[j], 0, false);
                d = __builtin_amdgcn_sudot4(true, load_u32_align2(p + 6 + 4 * j), true, a.qs[j + 1], d, false);
                d += __shfl_xor(d, 1, 32);
                d += __shfl_xor(d, 2, 32);
                if (col == 0) sh[sp][16 * k + g] = make_float2(load_f16_align2(p) * a.d, float(d));
            }
        }
        __syncthreads();
        if (tid < 4) {
            const int lim = (off + 64 < b_per) ? 64 : (b_per - off);
            const float2* sp_p = sh[tid];
            for (int s = 0; s < lim; ++s) sp_acc = fmaf(sp_p[s].x, sp_p[s].y, sp_acc);
        }
        if (off + 64 < b_per) __syncthreads();
    }
    if (tid < 32) {
        const float p1 = __shfl(sp_acc, 1, 32);
        const float p2 = __shfl(sp_acc, 2, 32);
        const float p3 = __shfl(sp_acc, 3, 32);
        if (tid == 0) {
            q4_b32_hc_store(low, 1, 0, row, rank, hc, ((sp_acc + p1) + p2) + p3);
        }
    }
}

// Track E5-v4: M=2,3,4 coalesced 4-lane weight-sharing HC Down: grid=(rows, 1, 1), block=256 (2,080 waves, 1 barrier!)
template<int M>
__device__ static __forceinline__ void q4_b32_hc_down_coal_mN(
        const uint8_t* __restrict__ w, const Q8ActBlock* __restrict__ x,
        float* __restrict__ low, int cols, int rank, int hc) {
    __shared__ float2 sh[4][M][65];
    const int row = int(blockIdx.x);
    const int tid = threadIdx.x;
    const int sp = tid >> 6;
    const int l64 = tid & 63;
    const int g = l64 >> 2;
    const int col = l64 & 3;
    const int j = 2 * col;
    const int nb = cols >> 5;
    const uint8_t* wr = w + size_t(row) * nb * 34;

    if (nb == 256) {
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int b = sp * 64 + 16 * k + g;
            const uint8_t* p = wr + size_t(b) * 34;
            const uint32_t w0 = load_u32_align2(p + 2 + 4 * j);
            const uint32_t w1 = load_u32_align2(p + 6 + 4 * j);
            const float wd = load_f16_align2(p);
            #pragma unroll
            for (int t = 0; t < M; ++t) {
                const Q8ActBlock& a = x[size_t(t) * nb + b];
                int d = __builtin_amdgcn_sudot4(true, w0, true, a.qs[j], 0, false);
                d = __builtin_amdgcn_sudot4(true, w1, true, a.qs[j + 1], d, false);
                d += __shfl_xor(d, 1, 32);
                d += __shfl_xor(d, 2, 32);
                if (col == 0) sh[sp][t][16 * k + g] = make_float2(wd * a.d, float(d));
            }
        }
        __syncthreads();
        if (tid < 32) {
            const int r_tok = tid >> 2;
            const int r_sp = tid & 3;
            float acc = 0.0f;
            if (r_tok < M) {
                const float2* sp_p = sh[r_sp][r_tok];
                #pragma unroll
                for (int s = 0; s < 64; ++s) acc = fmaf(sp_p[s].x, sp_p[s].y, acc);
            }
            const float p1 = __shfl(acc, r_tok * 4 + 1, 32);
            const float p2 = __shfl(acc, r_tok * 4 + 2, 32);
            const float p3 = __shfl(acc, r_tok * 4 + 3, 32);
            if (r_tok < M && r_sp == 0) {
                q4_b32_hc_store(low, M, r_tok, row, rank, hc, ((acc + p1) + p2) + p3);
            }
        }
        return;
    }
    const int b_per = nb >> 2;
    float sp_acc = 0.0f;
    const int r_tok = tid >> 2;
    const int r_sp = tid & 3;
    for (int off = 0; off < b_per; off += 64) {
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int idx = off + 16 * k + g;
            if (idx < b_per) {
                const int b = sp * b_per + idx;
                const uint8_t* p = wr + size_t(b) * 34;
                const uint32_t w0 = load_u32_align2(p + 2 + 4 * j);
                const uint32_t w1 = load_u32_align2(p + 6 + 4 * j);
                const float wd = load_f16_align2(p);
                #pragma unroll
                for (int t = 0; t < M; ++t) {
                    const Q8ActBlock& a = x[size_t(t) * nb + b];
                    int d = __builtin_amdgcn_sudot4(true, w0, true, a.qs[j], 0, false);
                    d = __builtin_amdgcn_sudot4(true, w1, true, a.qs[j + 1], d, false);
                    d += __shfl_xor(d, 1, 32);
                    d += __shfl_xor(d, 2, 32);
                    if (col == 0) sh[sp][t][16 * k + g] = make_float2(wd * a.d, float(d));
                }
            }
        }
        __syncthreads();
        if (tid < 32 && r_tok < M) {
            const int lim = (off + 64 < b_per) ? 64 : (b_per - off);
            const float2* sp_p = sh[r_sp][r_tok];
            for (int s = 0; s < lim; ++s) sp_acc = fmaf(sp_p[s].x, sp_p[s].y, sp_acc);
        }
        if (off + 64 < b_per) __syncthreads();
    }
    if (tid < 32) {
        const float p1 = __shfl(sp_acc, r_tok * 4 + 1, 32);
        const float p2 = __shfl(sp_acc, r_tok * 4 + 2, 32);
        const float p3 = __shfl(sp_acc, r_tok * 4 + 3, 32);
        if (r_tok < M && r_sp == 0) {
            q4_b32_hc_store(low, M, r_tok, row, rank, hc, ((sp_acc + p1) + p2) + p3);
        }
    }
}

// M=8: 4 waves = 4 splits, grid=(rows, 1, 1), block=128 (zero-LDS K-loop, beats B32=0 at M=8!)
template<int M>
__device__ static __forceinline__ void q4_b32_hc_down_tp_mN(
        const uint8_t* __restrict__ w, const Q8ActBlock* __restrict__ x,
        float* __restrict__ low, int cols, int rank, int hc) {
    __shared__ float sh_sp[4][M];
    const int row = int(blockIdx.x);
    const int tid = threadIdx.x;
    const int sp = tid >> 5;
    const int lane = tid & 31;
    const int nb = cols >> 5;
    const int b_per = nb >> 2;
    const int b0 = sp * b_per;
    const uint8_t* wr = w + size_t(row) * nb * 34;

    if constexpr (M == 8) {
        const int tok = lane >> 2;
        const int col = lane & 3;
        const float acc = q4_b32_q8_range_4lane(wr, x + size_t(tok) * nb, b0, b0 + b_per, col);
        if (col == 0) sh_sp[sp][tok] = acc;
    } else {
        const int tok = lane >> 3;
        const int col = lane & 7;
        if (tok < M) {
            const float acc = q4_b32_q8_range_8lane(wr, x + size_t(tok) * nb, b0, b0 + b_per, col);
            if (col == 0) sh_sp[sp][tok] = acc;
        }
    }
    __syncthreads();
    if (tid < M) {
        const float sum = ((sh_sp[0][tid] + sh_sp[1][tid]) + sh_sp[2][tid]) + sh_sp[3][tid];
        q4_b32_hc_store(low, M, tid, row, rank, hc, sum);
    }
}

#ifdef Q4_JOURNAL
// E7: Small verify tiles. One lane owns the entire 32-element integer dot.
// Only the integer work is redistributed. Preserve B32's FP32 FMA chain,
// and, for HC, the four independent splits and the ordered final additions.
template<int M>
__device__ static __forceinline__ void q4_e7_hc(
        const uint8_t* w, const Q8ActBlock* x, float* low, int cols, int rank, int hc) {
    __shared__ float2 sh[M * 4][65];
    const int tid = threadIdx.x, row = blockIdx.x;
    const int nb = cols >> 5; // dispatch only for K=8192
    const uint8_t* p = w + (size_t(row) * nb + tid) * 34;
    const float wd = load_f16_align2(p);
    #pragma unroll
    for (int t = 0; t < M; ++t) {
        const Q8ActBlock& a = x[t * nb + tid];
        sh[4 * t + (tid >> 6)][tid & 63] = make_float2(wd * a.d, float(q4_b32_q8_dot32_1lane(p, a)));
    }
    __syncthreads();
    if (tid < 32) {
        float acc = 0.0f;
        if (tid < 4 * M) {
            #pragma unroll
            for (int i = 0; i < 64; ++i) acc = fmaf(sh[tid][i].x, sh[tid][i].y, acc);
        }
        const float s1 = __shfl(acc, 1, 4);
        const float s2 = __shfl(acc, 2, 4);
        const float s3 = __shfl(acc, 3, 4);
        if (tid < 4 * M && !(tid & 3))
            q4_b32_hc_store(low, M, tid >> 2, row, rank, hc, ((acc + s1) + s2) + s3);
    }
}
template<int M>
__device__ static __forceinline__ void q4_e7_q8(
        const uint8_t* w, const Q8ActBlock* x, float* out, int cols, int rows, int xs, int ys) {
    __shared__ float2 sh[4][M][33];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp, nb = cols >> 5;
    if (row >= rows) return;
    float acc = 0.0f;
    for (int base = 0; base < nb; base += 32) {
        const int b = base + lane;
        if (b < nb) {
            const uint8_t* p = w + (size_t(row) * nb + b) * 34;
            const float wd = load_f16_align2(p);
            #pragma unroll
            for (int t = 0; t < M; ++t) {
                const Q8ActBlock& a = x[size_t(t) * xs + b];
                sh[warp][t][lane] = make_float2(wd * a.d, float(q4_b32_q8_dot32_1lane(p, a)));
            }
        }
        __builtin_amdgcn_wave_barrier();
        if (lane < M) {
            #pragma unroll
            for (int i = 0; i < 32; ++i) {
                if (base + i < nb) acc = fmaf(sh[warp][lane][i].x, sh[warp][lane][i].y, acc);
            }
        }
        __builtin_amdgcn_wave_barrier();
    }
    if (lane < M) out[size_t(lane) * ys + row] = acc;
}
#define Q4_E7_VERIFY(M) \
extern "C" __global__ __launch_bounds__(256) void q4_e7_hc_m##M( \
        const uint8_t* w, const Q8ActBlock* x, float* y, int k, int r, int h) { \
    q4_e7_hc<M>(w, x, y, k, r, h); \
} \
extern "C" __global__ __launch_bounds__(128) void q4_e7_q8_m##M( \
        const uint8_t* w, const Q8ActBlock* x, float* y, int k, int n, int xs, int ys) { \
    q4_e7_q8<M>(w, x, y, k, n, xs, ys); \
}
Q4_E7_VERIFY(2)
Q4_E7_VERIFY(3)
Q4_E7_VERIFY(4)
#undef Q4_E7_VERIFY
extern "C" __global__ __launch_bounds__(128) void q4_e7_q8_m8(
        const uint8_t* w, const Q8ActBlock* x, float* y, int k, int n, int xs, int ys) {
    q4_e7_q8<8>(w, x, y, k, n, xs, ys);
}
// For eight tokens, each thread handles blocks tid and tid+128.
extern "C" __global__ __launch_bounds__(128) void q4_e7_hc_m8(
        const uint8_t* w, const Q8ActBlock* x, float* low, int cols, int rank, int hc) {
    __shared__ float2 sh[32][65];
    const int tid = threadIdx.x, row = blockIdx.x, nb = cols >> 5;
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int b = tid + i * 128;
        const uint8_t* p = w + (size_t(row) * nb + b) * 34;
        const float wd = load_f16_align2(p);
        #pragma unroll
        for (int t = 0; t < 8; ++t) {
            const Q8ActBlock& a = x[t * nb + b];
            sh[t * 4 + (b >> 6)][b & 63] = make_float2(wd * a.d, float(q4_b32_q8_dot32_1lane(p, a)));
        }
    }
    __syncthreads();
    if (tid < 32) {
        float acc = 0.0f;
        #pragma unroll
        for (int i = 0; i < 64; ++i) acc = fmaf(sh[tid][i].x, sh[tid][i].y, acc);
        const float s1 = __shfl(acc, 1, 4);
        const float s2 = __shfl(acc, 2, 4);
        const float s3 = __shfl(acc, 3, 4);
        if (!(tid & 3)) q4_b32_hc_store(low, 8, tid >> 2, row, rank, hc, ((acc + s1) + s2) + s3);
    }
}
#endif

extern "C" __global__ __launch_bounds__(256) void q4_b32_hc_down_m2(
        const uint8_t* __restrict__ w, const Q8ActBlock* __restrict__ x,
        float* __restrict__ low, int cols, int rank, int hc) {
    q4_b32_hc_down_coal_mN<2>(w, x, low, cols, rank, hc);
}
extern "C" __global__ __launch_bounds__(256) void q4_b32_hc_down_m3(
        const uint8_t* __restrict__ w, const Q8ActBlock* __restrict__ x,
        float* __restrict__ low, int cols, int rank, int hc) {
    q4_b32_hc_down_coal_mN<3>(w, x, low, cols, rank, hc);
}
extern "C" __global__ __launch_bounds__(256) void q4_b32_hc_down_m4(
        const uint8_t* __restrict__ w, const Q8ActBlock* __restrict__ x,
        float* __restrict__ low, int cols, int rank, int hc) {
    q4_b32_hc_down_coal_mN<4>(w, x, low, cols, rank, hc);
}
extern "C" __global__ __launch_bounds__(128) void q4_b32_hc_down_m8(
        const uint8_t* __restrict__ w, const Q8ActBlock* __restrict__ x,
        float* __restrict__ low, int cols, int rank, int hc) {
    q4_b32_hc_down_tp_mN<8>(w, x, low, cols, rank, hc);
}

// Arbitrary-M HC Down: grid=(rows, m, 1), block=128 (4 waves = 4 splits, 1 single barrier!)
extern "C" __global__ __launch_bounds__(128) void q4_b32_hc_down_any(
        const uint8_t* __restrict__ w, const Q8ActBlock* __restrict__ x,
        float* __restrict__ low, int cols, int rank, int hc, int m) {
    __shared__ float sh_sp[4];
    const int row = int(blockIdx.x);
    const int tok = int(blockIdx.y);
    if (row >= rank + hc || tok >= m) return;
    const int tid = threadIdx.x;
    const int sp = tid >> 5;
    const int lane = tid & 31;
    const int nb = cols >> 5;
    const int b_per = nb >> 2;
    const int b0 = sp * b_per;
    if (lane < 8) {
        const float acc = q4_b32_q8_range_8lane(
            w + size_t(row) * nb * 34, x + size_t(tok) * nb, b0, b0 + b_per, lane);
        if (lane == 0) sh_sp[sp] = acc;
    }
    __syncthreads();
    if (tid == 0) {
        const float sum = ((sh_sp[0] + sh_sp[1]) + sh_sp[2]) + sh_sp[3];
        q4_b32_hc_store(low, m, tok, row, rank, hc, sum);
    }
}

// ============================================================================
// E3a/E5-6: Unified Block-32 Exact Contract for Q6_K (fmt=14) + Fused HC Up+Mix+Pack
// ============================================================================

// grid=(ceil(rows/8), 1, 1), block=64 (2 waves x 4 rows/wave, 8 lanes/row, 3-load/half)
extern "C" __global__ __launch_bounds__(64) void q4_b32_q6_wave1(
        const uint8_t* __restrict__ w, const Q8ActBlock* __restrict__ x,
        float* __restrict__ out, int cols, int rows) {
    const int row = int(blockIdx.x) * 8 + (threadIdx.x >> 3);
    if (row >= rows) return;
    const int col = threadIdx.x & 7;
    const int n_sb = cols >> 8;
    const uint8_t* wr = w + size_t(row) * n_sb * 210;
    float acc = 0.0f;
    for (int sb = 0; sb < n_sb; ++sb) {
        acc = q4_b32_q6_sb_8lane(wr + size_t(sb) * 210, x + 8 * sb, col, acc);
    }
    if (col == 0) out[row] = acc;
}

// grid=(ceil(rows/8), m, 1), block=64
extern "C" __global__ __launch_bounds__(64) void q4_b32_dense_any_q6(
        const uint8_t* __restrict__ w, const Q8ActBlock* __restrict__ x,
        float* __restrict__ out, int cols, int rows, int m) {
    const int row = int(blockIdx.x) * 8 + (threadIdx.x >> 3);
    const int tok = int(blockIdx.y);
    if (row >= rows || tok >= m) return;
    const int col = threadIdx.x & 7;
    const int nb = cols >> 5;
    const int n_sb = cols >> 8;
    const uint8_t* wr = w + size_t(row) * n_sb * 210;
    const Q8ActBlock* xp = x + size_t(tok) * nb;
    float acc = 0.0f;
    for (int sb = 0; sb < n_sb; ++sb) {
        acc = q4_b32_q6_sb_8lane(wr + size_t(sb) * 210, xp + 8 * sb, col, acc);
    }
    if (col == 0) out[size_t(tok) * rows + row] = acc;
}

template<int M>
__device__ static __forceinline__ void q4_b32_q6_tp_mN(
        const uint8_t* __restrict__ w, const Q8ActBlock* __restrict__ x,
        float* __restrict__ out, int cols, int rows) {
    const int nb = cols >> 5;
    const int n_sb = cols >> 8;
    if constexpr (M == 8) {
        // grid=(ceil(rows/4), 1, 1), block=128, tok=lane>>2, col=lane&3
        const int row = int(blockIdx.x) * 4 + (threadIdx.x >> 5);
        if (row >= rows) return;
        const int lane = threadIdx.x & 31;
        const int tok = lane >> 2;
        const int col = lane & 3;
        const uint8_t* wr = w + size_t(row) * n_sb * 210;
        const Q8ActBlock* xp = x + size_t(tok) * nb;
        float acc = 0.0f;
        for (int sb = 0; sb < n_sb; ++sb) {
            acc = q4_b32_q6_sb_4lane(wr + size_t(sb) * 210, xp + 8 * sb, col, acc);
        }
        if (col == 0) out[size_t(tok) * rows + row] = acc;
    } else if constexpr (M == 2) {
        // grid=(ceil(rows/4), 1, 1), block=64, tok=(tid>>3)&1, col=tid&7
        const int row = int(blockIdx.x) * 4 + (threadIdx.x >> 4);
        if (row >= rows) return;
        const int tok = (threadIdx.x >> 3) & 1;
        const int col = threadIdx.x & 7;
        const uint8_t* wr = w + size_t(row) * n_sb * 210;
        const Q8ActBlock* xp = x + size_t(tok) * nb;
        float acc = 0.0f;
        for (int sb = 0; sb < n_sb; ++sb) {
            acc = q4_b32_q6_sb_8lane(wr + size_t(sb) * 210, xp + 8 * sb, col, acc);
        }
        if (col == 0) out[size_t(tok) * rows + row] = acc;
    } else {
        // M=3,4: grid=(ceil(rows/4), 1, 1), block=128, tok=lane>>3, col=lane&7
        const int row = int(blockIdx.x) * 4 + (threadIdx.x >> 5);
        if (row >= rows) return;
        const int lane = threadIdx.x & 31;
        const int tok = lane >> 3;
        if (tok >= M) return;
        const int col = lane & 7;
        const uint8_t* wr = w + size_t(row) * n_sb * 210;
        const Q8ActBlock* xp = x + size_t(tok) * nb;
        float acc = 0.0f;
        for (int sb = 0; sb < n_sb; ++sb) {
            acc = q4_b32_q6_sb_8lane(wr + size_t(sb) * 210, xp + 8 * sb, col, acc);
        }
        if (col == 0) out[size_t(tok) * rows + row] = acc;
    }
}

extern "C" __global__ __launch_bounds__(64) void q4_b32_q6_m2(
        const uint8_t* __restrict__ w, const Q8ActBlock* __restrict__ x,
        float* __restrict__ out, int cols, int rows) {
    q4_b32_q6_tp_mN<2>(w, x, out, cols, rows);
}
extern "C" __global__ __launch_bounds__(128) void q4_b32_q6_m3(
        const uint8_t* __restrict__ w, const Q8ActBlock* __restrict__ x,
        float* __restrict__ out, int cols, int rows) {
    q4_b32_q6_tp_mN<3>(w, x, out, cols, rows);
}
extern "C" __global__ __launch_bounds__(128) void q4_b32_q6_m4(
        const uint8_t* __restrict__ w, const Q8ActBlock* __restrict__ x,
        float* __restrict__ out, int cols, int rows) {
    q4_b32_q6_tp_mN<4>(w, x, out, cols, rows);
}
extern "C" __global__ __launch_bounds__(128) void q4_b32_q6_m8(
        const uint8_t* __restrict__ w, const Q8ActBlock* __restrict__ x,
        float* __restrict__ out, int cols, int rows) {
    q4_b32_q6_tp_mN<8>(w, x, out, cols, rows);
}

// Track E5-v3: Fused 0-bit exact Block-32 pack(low) + hc_up (Q6_K, rank=256, hc=4) + hc_mix_pack.
// 1-lane = 1 full 32-elem sub-block (g=tid&7, 32 rows/iter x 4 iters = 128 rows, 0 dot16 shuffles, only 7 __shfl/row!)
extern "C" __global__ __launch_bounds__(256) void q4_b32_hc_up_mix_q6_wide(
        const uint8_t* __restrict__ w, const float* __restrict__ low,
        const float* __restrict__ norm, float* __restrict__ mixed,
        Q8ActBlock* __restrict__ packed, int dim) {
    __shared__ Q8ActBlock s_x[8];
    __shared__ float s_gate[4][32];
    __shared__ float s_out[32];
    const size_t t = blockIdx.y;
    const int tid = threadIdx.x;
    if (tid < 64) {
        pack_gqa_head(low + t * 256, s_x, 0, tid, 256);
    }
    __syncthreads();

    const int j0 = int(blockIdx.x) * 32;
    const int r_grp = tid >> 3; // 0..31 (32 rows in parallel, 8 lanes/row = 8 sub-blocks/row!)
    const int g = tid & 7;      // 0..7
    const int half = g >> 2;
    const int q = g & 3;
    const int ql_shift = (q >> 1) * 4;
    const int qh_shift = q * 2;
    const int base = (tid & 31) & ~7;
    const Q8ActBlock& a = s_x[g];
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int row = k * dim + j0 + r_grp;
        const uint8_t* blk = w + size_t(row) * 210;
        const uint8_t* ql_src = blk + half * 64 + (q & 1) * 32;
        const uint8_t* qh_src = blk + 128 + half * 32;
        const int8_t* sc_ptr = reinterpret_cast<const int8_t*>(blk + 192 + half * 8);
        int d16 = 0, d_hi = 0;
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            const uint32_t ql4 = (load_u32_unaligned(ql_src + 4 * c) >> ql_shift) & 0x0f0f0f0fu;
            const uint32_t qh4 = ((load_u32_unaligned(qh_src + 4 * c) >> qh_shift) & 0x03030303u) << 4;
            const uint32_t w0 = ((ql4 | qh4) + 0x60606060u) ^ 0x80808080u;
            d16 = __builtin_amdgcn_sudot4(true, w0, true, a.qs[c], d16, false);
        }
        #pragma unroll
        for (int c = 4; c < 8; ++c) {
            const uint32_t ql4 = (load_u32_unaligned(ql_src + 4 * c) >> ql_shift) & 0x0f0f0f0fu;
            const uint32_t qh4 = ((load_u32_unaligned(qh_src + 4 * c) >> qh_shift) & 0x03030303u) << 4;
            const uint32_t w0 = ((ql4 | qh4) + 0x60606060u) ^ 0x80808080u;
            d_hi = __builtin_amdgcn_sudot4(true, w0, true, a.qs[c], d_hi, false);
        }
        const float wf = float(int(sc_ptr[2 * q]) * d16 + int(sc_ptr[2 * q + 1]) * d_hi);
        const float bd = load_f16_align2(blk + 208);
        float acc = 0.0f;
        #pragma unroll
        for (int gg = 0; gg < 8; ++gg) {
            const float wfg = __shfl(wf, base + gg, 32);
            if (g == 0) acc = fmaf(bd * s_x[gg].d, wfg, acc);
        }
        if (g == 0) s_gate[k][r_grp] = acc;
    }
    __syncthreads();
    if (tid < 32) {
        const int j = j0 + tid;
        const float* nt = norm + t * size_t(4 * dim);
        float v = 0.0f;
        #pragma unroll 1
        for (int i = 0; i < 4; ++i) {
            v = fmaf(nt[size_t(i) * dim + j], sigmoid_f32(s_gate[i][tid]), v);
        }
        s_out[tid] = mixed[t * size_t(dim) + j] = v * 0.25f;
    }
    __syncthreads();
    if (tid < 8) {
        pack_gqa_head(s_out, packed + t * size_t(dim >> 5), int(blockIdx.x), tid, 32);
    }
}

#ifdef Q4_JOURNAL
// Two tokens share a decoded rank-256 Q6_K row. Each token retains its
// own low pack, eight ordered FP32 contributions and four-channel mix.
extern "C" __global__ __launch_bounds__(256) void q4_e7_hc_up_pair(
        const uint8_t* __restrict__ w, const float* __restrict__ low,
        const float* __restrict__ norm, float* __restrict__ mixed,
        Q8ActBlock* __restrict__ packed, int dim) {
    __shared__ Q8ActBlock sx[2][8];
    __shared__ float gate[2][4][32], out[2][32];
    const int tid = threadIdx.x, t = 2 * blockIdx.y;
    const int j0 = 32 * blockIdx.x, r = tid >> 3, g = tid & 7;
    if (tid < 128) pack_gqa_head(low + (t + (tid >> 6)) * 256, sx[tid >> 6], 0, tid & 63, 256);
    __syncthreads();
    const int half = g >> 2, q = g & 3;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        const uint8_t* blk = w + size_t(k * dim + j0 + r) * 210;
        const uint8_t* ql = blk + half * 64 + (q & 1) * 32;
        const uint8_t* qh = blk + 128 + half * 32;
        const int8_t* sc = reinterpret_cast<const int8_t*>(blk + 192) + 2 * g;
        const float bd = load_f16_align2(blk + 208);
        int dot[2][2] = {};
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint32_t l = (load_u32_unaligned(ql + 4 * i) >> ((q >> 1) * 4)) & 0x0f0f0f0fu;
            const uint32_t h = ((load_u32_unaligned(qh + 4 * i) >> (2 * q)) & 0x03030303u) << 4;
            const uint32_t v = ((l | h) + 0x60606060u) ^ 0x80808080u;
            #pragma unroll
            for (int tok = 0; tok < 2; ++tok)
                dot[tok][i >> 2] = __builtin_amdgcn_sudot4(true, v, true, sx[tok][g].qs[i], dot[tok][i >> 2], false);
        }
        #pragma unroll
        for (int tok = 0; tok < 2; ++tok) {
            const float wf = float(sc[0] * dot[tok][0] + sc[1] * dot[tok][1]);
            float acc = 0.0f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float v = __shfl(wf, i, 8);
                if (g == 0) acc = fmaf(bd * sx[tok][i].d, v, acc);
            }
            if (g == 0) gate[tok][k][r] = acc;
        }
    }
    __syncthreads();
    if (tid < 64) {
        const int tok = tid >> 5, j = tid & 31;
        const float* nt = norm + size_t(t + tok) * 4 * dim;
        float v = 0.0f;
        #pragma unroll 1
        for (int k = 0; k < 4; ++k) v = fmaf(nt[k * dim + j0 + j], sigmoid_f32(gate[tok][k][j]), v);
        out[tok][j] = mixed[(t + tok) * dim + j0 + j] = v * 0.25f;
    }
    __syncthreads();
    if (tid < 16) {
        const int tok = tid >> 3;
        pack_gqa_head(out[tok], packed + (t + tok) * (dim >> 5), blockIdx.x, tid & 7, 32);
    }
}
#endif

// Track E5-v3: Fused 0-bit exact Block-32 pack(low) + hc_up (Q8_0, rank=256, hc=4) + hc_mix_pack.
// 1-lane = 1 full 32-elem Q8_0 block (g=tid&7, 0 dot32 shuffles, 8 blocks/row in parallel!)
extern "C" __global__ __launch_bounds__(256) void q4_b32_hc_up_mix_q8_wide(
        const uint8_t* __restrict__ w, const float* __restrict__ low,
        const float* __restrict__ norm, float* __restrict__ mixed,
        Q8ActBlock* __restrict__ packed, int dim) {
    __shared__ Q8ActBlock s_x[8];
    __shared__ float s_gate[4][32];
    __shared__ float s_out[32];
    const size_t t = blockIdx.y;
    const int tid = threadIdx.x;
    if (tid < 64) {
        pack_gqa_head(low + t * 256, s_x, 0, tid, 256);
    }
    __syncthreads();

    const int j0 = int(blockIdx.x) * 32;
    const int r_grp = tid >> 3;
    const int g = tid & 7;
    const int base = (tid & 31) & ~7;
    const Q8ActBlock& a = s_x[g];
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int row = k * dim + j0 + r_grp;
        const uint8_t* p = w + size_t(row) * 272 + size_t(g) * 34;
        const float sd = load_f16_align2(p) * a.d;
        const float df = float(q4_b32_q8_dot32_1lane(p, a));
        float acc = 0.0f;
        #pragma unroll
        for (int gg = 0; gg < 8; ++gg) {
            const float sg = __shfl(sd, base + gg, 32);
            const float dg = __shfl(df, base + gg, 32);
            if (g == 0) acc = fmaf(sg, dg, acc);
        }
        if (g == 0) s_gate[k][r_grp] = acc;
    }
    __syncthreads();
    if (tid < 32) {
        const int j = j0 + tid;
        const float* nt = norm + t * size_t(4 * dim);
        float v = 0.0f;
        #pragma unroll 1
        for (int i = 0; i < 4; ++i) {
            v = fmaf(nt[size_t(i) * dim + j], sigmoid_f32(s_gate[i][tid]), v);
        }
        s_out[tid] = mixed[t * size_t(dim) + j] = v * 0.25f;
    }
    __syncthreads();
    if (tid < 8) {
        pack_gqa_head(s_out, packed + t * size_t(dim >> 5), int(blockIdx.x), tid, 32);
    }
}

// ============================================================================
// E3b/E5-v2: Unified Block-32 Exact Contract for IQ4_XS (fmt=23, MoE gate/up)
// 1-lane = 1 full 32-elem sub-block (4 SBs x 8 sub-blocks/wave = 32 lanes),
// iq4_lookup (v_perm_b32), ZERO __shfl_xor, 128B coalesced weight & act loads,
// 2 iterations for K=2048, grid=(ceil(rows/4), 1, slots), block=128 (4,096 waves M=1)!
// ============================================================================

extern "C" __global__ __launch_bounds__(128) void q4_b32_moe_gu_iq4xs(
        const uint8_t* __restrict__ wg, const uint8_t* __restrict__ wu,
        const Q8ActBlock* __restrict__ x, float* __restrict__ yg, float* __restrict__ yu,
        int cols, int rows, const int* __restrict__ ids, int stride, int top) {
    __shared__ float2 sh_gu[4][2][33];
    const int slot = int(blockIdx.z);
    const int tok = slot / top;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int u = lane >> 3;
    const int g = lane & 7;
    const int row = int(blockIdx.x) * 4 + warp;
    if (row >= rows) return;
    const int nb = cols >> 5;
    const int n_sb = cols >> 8;
    const int e = ids[slot];
    const uint8_t* wrg = wg + size_t(e) * stride + size_t(row) * n_sb * 136;
    const uint8_t* wru = wu + size_t(e) * stride + size_t(row) * n_sb * 136;
    const Q8ActBlock* xp = x + size_t(tok) * nb;

    float tot = 0.0f;
    for (int sb_base = 0; sb_base < n_sb; sb_base += 4) {
        const int sb = sb_base + u;
        if (sb < n_sb) {
            const uint8_t* bg = wrg + size_t(sb) * 136;
            const uint8_t* bu = wru + size_t(sb) * 136;
            const int scg = ((bg[4 + (g >> 1)] >> (4 * (g & 1))) & 15) + 16 * ((bg[2 + (g >> 2)] >> (2 * (g & 3))) & 3) - 32;
            const int scu = ((bu[4 + (g >> 1)] >> (4 * (g & 1))) & 15) + 16 * ((bu[2 + (g >> 2)] >> (2 * (g & 3))) & 3) - 32;
            const Q8ActBlock& a = xp[8 * sb + g];
            int dg = 0, du = 0;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint32_t qg = load_u32_unaligned(bg + 8 + 16 * g + 4 * j);
                const uint32_t qu = load_u32_unaligned(bu + 8 + 16 * g + 4 * j);
                const int32_t a0 = a.qs[j], a1 = a.qs[j + 4];
                dg = __builtin_amdgcn_sudot4(true, iq4_lookup(qg), true, a0, dg, false);
                dg = __builtin_amdgcn_sudot4(true, iq4_lookup(qg >> 4), true, a1, dg, false);
                du = __builtin_amdgcn_sudot4(true, iq4_lookup(qu), true, a0, du, false);
                du = __builtin_amdgcn_sudot4(true, iq4_lookup(qu >> 4), true, a1, du, false);
            }
            sh_gu[warp][0][lane] = make_float2(load_f16_align2(bg) * a.d, float(scg * dg));
            sh_gu[warp][1][lane] = make_float2(load_f16_align2(bu) * a.d, float(scu * du));
        }
        __builtin_amdgcn_wave_barrier();
        if (lane < 2) {
            const int lim = ((n_sb - sb_base) < 4) ? ((n_sb - sb_base) * 8) : 32;
            const float2* sp = sh_gu[warp][lane];
            #pragma unroll
            for (int s = 0; s < lim; ++s) {
                tot = fmaf(sp[s].x, sp[s].y, tot);
            }
        }
        if (sb_base + 4 < n_sb) __builtin_amdgcn_wave_barrier();
    }
    if (lane < 2) {
        const int out_slot = tok * (top + 1) + (slot % top);
        (lane ? yu : yg)[size_t(out_slot) * rows + row] = tot;
    }
}

// Track E6: Dedup IQ4_XS Gate+Up with wave-local bank-conflict-free LDS (0 cross-wave s_barrier stalls!)
template<int C>
__device__ static __forceinline__ void q4_b32_moe_gu_iq4xs_c(
        float2 sh_gu[4][8][33],
        const uint8_t* __restrict__ wg, const uint8_t* __restrict__ wu,
        const Q8ActBlock* __restrict__ x, float* __restrict__ yg, float* __restrict__ yu,
        int cols, int rows, int e, uint32_t packed_slots, int stride, int top) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int u = lane >> 3;
    const int g = lane & 7;
    const int row = int(blockIdx.x) * 4 + warp;
    if (row >= rows) return;
    const int nb = cols >> 5;
    const int n_sb = cols >> 8;
    const uint8_t* wrg = wg + size_t(e) * stride + size_t(row) * n_sb * 136;
    const uint8_t* wru = wu + size_t(e) * stride + size_t(row) * n_sb * 136;

    int toks[C];
    #pragma unroll
    for (int c = 0; c < C; ++c) {
        toks[c] = int((packed_slots >> (8 * c)) & 0xffu) / top;
    }

    float tot = 0.0f;
    for (int sb_base = 0; sb_base < n_sb; sb_base += 4) {
        const int sb = sb_base + u;
        if (sb < n_sb) {
            const uint8_t* bg = wrg + size_t(sb) * 136;
            const uint8_t* bu = wru + size_t(sb) * 136;
            const int scg = ((bg[4 + (g >> 1)] >> (4 * (g & 1))) & 15) + 16 * ((bg[2 + (g >> 2)] >> (2 * (g & 3))) & 3) - 32;
            const int scu = ((bu[4 + (g >> 1)] >> (4 * (g & 1))) & 15) + 16 * ((bu[2 + (g >> 2)] >> (2 * (g & 3))) & 3) - 32;
            const float bdg = load_f16_align2(bg);
            const float bdu = load_f16_align2(bu);
            int dg[C], du[C];
            #pragma unroll
            for (int c = 0; c < C; ++c) { dg[c] = 0; du[c] = 0; }
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint32_t qg = load_u32_unaligned(bg + 8 + 16 * g + 4 * j);
                const uint32_t qu = load_u32_unaligned(bu + 8 + 16 * g + 4 * j);
                const uint32_t wgl = iq4_lookup(qg), wgh = iq4_lookup(qg >> 4);
                const uint32_t wul = iq4_lookup(qu), wuh = iq4_lookup(qu >> 4);
                #pragma unroll
                for (int c = 0; c < C; ++c) {
                    const Q8ActBlock& a = x[size_t(toks[c]) * nb + 8 * sb + g];
                    const int32_t a0 = a.qs[j], a1 = a.qs[j + 4];
                    dg[c] = __builtin_amdgcn_sudot4(true, wgl, true, a0, dg[c], false);
                    dg[c] = __builtin_amdgcn_sudot4(true, wgh, true, a1, dg[c], false);
                    du[c] = __builtin_amdgcn_sudot4(true, wul, true, a0, du[c], false);
                    du[c] = __builtin_amdgcn_sudot4(true, wuh, true, a1, du[c], false);
                }
            }
            #pragma unroll
            for (int c = 0; c < C; ++c) {
                const float ad = x[size_t(toks[c]) * nb + 8 * sb + g].d;
                sh_gu[warp][2 * c + 0][lane] = make_float2(bdg * ad, float(scg * dg[c]));
                sh_gu[warp][2 * c + 1][lane] = make_float2(bdu * ad, float(scu * du[c]));
            }
        }
        __builtin_amdgcn_wave_barrier();
        if (lane < 2 * C) {
            const int lim = ((n_sb - sb_base) < 4) ? ((n_sb - sb_base) * 8) : 32;
            const float2* sp = sh_gu[warp][lane];
            #pragma unroll
            for (int s = 0; s < lim; ++s) {
                tot = fmaf(sp[s].x, sp[s].y, tot);
            }
        }
        if (sb_base + 4 < n_sb) __builtin_amdgcn_wave_barrier();
    }
    if (lane < 2 * C) {
        const int c = lane >> 1;
        const int is_up = lane & 1;
        const int s = int((packed_slots >> (8 * c)) & 0xffu);
        const int out_slot = (s / top) * (top + 1) + (s % top);
        (is_up ? yu : yg)[size_t(out_slot) * rows + row] = tot;
    }
}

extern "C" __global__ __launch_bounds__(128) void q4_b32_moe_gu_dedup_iq4xs(
        const uint8_t* __restrict__ wg, const uint8_t* __restrict__ wu,
        const Q8ActBlock* __restrict__ x, float* __restrict__ yg, float* __restrict__ yu,
        int cols, int rows, const uint32_t* __restrict__ meta, int stride, int top) {
    __shared__ float2 sh_gu[4][8][33];
    const int grp = int(blockIdx.z);
    if (grp >= int(meta[0])) return;
    const uint32_t w0 = meta[1 + 2 * grp];
    const uint32_t w1 = meta[1 + 2 * grp + 1];
    const int e = int(w0 & 0xffffu);
    const int cnt = int(w0 >> 16);
    if (cnt == 1) q4_b32_moe_gu_iq4xs_c<1>(sh_gu, wg, wu, x, yg, yu, cols, rows, e, w1, stride, top);
    else if (cnt == 2) q4_b32_moe_gu_iq4xs_c<2>(sh_gu, wg, wu, x, yg, yu, cols, rows, e, w1, stride, top);
    else if (cnt == 3) q4_b32_moe_gu_iq4xs_c<3>(sh_gu, wg, wu, x, yg, yu, cols, rows, e, w1, stride, top);
    else q4_b32_moe_gu_iq4xs_c<4>(sh_gu, wg, wu, x, yg, yu, cols, rows, e, w1, stride, top);
}

// Prefill small tiles (valid=1..4) for IQ4_XS: grid=(ceil(rows/4), 1, max_small), block=128
template<int Valid>
__device__ static __forceinline__ void q4_b32_iq4xs_small_impl(
        const uint8_t* __restrict__ w, const Q8ActBlock* __restrict__ in,
        float* __restrict__ out, int cols, int rows) {
    const int row = int(blockIdx.x) * 4 + (threadIdx.x >> 5);
    if (row >= rows) return;
    const int lane = threadIdx.x & 31;
    const int tok = lane >> 3;
    if (tok >= Valid) return;
    const int half = (lane >> 2) & 1;
    const int col = lane & 3;
    const int nb = cols >> 5;
    const int n_sb = cols >> 8;
    const uint8_t* wr = w + size_t(row) * n_sb * 136;
    const Q8ActBlock* xp = in + size_t(tok) * nb;

    float tot = 0.0f;
    for (int sb = 0; sb < n_sb; ++sb) {
        const uint8_t* blk = wr + size_t(sb) * 136;
        const float bd = load_f16_align2(blk);
        const uint32_t sh = load_u16_align2(blk + 2);
        const uint32_t sl = load_u32_unaligned(blk + 4);
        #pragma unroll
        for (int g = 0; g < 8; ++g) {
            const uint32_t q = load_u32_unaligned(blk + 8 + 16 * g + 4 * col);
            const uint32_t wv = iq4_lookup(half ? (q >> 4) : q);
            const Q8ActBlock& a = xp[8 * sb + g];
            int d = __builtin_amdgcn_sudot4(true, wv, true, a.qs[half * 4 + col], 0, false);
            d += __shfl_xor(d, 1, 32);
            d += __shfl_xor(d, 2, 32);
            d += __shfl_xor(d, 4, 32);
            if ((lane & 7) == 0) {
                const int sc = int((sl >> (4 * g)) & 15u) + 16 * int((sh >> (2 * g)) & 3u) - 32;
                tot = fmaf(bd * a.d, float(sc * d), tot);
            }
        }
    }
    if ((lane & 7) == 0) out[size_t(tok) * rows + row] = tot;
}

extern "C" __global__ __launch_bounds__(128) void q4_b32_moe_project_small_iq4xs(
        const uint8_t* __restrict__ w, int fmt, const Q8ActBlock* __restrict__ in,
        float* __restrict__ out, int cols, int rows, const int* __restrict__ map,
        int stride, int slots) {
    (void)fmt;
    const int p = blockIdx.z;
    if (p >= map[4 * slots + 1]) return;
    const int desc = map[slots - 1 - p];
    const int start = (desc >> 8) & 65535;
    const int alloc = desc >> 24;
    w += size_t(desc & 255) * stride;
    in += size_t(start) * (cols >> 5);
    out += size_t(start) * rows;
    if (alloc == 4) q4_b32_iq4xs_small_impl<4>(w, in, out, cols, rows);
    else q4_b32_iq4xs_small_impl<2>(w, in, out, cols, rows);
}

extern "C" __global__ __launch_bounds__(128) void q4_b32_batch_pair_iq4xs(
        const uint8_t* __restrict__ w, int fmt, const Q8ActBlock* __restrict__ in,
        float* __restrict__ out, int cols, int rows, const int* __restrict__ pairs,
        int stride, int slots) {
    (void)fmt;
    const int p = blockIdx.z;
    if (p >= pairs[3 * slots]) return;
    w += size_t(pairs[3 * p]) * stride;
    in += size_t(p) * 2 * (cols >> 5);
    out += size_t(p) * 2 * rows;
    q4_b32_iq4xs_small_impl<2>(w, in, out, cols, rows);
}

// Prefill fused small-tile Gate+Up+SiLU for IQ4_XS: grid=(ceil(rows/4), 1, max_small), block=128
// 100% lane utilization for BOTH Valid=4 (is_up x 4 toks x 4 cols) and Valid=2 (is_up x 2 toks x 2 halves x 4 cols)!
template<int Valid>
__device__ static __forceinline__ void q4_b32_iq4xs_gu_small_impl(
        const uint8_t* __restrict__ wg, const uint8_t* __restrict__ wu,
        const Q8ActBlock* __restrict__ in, float* __restrict__ out, int cols, int rows) {
    const int row = int(blockIdx.x) * 4 + (threadIdx.x >> 5);
    if (row >= rows) return;
    const int lane = threadIdx.x & 31;
    const int is_up = lane >> 4;
    const int nb = cols >> 5;
    const int n_sb = cols >> 8;
    const uint8_t* wr = (is_up ? wu : wg) + size_t(row) * size_t(n_sb) * 136;

    if constexpr (Valid == 4) {
        const int tok = (lane >> 2) & 3;
        const int col = lane & 3;
        const Q8ActBlock* xp = in + size_t(tok) * nb;
        float tot = 0.0f;
        for (int sb = 0; sb < n_sb; ++sb) {
            const uint8_t* blk = wr + size_t(sb) * 136;
            const float bd = load_f16_align2(blk);
            const uint32_t sh = load_u16_align2(blk + 2);
            const uint32_t sl = load_u32_unaligned(blk + 4);
            #pragma unroll
            for (int g = 0; g < 8; ++g) {
                const uint32_t q = load_u32_unaligned(blk + 8 + 16 * g + 4 * col);
                const Q8ActBlock& a = xp[8 * sb + g];
                int d = __builtin_amdgcn_sudot4(true, iq4_lookup(q), true, a.qs[col], 0, false);
                d = __builtin_amdgcn_sudot4(true, iq4_lookup(q >> 4), true, a.qs[col + 4], d, false);
                d += __shfl_xor(d, 1, 32);
                d += __shfl_xor(d, 2, 32);
                if (col == 0) {
                    const int sc = int((sl >> (4 * g)) & 15u) + 16 * int((sh >> (2 * g)) & 3u) - 32;
                    tot = fmaf(bd * a.d, float(sc * d), tot);
                }
            }
        }
        const float uv = __shfl_xor(tot, 16, 32);
        if (!is_up && col == 0) {
            out[size_t(tok) * rows + row] = (tot / (1.f + expf(-tot))) * uv;
        }
    } else {
        const int tok = (lane >> 3) & 1;
        const int half = (lane >> 2) & 1;
        const int col = lane & 3;
        const Q8ActBlock* xp = in + size_t(tok) * nb;
        float tot = 0.0f;
        for (int sb = 0; sb < n_sb; ++sb) {
            const uint8_t* blk = wr + size_t(sb) * 136;
            const float bd = load_f16_align2(blk);
            const uint32_t sh = load_u16_align2(blk + 2);
            const uint32_t sl = load_u32_unaligned(blk + 4);
            #pragma unroll
            for (int g = 0; g < 8; ++g) {
                const uint32_t q = load_u32_unaligned(blk + 8 + 16 * g + 4 * col);
                const uint32_t wv = iq4_lookup(half ? (q >> 4) : q);
                const Q8ActBlock& a = xp[8 * sb + g];
                int d = __builtin_amdgcn_sudot4(true, wv, true, a.qs[half * 4 + col], 0, false);
                d += __shfl_xor(d, 1, 32);
                d += __shfl_xor(d, 2, 32);
                d += __shfl_xor(d, 4, 32);
                if ((lane & 7) == 0) {
                    const int sc = int((sl >> (4 * g)) & 15u) + 16 * int((sh >> (2 * g)) & 3u) - 32;
                    tot = fmaf(bd * a.d, float(sc * d), tot);
                }
            }
        }
        const float uv = __shfl_xor(tot, 16, 32);
        if (!is_up && (lane & 7) == 0) {
            out[size_t(tok) * rows + row] = (tot / (1.f + expf(-tot))) * uv;
        }
    }
}

extern "C" __global__ __launch_bounds__(128) void q4_b32_moe_gu_small_iq4xs(
        const uint8_t* __restrict__ wg, const uint8_t* __restrict__ wu,
        const Q8ActBlock* __restrict__ in, float* __restrict__ out,
        int cols, int rows, const int* __restrict__ map, int stride, int slots) {
    const int p = blockIdx.z;
    if (p >= map[4 * slots + 1]) return;
    const int desc = map[slots - 1 - p];
    const int start = (desc >> 8) & 65535;
    const int alloc = desc >> 24;
    wg += size_t(desc & 255) * stride;
    wu += size_t(desc & 255) * stride;
    in += size_t(start) * (cols >> 5);
    out += size_t(start) * rows;
    if (alloc == 4) q4_b32_iq4xs_gu_small_impl<4>(wg, wu, in, out, cols, rows);
    else q4_b32_iq4xs_gu_small_impl<2>(wg, wu, in, out, cols, rows);
}

// ============================================================================
// Track E5-8: Block-32 Fused Phase 20/24 Verify & M=1 Kernels
// ============================================================================

#ifndef Q4_MULTI
// M=1 Fused DeltaNet BA Q8_0 + sigmoid/softplus: grid=(ceil(2*heads/16), 1, 1), block=128
extern "C" __global__ __launch_bounds__(128) void q4_b32_decode_ba(
        const uint8_t* __restrict__ w, const Q8ActBlock* __restrict__ x,
        float* __restrict__ ba, const float* __restrict__ a, const float* __restrict__ bias,
        int cols, int heads) {
    const int i = int(blockIdx.x) * 16 + (threadIdx.x >> 3);
    const int lane = threadIdx.x & 7;
    if (i >= 2 * heads) return;
    const float v = q4_b32_q8_dot_row_8lane(w, i, x, cols, lane);
    if (!lane) ba[i] = i < heads ? sigmoid_f32(v) : a[i - heads] * softplus_f32(v + bias[i - heads]);
}
#endif

// Fused Router Select + Shared Gate/Up (non-BW fallback for both M=1 and M>1)
extern "C" __global__ __launch_bounds__(128) void q4_b32_route_shared(
        const float* __restrict__ scores, int* __restrict__ ids, float* __restrict__ weights,
        int experts, int top, const uint8_t* __restrict__ u, const uint8_t* __restrict__ v,
        const Q8ActBlock* __restrict__ x, float* __restrict__ y, float* __restrict__ z,
        int cols, int rows) {
    if (blockIdx.x) {
        const int r = int(blockIdx.z);
        const int part = (int(blockIdx.x) - 1) * 16 + (threadIdx.x >> 3);
        const bool up = part >= rows;
        const int i = up ? (part - rows) : part;
        const int lane = threadIdx.x & 7;
        if (i >= rows) return;
        const float a = q4_b32_q8_dot_row_8lane(up ? v : u, i, x + size_t(r) * (cols >> 5), cols, lane);
        if (!lane) (up ? z : y)[size_t(r * (top + 1) + top) * rows + i] = a;
        return;
    }
    if (threadIdx.x >= 32) return;
#ifdef Q4_MULTI
    scores += blockIdx.z * (experts + 1);
    ids += blockIdx.z * top;
    weights += blockIdx.z * (top + 1);
#endif
    const int lane = threadIdx.x;
    float p[8], high = -INFINITY;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int id = i * 32 + lane;
        p[i] = id < experts ? scores[id] : -INFINITY;
        high = fmaxf(high, p[i]);
    }
    #pragma unroll
    for (int s = 16; s; s >>= 1) high = fmaxf(high, __shfl_xor(high, s, 32));
    float sum = 0.f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        p[i] = expf(p[i] - high);
        sum += p[i];
    }
    const float inv = 1.f / wave_reduce_sum(sum);
    #pragma unroll
    for (int i = 0; i < 8; ++i) p[i] = (i * 32 + lane < experts) ? p[i] * inv : -2.f;
    float selected = 0.f, own = 0.f;
    int chosen = 0;
    for (int k = 0; k < top; ++k) {
        float best = -1.f;
        int id = experts;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            if (p[i] > best) { best = p[i]; id = i * 32 + lane; }
        }
        #pragma unroll
        for (int s = 16; s; s >>= 1) {
            const float b = __shfl_xor(best, s, 32);
            const int other = __shfl_xor(id, s, 32);
            if (b > best || (b == best && other < id)) { best = b; id = other; }
        }
        if (lane == k) { chosen = id; own = best; }
        if ((id & 31) == lane) selected += best;
        #pragma unroll
        for (int i = 0; i < 8; ++i) if (i * 32 + lane == id) p[i] = -2.f;
    }
    const float total = wave_reduce_sum(selected);
    if (lane < top) {
        ids[lane] = chosen;
        weights[lane] = own * (total > 0.f ? 1.f / total : 0.f);
    }
    if (lane == top) weights[top] = sigmoid_f32(scores[experts]);
}

#if defined(Q4_MULTI) && defined(Q4_JOURNAL)
// Track E5: Block-32 Fused strided Conv1D + SiLU + L2 + Lazy Conv Commit + BA Q8_0.
// Grid: (conv_dim/128 + h_v, 1, 1) = 96 WGs (1.00 WG/CU), Block: 128.
extern "C" __global__ __launch_bounds__(128) void q4_b32_gdn_conv_silu_l2_ba_lazy(
        const float* __restrict__ qz_in,
        const float* __restrict__ conv_w,
        float* __restrict__ conv_state,
        float* __restrict__ qkv_conv_out,
        float* __restrict__ hist_buf,
        const uint8_t* __restrict__ ba_w,
        const Q8ActBlock* __restrict__ packed,
        const float* __restrict__ a_vec,
        const float* __restrict__ bias_vec,
        float* __restrict__ controls,
        const int* __restrict__ lazy,
        int conv_dim,
        int qz_stride,
        int two_key_dim,
        int h_v,
        int ba_k,
        int M,
        float eps) {
    if (int(blockIdx.x) >= (conv_dim >> 7)) {
        const int bx = int(blockIdx.x) - (conv_dim >> 7);
        const int tid = threadIdx.x;
        const int row = bx * 2 + (tid >> 6);
        const int tok = (tid >> 3) & 7;
        const int lane = tid & 7;
        if (row >= 2 * h_v || tok >= M) return;
        const float v = q4_b32_q8_dot_row_8lane(ba_w, row, packed + size_t(tok) * (ba_k >> 5), ba_k, lane);
        if (!lane) {
            if (row < h_v) controls[size_t(tok) * h_v + row] = sigmoid_f32(v);
            else controls[size_t(M + tok) * h_v + (row - h_v)] = a_vec[row - h_v] * softplus_f32(v + bias_vec[row - h_v]);
        }
        return;
    }

    __shared__ float warp_sq[4];
    __shared__ float values[128];
    const int ch = int(blockIdx.x) * 128 + threadIdx.x;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;

    const int prev_keep = lazy[0];
    const int cur_parity = lazy[2];
    const int prev_parity = cur_parity ^ 1;
    const int prev_split = lazy[3] & 0xFF;
    const int cur_split = (lazy[3] >> 8) & 0xFF;
    const float* prev_qkv = hist_buf + size_t(prev_parity) * 8 * conv_dim;
    float* cur_qkv = hist_buf + size_t(cur_parity) * 8 * conv_dim;

    const float4 w4 = *reinterpret_cast<const float4*>(conv_w + ch * 4);
    float s0 = conv_state[ch * 3 + 0];
    float s1 = conv_state[ch * 3 + 1];
    float s2 = conv_state[ch * 3 + 2];

    if (prev_keep > 0) {
        for (int t = 0; t < prev_keep; ++t) {
            const int src_t = q4_lazy_src_slot(t, prev_split);
            s0 = s1;
            s1 = s2;
            s2 = prev_qkv[size_t(src_t) * conv_dim + ch];
        }
        conv_state[ch * 3 + 0] = s0;
        conv_state[ch * 3 + 1] = s1;
        conv_state[ch * 3 + 2] = s2;
    }

    const bool is_qk = (ch < two_key_dim);
    float s0_a = 0.0f, s1_a = 0.0f, s2_a = 0.0f;
    for (int t = 0; t < M; ++t) {
        if (cur_split > 0 && t == cur_split) {
            s0 = s0_a;
            s1 = s1_a;
            s2 = s2_a;
        }
        const float x_new = qz_in[size_t(t) * qz_stride + ch];
        cur_qkv[size_t(t) * conv_dim + ch] = x_new;
#ifdef QWEN_GDN_ORDER
        float y = fmaf(w4.w, x_new, fmaf(w4.z, s2, fmaf(w4.y, s1, w4.x * s0)));
#else
        float y = w4.x * s0 + w4.y * s1 + w4.z * s2 + w4.w * x_new;
#endif
        s0 = s1;
        s1 = s2;
        s2 = x_new;
        if (t == 0) {
            s0_a = s0;
            s1_a = s1;
            s2_a = s2;
        }
        y = silu_f32(y);

        if (is_qk) {
#ifdef QWEN_GDN_ORDER
            values[threadIdx.x] = y;
            __syncthreads();
            float sq = 0.f;
            if (!warp) {
                const float* p = values + lane * 4;
                sq = fmaf(p[0], p[0], p[1] * p[1]);
                sq = fmaf(p[2], p[2], sq);
                sq = fmaf(p[3], p[3], sq);
                sq = wave_reduce_sum(sq);
            }
#else
            float sq = wave_reduce_sum(y * y);
#endif
            if (lane == 0) warp_sq[warp] = sq;
            __syncthreads();
            if (warp == 0) {
                float tot = (lane < 4) ? warp_sq[lane] : 0.0f;
                tot = wave_reduce_sum(tot);
#ifdef QWEN_GDN_ORDER
                if (!lane) warp_sq[0] = rsqrtf((tot + eps) / float(blockDim.x));
#else
                if (lane == 0) warp_sq[0] = rsqrtf(tot + eps);
#endif
            }
            __syncthreads();
            y *= warp_sq[0];
#ifdef QWEN_GDN_ORDER
            y *= rsqrtf(float(blockDim.x));
#endif
            __syncthreads();
        }
        qkv_conv_out[size_t(t) * conv_dim + ch] = y;
    }
}

// Track E5-v2: Block-32 Fused Router + Shared Gate/Up (1,281 WGs = 13.3 WGs/CU; ALL 256 threads active in both branches!)
// Shared GU branch: g=tid>>2 (0..63 = ALL 64 blocks in 1 pass for K=2048!), col=tid&3, 1 single barrier, 4 KiB LDS!
template<int M>
__device__ static __forceinline__ void q4_b32_router_shared_gu_mN(
        const float* __restrict__ router, const float* __restrict__ shared_w,
        const float* __restrict__ x_mixed, float* __restrict__ scores,
        const uint8_t* __restrict__ sg_w, const uint8_t* __restrict__ su_w,
        const Q8ActBlock* __restrict__ x_packed, float* __restrict__ gate, float* __restrict__ up,
        int dim, int experts, int ff, int top) {
    __shared__ float2 sh_gu[M][65];
    const int bx = int(blockIdx.x);
    const int tid = threadIdx.x;
    if (bx <= experts) {
        const float* w = (bx == experts) ? shared_w : (router + size_t(bx) * dim);
        float v[M];
        #pragma unroll
        for (int m = 0; m < M; ++m) v[m] = 0.f;
        #pragma unroll 4
        for (int j = tid * 2; j < dim; j += 512) {
            const float w0 = w[j], w1 = w[j + 1];
            #pragma unroll
            for (int m = 0; m < M; ++m) {
                const float* xm = x_mixed + size_t(m) * dim;
                v[m] = fmaf(xm[j], w0, v[m]);
                v[m] = fmaf(xm[j + 1], w1, v[m]);
            }
        }
        #pragma unroll
        for (int m = 0; m < M; ++m) {
            const float s = wave_reduce_sum(v[m]);
            if (!(tid & 31)) sh_gu[m][tid >> 5].x = s;
        }
        __syncthreads();
        if (!tid) {
            #pragma unroll
            for (int m = 0; m < M; ++m) {
                scores[size_t(m) * (experts + 1) + bx] =
                    ((sh_gu[m][0].x + sh_gu[m][4].x) + (sh_gu[m][2].x + sh_gu[m][6].x)) +
                    ((sh_gu[m][1].x + sh_gu[m][5].x) + (sh_gu[m][3].x + sh_gu[m][7].x));
            }
        }
        return;
    }
    const int sidx = bx - (experts + 1);
    const bool is_right = sidx >= ff;
    const int row = is_right ? (sidx - ff) : sidx;
    if (row >= ff) return;
    const int nb = dim >> 5;
    const int g = tid >> 2;
    const int col = tid & 3;
    const int j = 2 * col;
    const uint8_t* wr = (is_right ? su_w : sg_w) + size_t(row) * nb * 34;
    float* dst = is_right ? up : gate;
    const int y_stride = (top + 1) * ff;
    const int y_offset = top * ff;

    float acc = 0.0f;
    for (int b_base = 0; b_base < nb; b_base += 64) {
        const int b = b_base + g;
        if (b < nb) {
            const uint8_t* p = wr + size_t(b) * 34;
            const uint32_t w0 = load_u32_align2(p + 2 + 4 * j);
            const uint32_t w1 = load_u32_align2(p + 6 + 4 * j);
            const float wd = load_f16_align2(p);
            #pragma unroll
            for (int t = 0; t < M; ++t) {
                const Q8ActBlock& a = x_packed[size_t(t) * nb + b];
                int d = __builtin_amdgcn_sudot4(true, w0, true, a.qs[j], 0, false);
                d = __builtin_amdgcn_sudot4(true, w1, true, a.qs[j + 1], d, false);
                d += __shfl_xor(d, 1, 32);
                d += __shfl_xor(d, 2, 32);
                if (col == 0) sh_gu[t][g] = make_float2(wd * a.d, float(d));
            }
        }
        __syncthreads();
        if (tid < M) {
            const int lim = (b_base + 64 < nb) ? 64 : (nb - b_base);
            #pragma unroll
            for (int s = 0; s < lim; ++s) {
                const float2 v = sh_gu[tid][s];
                acc = fmaf(v.x, v.y, acc);
            }
        }
        if (b_base + 64 < nb) __syncthreads();
    }
    if (tid < M) dst[size_t(tid) * y_stride + y_offset + row] = acc;
}

extern "C" __global__ __launch_bounds__(256) void q4_b32_router_shared_gu_m2(
        const float* __restrict__ router, const float* __restrict__ shared_w,
        const float* __restrict__ x_mixed, float* __restrict__ scores,
        const uint8_t* __restrict__ sg_w, const uint8_t* __restrict__ su_w,
        const Q8ActBlock* __restrict__ x_packed, float* __restrict__ gate, float* __restrict__ up,
        int dim, int experts, int ff, int top) {
    q4_b32_router_shared_gu_mN<2>(router, shared_w, x_mixed, scores, sg_w, su_w, x_packed, gate, up, dim, experts, ff, top);
}
extern "C" __global__ __launch_bounds__(256) void q4_b32_router_shared_gu_m3(
        const float* __restrict__ router, const float* __restrict__ shared_w,
        const float* __restrict__ x_mixed, float* __restrict__ scores,
        const uint8_t* __restrict__ sg_w, const uint8_t* __restrict__ su_w,
        const Q8ActBlock* __restrict__ x_packed, float* __restrict__ gate, float* __restrict__ up,
        int dim, int experts, int ff, int top) {
    q4_b32_router_shared_gu_mN<3>(router, shared_w, x_mixed, scores, sg_w, su_w, x_packed, gate, up, dim, experts, ff, top);
}
extern "C" __global__ __launch_bounds__(256) void q4_b32_router_shared_gu_m4(
        const float* __restrict__ router, const float* __restrict__ shared_w,
        const float* __restrict__ x_mixed, float* __restrict__ scores,
        const uint8_t* __restrict__ sg_w, const uint8_t* __restrict__ su_w,
        const Q8ActBlock* __restrict__ x_packed, float* __restrict__ gate, float* __restrict__ up,
        int dim, int experts, int ff, int top) {
    q4_b32_router_shared_gu_mN<4>(router, shared_w, x_mixed, scores, sg_w, su_w, x_packed, gate, up, dim, experts, ff, top);
}
extern "C" __global__ __launch_bounds__(256) void q4_b32_router_shared_gu_m8(
        const float* __restrict__ router, const float* __restrict__ shared_w,
        const float* __restrict__ x_mixed, float* __restrict__ scores,
        const uint8_t* __restrict__ sg_w, const uint8_t* __restrict__ su_w,
        const Q8ActBlock* __restrict__ x_packed, float* __restrict__ gate, float* __restrict__ up,
        int dim, int experts, int ff, int top) {
    q4_b32_router_shared_gu_mN<8>(router, shared_w, x_mixed, scores, sg_w, su_w, x_packed, gate, up, dim, experts, ff, top);
}
#endif
