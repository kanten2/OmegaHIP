#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include "q8_dot.h"
#include "parallel_rms.h"
#include "pack_half.h"
#include "reference_situ.h"

// Build with -ffp-contract=off -fno-unsafe-math-optimizations to preserve
// bit-exact IEEE-754 parity with relative_sink, moe_route, expert_slot_tiles,
// and batch_residual_mix.

namespace {

// ---------------------------------------------------------------------------
// 1a. Fused relative (Q8_0, reusing pre-packed input) + L2-norm clip
//     Grid: (24, 1, 1), Block: (256, 1, 1) [8 waves]
// ---------------------------------------------------------------------------
template<int M>
static __device__ __forceinline__ void verify_relative_clip_body(
    const Q8Block* __restrict__ weights,
    const Q8Block* __restrict__ packed_input,
    const float* __restrict__ clip_weights,
    float* __restrict__ params
) {
    constexpr int HEADS = 24;
    constexpr int BLOCKS = 72; // 2304 / 32

    const int head = blockIdx.x;
    const int tid = threadIdx.x;
    const int wave = tid >> 5;   // 0..7
    const int wlane = tid & 31;  // 0..31
    const int lane = tid & 7;    // 0..7
    const int group = wlane >> 3; // 0..3

    __shared__ float rel_lds[M][16];
    __shared__ float x_scale[2][M][4];
    __shared__ unsigned x_codes[2][M][4][8];

    // Phase 1: Double-buffered LDS-tiled Q8_0 relative projection (16 rows = 8 waves x 2 rows).
    const int r0 = head * 16 + wave * 2;
    const int r1 = r0 + 1;
    const Q8Block* __restrict__ w0 = weights + size_t(r0) * BLOCKS;
    const Q8Block* __restrict__ w1 = weights + size_t(r1) * BLOCKS;

    auto load_q8_tile = [&](int buf, int b0) {
        if (tid < M * 32) {
            const int tok = tid >> 5;
            const int s = (tid >> 3) & 3;
            const int l = tid & 7;
            const Q8Block& xb = packed_input[size_t(tok) * BLOCKS + b0 + s];
            unsigned act;
            __builtin_memcpy(&act, &xb.codes[l * 4], sizeof(act));
            x_codes[buf][tok][s][l] = act;
            if (l == 0) x_scale[buf][tok][s] = __half2float(xb.scale);
        }
    };

    load_q8_tile(0, 0);
    __syncthreads();

    const int tok0 = group;
    const int tok1 = (M == 8) ? (4 + group) : min(4 + group, M - 1);

    float s0_0 = 0.f, s0_1 = 0.f;
    float s1_0 = 0.f, s1_1 = 0.f;

    int buf = 0;
    for (int b0 = 0; b0 < BLOCKS; b0 += 4) {
        if (b0 + 4 < BLOCKS) {
            load_q8_tile(buf ^ 1, b0 + 4);
        }

        const Q8Block* p0 = w0 + b0;
        const float ws0_0 = __half2float(p0[0].scale);
        const float ws0_1 = __half2float(p0[1].scale);
        const float ws0_2 = __half2float(p0[2].scale);
        const float ws0_3 = __half2float(p0[3].scale);
        unsigned ww0_0, ww0_1, ww0_2, ww0_3;
        __builtin_memcpy(&ww0_0, &p0[0].codes[lane * 4], sizeof(unsigned));
        __builtin_memcpy(&ww0_1, &p0[1].codes[lane * 4], sizeof(unsigned));
        __builtin_memcpy(&ww0_2, &p0[2].codes[lane * 4], sizeof(unsigned));
        __builtin_memcpy(&ww0_3, &p0[3].codes[lane * 4], sizeof(unsigned));

        const Q8Block* p1 = w1 + b0;
        const float ws1_0 = __half2float(p1[0].scale);
        const float ws1_1 = __half2float(p1[1].scale);
        const float ws1_2 = __half2float(p1[2].scale);
        const float ws1_3 = __half2float(p1[3].scale);
        unsigned ww1_0, ww1_1, ww1_2, ww1_3;
        __builtin_memcpy(&ww1_0, &p1[0].codes[lane * 4], sizeof(unsigned));
        __builtin_memcpy(&ww1_1, &p1[1].codes[lane * 4], sizeof(unsigned));
        __builtin_memcpy(&ww1_2, &p1[2].codes[lane * 4], sizeof(unsigned));
        __builtin_memcpy(&ww1_3, &p1[3].codes[lane * 4], sizeof(unsigned));

        {
            const float xs0 = x_scale[buf][tok0][0], xs1 = x_scale[buf][tok1][0];
            const unsigned xc0 = x_codes[buf][tok0][0][lane], xc1 = x_codes[buf][tok1][0][lane];
            s0_0 = fmaf(ws0_0 * xs0, float(__builtin_amdgcn_sudot4(true, ww0_0, true, xc0, 0, false)), s0_0);
            s0_1 = fmaf(ws0_0 * xs1, float(__builtin_amdgcn_sudot4(true, ww0_0, true, xc1, 0, false)), s0_1);
            s1_0 = fmaf(ws1_0 * xs0, float(__builtin_amdgcn_sudot4(true, ww1_0, true, xc0, 0, false)), s1_0);
            s1_1 = fmaf(ws1_0 * xs1, float(__builtin_amdgcn_sudot4(true, ww1_0, true, xc1, 0, false)), s1_1);
        }
        {
            const float xs0 = x_scale[buf][tok0][1], xs1 = x_scale[buf][tok1][1];
            const unsigned xc0 = x_codes[buf][tok0][1][lane], xc1 = x_codes[buf][tok1][1][lane];
            s0_0 = fmaf(ws0_1 * xs0, float(__builtin_amdgcn_sudot4(true, ww0_1, true, xc0, 0, false)), s0_0);
            s0_1 = fmaf(ws0_1 * xs1, float(__builtin_amdgcn_sudot4(true, ww0_1, true, xc1, 0, false)), s0_1);
            s1_0 = fmaf(ws1_1 * xs0, float(__builtin_amdgcn_sudot4(true, ww1_1, true, xc0, 0, false)), s1_0);
            s1_1 = fmaf(ws1_1 * xs1, float(__builtin_amdgcn_sudot4(true, ww1_1, true, xc1, 0, false)), s1_1);
        }
        {
            const float xs0 = x_scale[buf][tok0][2], xs1 = x_scale[buf][tok1][2];
            const unsigned xc0 = x_codes[buf][tok0][2][lane], xc1 = x_codes[buf][tok1][2][lane];
            s0_0 = fmaf(ws0_2 * xs0, float(__builtin_amdgcn_sudot4(true, ww0_2, true, xc0, 0, false)), s0_0);
            s0_1 = fmaf(ws0_2 * xs1, float(__builtin_amdgcn_sudot4(true, ww0_2, true, xc1, 0, false)), s0_1);
            s1_0 = fmaf(ws1_2 * xs0, float(__builtin_amdgcn_sudot4(true, ww1_2, true, xc0, 0, false)), s1_0);
            s1_1 = fmaf(ws1_2 * xs1, float(__builtin_amdgcn_sudot4(true, ww1_2, true, xc1, 0, false)), s1_1);
        }
        {
            const float xs0 = x_scale[buf][tok0][3], xs1 = x_scale[buf][tok1][3];
            const unsigned xc0 = x_codes[buf][tok0][3][lane], xc1 = x_codes[buf][tok1][3][lane];
            s0_0 = fmaf(ws0_3 * xs0, float(__builtin_amdgcn_sudot4(true, ww0_3, true, xc0, 0, false)), s0_0);
            s0_1 = fmaf(ws0_3 * xs1, float(__builtin_amdgcn_sudot4(true, ww0_3, true, xc1, 0, false)), s0_1);
            s1_0 = fmaf(ws1_3 * xs0, float(__builtin_amdgcn_sudot4(true, ww1_3, true, xc0, 0, false)), s1_0);
            s1_1 = fmaf(ws1_3 * xs1, float(__builtin_amdgcn_sudot4(true, ww1_3, true, xc1, 0, false)), s1_1);
        }

        buf ^= 1;
        if (b0 + 4 < BLOCKS) {
            __syncthreads();
        }
    }

    s0_0 = reduce(s0_0);
    s0_1 = reduce(s0_1);
    s1_0 = reduce(s1_0);
    s1_1 = reduce(s1_1);

    if (lane == 0) {
        const float cw0 = clip_weights[r0];
        const float cw1 = clip_weights[r1];
        rel_lds[tok0][wave * 2 + 0] = __fmul_rn(s0_0, cw0);
        rel_lds[tok0][wave * 2 + 1] = __fmul_rn(s1_0, cw1);
        if (4 + group < M) {
            rel_lds[4 + group][wave * 2 + 0] = __fmul_rn(s0_1, cw0);
            rel_lds[4 + group][wave * 2 + 1] = __fmul_rn(s1_1, cw1);
        }
    }
    __syncthreads();

    // Phase 2: L2-norm clip across all 16 dims x M tokens.
    if (tid < M * 16) {
        const int tok = tid >> 4;
        const int d = tid & 15;
        float squares = 0.f;
        #pragma unroll
        for (int k = 0; k < 16; ++k) {
            const float r = rel_lds[tok][k];
            squares = __fadd_rn(squares, __fmul_rn(r, r));
        }
        params[size_t(tok) * (HEADS * 17) + head * 16 + d] =
            rel_lds[tok][d] * fminf(1.f, 8.f / (sqrtf(squares) + 1e-6f));
    }
}

// ---------------------------------------------------------------------------
// 2. Weight-shared MoE router scores (128 rows x 2304 cols x M tokens)
//    Grid: (128, 2, 1), Block: (32, 1, 1) [256 waves, zero LDS, zero barriers]
// ---------------------------------------------------------------------------
template<int M>
static __device__ __forceinline__ void verify_route_scores_body(
    const float* __restrict__ w,
    const float* __restrict__ x,
    float* __restrict__ scores
) {
    constexpr int WIDTH = 2304;
    const int row = blockIdx.x;
    const int half = blockIdx.y; // 0: tokens 0..3, 1: tokens 4..M-1
    const int lane = threadIdx.x;
    const int t0 = half * 4;
    const float* __restrict__ w_row = w + size_t(row) * WIDTH;

    if (half == 0 || M == 8) {
        const float* __restrict__ x0 = x + size_t(t0 + 0) * WIDTH;
        const float* __restrict__ x1 = x + size_t(t0 + 1) * WIDTH;
        const float* __restrict__ x2 = x + size_t(t0 + 2) * WIDTH;
        const float* __restrict__ x3 = x + size_t(t0 + 3) * WIDTH;
        float s0 = 0.f, s1 = 0.f, s2 = 0.f, s3 = 0.f;
        for (int base = 0; base < WIDTH; base += 128) {
            const float w0 = w_row[base + lane];
            const float w1 = w_row[base + lane + 32];
            const float w2 = w_row[base + lane + 64];
            const float w3 = w_row[base + lane + 96];
            s0 = fmaf(w0, x0[base + lane], s0);
            s0 = fmaf(w1, x0[base + lane + 32], s0);
            s0 = fmaf(w2, x0[base + lane + 64], s0);
            s0 = fmaf(w3, x0[base + lane + 96], s0);
            s1 = fmaf(w0, x1[base + lane], s1);
            s1 = fmaf(w1, x1[base + lane + 32], s1);
            s1 = fmaf(w2, x1[base + lane + 64], s1);
            s1 = fmaf(w3, x1[base + lane + 96], s1);
            s2 = fmaf(w0, x2[base + lane], s2);
            s2 = fmaf(w1, x2[base + lane + 32], s2);
            s2 = fmaf(w2, x2[base + lane + 64], s2);
            s2 = fmaf(w3, x2[base + lane + 96], s2);
            s3 = fmaf(w0, x3[base + lane], s3);
            s3 = fmaf(w1, x3[base + lane + 32], s3);
            s3 = fmaf(w2, x3[base + lane + 64], s3);
            s3 = fmaf(w3, x3[base + lane + 96], s3);
        }
        float ss[4] = {s0, s1, s2, s3};
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            float sum = ss[k];
            for (int delta = 16; delta >= 4; delta >>= 1) sum += __shfl_xor(sum, delta, 32);
            sum += __shfl_xor(sum, 1, 32);
            sum = sum + __shfl_xor(sum, 2, 32);
            if (lane == 0) scores[(t0 + k) * 128 + row] = 1.f / (1.f + reference_exp(-sum));
        }
    } else {
        // M == 7, half == 1 -> 3 tokens (4, 5, 6)
        const float* __restrict__ x0 = x + size_t(t0 + 0) * WIDTH;
        const float* __restrict__ x1 = x + size_t(t0 + 1) * WIDTH;
        const float* __restrict__ x2 = x + size_t(t0 + 2) * WIDTH;
        float s0 = 0.f, s1 = 0.f, s2 = 0.f;
        for (int base = 0; base < WIDTH; base += 128) {
            const float w0 = w_row[base + lane];
            const float w1 = w_row[base + lane + 32];
            const float w2 = w_row[base + lane + 64];
            const float w3 = w_row[base + lane + 96];
            s0 = fmaf(w0, x0[base + lane], s0);
            s0 = fmaf(w1, x0[base + lane + 32], s0);
            s0 = fmaf(w2, x0[base + lane + 64], s0);
            s0 = fmaf(w3, x0[base + lane + 96], s0);
            s1 = fmaf(w0, x1[base + lane], s1);
            s1 = fmaf(w1, x1[base + lane + 32], s1);
            s1 = fmaf(w2, x1[base + lane + 64], s1);
            s1 = fmaf(w3, x1[base + lane + 96], s1);
            s2 = fmaf(w0, x2[base + lane], s2);
            s2 = fmaf(w1, x2[base + lane + 32], s2);
            s2 = fmaf(w2, x2[base + lane + 64], s2);
            s2 = fmaf(w3, x2[base + lane + 96], s2);
        }
        float ss[3] = {s0, s1, s2};
        #pragma unroll
        for (int k = 0; k < 3; ++k) {
            float sum = ss[k];
            for (int delta = 16; delta >= 4; delta >>= 1) sum += __shfl_xor(sum, delta, 32);
            sum += __shfl_xor(sum, 1, 32);
            sum = sum + __shfl_xor(sum, 2, 32);
            if (lane == 0) scores[(t0 + k) * 128 + row] = 1.f / (1.f + reference_exp(-sum));
        }
    }
}

// ---------------------------------------------------------------------------
// 3. Compact Q5_K Gate+Up & Q8_0 Down expert projections (layers 20..23)
// ---------------------------------------------------------------------------
template<int N>
static __device__ __forceinline__ void q5_gate_compact_body(
    const unsigned char* __restrict__ bank,
    const char* __restrict__ inputs,
    const int* __restrict__ rec,
    float* __restrict__ output,
    int rows,
    int blocks,
    int pitch,
    int routes
) {
    const int row = (blockIdx.x * blockDim.x + threadIdx.x) >> 3;
    if (row >= rows) return;
    const int lane = threadIdx.x & 7;
    const int e = rec[0];

    int slot[N];
    const char* xp[N];
    #pragma unroll
    for (int k = 0; k < N; ++k) {
        slot[k] = rec[1 + k];
        xp[k] = inputs + size_t(slot[k] / routes) * pitch;
    }

    const unsigned char* __restrict__ w0 = bank + (size_t(e) * rows + row) * blocks * 176;
    float sums[N], corrs[N];
    #pragma unroll
    for (int k = 0; k < N; ++k) {
        sums[k] = 0.f;
        corrs[k] = 0.f;
    }

    for (int b = 0; b < blocks; ++b) {
        const unsigned char* __restrict__ w = w0 + b * 176;
        const unsigned char* __restrict__ scales = w + 4;
        const __half* __restrict__ hf = reinterpret_cast<const __half*>(w);
        const float d0 = __half2float(hf[0]);
        const float d1 = __half2float(hf[1]);

        unsigned qh;
        __builtin_memcpy(&qh, w + 16 + lane * 4, sizeof(unsigned));
        unsigned qs0, qs1, qs2, qs3;
        __builtin_memcpy(&qs0, w + 48 + 0 * 32 + lane * 4, sizeof(unsigned));
        __builtin_memcpy(&qs1, w + 48 + 1 * 32 + lane * 4, sizeof(unsigned));
        __builtin_memcpy(&qs2, w + 48 + 2 * 32 + lane * 4, sizeof(unsigned));
        __builtin_memcpy(&qs3, w + 48 + 3 * 32 + lane * 4, sizeof(unsigned));

        unsigned weights[8];
        weights[0] = (qs0 & 0x0F0F0F0Fu) | (((qh >> 0) & 0x01010101u) << 4);
        weights[1] = ((qs0 >> 4) & 0x0F0F0F0Fu) | (((qh >> 1) & 0x01010101u) << 4);
        weights[2] = (qs1 & 0x0F0F0F0Fu) | (((qh >> 2) & 0x01010101u) << 4);
        weights[3] = ((qs1 >> 4) & 0x0F0F0F0Fu) | (((qh >> 3) & 0x01010101u) << 4);
        weights[4] = (qs2 & 0x0F0F0F0Fu) | (((qh >> 4) & 0x01010101u) << 4);
        weights[5] = ((qs2 >> 4) & 0x0F0F0F0Fu) | (((qh >> 5) & 0x01010101u) << 4);
        weights[6] = (qs3 & 0x0F0F0F0Fu) | (((qh >> 6) & 0x01010101u) << 4);
        weights[7] = ((qs3 >> 4) & 0x0F0F0F0Fu) | (((qh >> 7) & 0x01010101u) << 4);

        int factors[8];
        factors[0] = scales[0] & 63;
        factors[1] = scales[1] & 63;
        factors[2] = scales[2] & 63;
        factors[3] = scales[3] & 63;
        factors[4] = (scales[8] & 15) | ((scales[0] >> 6) << 4);
        factors[5] = (scales[9] & 15) | ((scales[1] >> 6) << 4);
        factors[6] = (scales[10] & 15) | ((scales[2] >> 6) << 4);
        factors[7] = (scales[11] & 15) | ((scales[3] >> 6) << 4);

        const int m = (lane < 4) ? (scales[4 + lane] & 63)
                                 : ((scales[4 + lane] >> 4) | ((scales[lane] >> 6) << 4));

        #pragma unroll
        for (int k = 0; k < N; ++k) {
            const char* __restrict__ x = xp[k] + b * 292;
            const float xscale = *reinterpret_cast<const float*>(x);
            int dot = 0;
            #pragma unroll
            for (int g = 0; g < 8; ++g) {
                unsigned codes;
                __builtin_memcpy(&codes, x + 4 + g * 32 + lane * 4, sizeof(unsigned));
                dot += factors[g] * __builtin_amdgcn_sudot4(true, weights[g], true, codes, 0, false);
            }
            const short* __restrict__ bs = reinterpret_cast<const short*>(x + 260);
            int corr = m * (bs[2 * lane] + bs[2 * lane + 1]);
            for (int step = 4; step; step >>= 1) corr += __shfl_xor(corr, step, 8);
            sums[k] = fmaf(xscale * d0, float(dot), sums[k]);
            corrs[k] = fmaf(-xscale * d1, float(corr), corrs[k]);
        }
    }

    #pragma unroll
    for (int k = 0; k < N; ++k) {
        const float y = reduce(sums[k]);
        if (lane == 0) output[size_t(slot[k]) * rows + row] = y + corrs[k];
    }
}

template<int N>
static __device__ __forceinline__ void q8_down_compact_body(
    const Q8Block* __restrict__ bank,
    const char* __restrict__ inputs,
    const int* __restrict__ rec,
    float* __restrict__ output,
    int rows,
    int blocks,
    int pitch
) {
    const int row = (blockIdx.x * blockDim.x + threadIdx.x) >> 3;
    if (row >= rows) return;
    const int lane = threadIdx.x & 7;
    const int e = rec[0];

    int slot[N];
    const Q8Block* xp[N];
    #pragma unroll
    for (int k = 0; k < N; ++k) {
        slot[k] = rec[1 + k];
        xp[k] = reinterpret_cast<const Q8Block*>(inputs + size_t(slot[k]) * pitch);
    }

    const Q8Block* __restrict__ w = bank + (size_t(e) * rows + row) * blocks;
    float sums[N];
    #pragma unroll
    for (int k = 0; k < N; ++k) sums[k] = 0.f;

    int b = 0;
    for (; b + 3 < blocks; b += 4) {
        const float ws0 = __half2float(w[b + 0].scale);
        const float ws1 = __half2float(w[b + 1].scale);
        const float ws2 = __half2float(w[b + 2].scale);
        const float ws3 = __half2float(w[b + 3].scale);
        unsigned ww0, ww1, ww2, ww3;
        __builtin_memcpy(&ww0, w[b + 0].codes + 4 * lane, sizeof(unsigned));
        __builtin_memcpy(&ww1, w[b + 1].codes + 4 * lane, sizeof(unsigned));
        __builtin_memcpy(&ww2, w[b + 2].codes + 4 * lane, sizeof(unsigned));
        __builtin_memcpy(&ww3, w[b + 3].codes + 4 * lane, sizeof(unsigned));

        #pragma unroll
        for (int k = 0; k < N; ++k) {
            const Q8Block* __restrict__ xb = xp[k] + b;
            unsigned xv0, xv1, xv2, xv3;
            __builtin_memcpy(&xv0, xb[0].codes + 4 * lane, sizeof(unsigned));
            __builtin_memcpy(&xv1, xb[1].codes + 4 * lane, sizeof(unsigned));
            __builtin_memcpy(&xv2, xb[2].codes + 4 * lane, sizeof(unsigned));
            __builtin_memcpy(&xv3, xb[3].codes + 4 * lane, sizeof(unsigned));
            const float xs0 = __half2float(xb[0].scale);
            const float xs1 = __half2float(xb[1].scale);
            const float xs2 = __half2float(xb[2].scale);
            const float xs3 = __half2float(xb[3].scale);
            sums[k] = fmaf(ws0 * xs0, float(__builtin_amdgcn_sudot4(true, ww0, true, xv0, 0, false)), sums[k]);
            sums[k] = fmaf(ws1 * xs1, float(__builtin_amdgcn_sudot4(true, ww1, true, xv1, 0, false)), sums[k]);
            sums[k] = fmaf(ws2 * xs2, float(__builtin_amdgcn_sudot4(true, ww2, true, xv2, 0, false)), sums[k]);
            sums[k] = fmaf(ws3 * xs3, float(__builtin_amdgcn_sudot4(true, ww3, true, xv3, 0, false)), sums[k]);
        }
    }
    for (; b < blocks; ++b) {
        const float ws = __half2float(w[b].scale);
        unsigned ww;
        __builtin_memcpy(&ww, w[b].codes + 4 * lane, sizeof(unsigned));
        #pragma unroll
        for (int k = 0; k < N; ++k) {
            const Q8Block* __restrict__ xb = xp[k] + b;
            unsigned xv;
            __builtin_memcpy(&xv, xb->codes + 4 * lane, sizeof(unsigned));
            sums[k] = fmaf(ws * __half2float(xb->scale), float(__builtin_amdgcn_sudot4(true, ww, true, xv, 0, false)), sums[k]);
        }
    }

    #pragma unroll
    for (int k = 0; k < N; ++k) {
        const float y = reduce(sums[k]);
        if (lane == 0) output[size_t(slot[k]) * rows + row] = y;
    }
}

} // namespace

// ===========================================================================
// Exported entry points
// ===========================================================================

// Grid: (24, 1, 1), Block: (256, 1, 1)
extern "C" __global__ __launch_bounds__(256) void verify_relative_clip_m7(
    const Q8Block* __restrict__ weights,
    const Q8Block* __restrict__ packed_input,
    const float* __restrict__ clip_weights,
    float* __restrict__ params
) {
    verify_relative_clip_body<7>(weights, packed_input, clip_weights, params);
}

// Grid: (24, 1, 1), Block: (256, 1, 1)
extern "C" __global__ __launch_bounds__(256) void verify_relative_clip_m8(
    const Q8Block* __restrict__ weights,
    const Q8Block* __restrict__ packed_input,
    const float* __restrict__ clip_weights,
    float* __restrict__ params
) {
    verify_relative_clip_body<8>(weights, packed_input, clip_weights, params);
}

// 1b. Zero-contention 192-WG BF16 sink projection (1 wave/SIMD across all 96 CUs).
//     Grid: (24, M, 1), Block: (64, 1, 1). Stages full 2304 w + x into 18 KB LDS once.
extern "C" __global__ __launch_bounds__(64) void verify_sink_fast(
    const unsigned short* __restrict__ sink_weights,
    const float* __restrict__ fp32_inputs,
    float* __restrict__ params
) {
    constexpr int HEADS = 24;
    constexpr int WIDTH = 2304;
    const int head = blockIdx.x;
    const int tok = blockIdx.y;
    const int tid = threadIdx.x;

    __shared__ __align__(16) float w_lds[WIDTH];
    __shared__ __align__(16) float x_lds[WIDTH];

    const ushort4* __restrict__ sw4 = reinterpret_cast<const ushort4*>(sink_weights + size_t(head) * WIDTH);
    const float4* __restrict__ xi4 = reinterpret_cast<const float4*>(fp32_inputs + size_t(tok) * WIDTH);
    float4* __restrict__ wl4 = reinterpret_cast<float4*>(w_lds);
    float4* __restrict__ xl4 = reinterpret_cast<float4*>(x_lds);

    #pragma unroll
    for (int i = tid; i < WIDTH / 4; i += 64) {
        const ushort4 s = sw4[i];
        wl4[i] = make_float4(
            __uint_as_float(unsigned(s.x) << 16),
            __uint_as_float(unsigned(s.y) << 16),
            __uint_as_float(unsigned(s.z) << 16),
            __uint_as_float(unsigned(s.w) << 16)
        );
        xl4[i] = xi4[i];
    }
    __syncthreads();

    if (tid == 0) {
        float sink_acc = 0.f;
        float4 wv = wl4[0];
        float4 xv = xl4[0];
        #pragma unroll 4
        for (int j = 0; j < WIDTH / 4; ++j) {
            const float4 wn = (j + 1 < WIDTH / 4) ? wl4[j + 1] : make_float4(0.f, 0.f, 0.f, 0.f);
            const float4 xn = (j + 1 < WIDTH / 4) ? xl4[j + 1] : make_float4(0.f, 0.f, 0.f, 0.f);
            sink_acc = fmaf(wv.x, xv.x, sink_acc);
            sink_acc = fmaf(wv.y, xv.y, sink_acc);
            sink_acc = fmaf(wv.z, xv.z, sink_acc);
            sink_acc = fmaf(wv.w, xv.w, sink_acc);
            wv = wn;
            xv = xn;
        }
        params[size_t(tok) * (HEADS * 17) + HEADS * 16 + head] = sink_acc;
    }
}

// Grid: (128, 2, 1), Block: (32, 1, 1)
extern "C" __global__ __launch_bounds__(32) void verify_route_scores_m7(
    const float* __restrict__ w,
    const float* __restrict__ x,
    float* __restrict__ scores
) {
    verify_route_scores_body<7>(w, x, scores);
}

// Grid: (128, 2, 1), Block: (32, 1, 1)
extern "C" __global__ __launch_bounds__(32) void verify_route_scores_m8(
    const float* __restrict__ w,
    const float* __restrict__ x,
    float* __restrict__ scores
) {
    verify_route_scores_body<8>(w, x, scores);
}

// Grid: (1, 1, 1), Block: (128, 1, 1)
extern "C" __global__ __launch_bounds__(128) void verify_q5_group_compact(
    const int* __restrict__ ids,
    int slots,
    int* __restrict__ groups
) {
    __shared__ int s_ids[64];
    __shared__ int total;
    const int expert = threadIdx.x;
    if (expert == 0) total = 0;
    if (expert < slots) s_ids[expert] = ids[expert];
    __syncthreads();

    int chunk[4];
    int count = 0;
    for (int i = 0; i < slots; ++i) {
        if (s_ids[i] != expert) continue;
        chunk[count++] = i;
        if (count == 4) {
            const int dst = 1 + 5 * atomicAdd(&total, 1);
            groups[dst + 0] = expert;
            groups[dst + 1] = chunk[0];
            groups[dst + 2] = chunk[1];
            groups[dst + 3] = chunk[2];
            groups[dst + 4] = chunk[3];
            count = 0;
        }
    }
    if (count) {
        const int dst = 1 + 5 * atomicAdd(&total, 1);
        groups[dst + 0] = expert;
        groups[dst + 1] = chunk[0];
        groups[dst + 2] = (count > 1) ? chunk[1] : -1;
        groups[dst + 3] = (count > 2) ? chunk[2] : -1;
        groups[dst + 4] = (count > 3) ? chunk[3] : -1;
    }
    __syncthreads();
    if (expert == 0) groups[0] = total;
}

// Grid: (rows.div_ceil(16), slots, 1), Block: (128, 1, 1)
extern "C" __global__ __launch_bounds__(128) void verify_q5_gate_compact(
    const unsigned char* __restrict__ bank,
    const char* __restrict__ inputs,
    const int* __restrict__ groups,
    float* __restrict__ output,
    int rows,
    int blocks,
    int pitch,
    int routes
) {
    const int group = blockIdx.y;
    if (group >= groups[0]) return;
    const int* __restrict__ rec = groups + 1 + 5 * group;
    if (rec[2] < 0) q5_gate_compact_body<1>(bank, inputs, rec, output, rows, blocks, pitch, routes);
    else if (rec[3] < 0) q5_gate_compact_body<2>(bank, inputs, rec, output, rows, blocks, pitch, routes);
    else if (rec[4] < 0) q5_gate_compact_body<3>(bank, inputs, rec, output, rows, blocks, pitch, routes);
    else q5_gate_compact_body<4>(bank, inputs, rec, output, rows, blocks, pitch, routes);
}

// Grid: (rows.div_ceil(16), slots, 1), Block: (128, 1, 1)
extern "C" __global__ __launch_bounds__(128) void verify_q8_down_compact(
    const Q8Block* __restrict__ bank,
    const char* __restrict__ inputs,
    const int* __restrict__ groups,
    float* __restrict__ output,
    int rows,
    int blocks,
    int pitch
) {
    const int group = blockIdx.y;
    if (group >= groups[0]) return;
    const int* __restrict__ rec = groups + 1 + 5 * group;
    if (rec[2] < 0) q8_down_compact_body<1>(bank, inputs, rec, output, rows, blocks, pitch);
    else if (rec[3] < 0) q8_down_compact_body<2>(bank, inputs, rec, output, rows, blocks, pitch);
    else if (rec[4] < 0) q8_down_compact_body<3>(bank, inputs, rec, output, rows, blocks, pitch);
    else q8_down_compact_body<4>(bank, inputs, rec, output, rows, blocks, pitch);
}

// ---------------------------------------------------------------------------
// 4. Bank-conflict-free float4-vectorized batch_residual_mix
//    Grid: (tokens, nq, 1), Block: (256, 1, 1)
//    Dynamic LDS: (depth + 1) * (width + 5) * 4 bytes (<= 46.2 KB for depth<=4, width=2304)
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(256) void verify_batch_residual_mix(
    const float* __restrict__ current,
    const float* __restrict__ history,
    const float* __restrict__ queries,
    float* __restrict__ out0,
    float* __restrict__ out1,
    float* __restrict__ out2,
    float* __restrict__ out3,
    const float* __restrict__ scale,
    unsigned short* __restrict__ packed,
    int width,
    int depth,
    int stride,
    float divisor
) {
    const int token = blockIdx.x;
    const int query = blockIdx.y;
    const int count = gridDim.x;
    const int tid = threadIdx.x;
    const int stride_lds = width + 4; // 2308: 16B aligned and 2308 % 32 == 4 -> zero bank conflicts

    current += size_t(token) * width;
    history += size_t(token) * width;
    queries += query * stride;
    float* outputs[] = {out0, out1, out2, out3};
    float* __restrict__ out = outputs[query] + size_t(token) * width;

    // Exact strided FP64 reduction matching residual_ordered / batch_residual_mix.
    double partial = 0.;
    for (int col = tid; col < width; col += 256) {
        partial += double(__fmul_rn(current[col], current[col]));
    }
    for (int d = 16; d; d >>= 1) partial += __shfl_down(partial, d, 32);
    __shared__ double waves[8];
    __shared__ float inv;
    if ((tid & 31) == 0) waves[tid >> 5] = partial;
    __syncthreads();
    if (tid == 0) {
        double sum = 0.;
        for (int w = 0; w < 8; ++w) sum += waves[w];
        inv = float(1. / double(float(sqrt(double(float(sum / double(width)) + 1.e-6f)))));
    }
    __syncthreads();

    extern __shared__ __align__(16) float tmp[];
    float* probs = tmp + size_t(depth + 1) * stride_lds;

    const int n4 = width >> 2;
    const float4* __restrict__ cur4 = reinterpret_cast<const float4*>(current);
    const float4* __restrict__ q4 = reinterpret_cast<const float4*>(queries);
    const float inv_reg = inv;

    // Vectorized float4 product stage into padded LDS.
    for (int state = 0; state <= depth; ++state) {
        float4* __restrict__ dst4 = reinterpret_cast<float4*>(tmp + size_t(state) * stride_lds);
        if (state == depth) {
            for (int c4 = tid; c4 < n4; c4 += 256) {
                const float4 cv = cur4[c4];
                const float4 qv = q4[c4];
                dst4[c4] = make_float4(
                    __fmul_rn(__fmul_rn(cv.x, inv_reg), qv.x),
                    __fmul_rn(__fmul_rn(cv.y, inv_reg), qv.y),
                    __fmul_rn(__fmul_rn(cv.z, inv_reg), qv.z),
                    __fmul_rn(__fmul_rn(cv.w, inv_reg), qv.w)
                );
            }
        } else {
            const float4* __restrict__ h4 = reinterpret_cast<const float4*>(
                history + size_t(depth - 1 - state) * count * width);
            for (int c4 = tid; c4 < n4; c4 += 256) {
                const float4 hv = h4[c4];
                const float4 qv = q4[c4];
                dst4[c4] = make_float4(
                    __fmul_rn(hv.x, qv.x),
                    __fmul_rn(hv.y, qv.y),
                    __fmul_rn(hv.z, qv.z),
                    __fmul_rn(hv.w, qv.w)
                );
            }
        }
    }
    __syncthreads();

    // Bank-conflict-free ds_load_b128 + latency-hidden exact sequential FP32 sum.
    if (tid <= depth) {
        float sum = 0.f;
        const float4* __restrict__ p4 = reinterpret_cast<const float4*>(tmp + size_t(tid) * stride_lds);
        float4 cur = p4[0];
        #pragma unroll 4
        for (int c4 = 0; c4 < n4; ++c4) {
            const float4 nxt = (c4 + 1 < n4) ? p4[c4 + 1] : make_float4(0.f, 0.f, 0.f, 0.f);
            sum = __fadd_rn(sum, cur.x);
            sum = __fadd_rn(sum, cur.y);
            sum = __fadd_rn(sum, cur.z);
            sum = __fadd_rn(sum, cur.w);
            cur = nxt;
        }
        probs[tid] = __fdiv_rn(sum, divisor);
    }
    __syncthreads();

    if (tid == 0) {
        float peak = probs[0];
        for (int i = 1; i <= depth; ++i) peak = fmaxf(peak, probs[i]);
        float sum = 0.f;
        for (int i = 0; i <= depth; ++i) {
            probs[i] = reference_exp(probs[i] - peak);
            sum = __fadd_rn(sum, probs[i]);
        }
        for (int i = 0; i <= depth; ++i) probs[i] = __fdiv_rn(probs[i], sum);
    }
    __syncthreads();

    // Vectorized float4 weighted mixture.
    float p_reg[5];
    for (int i = 0; i <= depth; ++i) p_reg[i] = probs[i];
    const float p_cur = p_reg[depth];
    float4* __restrict__ out4 = reinterpret_cast<float4*>(scale ? tmp : out);
    for (int c4 = tid; c4 < n4; c4 += 256) {
        float s0 = 0.f, s1 = 0.f, s2 = 0.f, s3 = 0.f;
        for (int i = 0; i < depth; ++i) {
            const float pi = p_reg[i];
            const float4 hv = reinterpret_cast<const float4*>(
                history + size_t(depth - 1 - i) * count * width)[c4];
            s0 = __fadd_rn(s0, __fmul_rn(hv.x, pi));
            s1 = __fadd_rn(s1, __fmul_rn(hv.y, pi));
            s2 = __fadd_rn(s2, __fmul_rn(hv.z, pi));
            s3 = __fadd_rn(s3, __fmul_rn(hv.w, pi));
        }
        const float4 cv = cur4[c4];
        out4[c4] = make_float4(
            __fadd_rn(s0, __fmul_rn(__fmul_rn(cv.x, inv_reg), p_cur)),
            __fadd_rn(s1, __fmul_rn(__fmul_rn(cv.y, inv_reg), p_cur)),
            __fadd_rn(s2, __fmul_rn(__fmul_rn(cv.z, inv_reg), p_cur)),
            __fadd_rn(s3, __fmul_rn(__fmul_rn(cv.w, inv_reg), p_cur))
        );
    }

    if (scale) {
        __syncthreads();
        const float norm = parallel_rms_inverse(tmp, width);
        const float4* __restrict__ sc4 = reinterpret_cast<const float4*>(scale);
        const float4* __restrict__ t4 = reinterpret_cast<const float4*>(tmp);
        float4* __restrict__ dst4 = reinterpret_cast<float4*>(out);
        unsigned short* __restrict__ p_out = packed + size_t(token) * width;
        for (int c4 = tid; c4 < n4; c4 += 256) {
            const float4 tv = t4[c4];
            const float4 sv = sc4[c4];
            const float v0 = __fmul_rn(__fmul_rn(tv.x, norm), sv.x);
            const float v1 = __fmul_rn(__fmul_rn(tv.y, norm), sv.y);
            const float v2 = __fmul_rn(__fmul_rn(tv.z, norm), sv.z);
            const float v3 = __fmul_rn(__fmul_rn(tv.w, norm), sv.w);
            dst4[c4] = make_float4(v0, v1, v2, v3);
            const int col = c4 << 2;
            p_out[col + 0] = pack_half(v0);
            p_out[col + 1] = pack_half(v1);
            p_out[col + 2] = pack_half(v2);
            p_out[col + 3] = pack_half(v3);
        }
    }
}
