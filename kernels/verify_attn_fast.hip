#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include "attention_exp.h"

namespace {

static __device__ __forceinline__ size_t ragged_preceding(int base, int window, int t) {
    const int rising = min(t, max(0, window - base - 1));
    return size_t(rising) * (base + 1) + size_t(rising * (rising - 1) / 2)
         + size_t(t - rising) * window;
}

static __device__ __forceinline__ float dot4_seq(float sum, float4 q, float k0, float k1, float k2, float k3) {
    sum = __fadd_rn(sum, __fmul_rn(q.x, k0));
    sum = __fadd_rn(sum, __fmul_rn(q.y, k1));
    sum = __fadd_rn(sum, __fmul_rn(q.z, k2));
    sum = __fadd_rn(sum, __fmul_rn(q.w, k3));
    return sum;
}

template<int TOKENS>
static __device__ __forceinline__ void verify_qk_body(
    const float* __restrict__ prefix,
    const float* __restrict__ suffix,
    const float* __restrict__ queries,
    float* __restrict__ output,
    const int* __restrict__ d_base,
    int window
) {
    constexpr int HEADS = 24;
    constexpr int HEADS_PER_KV = 3;
    constexpr int CHANNELS = 128;
    constexpr int KV_STRIDE_F4 = 256; // 8 kv heads * 128 / 4
    constexpr int TILE = 32;

    const int base = d_base[0];
    const int kv = blockIdx.y;
    const int first = max(0, base + 1 - window) + blockIdx.x * TILE;
    if (first >= base + TOKENS) return;

    const int wave = __builtin_amdgcn_readfirstlane(threadIdx.x >> 5); // 0..3
    const int lane = threadIdx.x & 31;                                 // 0..31

    // 128 x 33 floats = 16,896 bytes LDS, zero bank conflicts on both store and load.
    __shared__ float k_lds[CHANNELS][TILE + 1];

    const float4* __restrict__ prefix4 = reinterpret_cast<const float4*>(prefix) + kv * 32;
    const float4* __restrict__ suffix4 = reinterpret_cast<const float4*>(suffix) + kv * 32;

    // 4 waves cooperatively load 32 K rows (8 rows/wave) using wave-uniform coalesced float4 loads.
    #pragma unroll
    for (int col = wave; col < TILE; col += 4) {
        const int p = first + col;
        float4 kv4 = make_float4(0.f, 0.f, 0.f, 0.f);
        if (p < base) {
            kv4 = prefix4[size_t(p) * KV_STRIDE_F4 + lane];
        } else if (p < base + TOKENS) {
            kv4 = suffix4[size_t(p - base) * KV_STRIDE_F4 + lane];
        }
        const int c0 = lane << 2;
        k_lds[c0 + 0][col] = kv4.x;
        k_lds[c0 + 1][col] = kv4.y;
        k_lds[c0 + 2][col] = kv4.z;
        k_lds[c0 + 3][col] = kv4.w;
    }
    __syncthreads();

    // Each wave handles 2 tokens (t0 = wave*2, t1 = wave*2 + 1) x 3 Q heads.
    // All 32 lanes in a wave share the same Q vector (scalar broadcast) for 32 K positions (col = lane).
    const int col = lane;
    const int pos = first + col;
    const int t0 = wave * 2;
    const int t1 = t0 + 1;
    const bool has_t1 = (t1 < TOKENS);
    const int h_base = kv * HEADS_PER_KV;

    const float4* __restrict__ q0_0 = reinterpret_cast<const float4*>(queries + (size_t(t0) * HEADS + h_base + 0) * CHANNELS);
    const float4* __restrict__ q1_0 = reinterpret_cast<const float4*>(queries + (size_t(t0) * HEADS + h_base + 1) * CHANNELS);
    const float4* __restrict__ q2_0 = reinterpret_cast<const float4*>(queries + (size_t(t0) * HEADS + h_base + 2) * CHANNELS);

    const float4* __restrict__ q0_1 = has_t1 ? reinterpret_cast<const float4*>(queries + (size_t(t1) * HEADS + h_base + 0) * CHANNELS) : q0_0;
    const float4* __restrict__ q1_1 = has_t1 ? reinterpret_cast<const float4*>(queries + (size_t(t1) * HEADS + h_base + 1) * CHANNELS) : q1_0;
    const float4* __restrict__ q2_1 = has_t1 ? reinterpret_cast<const float4*>(queries + (size_t(t1) * HEADS + h_base + 2) * CHANNELS) : q2_0;

    float s00 = 0.f, s10 = 0.f, s20 = 0.f;
    float s01 = 0.f, s11 = 0.f, s21 = 0.f;

    if (has_t1) {
        #pragma unroll 2
        for (int c4 = 0; c4 < 32; ++c4) {
            const int c0 = c4 << 2;
            const float k0 = k_lds[c0 + 0][col];
            const float k1 = k_lds[c0 + 1][col];
            const float k2 = k_lds[c0 + 2][col];
            const float k3 = k_lds[c0 + 3][col];
            s00 = dot4_seq(s00, q0_0[c4], k0, k1, k2, k3);
            s10 = dot4_seq(s10, q1_0[c4], k0, k1, k2, k3);
            s20 = dot4_seq(s20, q2_0[c4], k0, k1, k2, k3);
            s01 = dot4_seq(s01, q0_1[c4], k0, k1, k2, k3);
            s11 = dot4_seq(s11, q1_1[c4], k0, k1, k2, k3);
            s21 = dot4_seq(s21, q2_1[c4], k0, k1, k2, k3);
        }
    } else {
        #pragma unroll 2
        for (int c4 = 0; c4 < 32; ++c4) {
            const int c0 = c4 << 2;
            const float k0 = k_lds[c0 + 0][col];
            const float k1 = k_lds[c0 + 1][col];
            const float k2 = k_lds[c0 + 2][col];
            const float k3 = k_lds[c0 + 3][col];
            s00 = dot4_seq(s00, q0_0[c4], k0, k1, k2, k3);
            s10 = dot4_seq(s10, q1_0[c4], k0, k1, k2, k3);
            s20 = dot4_seq(s20, q2_0[c4], k0, k1, k2, k3);
        }
    }

    // Store t0
    {
        const int end = base + t0 + 1;
        const int n = min(window, end);
        const int begin = end - n;
        if (pos >= begin && pos < end) {
            const size_t base_out = ragged_preceding(base, window, t0) * HEADS + (pos - begin);
            output[base_out + size_t(h_base + 0) * n] = s00;
            output[base_out + size_t(h_base + 1) * n] = s10;
            output[base_out + size_t(h_base + 2) * n] = s20;
        }
    }
    // Store t1
    if (has_t1) {
        const int end = base + t1 + 1;
        const int n = min(window, end);
        const int begin = end - n;
        if (pos >= begin && pos < end) {
            const size_t base_out = ragged_preceding(base, window, t1) * HEADS + (pos - begin);
            output[base_out + size_t(h_base + 0) * n] = s01;
            output[base_out + size_t(h_base + 1) * n] = s11;
            output[base_out + size_t(h_base + 2) * n] = s21;
        }
    }
}

static __device__ __forceinline__ float weighted_step(float sum, float p, float v) {
    const float term = __half2float(__float2half_rn(p * v));
    return __fadd_rn(sum, term);
}

template<int TOKENS>
static __device__ __forceinline__ void verify_value_body(
    const float* __restrict__ probs,
    const float* __restrict__ prefix,
    const float* __restrict__ suffix,
    float* __restrict__ output,
    const int* __restrict__ d_base,
    int window
) {
    constexpr int HEADS = 24;
    constexpr int CHANNELS = 128;
    constexpr int KV_STRIDE = 1024; // 8 kv heads * 128

    const int kv = blockIdx.x;       // 0..7
    const int ch_chunk = blockIdx.y; // 0..3
    const int q_sub = blockIdx.z;    // 0..2
    const int head = kv * 3 + q_sub;
    const int wave = __builtin_amdgcn_readfirstlane(threadIdx.x >> 5); // 0 (tokens 0..3) or 1 (tokens 4..TOKENS-1)
    const int lane = threadIdx.x & 31;
    const int c = ch_chunk * 32 + lane;
    const int kv_off = kv * CHANNELS + c;

    const int base = d_base[0];
    const int t_base = wave * 4;
    const int t_count = min(4, TOKENS - t_base);

    if (t_count == 4) {
        int begin[4], end[4];
        const float* row[4];
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int t = t_base + k;
            end[k] = base + 1 + t;
            const int n = min(end[k], window);
            begin[k] = end[k] - n;
            row[k] = probs + ragged_preceding(base, window, t) * HEADS + size_t(head) * n;
        }

        float s0 = 0.f, s1 = 0.f, s2 = 0.f, s3 = 0.f;
        const int common_begin = min(begin[3], base);

        // Phase 1: pre-common prefix positions (0..3 iterations when local window is active)
        for (int pos = begin[0]; pos < common_begin; ++pos) {
            const float v = prefix[size_t(pos) * KV_STRIDE + kv_off];
            if (pos >= begin[0]) s0 = weighted_step(s0, row[0][pos - begin[0]], v);
            if (pos >= begin[1]) s1 = weighted_step(s1, row[1][pos - begin[1]], v);
            if (pos >= begin[2]) s2 = weighted_step(s2, row[2][pos - begin[2]], v);
        }

        // Phase 2: hot common prefix loop (all 4 tokens active, prefix only, 4-way unrolled)
        const float* __restrict__ vp = prefix + size_t(common_begin) * KV_STRIDE + kv_off;
        const float* __restrict__ p0 = row[0] + (common_begin - begin[0]);
        const float* __restrict__ p1 = row[1] + (common_begin - begin[1]);
        const float* __restrict__ p2 = row[2] + (common_begin - begin[2]);
        const float* __restrict__ p3 = row[3] + (common_begin - begin[3]);
        int rem = base - common_begin;
        while (rem >= 4) {
            const float v0 = vp[0];
            const float v1 = vp[KV_STRIDE];
            const float v2 = vp[2 * KV_STRIDE];
            const float v3 = vp[3 * KV_STRIDE];
            const float a0 = p0[0], a1 = p0[1], a2 = p0[2], a3 = p0[3];
            const float b0 = p1[0], b1 = p1[1], b2 = p1[2], b3 = p1[3];
            const float c0 = p2[0], c1 = p2[1], c2 = p2[2], c3 = p2[3];
            const float d0 = p3[0], d1 = p3[1], d2 = p3[2], d3 = p3[3];
            s0 = weighted_step(s0, a0, v0);
            s0 = weighted_step(s0, a1, v1);
            s0 = weighted_step(s0, a2, v2);
            s0 = weighted_step(s0, a3, v3);
            s1 = weighted_step(s1, b0, v0);
            s1 = weighted_step(s1, b1, v1);
            s1 = weighted_step(s1, b2, v2);
            s1 = weighted_step(s1, b3, v3);
            s2 = weighted_step(s2, c0, v0);
            s2 = weighted_step(s2, c1, v1);
            s2 = weighted_step(s2, c2, v2);
            s2 = weighted_step(s2, c3, v3);
            s3 = weighted_step(s3, d0, v0);
            s3 = weighted_step(s3, d1, v1);
            s3 = weighted_step(s3, d2, v2);
            s3 = weighted_step(s3, d3, v3);
            vp += 4 * KV_STRIDE;
            p0 += 4; p1 += 4; p2 += 4; p3 += 4;
            rem -= 4;
        }
        while (rem > 0) {
            const float v = vp[0];
            s0 = weighted_step(s0, p0[0], v);
            s1 = weighted_step(s1, p1[0], v);
            s2 = weighted_step(s2, p2[0], v);
            s3 = weighted_step(s3, p3[0], v);
            vp += KV_STRIDE;
            ++p0; ++p1; ++p2; ++p3;
            --rem;
        }

        // Phase 3: suffix positions (base .. base + t_base + 3)
        const int suf_len = t_base + 4;
        for (int j = 0; j < suf_len; ++j) {
            const int pos = base + j;
            const float v = suffix[size_t(j) * KV_STRIDE + kv_off];
            if (pos < end[0]) s0 = weighted_step(s0, row[0][pos - begin[0]], v);
            if (pos < end[1]) s1 = weighted_step(s1, row[1][pos - begin[1]], v);
            if (pos < end[2]) s2 = weighted_step(s2, row[2][pos - begin[2]], v);
            s3 = weighted_step(s3, row[3][pos - begin[3]], v);
        }

        output[(size_t(t_base + 0) * HEADS + head) * CHANNELS + c] = s0;
        output[(size_t(t_base + 1) * HEADS + head) * CHANNELS + c] = s1;
        output[(size_t(t_base + 2) * HEADS + head) * CHANNELS + c] = s2;
        output[(size_t(t_base + 3) * HEADS + head) * CHANNELS + c] = s3;
    } else {
        // Wave 1 for TOKENS == 7: 3 tokens (4, 5, 6)
        int begin[3], end[3];
        const float* row[3];
        #pragma unroll
        for (int k = 0; k < 3; ++k) {
            const int t = t_base + k;
            end[k] = base + 1 + t;
            const int n = min(end[k], window);
            begin[k] = end[k] - n;
            row[k] = probs + ragged_preceding(base, window, t) * HEADS + size_t(head) * n;
        }

        float s0 = 0.f, s1 = 0.f, s2 = 0.f;
        const int common_begin = min(begin[2], base);

        for (int pos = begin[0]; pos < common_begin; ++pos) {
            const float v = prefix[size_t(pos) * KV_STRIDE + kv_off];
            if (pos >= begin[0]) s0 = weighted_step(s0, row[0][pos - begin[0]], v);
            if (pos >= begin[1]) s1 = weighted_step(s1, row[1][pos - begin[1]], v);
        }

        const float* __restrict__ vp = prefix + size_t(common_begin) * KV_STRIDE + kv_off;
        const float* __restrict__ p0 = row[0] + (common_begin - begin[0]);
        const float* __restrict__ p1 = row[1] + (common_begin - begin[1]);
        const float* __restrict__ p2 = row[2] + (common_begin - begin[2]);
        int rem = base - common_begin;
        while (rem >= 4) {
            const float v0 = vp[0];
            const float v1 = vp[KV_STRIDE];
            const float v2 = vp[2 * KV_STRIDE];
            const float v3 = vp[3 * KV_STRIDE];
            const float a0 = p0[0], a1 = p0[1], a2 = p0[2], a3 = p0[3];
            const float b0 = p1[0], b1 = p1[1], b2 = p1[2], b3 = p1[3];
            const float c0 = p2[0], c1 = p2[1], c2 = p2[2], c3 = p2[3];
            s0 = weighted_step(s0, a0, v0);
            s0 = weighted_step(s0, a1, v1);
            s0 = weighted_step(s0, a2, v2);
            s0 = weighted_step(s0, a3, v3);
            s1 = weighted_step(s1, b0, v0);
            s1 = weighted_step(s1, b1, v1);
            s1 = weighted_step(s1, b2, v2);
            s1 = weighted_step(s1, b3, v3);
            s2 = weighted_step(s2, c0, v0);
            s2 = weighted_step(s2, c1, v1);
            s2 = weighted_step(s2, c2, v2);
            s2 = weighted_step(s2, c3, v3);
            vp += 4 * KV_STRIDE;
            p0 += 4; p1 += 4; p2 += 4;
            rem -= 4;
        }
        while (rem > 0) {
            const float v = vp[0];
            s0 = weighted_step(s0, p0[0], v);
            s1 = weighted_step(s1, p1[0], v);
            s2 = weighted_step(s2, p2[0], v);
            vp += KV_STRIDE;
            ++p0; ++p1; ++p2;
            --rem;
        }

        const int suf_len = t_base + 3;
        for (int j = 0; j < suf_len; ++j) {
            const int pos = base + j;
            const float v = suffix[size_t(j) * KV_STRIDE + kv_off];
            if (pos < end[0]) s0 = weighted_step(s0, row[0][pos - begin[0]], v);
            if (pos < end[1]) s1 = weighted_step(s1, row[1][pos - begin[1]], v);
            s2 = weighted_step(s2, row[2][pos - begin[2]], v);
        }

        output[(size_t(t_base + 0) * HEADS + head) * CHANNELS + c] = s0;
        output[(size_t(t_base + 1) * HEADS + head) * CHANNELS + c] = s1;
        output[(size_t(t_base + 2) * HEADS + head) * CHANNELS + c] = s2;
    }
}

} // namespace

// Grid: (max_span.div_ceil(32), 8, 1), Block: (128, 1, 1).
extern "C" __global__ __launch_bounds__(128) void verify_qk_fast_m7(
    const float* __restrict__ prefix,
    const float* __restrict__ suffix,
    const float* __restrict__ queries,
    float* __restrict__ output,
    const int* __restrict__ d_base,
    int window
) {
    verify_qk_body<7>(prefix, suffix, queries, output, d_base, window);
}

// Grid: (max_span.div_ceil(32), 8, 1), Block: (128, 1, 1).
extern "C" __global__ __launch_bounds__(128) void verify_qk_fast_m8(
    const float* __restrict__ prefix,
    const float* __restrict__ suffix,
    const float* __restrict__ queries,
    float* __restrict__ output,
    const int* __restrict__ d_base,
    int window
) {
    verify_qk_body<8>(prefix, suffix, queries, output, d_base, window);
}

// Grid: (8, 4, 3), Block: (64, 1, 1).
extern "C" __global__ __launch_bounds__(64) void verify_value_fast_m7(
    const float* __restrict__ probs,
    const float* __restrict__ prefix,
    const float* __restrict__ suffix,
    float* __restrict__ output,
    const int* __restrict__ d_base,
    int window
) {
    verify_value_body<7>(probs, prefix, suffix, output, d_base, window);
}

// Grid: (8, 4, 3), Block: (64, 1, 1).
extern "C" __global__ __launch_bounds__(64) void verify_value_fast_m8(
    const float* __restrict__ probs,
    const float* __restrict__ prefix,
    const float* __restrict__ suffix,
    float* __restrict__ output,
    const int* __restrict__ d_base,
    int window
) {
    verify_value_body<8>(probs, prefix, suffix, output, d_base, window);
}

// Bit-exact optimized probabilities kernel (relative_width == 16, float4 scalar params, warp-tree max, single writeback).
// Grid: (24, tokens, 1), Block: (128, 1, 1), Dynamic LDS: (ctx.min(window) + 1) * 4 bytes.
extern "C" __global__ __launch_bounds__(128) void verify_probs_fast(
    const float* __restrict__ raw,
    const float* __restrict__ table,
    const float* __restrict__ params,
    float* __restrict__ output,
    int extent,
    const int* __restrict__ d_base,
    int window,
    float scale
) {
    constexpr int HEADS = 24;
    constexpr int REL_W = 16;
    const int base = d_base[0];
    const int first = base + 1;
    const int head = blockIdx.x;
    const int token = blockIdx.y;
    const int tid = threadIdx.x;
    const int end = first + token;
    const int n = min(end, window);
    const size_t prec = ragged_preceding(base, window, token);
    const float* __restrict__ scores = raw + prec * HEADS + size_t(head) * n;
    float* __restrict__ out_row = output + prec * HEADS + size_t(head) * n;
    const float* __restrict__ token_params = params + size_t(token) * HEADS * (REL_W + 1);

    // Load 16 relative parameters + sink once into registers (uniform across entire block -> s_load_b128).
    const float4* __restrict__ hp4 = reinterpret_cast<const float4*>(token_params + head * REL_W);
    const float4 p0 = hp4[0];
    const float4 p1 = hp4[1];
    const float4 p2 = hp4[2];
    const float4 p3 = hp4[3];
    const float neg_sink = -token_params[REL_W * HEADS + head];
    const float4* __restrict__ table4 = reinterpret_cast<const float4*>(table);

    extern __shared__ float row[];
    __shared__ float wave_max[4];
    __shared__ float maximum, denominator;

    float m = 0.f;
    for (int j = tid; j < n; j += 128) {
        const int distance = n - 1 - j;
        float relative = 0.f;
        if (distance < extent) {
            const float4* __restrict__ t4 = table4 + size_t(distance) * 4;
            const float4 a = t4[0], b = t4[1], c = t4[2], d = t4[3];
            relative = dot4_seq(relative, p0, a.x, a.y, a.z, a.w);
            relative = dot4_seq(relative, p1, b.x, b.y, b.z, b.w);
            relative = dot4_seq(relative, p2, c.x, c.y, c.z, c.w);
            relative = dot4_seq(relative, p3, d.x, d.y, d.z, d.w);
        }
        const float bias = __fadd_rn(relative, neg_sink);
        const float val = __fadd_rn(__fmul_rn(scores[j], scale), bias);
        row[j] = val;
        m = fmaxf(m, val);
    }

    // Wave32 max reduction
    m = fmaxf(m, __shfl_xor(m, 16, 32));
    m = fmaxf(m, __shfl_xor(m, 8, 32));
    m = fmaxf(m, __shfl_xor(m, 4, 32));
    m = fmaxf(m, __shfl_xor(m, 2, 32));
    m = fmaxf(m, __shfl_xor(m, 1, 32));
    if ((tid & 31) == 0) wave_max[tid >> 5] = m;
    __syncthreads();
    if (tid == 0) {
        float bm = fmaxf(fmaxf(wave_max[0], wave_max[1]), fmaxf(wave_max[2], wave_max[3]));
        maximum = bm;
        row[n] = 0.f;
    }
    __syncthreads();

    const float max_v = maximum;
    for (int j = tid; j <= n; j += 128) {
        row[j] = softmax_exp(row[j] - max_v);
    }
    __syncthreads();

    if (tid == 0) {
        float sum = 0.f;
        for (int j = 0; j <= n; ++j) sum = __fadd_rn(sum, row[j]);
        denominator = sum;
    }
    __syncthreads();

    const float inv_denom = denominator;
    for (int j = tid; j < n; j += 128) {
        out_row[j] = __half2float(__float2half_rn(__fdiv_rn(row[j], inv_denom)));
    }
}
