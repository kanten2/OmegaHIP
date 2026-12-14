#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include "parallel_rms.h"
#include "pack_half.h"
#include "control_dot.h"
#include "q8_dot.h"
#include "reference_situ.h"

namespace {

constexpr int D2_MODEL = 2304;
constexpr int D2_MIX_STRIDE = 2308; // +4 padding eliminates 5-way LDS bank conflicts
constexpr int D2_PACKED_STRIDE_BYTES = 2464; // >= 72 * 34 = 2448, 32-byte aligned

struct DecodeStep {
    unsigned token;
    int end;
    int history_count;
    int history_next;
};

struct Choice {
    float value;
    int id;
};

__device__ static inline Choice best_choice(Choice a, Choice b) {
    if (isnan(a.value)) return a;
    if (isnan(b.value)) return b;
    return b.value > a.value || (b.value == a.value && b.id < a.id) ? b : a;
}

__device__ static inline float d2_softmax_exp(float x) {
    if (isnan(x)) return x;
    if (x <= -104.f) return 0.f;
    double v = x;
    int k = __double2int_rn(v * 0x1.71547652b82fep+6);
    double r = fma(-double(k), 0x1.62e42fefa39efp-7, v);
    double p = fma(r * r, fma(r, 1.0 / 6.0, 0.5), r);
    double a = exp2_64[k & 63];
    return float(ldexp(fma(a, p, a), (k - (k & 63)) / 64));
}

__device__ static inline int load_i32_unaligned(const signed char* p) {
    int v;
    __builtin_memcpy(&v, p, 4);
    return v;
}

__device__ static inline float reduce_inv_rms_256(double partial) {
    for (int delta = 16; delta; delta /= 2) partial += __shfl_down(partial, delta, 32);
    __shared__ double waves[8];
    if ((threadIdx.x & 31) == 0) waves[threadIdx.x >> 5] = partial;
    __syncthreads();
    __shared__ float inverse;
    if (threadIdx.x == 0) {
        double sum = 0.;
        #pragma unroll
        for (int w = 0; w < 8; ++w) sum += waves[w];
        const float mean = float(sum / double(D2_MODEL));
        inverse = float(1.0 / double(float(sqrt(double(mean + 1.e-6f)))));
    }
    __syncthreads();
    return inverse;
}

__device__ static inline void stage_q8_input(const Q8Block* __restrict__ input, int blocks,
        float* in_scale, int* in_codes) {
    const int tid = threadIdx.x;
    const int nthreads = blockDim.x;
    for (int b = tid; b < blocks; b += nthreads) {
        in_scale[b] = __half2float(input[b].scale);
    }
    const int total_words = blocks * 8;
    for (int w = tid; w < total_words; w += nthreads) {
        const int b = w >> 3;
        const int sub = w & 7;
        in_codes[w] = load_i32_unaligned(input[b].codes + sub * 4);
    }
}

__device__ static inline float wave_row_sdot4(const Q8Block* __restrict__ weight,
        const float* __restrict__ in_scale, const int* __restrict__ in_codes, int blocks) {
    const int lane = threadIdx.x & 31;
    const int part = lane >> 3;
    const int sub = lane & 7;
    float sum = 0.f;
    for (int base = 0; base < blocks; base += 4) {
        const int b = base + part;
        int dot = 0;
        float scale = 0.f;
        if (b < blocks) {
            scale = __half2float(weight[b].scale) * in_scale[b];
            const int w4 = load_i32_unaligned(weight[b].codes + sub * 4);
            const int a4 = in_codes[b * 8 + sub];
            dot = __builtin_amdgcn_sudot4(true, w4, true, a4, 0, false);
        }
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int source = (j << 3) + sub;
            const int product = __shfl(dot, source, 32);
            const float factor = __shfl(scale, source, 32);
            if (base + j < blocks) sum = fmaf(factor, float(product), sum);
        }
    }
    return reduce(sum);
}

// Compute ordered residual mix for one query in bank-conflict-free LDS, writing
// scores[0..depth] into `scores`. Caller receives `inv` for current row.
__device__ static inline float compute_mix_scores(const float* __restrict__ current,
        const float* __restrict__ history, const float* __restrict__ query_row,
        float* storage, float* scores, int depth) {
    const int tid = threadIdx.x;
    const int states = depth + 1;
    const float inv = parallel_rms_inverse(current, D2_MODEL);
    const float4* __restrict__ cur4 = reinterpret_cast<const float4*>(current);
    const float4* __restrict__ q4 = reinterpret_cast<const float4*>(query_row);
    for (int state = 0; state < states; ++state) {
        float4* dst4 = reinterpret_cast<float4*>(storage + state * D2_MIX_STRIDE);
        if (state == depth) {
            for (int i = tid; i < D2_MODEL / 4; i += 256) {
                const float4 cv = cur4[i];
                const float4 qv = q4[i];
                dst4[i] = make_float4(
                    __fmul_rn(__fmul_rn(cv.x, inv), qv.x),
                    __fmul_rn(__fmul_rn(cv.y, inv), qv.y),
                    __fmul_rn(__fmul_rn(cv.z, inv), qv.z),
                    __fmul_rn(__fmul_rn(cv.w, inv), qv.w)
                );
            }
        } else {
            const float4* __restrict__ h4 = reinterpret_cast<const float4*>(
                history + size_t(depth - 1 - state) * D2_MODEL);
            for (int i = tid; i < D2_MODEL / 4; i += 256) {
                const float4 hv = h4[i];
                const float4 qv = q4[i];
                dst4[i] = make_float4(
                    __fmul_rn(hv.x, qv.x),
                    __fmul_rn(hv.y, qv.y),
                    __fmul_rn(hv.z, qv.z),
                    __fmul_rn(hv.w, qv.w)
                );
            }
        }
    }
    __syncthreads();

    if (tid < states) {
        const float4* prod4 = reinterpret_cast<const float4*>(storage + tid * D2_MIX_STRIDE);
        float total = 0.f;
        float4 pv = prod4[0];
        #pragma unroll 4
        for (int j = 0; j < D2_MODEL / 4; ++j) {
            const float4 pn = (j + 1 < D2_MODEL / 4) ? prod4[j + 1] : make_float4(0.f, 0.f, 0.f, 0.f);
            total = __fadd_rn(total, pv.x);
            total = __fadd_rn(total, pv.y);
            total = __fadd_rn(total, pv.z);
            total = __fadd_rn(total, pv.w);
            pv = pn;
        }
        scores[tid] = __fdiv_rn(total, 48.f);
    }
    __syncthreads();

    if (tid == 0) {
        float peak = scores[0];
        for (int i = 1; i < states; ++i) peak = fmaxf(peak, scores[i]);
        float sum = 0.f;
        for (int i = 0; i < states; ++i) {
            scores[i] = reference_exp(scores[i] - peak);
            sum = __fadd_rn(sum, scores[i]);
        }
        for (int i = 0; i < states; ++i) scores[i] = __fdiv_rn(scores[i], sum);
    }
    __syncthreads();
    return inv;
}

__device__ static inline float4 eval_mixed_float4(const float* __restrict__ current,
        const float* __restrict__ history, const float* scores, float inv, int depth, int i) {
    float4 m = make_float4(0.f, 0.f, 0.f, 0.f);
    for (int s = 0; s < depth; ++s) {
        const float4 hv = reinterpret_cast<const float4*>(history + size_t(depth - 1 - s) * D2_MODEL)[i];
        const float w = scores[s];
        m.x = __fadd_rn(m.x, __fmul_rn(hv.x, w));
        m.y = __fadd_rn(m.y, __fmul_rn(hv.y, w));
        m.z = __fadd_rn(m.z, __fmul_rn(hv.z, w));
        m.w = __fadd_rn(m.w, __fmul_rn(hv.w, w));
    }
    const float4 cv = reinterpret_cast<const float4*>(current)[i];
    const float wd = scores[depth];
    m.x = __fadd_rn(m.x, __fmul_rn(__fmul_rn(cv.x, inv), wd));
    m.y = __fadd_rn(m.y, __fmul_rn(__fmul_rn(cv.y, inv), wd));
    m.z = __fadd_rn(m.z, __fmul_rn(__fmul_rn(cv.z, inv), wd));
    m.w = __fadd_rn(m.w, __fmul_rn(__fmul_rn(cv.w, inv), wd));
    return m;
}

__device__ static inline void pack_norm_row_q8(const float* __restrict__ src_lds,
        const float* __restrict__ scale, float inv2, float* __restrict__ out_fp32,
        Q8Block* __restrict__ out_q8) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    #pragma unroll
    for (int blk = warp; blk < D2_MODEL / 32; blk += 8) {
        const int c = blk * 32 + lane;
        const float val = (src_lds[c] * inv2) * scale[c];
        out_fp32[c] = val;
        float peak = fabsf(val);
        for (int d = 16; d; d >>= 1) peak = fmaxf(peak, __shfl_xor(peak, d, 32));
        const float inv_q = peak == 0.f ? 0.f : float(127.0 / double(peak));
        if (lane == 0) out_q8[blk].scale = __float2half_rn(float(double(peak) / 127.0));
        out_q8[blk].codes[lane] = (signed char)__float2int_rn(val * inv_q);
    }
}

} // namespace

// 1. Bank-conflict-free ordered residual mix + optional bit-exact RMS inverse output.
// Grid: (queries_count, 1), Block: (256, 1), Dynamic LDS: ((depth + 1) * 2308 + 8) * 4 bytes.
extern "C" __global__ __launch_bounds__(256) void d2_ordered_mix_fast(
    const float* __restrict__ current,
    const float* __restrict__ history,
    const float* __restrict__ queries,
    float* __restrict__ out,
    float* __restrict__ inv_out,
    int depth,
    int query_stride
) {
    const int tid = threadIdx.x;
    const int query = blockIdx.x;
    extern __shared__ float storage[];
    float* scores = storage + (depth + 1) * D2_MIX_STRIDE;

    const float inv = compute_mix_scores(current, history, queries + size_t(query) * query_stride,
        storage, scores, depth);

    float4* __restrict__ dst4 = reinterpret_cast<float4*>(out + size_t(query) * D2_MODEL);
    double partial = 0.;
    for (int i = tid; i < D2_MODEL / 4; i += 256) {
        const float4 m = eval_mixed_float4(current, history, scores, inv, depth, i);
        dst4[i] = m;
        if (inv_out) {
            partial += double(__fmul_rn(m.x, m.x));
            partial += double(__fmul_rn(m.y, m.y));
            partial += double(__fmul_rn(m.z, m.z));
            partial += double(__fmul_rn(m.w, m.w));
        }
    }
    if (inv_out) {
        const float inv2 = reduce_inv_rms_256(partial);
        if (tid == 0) inv_out[query] = inv2;
    }
}

// 2. Fused residual mix (or copy when queries == null) + RMSNorm + FP32 write + Q8_0 pack.
// Grid: (count, 1) where count in {1, 3}, Block: (256, 1),
// Dynamic LDS: max((depth + 1) * 2308 + 8, 2308) * 4 bytes.
extern "C" __global__ __launch_bounds__(256) void d2_mix_norm_pack(
    const float* __restrict__ current,
    const float* __restrict__ history,
    const float* __restrict__ queries,
    const float* __restrict__ s0,
    const float* __restrict__ s1,
    const float* __restrict__ s2,
    float* __restrict__ out,
    unsigned char* __restrict__ packed,
    int depth,
    int query_stride
) {
    const int tid = threadIdx.x;
    const int query = blockIdx.x;
    extern __shared__ float storage[];
    float* scores = storage + (depth + 1) * D2_MIX_STRIDE;

    double partial = 0.;
    if (queries) {
        const float inv = compute_mix_scores(current, history, queries + size_t(query) * query_stride,
            storage, scores, depth);
        float4* lds4 = reinterpret_cast<float4*>(storage);
        for (int i = tid; i < D2_MODEL / 4; i += 256) {
            const float4 m = eval_mixed_float4(current, history, scores, inv, depth, i);
            lds4[i] = m;
            partial += double(__fmul_rn(m.x, m.x));
            partial += double(__fmul_rn(m.y, m.y));
            partial += double(__fmul_rn(m.z, m.z));
            partial += double(__fmul_rn(m.w, m.w));
        }
    } else {
        const float4* __restrict__ cur4 = reinterpret_cast<const float4*>(current);
        float4* lds4 = reinterpret_cast<float4*>(storage);
        for (int i = tid; i < D2_MODEL / 4; i += 256) {
            const float4 m = cur4[i];
            lds4[i] = m;
            partial += double(__fmul_rn(m.x, m.x));
            partial += double(__fmul_rn(m.y, m.y));
            partial += double(__fmul_rn(m.z, m.z));
            partial += double(__fmul_rn(m.w, m.w));
        }
    }
    const float inv2 = reduce_inv_rms_256(partial);
    const float* __restrict__ scale = (query == 0 ? s0 : (query == 1 ? s1 : s2));
    Q8Block* __restrict__ pb = reinterpret_cast<Q8Block*>(packed + size_t(query) * D2_PACKED_STRIDE_BYTES);
    pack_norm_row_q8(storage, scale, inv2, out + size_t(query) * D2_MODEL, pb);
}

// 3. Fused FFN residual mix + RMSNorm + FP32 & FP16 output (for 24 non-loop FFN visits).
// Grid: (1, 1), Block: (256, 1), Dynamic LDS: ((depth + 1) * 2308 + 8) * 4 bytes.
extern "C" __global__ __launch_bounds__(256) void d2_mix_norm_half(
    const float* __restrict__ current,
    const float* __restrict__ history,
    const float* __restrict__ query,
    const float* __restrict__ scale,
    float* __restrict__ out,
    unsigned short* __restrict__ half_out,
    int depth
) {
    const int tid = threadIdx.x;
    extern __shared__ float storage[];
    float* scores = storage + (depth + 1) * D2_MIX_STRIDE;

    const float inv = compute_mix_scores(current, history, query, storage, scores, depth);
    float4* lds4 = reinterpret_cast<float4*>(storage);
    double partial = 0.;
    for (int i = tid; i < D2_MODEL / 4; i += 256) {
        const float4 m = eval_mixed_float4(current, history, scores, inv, depth, i);
        lds4[i] = m;
        partial += double(__fmul_rn(m.x, m.x));
        partial += double(__fmul_rn(m.y, m.y));
        partial += double(__fmul_rn(m.z, m.z));
        partial += double(__fmul_rn(m.w, m.w));
    }
    const float inv2 = reduce_inv_rms_256(partial);
    for (int i = tid; i < D2_MODEL; i += 256) {
        const float val = (storage[i] * inv2) * scale[i];
        out[i] = val;
        half_out[i] = pack_half(val);
    }
}

// 4. Zero-LDS, zero-barrier, zero-redundant-RMS control Down for 1 or 3 channels.
// Grid: (64, channels), Block: (32, 1)
extern "C" __global__ __launch_bounds__(32) void d2_control_down_3ch(
    const float* __restrict__ s0, const float* __restrict__ s1, const float* __restrict__ s2,
    const float* __restrict__ m0, const float* __restrict__ m1, const float* __restrict__ m2,
    const float* __restrict__ w0, const float* __restrict__ w1, const float* __restrict__ w2,
    const float* __restrict__ inv_s,
    const float* __restrict__ inv_m,
    float* __restrict__ rank_out
) {
    const int row = blockIdx.x;
    const int ch = blockIdx.y;
    const int lane = threadIdx.x;
    const float* __restrict__ st = (ch == 0 ? s0 : (ch == 1 ? s1 : s2));
    const float* __restrict__ ms = (ch == 0 ? m0 : (ch == 1 ? m1 : m2));
    const float* __restrict__ w = (ch == 0 ? w0 : (ch == 1 ? w1 : w2)) + size_t(row) * (2 * D2_MODEL);
    const float is = inv_s[ch];
    const float im = inv_m[ch];

    float sum = 0.f;
    #pragma unroll 8
    for (int c = lane; c < D2_MODEL; c += 32) {
        sum = fmaf(w[c], __fmul_rn(st[c], is), sum);
    }
    #pragma unroll 8
    for (int c = lane; c < D2_MODEL; c += 32) {
        sum = fmaf(w[D2_MODEL + c], __fmul_rn(ms[c], im), sum);
    }
    for (int delta = 16; delta >= 4; delta >>= 1) sum += __shfl_xor(sum, delta, 32);
    sum += __shfl_xor(sum, 1, 32);
    sum += __shfl_xor(sum, 2, 32);
    if (lane == 0) rank_out[ch * 64 + row] = sum;
}

// 5. Batched 1- or 3-channel control gain/forget with 256-B LDS rank staging.
// Grid: (288, channels), Block: (256, 1) (8 waves = 8 rows per WG).
extern "C" __global__ __launch_bounds__(256) void d2_control_gain_3ch(
    const float* __restrict__ g0, const float* __restrict__ g1, const float* __restrict__ g2,
    const float* __restrict__ f0, const float* __restrict__ f1, const float* __restrict__ f2,
    const float* __restrict__ rank_in,
    const float* __restrict__ s0, const float* __restrict__ s1, const float* __restrict__ s2,
    const float* __restrict__ m0, const float* __restrict__ m1, const float* __restrict__ m2,
    float* __restrict__ out0, float* __restrict__ out1, float* __restrict__ out2
) {
    const int ch = blockIdx.y;
    const int tid = threadIdx.x;
    __shared__ float x_lds[64];
    if (tid < 64) x_lds[tid] = rank_in[ch * 64 + tid];
    __syncthreads();

    const int row = blockIdx.x * 8 + (tid >> 5);
    const int lane = tid & 31;
    const float* __restrict__ gw = (ch == 0 ? g0 : (ch == 1 ? g1 : g2)) + size_t(row) * 64;
    const float* __restrict__ fw = (ch == 0 ? f0 : (ch == 1 ? f1 : f2)) + size_t(row) * 64;
    const float a = row_dot(gw, x_lds, 64, lane);
    const float b = row_dot(fw, x_lds, 64, lane);
    if (lane == 0) {
        const float* __restrict__ st = (ch == 0 ? s0 : (ch == 1 ? s1 : s2));
        const float* __restrict__ ms = (ch == 0 ? m0 : (ch == 1 ? m1 : m2));
        float* __restrict__ dst = (ch == 0 ? out0 : (ch == 1 ? out1 : out2));
        const float sv = st[row];
        dst[row] = (sv - reference_tanh(b) * sv) + reference_tanh(a) * ms[row];
    }
}

// 6. Fused 3-channel Attention RMSNorm + FP32 in-place write + Q8_0 pack (6 launches -> 1).
// Grid: (3, 1), Block: (256, 1)
extern "C" __global__ __launch_bounds__(256) void d2_attn_norm_pack_3ch(
    float* __restrict__ r0, float* __restrict__ r1, float* __restrict__ r2,
    const float* __restrict__ s0, const float* __restrict__ s1, const float* __restrict__ s2,
    unsigned char* __restrict__ packed
) {
    const int ch = blockIdx.x;
    const int tid = threadIdx.x;
    float* __restrict__ row = (ch == 0 ? r0 : (ch == 1 ? r1 : r2));
    const float* __restrict__ scale = (ch == 0 ? s0 : (ch == 1 ? s1 : s2));
    __shared__ float row_lds[D2_MODEL];
    const float4* __restrict__ r4 = reinterpret_cast<const float4*>(row);
    float4* lds4 = reinterpret_cast<float4*>(row_lds);
    double partial = 0.;
    for (int i = tid; i < D2_MODEL / 4; i += 256) {
        const float4 v = r4[i];
        lds4[i] = v;
        partial += double(__fmul_rn(v.x, v.x));
        partial += double(__fmul_rn(v.y, v.y));
        partial += double(__fmul_rn(v.z, v.z));
        partial += double(__fmul_rn(v.w, v.w));
    }
    const float inv2 = reduce_inv_rms_256(partial);
    Q8Block* __restrict__ pb = reinterpret_cast<Q8Block*>(packed + size_t(ch) * D2_PACKED_STRIDE_BYTES);
    pack_norm_row_q8(row_lds, scale, inv2, row, pb);
}

// 7. Fused relative Q8_0 projection + head L2 clip (blocks 0..23) + 18-KB LDS BF16 sink (blocks 24..47).
// Grid: (48, 1), Block: (128, 1)
extern "C" __global__ __launch_bounds__(128) void d2_relative_sink_clip(
    const Q8Block* __restrict__ rw,
    const Q8Block* __restrict__ packed_q,
    const unsigned short* __restrict__ sw,
    const float* __restrict__ x,
    const float* __restrict__ clip,
    float* __restrict__ out
) {
    constexpr int BLOCKS = D2_MODEL / 32; // 72
    const int tid = threadIdx.x;
    __shared__ union {
        struct {
            float in_scale[BLOCKS];
            int in_codes[BLOCKS * 8];
            float rel[16];
        } rel_s;
        struct {
            float w_lds[D2_MODEL];
            float x_lds[D2_MODEL];
        } sink_s;
    } smem;

    if (blockIdx.x < 24) {
        const int head = blockIdx.x;
        stage_q8_input(packed_q, BLOCKS, smem.rel_s.in_scale, smem.rel_s.in_codes);
        __syncthreads();

        const int r = tid >> 3;   // 0..15
        const int sub = tid & 7;  // 0..7
        const int row = head * 16 + r;
        const Q8Block* __restrict__ w = rw + size_t(row) * BLOCKS;
        float acc = 0.f;
        #pragma unroll 4
        for (int b = 0; b < BLOCKS; ++b) {
            const int w4 = load_i32_unaligned(w[b].codes + sub * 4);
            const int a4 = smem.rel_s.in_codes[b * 8 + sub];
            const int dot = __builtin_amdgcn_sudot4(true, w4, true, a4, 0, false);
            acc = fmaf(__half2float(w[b].scale) * smem.rel_s.in_scale[b], float(dot), acc);
        }
        acc = reduce(acc);
        if (sub == 0) smem.rel_s.rel[r] = acc * clip[row];
        __syncthreads();

        if (tid < 16) {
            float squares = 0.f;
            #pragma unroll
            for (int j = 0; j < 16; ++j) squares += smem.rel_s.rel[j] * smem.rel_s.rel[j];
            out[head * 16 + tid] = smem.rel_s.rel[tid] * fminf(1.f, 8.f / (sqrtf(squares) + 1e-6f));
        }
    } else {
        const int head = blockIdx.x - 24;
        const ushort4* __restrict__ sw4 = reinterpret_cast<const ushort4*>(sw + size_t(head) * D2_MODEL);
        const float4* __restrict__ x4 = reinterpret_cast<const float4*>(x);
        float4* wl4 = reinterpret_cast<float4*>(smem.sink_s.w_lds);
        float4* xl4 = reinterpret_cast<float4*>(smem.sink_s.x_lds);
        #pragma unroll
        for (int i = tid; i < D2_MODEL / 4; i += 128) {
            const ushort4 s = sw4[i];
            wl4[i] = make_float4(
                __uint_as_float(unsigned(s.x) << 16),
                __uint_as_float(unsigned(s.y) << 16),
                __uint_as_float(unsigned(s.z) << 16),
                __uint_as_float(unsigned(s.w) << 16)
            );
            xl4[i] = x4[i];
        }
        __syncthreads();

        if (tid == 0) {
            float acc = 0.f;
            float4 wv = wl4[0];
            float4 xv = xl4[0];
            #pragma unroll 4
            for (int j = 0; j < D2_MODEL / 4; ++j) {
                const float4 wn = (j + 1 < D2_MODEL / 4) ? wl4[j + 1] : make_float4(0.f, 0.f, 0.f, 0.f);
                const float4 xn = (j + 1 < D2_MODEL / 4) ? xl4[j + 1] : make_float4(0.f, 0.f, 0.f, 0.f);
                acc = fmaf(wv.x, xv.x, acc);
                acc = fmaf(wv.y, xv.y, acc);
                acc = fmaf(wv.z, xv.z, acc);
                acc = fmaf(wv.w, xv.w, acc);
                wv = wn;
                xv = xn;
            }
            out[384 + head] = acc;
        }
    }
}

// 8. Hardware sdot4 + LDS-staged Q8_0 matrix-vector projection (1 or 2 stacked weight matrices).
// Grid: ((first_rows + second_rows).div_ceil(4), 1), Block: (128, 1)
extern "C" __global__ __launch_bounds__(128) void d2_q8_rows_sdot4(
    const Q8Block* __restrict__ first,
    const Q8Block* __restrict__ second,
    const Q8Block* __restrict__ input,
    float* __restrict__ out,
    int blocks,
    int first_rows,
    int second_rows
) {
    __shared__ float in_scale[96];
    __shared__ int in_codes[96 * 8];
    stage_q8_input(input, blocks, in_scale, in_codes);
    __syncthreads();

    const int row = blockIdx.x * 4 + (threadIdx.x >> 5);
    if (row >= first_rows + second_rows) return;
    const Q8Block* __restrict__ w = row < first_rows
        ? first + size_t(row) * blocks
        : second + size_t(row - first_rows) * blocks;
    const float value = wave_row_sdot4(w, in_scale, in_codes, blocks);
    if ((threadIdx.x & 31) == 0) out[row] = value;
}

// 9. Single-launch split-input K and V Q8_0 projection (2 launches -> 1 on 28 split visits).
// Grid: ((2 * kv_rows) / 4, 1), Block: (128, 1) (kv_rows = 1024 divisible by 4).
extern "C" __global__ __launch_bounds__(128) void d2_kv_q8_2in_sdot4(
    const Q8Block* __restrict__ kw,
    const Q8Block* __restrict__ vw,
    const Q8Block* __restrict__ packed_k,
    const Q8Block* __restrict__ packed_v,
    float* __restrict__ out,
    int blocks,
    int kv_rows
) {
    const int base_row = blockIdx.x * 4;
    const bool is_v = base_row >= kv_rows;
    __shared__ float in_scale[72];
    __shared__ int in_codes[72 * 8];
    stage_q8_input(is_v ? packed_v : packed_k, blocks, in_scale, in_codes);
    __syncthreads();

    const int row = base_row + (threadIdx.x >> 5);
    const Q8Block* __restrict__ w = is_v
        ? vw + size_t(row - kv_rows) * blocks
        : kw + size_t(row) * blocks;
    const float value = wave_row_sdot4(w, in_scale, in_codes, blocks);
    if ((threadIdx.x & 31) == 0) out[row] = value;
}

// 10. Hardware sdot4 + LDS-staged vocabulary projection (32 rows/WG, bit-exact with vocab_rows).
// Grid: (rows.div_ceil(32), 1), Block: (256, 1)
extern "C" __global__ __launch_bounds__(256) void d2_vocab_rows_sdot4(
    const Q8Block* __restrict__ weights,
    const Q8Block* __restrict__ input,
    int blocks,
    int rows,
    Choice* __restrict__ groups,
    float* __restrict__ logits
) {
    __shared__ float in_scale[72];
    __shared__ int in_codes[72 * 8];
    stage_q8_input(input, blocks, in_scale, in_codes);
    __syncthreads();

    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int base = blockIdx.x * 32;
    Choice mine = {-INFINITY, 0x7fffffff};

    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int row = base + k * 8 + wave;
        if (row < rows) {
            const float sum = wave_row_sdot4(weights + size_t(row) * blocks, in_scale, in_codes, blocks);
            if (lane == 0) {
                const float score = 30.f * reference_tanh(sum * (1.f / 30.f));
                if (logits) logits[row] = score;
                mine = best_choice(mine, Choice{score, row});
            }
        }
    }

    __shared__ Choice wave_best[8];
    if (lane == 0) wave_best[wave] = mine;
    __syncthreads();

    if (tid == 0) {
        Choice winner = wave_best[0];
        #pragma unroll
        for (int w = 1; w < 8; ++w) winner = best_choice(winner, wave_best[w]);
        groups[blockIdx.x] = winner;
    }
}

// 11. GQA 3-Q-head-shared width-1 QK inner product (3x less K bandwidth, 100% active threads).
// Grid: (span.div_ceil(32), 8), Block: (96, 1) (3 waves = 3 Q heads per KV head).
template <bool GRAPH_STEP>
__device__ static inline void d2_qk_body(
    const float* __restrict__ keys,
    const float* __restrict__ queries,
    float* __restrict__ output,
    int stride,
    int first_end,
    int window,
    const DecodeStep* step
) {
    if constexpr (GRAPH_STEP) {
        first_end = step->end;
        if (int(blockIdx.x) * 32 >= min(first_end, window)) return;
    }
    const int n = min(first_end, window);
    const int start_pos = max(0, first_end - window);
    const int first_key = start_pos + int(blockIdx.x) * 32;
    const int kv_head = blockIdx.y;
    const int tid = threadIdx.x;

    // Stride 129 eliminates bank conflicts when lanes 0..31 read k_tile[lane][ch].
    __shared__ float k_tile[32][129];
    for (int idx = tid; idx < 32 * 32; idx += 96) {
        const int r = idx >> 5;
        const int c4 = idx & 31;
        const int pos = first_key + r;
        float4 kv = make_float4(0.f, 0.f, 0.f, 0.f);
        if (pos < first_end) {
            kv = reinterpret_cast<const float4*>(keys + size_t(pos) * stride + kv_head * 128)[c4];
        }
        k_tile[r][c4 * 4 + 0] = kv.x;
        k_tile[r][c4 * 4 + 1] = kv.y;
        k_tile[r][c4 * 4 + 2] = kv.z;
        k_tile[r][c4 * 4 + 3] = kv.w;
    }
    __syncthreads();

    const int g = tid >> 5;
    const int lane = tid & 31;
    const int pos = first_key + lane;
    if (pos >= first_end) return;

    const int q_head = kv_head * 3 + g;
    const float4* __restrict__ q4 = reinterpret_cast<const float4*>(queries + size_t(q_head) * 128);
    float sum = 0.f;
    #pragma unroll 4
    for (int c4 = 0; c4 < 32; ++c4) {
        const float4 qv = q4[c4]; // uniform across wave -> scalar broadcast
        const int ch = c4 * 4;
        sum = __fadd_rn(sum, __fmul_rn(qv.x, k_tile[lane][ch + 0]));
        sum = __fadd_rn(sum, __fmul_rn(qv.y, k_tile[lane][ch + 1]));
        sum = __fadd_rn(sum, __fmul_rn(qv.z, k_tile[lane][ch + 2]));
        sum = __fadd_rn(sum, __fmul_rn(qv.w, k_tile[lane][ch + 3]));
    }
    output[size_t(q_head) * n + (pos - start_pos)] = sum;
}

extern "C" __global__ __launch_bounds__(96) void d2_qk_fast(
    const float* keys, const float* queries, float* output,
    int stride, int first_end, int window
) {
    d2_qk_body<false>(keys, queries, output, stride, first_end, window, nullptr);
}

extern "C" __global__ __launch_bounds__(96) void d2_qk_fast_graph(
    const float* keys, const float* queries, float* output,
    int stride, int first_end, int window, const DecodeStep* step
) {
    d2_qk_body<true>(keys, queries, output, stride, first_end, window, step);
}

// 12. Fused bias + softmax + value weighted sum + gate sigmoid + Q8_0 O-input pack (-48 launches/step).
// Grid: (24, 1), Block: (128, 1), Dynamic LDS: (span + 1) * 4 bytes.
template <bool GRAPH_STEP>
__device__ static inline void d2_bsv_gate_pack_body(
    const float* __restrict__ raw,
    const float* __restrict__ table,
    const float* __restrict__ params,
    const float* __restrict__ values,
    const float* __restrict__ gate_query,
    Q8Block* __restrict__ packed_o,
    int extent,
    int first,
    int window,
    int stride,
    float scale,
    const DecodeStep* step
) {
    if constexpr (GRAPH_STEP) {
        first = step->end;
    }
    const int head = blockIdx.x;
    const int lane = threadIdx.x;
    const int n = min(first, window);
    const float* __restrict__ scores = raw + size_t(head) * n;

    const float4* __restrict__ p4 = reinterpret_cast<const float4*>(params + head * 16);
    const float4 pa = p4[0], pb = p4[1], pc = p4[2], pd = p4[3];
    const float neg_sink = -params[384 + head];

    extern __shared__ float row[];
    __shared__ float warp_max[4];
    __shared__ float maximum, denominator;

    float m = 0.f;
    for (int j = lane; j < n; j += 128) {
        const int distance = n - 1 - j;
        float relative = 0.f;
        if (distance < extent) {
            const float4* __restrict__ t4 = reinterpret_cast<const float4*>(table + size_t(distance) * 16);
            const float4 ta = t4[0], tb = t4[1], tc = t4[2], td = t4[3];
            relative = __fadd_rn(relative, __fmul_rn(pa.x, ta.x));
            relative = __fadd_rn(relative, __fmul_rn(pa.y, ta.y));
            relative = __fadd_rn(relative, __fmul_rn(pa.z, ta.z));
            relative = __fadd_rn(relative, __fmul_rn(pa.w, ta.w));
            relative = __fadd_rn(relative, __fmul_rn(pb.x, tb.x));
            relative = __fadd_rn(relative, __fmul_rn(pb.y, tb.y));
            relative = __fadd_rn(relative, __fmul_rn(pb.z, tb.z));
            relative = __fadd_rn(relative, __fmul_rn(pb.w, tb.w));
            relative = __fadd_rn(relative, __fmul_rn(pc.x, tc.x));
            relative = __fadd_rn(relative, __fmul_rn(pc.y, tc.y));
            relative = __fadd_rn(relative, __fmul_rn(pc.z, tc.z));
            relative = __fadd_rn(relative, __fmul_rn(pc.w, tc.w));
            relative = __fadd_rn(relative, __fmul_rn(pd.x, td.x));
            relative = __fadd_rn(relative, __fmul_rn(pd.y, td.y));
            relative = __fadd_rn(relative, __fmul_rn(pd.z, td.z));
            relative = __fadd_rn(relative, __fmul_rn(pd.w, td.w));
        }
        const float bias = __fadd_rn(relative, neg_sink);
        const float val = __fadd_rn(__fmul_rn(scores[j], scale), bias);
        row[j] = val;
        m = fmaxf(m, val);
    }
    for (int d = 16; d; d >>= 1) m = fmaxf(m, __shfl_xor(m, d, 32));
    if ((lane & 31) == 0) warp_max[lane >> 5] = m;
    __syncthreads();
    if (lane == 0) {
        float peak = fmaxf(fmaxf(warp_max[0], warp_max[1]), fmaxf(warp_max[2], warp_max[3]));
        maximum = peak;
        row[n] = 0.f;
    }
    __syncthreads();

    const float peak = maximum;
    for (int j = lane; j <= n; j += 128) row[j] = d2_softmax_exp(row[j] - peak);
    __syncthreads();

    if (lane == 0) {
        float sum = 0.f;
        int j = 0;
        #pragma unroll 4
        for (; j + 3 <= n; j += 4) {
            sum = __fadd_rn(sum, row[j]);
            sum = __fadd_rn(sum, row[j + 1]);
            sum = __fadd_rn(sum, row[j + 2]);
            sum = __fadd_rn(sum, row[j + 3]);
        }
        for (; j <= n; ++j) sum = __fadd_rn(sum, row[j]);
        denominator = sum;
    }
    __syncthreads();

    const float denom = denominator;
    for (int j = lane; j < n; j += 128) {
        row[j] = __half2float(__float2half_rn(__fdiv_rn(row[j], denom)));
    }
    __syncthreads();

    const float* __restrict__ v = values + size_t(first - n) * stride + (head / 3) * 128 + lane;
    float sum = 0.f;
    int j = 0;
    #pragma unroll 4
    for (; j + 3 < n; j += 4) {
        const float p0 = row[j], p1 = row[j + 1], p2 = row[j + 2], p3 = row[j + 3];
        const float v0 = v[size_t(j) * stride];
        const float v1 = v[size_t(j + 1) * stride];
        const float v2 = v[size_t(j + 2) * stride];
        const float v3 = v[size_t(j + 3) * stride];
        sum = __fadd_rn(sum, __half2float(__float2half_rn(p0 * v0)));
        sum = __fadd_rn(sum, __half2float(__float2half_rn(p1 * v1)));
        sum = __fadd_rn(sum, __half2float(__float2half_rn(p2 * v2)));
        sum = __fadd_rn(sum, __half2float(__float2half_rn(p3 * v3)));
    }
    for (; j < n; ++j) {
        sum = __fadd_rn(sum, __half2float(__float2half_rn(row[j] * v[size_t(j) * stride])));
    }

    // Fused inkling_gate_q8 epilogue (exact bit-for-bit match)
    const int col = head * 128 + lane;
    const float gate = gate_query[col];
    const float x = sum * (1.f / (1.f + reference_exp(-gate)));
    float ap = fabsf(x);
    for (int d = 16; d; d >>= 1) ap = fmaxf(ap, __shfl_xor(ap, d, 32));
    const float inv_q = ap == 0.f ? 0.f : float(127.0 / double(ap));
    Q8Block& blk = packed_o[col >> 5];
    if ((lane & 31) == 0) blk.scale = __float2half_rn(float(double(ap) / 127.0));
    blk.codes[lane & 31] = (signed char)__float2int_rn(x * inv_q);
}

extern "C" __global__ __launch_bounds__(128) void d2_bias_softmax_value_gate_pack(
    const float* raw, const float* table, const float* params, const float* values,
    const float* gate_query, Q8Block* packed_o,
    int extent, int first, int window, int stride, float scale
) {
    d2_bsv_gate_pack_body<false>(raw, table, params, values, gate_query, packed_o,
        extent, first, window, stride, scale, nullptr);
}

extern "C" __global__ __launch_bounds__(128) void d2_bias_softmax_value_gate_pack_graph(
    const float* raw, const float* table, const float* params, const float* values,
    const float* gate_query, Q8Block* packed_o,
    int extent, int first, int window, int stride, float scale, const DecodeStep* step
) {
    d2_bsv_gate_pack_body<true>(raw, table, params, values, gate_query, packed_o,
        extent, first, window, stride, scale, step);
}

// 13. Full-occupancy 128-WG width-1 MoE router scores (4x CU occupancy vs 32-WG route_scores).
// Grid: (128, 1), Block: (32, 1)
extern "C" __global__ __launch_bounds__(32) void d2_route_scores_fast(
    const float* __restrict__ w,
    const float* __restrict__ x,
    float* __restrict__ scores
) {
    const int row = blockIdx.x;
    const int lane = threadIdx.x;
    const float* __restrict__ wr = w + size_t(row) * D2_MODEL;
    float sum = 0.f;
    #pragma unroll 8
    for (int i = lane; i < D2_MODEL; i += 32) sum = fmaf(wr[i], x[i], sum);
    for (int delta = 16; delta >= 4; delta >>= 1) sum += __shfl_xor(sum, delta, 32);
    sum += __shfl_xor(sum, 1, 32);
    const float logit = sum + __shfl_xor(sum, 2, 32);
    if (lane == 0) scores[row] = 1.f / (1.f + reference_exp(-logit));
}

// 14. 18-KB LDS 1-barrier coalesced BF16 dynamic KV conv params (replaces 36-barrier decode_conv_params).
// Grid: (32, 2), Block: (64, 1)
extern "C" __global__ __launch_bounds__(64) void d2_conv_params_fast(
    const unsigned short* __restrict__ kw,
    const unsigned short* __restrict__ vw,
    const float* __restrict__ k,
    const float* __restrict__ v,
    float* __restrict__ out
) {
    const int r = blockIdx.x;
    const int c = blockIdx.y;
    const int tid = threadIdx.x;
    __shared__ __align__(16) float w_lds[D2_MODEL];
    __shared__ __align__(16) float x_lds[D2_MODEL];

    const ushort4* __restrict__ sw4 = reinterpret_cast<const ushort4*>((c ? vw : kw) + size_t(r) * D2_MODEL);
    const float4* __restrict__ x4 = reinterpret_cast<const float4*>(c ? v : k);
    float4* wl4 = reinterpret_cast<float4*>(w_lds);
    float4* xl4 = reinterpret_cast<float4*>(x_lds);
    #pragma unroll
    for (int i = tid; i < D2_MODEL / 4; i += 64) {
        const ushort4 s = sw4[i];
        wl4[i] = make_float4(
            __uint_as_float(unsigned(s.x) << 16),
            __uint_as_float(unsigned(s.y) << 16),
            __uint_as_float(unsigned(s.z) << 16),
            __uint_as_float(unsigned(s.w) << 16)
        );
        xl4[i] = x4[i];
    }
    __syncthreads();

    if (tid == 0) {
        float acc = 0.f;
        float4 wv = wl4[0];
        float4 xv = xl4[0];
        #pragma unroll 4
        for (int j = 0; j < D2_MODEL / 4; ++j) {
            const float4 wn = (j + 1 < D2_MODEL / 4) ? wl4[j + 1] : make_float4(0.f, 0.f, 0.f, 0.f);
            const float4 xn = (j + 1 < D2_MODEL / 4) ? xl4[j + 1] : make_float4(0.f, 0.f, 0.f, 0.f);
            acc = fmaf(wv.x, xv.x, acc);
            acc = fmaf(wv.y, xv.y, acc);
            acc = fmaf(wv.z, xv.z, acc);
            acc = fmaf(wv.w, xv.w, acc);
            wv = wn;
            xv = xn;
        }
        out[c * 32 + r] = acc;
    }
}
