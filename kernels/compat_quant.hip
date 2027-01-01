// Standalone generic quantization fallback module (`compat-quant`) for all 5 RDNA3/RDNA4 ISAs.
// Never loaded for `Status: OK (Fast)` models; zero impact on existing optimized `.co` modules.
// Zero WMMA, zero local-memory scratch arrays, zero VGPR spills.
#define GGML_COMMON_IMPL_HIP
#include "ggml-common.h"
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <math.h>
#include <stdint.h>

struct alignas(8) CompatQ8Act {
    float d;
    int sum_qs; // unused by generic dequant path; layout matches Q8ActBlock (40 B)
    int32_t qs[8];
};
static_assert(sizeof(CompatQ8Act) == 40, "CompatQ8Act must match Q8ActBlock");

struct CompatChoice {
    float value;
    int id;
};

__device__ static __forceinline__ uint16_t c_load_u16(const uint8_t* p) {
    uint16_t v;
    __builtin_memcpy(&v, p, sizeof(v));
    return v;
}

__device__ static __forceinline__ uint32_t c_load_u32(const uint8_t* p) {
    uint32_t v;
    __builtin_memcpy(&v, p, sizeof(v));
    return v;
}

__device__ static __forceinline__ float c_load_f16(const uint8_t* p) {
    __half h;
    __builtin_memcpy(&h, p, sizeof(h));
    return __half2float(h);
}

__device__ static __forceinline__ float c_load_bf16(const uint8_t* p) {
    uint32_t bits = uint32_t(c_load_u16(p)) << 16;
    float f;
    __builtin_memcpy(&f, &bits, sizeof(f));
    return f;
}

__device__ static __forceinline__ float c_wave_sum(float v) {
    #pragma unroll
    for (int d = 16; d >= 1; d >>= 1) {
        v += __shfl_xor(v, d, 32);
    }
    return v;
}

__device__ static __forceinline__ float c_silu(float x) {
    return x / (1.0f + expf(-x));
}

__device__ static __forceinline__ float c_sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ static __forceinline__ float c_e8m0_to_fp32_half(uint8_t e) {
    uint32_t bits = (e < 2) ? (0x00200000u << e) : (uint32_t(e - 1) << 23);
    float f;
    __builtin_memcpy(&f, &bits, sizeof(f));
    return f;
}

__device__ static __forceinline__ size_t c_row_bytes(int fmt, int cols) {
    switch (fmt) {
        case 0:  return size_t(cols) * 4;
        case 1:
        case 30: return size_t(cols) * 2;
        case 2:
        case 20: return size_t(cols >> 5) * 18;
        case 39: return size_t(cols >> 5) * 17;
        case 6:  return size_t(cols >> 5) * 22;
        case 8:  return size_t(cols >> 5) * 34;
        case 10: return size_t(cols >> 8) * 84;
        case 11:
        case 21: return size_t(cols >> 8) * 110;
        case 12: return size_t(cols >> 8) * 144;
        case 13: return size_t(cols >> 8) * 176;
        case 14: return size_t(cols >> 8) * 210;
        case 16: return size_t(cols >> 8) * 66;
        case 17: return size_t(cols >> 8) * 74;
        case 18: return size_t(cols >> 8) * 98;
        case 22: return size_t(cols >> 8) * 82;
        case 23: return size_t(cols >> 8) * 136;
        case 29: return size_t(cols >> 8) * 56;
        default: return 0;
    }
}

// Decode one element `(sb256, g in 0..7, lane in 0..31)` for 256-element super-block formats,
// or `(blk32 = sb256*8 + g, lane in 0..31)` for 1/32-element formats.
__device__ static __noinline__ float c_dequant_elem(
    int fmt, const uint8_t* row, int blk32, int lane
) {
    const int sb = blk32 >> 3;
    const int g = blk32 & 7;
    switch (fmt) {
        case 0: { // F32
            float v;
            __builtin_memcpy(&v, row + size_t(blk32 * 32 + lane) * 4, 4);
            return v;
        }
        case 1: // F16
            return c_load_f16(row + size_t(blk32 * 32 + lane) * 2);
        case 30: // BF16
            return c_load_bf16(row + size_t(blk32 * 32 + lane) * 2);
        case 2: { // Q4_0 (18 B / 32)
            const uint8_t* b = row + size_t(blk32) * 18;
            const float d = c_load_f16(b);
            const uint8_t qb = b[2 + (lane & 15)];
            const int q = (lane < 16) ? int(qb & 15) : int(qb >> 4);
            return d * float(q - 8);
        }
        case 6: { // Q5_0 (22 B / 32)
            const uint8_t* b = row + size_t(blk32) * 22;
            const float d = c_load_f16(b);
            const uint32_t qh = c_load_u32(b + 2);
            const uint8_t qb = b[6 + (lane & 15)];
            const int lo = (lane < 16) ? int(qb & 15) : int(qb >> 4);
            const int hi = int((qh >> lane) & 1u) << 4;
            return d * float((lo | hi) - 16);
        }
        case 8: { // Q8_0 (34 B / 32)
            const uint8_t* b = row + size_t(blk32) * 34;
            return c_load_f16(b) * float(int8_t(b[2 + lane]));
        }
        case 20: { // IQ4_NL (18 B / 32)
            const uint8_t* b = row + size_t(blk32) * 18;
            const float d = c_load_f16(b);
            const uint8_t qb = b[2 + (lane & 15)];
            const int idx = (lane < 16) ? int(qb & 15) : int(qb >> 4);
            return d * float(kvalues_iq4nl[idx]);
        }
        case 39: { // MXFP4 (17 B / 32)
            const uint8_t* b = row + size_t(blk32) * 17;
            const float d = c_e8m0_to_fp32_half(b[0]);
            const uint8_t qb = b[1 + (lane & 15)];
            const int idx = (lane < 16) ? int(qb & 15) : int(qb >> 4);
            return d * float(kvalues_mxfp4[idx]);
        }
        case 10: { // Q2_K (84 B / 256)
            const uint8_t* b = row + size_t(sb) * 84;
            const float d = c_load_f16(b + 80);
            const float dmin = c_load_f16(b + 82);
            const int half_idx = g >> 2;
            const int j = g & 3;
            const int is = 2 * g + (lane >= 16 ? 1 : 0);
            const uint8_t sc = b[is];
            const float dl = d * float(sc & 15);
            const float ml = dmin * float(sc >> 4);
            const int q = int((b[16 + 32 * half_idx + lane] >> (2 * j)) & 3);
            return dl * float(q) - ml;
        }
        case 11: { // Q3_K (110 B / 256)
            const uint8_t* b = row + size_t(sb) * 110;
            const float d = c_load_f16(b + 108);
            const int half_idx = g >> 2;
            const int j = g & 3;
            const int k = 2 * g + (lane >= 16 ? 1 : 0);
            const int sc = int((b[96 + (k & 7)] >> (4 * (k >> 3))) & 15)
                         + 16 * int((b[104 + (k & 3)] >> (2 * (k >> 2))) & 3) - 32;
            const int q = int((b[32 + 32 * half_idx + lane] >> (2 * j)) & 3)
                        - ((b[lane] & (1 << g)) ? 0 : 4);
            return d * float(sc * q);
        }
        case 12: { // Q4_K (144 B / 256)
            const uint8_t* b = row + size_t(sb) * 144;
            const float d = c_load_f16(b);
            const float dmin = c_load_f16(b + 2);
            const uint8_t* sc = b + 4;
            const int s = (g < 4) ? int(sc[g] & 63) : int((sc[g + 4] & 15) | ((sc[g - 4] >> 6) << 4));
            const int m = (g < 4) ? int(sc[g + 4] & 63) : int((sc[g + 4] >> 4) | ((sc[g] >> 6) << 4));
            const int q = int((b[16 + 32 * (g >> 1) + lane] >> (4 * (g & 1))) & 15);
            return d * float(s * q) - dmin * float(m);
        }
        case 13: { // Q5_K (176 B / 256)
            const uint8_t* b = row + size_t(sb) * 176;
            const float d = c_load_f16(b);
            const float dmin = c_load_f16(b + 2);
            const uint8_t* sc = b + 4;
            const int s = (g < 4) ? int(sc[g] & 63) : int((sc[g + 4] & 15) | ((sc[g - 4] >> 6) << 4));
            const int m = (g < 4) ? int(sc[g + 4] & 63) : int((sc[g + 4] >> 4) | ((sc[g] >> 6) << 4));
            const int lo = int((b[48 + 32 * (g >> 1) + lane] >> (4 * (g & 1))) & 15);
            const int hi = int((b[16 + lane] >> g) & 1) << 4;
            return d * float(s * (lo | hi)) - dmin * float(m);
        }
        case 14: { // Q6_K (210 B / 256)
            const uint8_t* b = row + size_t(sb) * 210;
            const float d = c_load_f16(b + 208);
            const int half_idx = g >> 2;
            const int quad = g & 3;
            const uint8_t ql = b[64 * half_idx + (quad & 1) * 32 + lane];
            const uint8_t qh = b[128 + 32 * half_idx + lane];
            const int qlo = int((ql >> (4 * (quad >> 1))) & 15);
            const int qhi = int((qh >> (2 * quad)) & 3);
            const int sc = int(int8_t(b[192 + 2 * g + (lane >= 16 ? 1 : 0)]));
            return d * float(sc * ((qlo | (qhi << 4)) - 32));
        }
        case 16: { // IQ2_XXS (66 B / 256)
            const uint8_t* b = row + size_t(sb) * 66;
            const float d = c_load_f16(b);
            const uint32_t aux0 = c_load_u32(b + 2 + 8 * g);
            const uint32_t aux1 = c_load_u32(b + 6 + 8 * g);
            const float db = d * (0.5f + float(aux1 >> 28)) * 0.25f;
            const int l = lane >> 3;
            const int j = lane & 7;
            const int gidx = int((aux0 >> (8 * l)) & 0xFFu);
            const uint64_t gv64 = iq2xxs_grid[gidx];
            const int gv = int((gv64 >> (8 * j)) & 0xFFu);
            const uint8_t signs = ksigns_iq2xs[(aux1 >> (7 * l)) & 127u];
            return db * float(gv) * ((signs & kmask_iq2xs[j]) ? -1.0f : 1.0f);
        }
        case 17: { // IQ2_XS (74 B / 256)
            const uint8_t* b = row + size_t(sb) * 74;
            const float d = c_load_f16(b);
            const int l = lane >> 3;
            const int j = lane & 7;
            const uint8_t scb = b[66 + g];
            const float db = d * (0.5f + float((l < 2) ? (scb & 15) : (scb >> 4))) * 0.25f;
            const uint16_t q16 = c_load_u16(b + 2 + 8 * g + 2 * l);
            const uint64_t gv64 = iq2xs_grid[q16 & 511u];
            const int gv = int((gv64 >> (8 * j)) & 0xFFu);
            const uint8_t signs = ksigns_iq2xs[q16 >> 9];
            return db * float(gv) * ((signs & kmask_iq2xs[j]) ? -1.0f : 1.0f);
        }
        case 18: { // IQ3_XXS (98 B / 256)
            const uint8_t* b = row + size_t(sb) * 98;
            const float d = c_load_f16(b);
            const uint32_t aux = c_load_u32(b + 66 + 4 * g);
            const float db = d * (0.5f + float(aux >> 28)) * 0.5f;
            const int l = lane >> 3;
            const int j = lane & 7;
            const uint8_t signs = ksigns_iq2xs[(aux >> (7 * l)) & 127u];
            const int gidx = int(b[2 + 8 * g + 2 * l + (j >> 2)]);
            const uint32_t gv32 = iq3xxs_grid[gidx];
            const int gv = int((gv32 >> (8 * (j & 3))) & 0xFFu);
            return db * float(gv) * ((signs & kmask_iq2xs[j]) ? -1.0f : 1.0f);
        }
        case 21: { // IQ3_S (110 B / 256)
            const uint8_t* b = row + size_t(sb) * 110;
            const float d = c_load_f16(b);
            const float db = d * float(1 + 2 * int((b[106 + (g >> 1)] >> (4 * (g & 1))) & 15));
            const int sub = lane >> 2;
            const int j = lane & 3;
            const int gidx = int(b[2 + 8 * g + sub]) | (int((b[66 + g] >> sub) & 1) << 8);
            const uint32_t gv32 = iq3s_grid[gidx];
            const int gv = int((gv32 >> (8 * j)) & 0xFFu);
            const int sgn = (b[74 + 4 * g + (sub >> 1)] >> (4 * (sub & 1) + j)) & 1;
            return db * float(gv) * (sgn ? -1.0f : 1.0f);
        }
        case 22: { // IQ2_S (82 B / 256)
            const uint8_t* b = row + size_t(sb) * 82;
            const float d = c_load_f16(b);
            const int l = lane >> 3;
            const int j = lane & 7;
            const uint8_t scb = b[74 + g];
            const float db = d * (0.5f + float((l < 2) ? (scb & 15) : (scb >> 4))) * 0.25f;
            const int gidx = int(b[2 + 4 * g + l]) | ((int(b[66 + g]) << (8 - 2 * l)) & 0x300);
            const uint64_t gv64 = iq2s_grid[gidx];
            const int gv = int((gv64 >> (8 * j)) & 0xFFu);
            const uint8_t sgn = b[34 + 4 * g + l] & kmask_iq2xs[j];
            return db * float(gv) * (sgn ? -1.0f : 1.0f);
        }
        case 23: { // IQ4_XS (136 B / 256)
            const uint8_t* b = row + size_t(sb) * 136;
            const float d = c_load_f16(b);
            const uint16_t hi = c_load_u16(b + 2);
            const int sc = int((b[4 + (g >> 1)] >> (4 * (g & 1))) & 15)
                         + 16 * int((hi >> (2 * g)) & 3) - 32;
            const uint8_t qb = b[8 + 16 * g + (lane & 15)];
            const int idx = (lane < 16) ? int(qb & 15) : int(qb >> 4);
            return d * float(sc) * float(kvalues_iq4nl[idx]);
        }
        case 29: { // IQ1_M (56 B / 256)
            const uint8_t* b = row + size_t(sb) * 56;
            const uint16_t sc0 = c_load_u16(b + 48);
            const uint16_t sc1 = c_load_u16(b + 50);
            const uint16_t sc2 = c_load_u16(b + 52);
            const uint16_t sc3 = c_load_u16(b + 54);
            const uint16_t d_bits = uint16_t((sc0 >> 12) | ((sc1 >> 8) & 0x00F0u)
                                           | ((sc2 >> 4) & 0x0F00u) | (sc3 & 0xF000u));
            __half dh;
            __builtin_memcpy(&dh, &d_bits, sizeof(dh));
            const float d = __half2float(dh);
            const int l = lane >> 3;
            const int j = lane & 7;
            const uint16_t sc_w = c_load_u16(b + 48 + 2 * (g >> 1));
            const float dl = d * float(2 * int((sc_w >> (6 * (g & 1) + (l >= 2 ? 3 : 0))) & 7) + 1);
            const uint8_t qhb = b[32 + 2 * g + (l >> 1)];
            const int gidx = int(b[4 * g + l]) | (((l & 1) == 0 ? (int(qhb) << 8) : (int(qhb) << 4)) & 0x700);
            const float delta = (qhb & ((l & 1) == 0 ? 0x08u : 0x80u)) ? -0.125f : 0.125f;
            const uint32_t gv32 = iq1s_grid_gpu[gidx];
            const int gv = int((gv32 >> (4 * j)) & 0xFu) - 1;
            return dl * (float(gv) + delta);
        }
        default:
            return 0.0f;
    }
}

__device__ static __forceinline__ float c_dot_row(
    int fmt, const uint8_t* row, const CompatQ8Act* x, int cols, int lane
) {
    const int nb = cols >> 5;
    const int q_word = lane >> 2;
    const int q_shift = (lane & 3) * 8;
    float acc = 0.0f;
    for (int blk = 0; blk < nb; ++blk) {
        const float wv = c_dequant_elem(fmt, row, blk, lane);
        const int8_t qx = int8_t((x[blk].qs[q_word] >> q_shift) & 0xFF);
        acc = fmaf(wv, x[blk].d * float(qx), acc);
    }
    return c_wave_sum(acc);
}

// 1. Generic embedding lookup (supports both 1-stream and Qwen4 H-stream HC replication).
// Grid: (cols/32, M, hc_streams), Block: (32, 1, 1)
extern "C" __global__ __launch_bounds__(32) void compat_embed_any(
    const uint8_t* __restrict__ w,
    int fmt,
    const int* __restrict__ ids,
    float* __restrict__ out,
    int cols,
    int vocab,
    int hc_streams
) {
    const int tok = blockIdx.y;
    const int id = ids[tok];
    if (id < 0 || id >= vocab) return;
    const int blk = blockIdx.x;
    const int lane = threadIdx.x;
    const int stream_idx = blockIdx.z;
    const uint8_t* row = w + size_t(id) * c_row_bytes(fmt, cols);
    const float v = c_dequant_elem(fmt, row, blk, lane);
    out[(size_t(tok) * hc_streams + stream_idx) * cols + blk * 32 + lane] = v;
}

// 1b. Scalar single-token embedding lookup (avoids H2D token buffer for scalar/compat steps).
// Grid: (cols/32, 1, hc_streams), Block: (32, 1, 1)
extern "C" __global__ __launch_bounds__(32) void compat_embed_one(
    const uint8_t* __restrict__ w,
    int fmt,
    int id,
    float* __restrict__ out,
    int cols,
    int vocab,
    int hc_streams
) {
    if (id < 0 || id >= vocab) return;
    const int blk = blockIdx.x;
    const int lane = threadIdx.x;
    const int stream_idx = blockIdx.z;
    const uint8_t* row = w + size_t(id) * c_row_bytes(fmt, cols);
    const float v = c_dequant_elem(fmt, row, blk, lane);
    out[size_t(stream_idx) * cols + blk * 32 + lane] = v;
}

// 2. Generic Dense GEMV/GEMM: Y = W * X (+ residual, op: 0=none, 1=sigmoid, 2=silu(out)*val).
// Grid: ((rows + 3)/4, M, 1), Block: (128, 1, 1)
extern "C" __global__ __launch_bounds__(128) void compat_proj_any(
    const uint8_t* __restrict__ w,
    int fmt,
    const CompatQ8Act* __restrict__ x,
    float* __restrict__ out,
    int cols,
    int rows,
    const float* __restrict__ residual,
    int op
) {
    const int row = int(blockIdx.x) * 4 + (threadIdx.x >> 5);
    if (row >= rows) return;
    const int lane = threadIdx.x & 31;
    const int tok = blockIdx.y;
    const CompatQ8Act* x_tok = x + size_t(tok) * (cols >> 5);
    const uint8_t* w_row = w + size_t(row) * c_row_bytes(fmt, cols);
    float sum = c_dot_row(fmt, w_row, x_tok, cols, lane);
    if (lane == 0) {
        const size_t idx = size_t(tok) * rows + row;
        if (residual) sum += residual[idx];
        if (op == 1) sum = c_sigmoid(sum);
        if (op == 2) sum = c_silu(out[idx]) * sum;
        out[idx] = sum;
    }
}

// 3. Generic LM Head + 16-row Choice reduction (matches qwen_vocab_proj contract).
// Grid: ((vocab + 15)/16, 1, 1), Block: (128, 1, 1)
extern "C" __global__ __launch_bounds__(128) void compat_vocab_any(
    const uint8_t* __restrict__ w,
    int fmt,
    const CompatQ8Act* __restrict__ x,
    float* __restrict__ logits,
    CompatChoice* __restrict__ groups,
    int vocab,
    int cols
) {
    __shared__ float row_vals[16];
    __shared__ int row_ids[16];
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int base_row = int(blockIdx.x) * 16;
    const size_t rbytes = c_row_bytes(fmt, cols);

    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        const int local_row = p * 4 + warp;
        const int row = base_row + local_row;
        float val = -INFINITY;
        if (row < vocab) {
            val = c_dot_row(fmt, w + size_t(row) * rbytes, x, cols, lane);
            if (lane == 0 && logits) logits[row] = val;
        }
        if (lane == 0) {
            row_vals[local_row] = val;
            row_ids[local_row] = (row < vocab) ? row : -1;
        }
    }
    __syncthreads();
    if (threadIdx.x < 16) {
        float best_v = row_vals[threadIdx.x];
        int best_i = row_ids[threadIdx.x];
        #pragma unroll
        for (int off = 8; off >= 1; off >>= 1) {
            float ov = __shfl_xor(best_v, off, 32);
            int oi = __shfl_xor(best_i, off, 32);
            if (oi >= 0 && (best_i < 0 || ov > best_v || (ov == best_v && oi < best_i))) {
                best_v = ov;
                best_i = oi;
            }
        }
        if (threadIdx.x == 0 && groups) {
            groups[blockIdx.x] = CompatChoice{best_v, best_i};
        }
    }
}

// 4. Generic Routed MoE projection (matches qwen4 `routed_projection` contract).
// Grid: ((rows + 3)/4, 1, top_k), Block: (128, 1, 1)
extern "C" __global__ __launch_bounds__(128) void compat_moe_any(
    const uint8_t* __restrict__ w,
    int fmt,
    const CompatQ8Act* __restrict__ x,
    float* __restrict__ out,
    int cols,
    int rows,
    const int* __restrict__ ids,
    int down,
    int expert_stride
) {
    const int row = int(blockIdx.x) * 4 + (threadIdx.x >> 5);
    if (row >= rows) return;
    const int lane = threadIdx.x & 31;
    const int slot = blockIdx.z;
    const int exp_id = ids[slot];
    const CompatQ8Act* x_in = down ? (x + size_t(slot) * (cols >> 5)) : x;
    const uint8_t* w_row = w + size_t(exp_id) * size_t(expert_stride) + size_t(row) * c_row_bytes(fmt, cols);
    const float sum = c_dot_row(fmt, w_row, x_in, cols, lane);
    if (lane == 0) {
        out[size_t(slot) * rows + row] = sum;
    }
}

__device__ static __forceinline__ float c_wave_max(float v) {
    v = fmaxf(v, __shfl_xor(v, 16, 32));
    v = fmaxf(v, __shfl_xor(v, 8, 32));
    v = fmaxf(v, __shfl_xor(v, 4, 32));
    v = fmaxf(v, __shfl_xor(v, 2, 32));
    v = fmaxf(v, __shfl_xor(v, 1, 32));
    return v;
}

__device__ static __forceinline__ void c_store_q81_warp(
    float v,
    int lane,
    int warp,
    int8_t* qbuf,
    CompatQ8Act* dst
) {
    const float amax = c_wave_max(fabsf(v));
    const float d = amax / 127.0f;
    const float id = (d > 0.0f) ? (127.0f / amax) : 0.0f;
    int q = __float2int_rn(v * id);
    if (q > 127) q = 127;
    if (q < -127) q = -127;
    int sum_q = q;
    sum_q += __shfl_xor(sum_q, 16, 32);
    sum_q += __shfl_xor(sum_q, 8, 32);
    sum_q += __shfl_xor(sum_q, 4, 32);
    sum_q += __shfl_xor(sum_q, 2, 32);
    sum_q += __shfl_xor(sum_q, 1, 32);
    qbuf[warp * 32 + lane] = int8_t(q);
    __threadfence_block();
    if (lane < 8) {
        const int base = warp * 32 + lane * 4;
        uint32_t packed = uint32_t(uint8_t(qbuf[base]))
                        | (uint32_t(uint8_t(qbuf[base + 1])) << 8)
                        | (uint32_t(uint8_t(qbuf[base + 2])) << 16)
                        | (uint32_t(uint8_t(qbuf[base + 3])) << 24);
        dst->qs[lane] = int32_t(packed);
    }
    if (lane == 0) {
        dst->d = d;
        dst->sum_qs = sum_q;
    }
}

// 5. Generic FP32 -> CompatQ8Act (40 B) packer.
// Grid: (((cols / 32) + 7)/8, M, 1), Block: (256, 1, 1)
extern "C" __global__ __launch_bounds__(256) void compat_pack_q81(
    const float* __restrict__ x,
    CompatQ8Act* __restrict__ out,
    int cols
) {
    __shared__ int8_t qbuf[256];
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int blk = int(blockIdx.x) * 8 + warp;
    const int nb = cols >> 5;
    if (blk >= nb) return;
    const int tok = blockIdx.y;
    const float v = x[size_t(tok) * cols + blk * 32 + lane];
    c_store_q81_warp(v, lane, warp, qbuf, &out[size_t(tok) * nb + blk]);
}

// 6. Generic SSM decay: g[i] = ssm_a[h] * softplus(g[i] + dt_bias[h]).
// Grid: (1, M, 1), Block: (64, 1, 1)
extern "C" __global__ __launch_bounds__(64) void compat_ssm_decay(
    float* __restrict__ g,
    const float* __restrict__ ssm_a,
    const float* __restrict__ dt_bias,
    int h_v
) {
    const int h = threadIdx.x;
    if (h >= h_v) return;
    const int idx = int(blockIdx.y) * h_v + h;
    const float x = g[idx] + dt_bias[h];
    const float sp = (x > 20.0f) ? x : log1pf(expf(x));
    g[idx] = ssm_a[h] * sp;
}

// 7. Fused SwiGLU + CompatQ8Act pack across MoE slots: out = pack_q81(silu(gate) * up).
// Grid: (((ff / 32) + 7)/8, slots, 1), Block: (256, 1, 1)
extern "C" __global__ __launch_bounds__(256) void compat_moe_swiglu_pack(
    const float* __restrict__ gate,
    const float* __restrict__ up,
    CompatQ8Act* __restrict__ out,
    int ff
) {
    __shared__ int8_t qbuf[256];
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int blk = int(blockIdx.x) * 8 + warp;
    const int nb = ff >> 5;
    if (blk >= nb) return;
    const int slot = blockIdx.y;
    const size_t idx = size_t(slot) * ff + blk * 32 + lane;
    const float v = c_silu(gate[idx]) * up[idx];
    c_store_q81_warp(v, lane, warp, qbuf, &out[size_t(slot) * nb + blk]);
}

// 8. Generic weighted MoE slot merge + optional residual add.
// Grid: ((d + 255)/256, 1, 1), Block: (256, 1, 1)
extern "C" __global__ __launch_bounds__(256) void compat_moe_merge_add(
    float* __restrict__ out,
    const float* __restrict__ residual,
    const float* __restrict__ down,
    const float* __restrict__ weights,
    int d,
    int slots
) {
    const int j = int(blockIdx.x) * 256 + threadIdx.x;
    if (j >= d) return;
    float acc = residual ? residual[j] : 0.0f;
    for (int s = 0; s < slots; ++s) {
        acc = fmaf(weights[s], down[size_t(s) * d + j], acc);
    }
    out[j] = acc;
}

// 9. Inkling 2 Mini SiTU + CompatQ8Act pack across top_k slots.
// raw has shape [top_k, 2 * ff] (first ff = gate, second ff = up).
// Grid: (((ff / 32) + 7)/8, top_k, 1), Block: (256, 1, 1)
extern "C" __global__ __launch_bounds__(256) void compat_situ_pack_q81(
    const float* __restrict__ raw,
    const float* __restrict__ gate_scales,
    CompatQ8Act* __restrict__ out,
    int ff
) {
    __shared__ int8_t qbuf[256];
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int blk = int(blockIdx.x) * 8 + warp;
    const int nb = ff >> 5;
    if (blk >= nb) return;
    const int slot = blockIdx.y;
    const float gs = gate_scales ? gate_scales[slot] : 1.0f;
    const size_t base = size_t(slot) * size_t(2 * ff);
    const int col = blk * 32 + lane;
    const float g = raw[base + col] * gs;
    const float u = raw[base + ff + col] * gs;
    const float v = (4.0f * tanhf(g * 0.25f) * c_sigmoid(g)) * (25.0f * tanhf(u * 0.04f));
    c_store_q81_warp(v, lane, warp, qbuf, &out[size_t(slot) * nb + blk]);
}
