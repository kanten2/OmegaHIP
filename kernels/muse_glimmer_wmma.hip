// Muse Glimmer 1.5 30B (INT4-Q4_K) pure-HIP RDNA3 WMMA kernels (gfx1100 only).
// Fused on-the-fly Q4_K -> FP16 dequantization + FP16->FP32 WMMA (zero external BLAS,
// zero intermediate FP16 weight buffer, zero WMMA on RDNA4 gfx1200/1201, zero VGPR spills).
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <stdint.h>
#include <math.h>

#if defined(__gfx1100__)

using H = _Float16;
using Frag = H __attribute__((ext_vector_type(16)));
using Acc = float __attribute__((ext_vector_type(8)));
using I4 = int __attribute__((ext_vector_type(4)));
using I8 = int __attribute__((ext_vector_type(8)));
using F8 = float __attribute__((ext_vector_type(8)));

struct Q8ActBlock {
    float d;
    float s;
    int32_t qs[8];
};
static_assert(sizeof(Q8ActBlock) == 40, "Q8ActBlock must be 40 bytes");

__device__ static __forceinline__ float wave_reduce_sum(float v) {
    v += __shfl_xor(v, 16, 32);
    v += __shfl_xor(v, 8, 32);
    v += __shfl_xor(v, 4, 32);
    v += __shfl_xor(v, 2, 32);
    v += __shfl_xor(v, 1, 32);
    return v;
}

__device__ static __forceinline__ float block256_reduce_sum(float v, float* sh8) {
    const int tid = threadIdx.x;
    v = wave_reduce_sum(v);
    if ((tid & 31) == 0) sh8[tid >> 5] = v;
    __syncthreads();
    float total = 0.0f;
    if (tid < 8) total = sh8[tid];
    total = wave_reduce_sum(total);
    if (tid == 0) sh8[0] = total;
    __syncthreads();
    return sh8[0];
}

// 1. Batched weighted RMSNorm -> FP16 (direct FP32 -> FP16, skips Q8ActBlock).
// Grid: (M, 1, 1), Block: (256, 1, 1)
extern "C" __global__ __launch_bounds__(256) void mg_rms_norm_f16_batch(
    const float* __restrict__ x,
    const float* __restrict__ w,
    H* __restrict__ out,
    int M,
    int dim,
    float eps
) {
    __shared__ float sh[8];
    const int m = blockIdx.x;
    if (m >= M) return;
    const int tid = threadIdx.x;
    const float* xm = x + size_t(m) * size_t(dim);
    H* om = out + size_t(m) * size_t(dim);
    float sq = 0.0f;
    for (int j = tid; j < dim; j += 256) {
        const float v = xm[j];
        sq = fmaf(v, v, sq);
    }
    const float total_sq = block256_reduce_sum(sq, sh);
    const float inv = rsqrtf(total_sq / float(dim) + eps);
    for (int j = tid; j < dim; j += 256) {
        om[j] = H(xm[j] * inv * w[j]);
    }
}

// 2. Direct FP32 -> FP16 conversion (total_elems multiple of 8).
// Grid: ((total_elems / 8 + 255) / 256, 1, 1), Block: (256, 1, 1)
extern "C" __global__ __launch_bounds__(256) void mg_f32_to_f16_batch(
    const float* __restrict__ x,
    H* __restrict__ out,
    int total_elems
) {
    const int idx8 = blockIdx.x * 256 + threadIdx.x;
    if (idx8 * 8 >= total_elems) return;
    const float4 a = reinterpret_cast<const float4*>(x)[idx8 * 2];
    const float4 b = reinterpret_cast<const float4*>(x)[idx8 * 2 + 1];
    H v[8];
    v[0] = H(a.x); v[1] = H(a.y); v[2] = H(a.z); v[3] = H(a.w);
    v[4] = H(b.x); v[5] = H(b.y); v[6] = H(b.z); v[7] = H(b.w);
    reinterpret_cast<uint4*>(out)[idx8] = *reinterpret_cast<const uint4*>(v);
}

// 3. Fused SwiGLU(gate, up) -> FP16.
// Grid: ((total_elems + 255) / 256, 1, 1), Block: (256, 1, 1)
extern "C" __global__ __launch_bounds__(256) void mg_swiglu_f16_batch(
    const float* __restrict__ gate,
    const float* __restrict__ up,
    H* __restrict__ out,
    int total_elems
) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= total_elems) return;
    const float g = gate[i];
    out[i] = H((g / (1.0f + expf(-g))) * up[i]);
}

__device__ static __forceinline__ __half2 unpack_nib2_h2(uint32_t nib2, __half2 hds, __half2 hdm) {
    const uint32_t bits = nib2 | 0x64006400u;
    const __half2 v = *reinterpret_cast<const __half2*>(&bits);
    const __half2 n = __hsub2(v, __float2half2_rn(1024.0f));
    return __hfma2(hds, n, hdm);
}

__device__ static __forceinline__ Frag unpack_q4k_lo(uint4 q, __half2 hds, __half2 hdm) {
    Frag v;
    __half2* p = reinterpret_cast<__half2*>(&v);
    p[0] = unpack_nib2_h2((q.x & 0x0000000Fu) | ((q.x & 0x00000F00u) << 8), hds, hdm);
    p[1] = unpack_nib2_h2(((q.x >> 16) & 0x0000000Fu) | ((q.x & 0x0F000000u) >> 8), hds, hdm);
    p[2] = unpack_nib2_h2((q.y & 0x0000000Fu) | ((q.y & 0x00000F00u) << 8), hds, hdm);
    p[3] = unpack_nib2_h2(((q.y >> 16) & 0x0000000Fu) | ((q.y & 0x0F000000u) >> 8), hds, hdm);
    p[4] = unpack_nib2_h2((q.z & 0x0000000Fu) | ((q.z & 0x00000F00u) << 8), hds, hdm);
    p[5] = unpack_nib2_h2(((q.z >> 16) & 0x0000000Fu) | ((q.z & 0x0F000000u) >> 8), hds, hdm);
    p[6] = unpack_nib2_h2((q.w & 0x0000000Fu) | ((q.w & 0x00000F00u) << 8), hds, hdm);
    p[7] = unpack_nib2_h2(((q.w >> 16) & 0x0000000Fu) | ((q.w & 0x0F000000u) >> 8), hds, hdm);
    return v;
}

__device__ static __forceinline__ Frag unpack_q4k_hi(uint4 q, __half2 hds, __half2 hdm) {
    Frag v;
    __half2* p = reinterpret_cast<__half2*>(&v);
    p[0] = unpack_nib2_h2(((q.x >> 4) & 0x0000000Fu) | ((q.x & 0x0000F000u) << 4), hds, hdm);
    p[1] = unpack_nib2_h2(((q.x >> 20) & 0x0000000Fu) | ((q.x & 0xF0000000u) >> 12), hds, hdm);
    p[2] = unpack_nib2_h2(((q.y >> 4) & 0x0000000Fu) | ((q.y & 0x0000F000u) << 4), hds, hdm);
    p[3] = unpack_nib2_h2(((q.y >> 20) & 0x0000000Fu) | ((q.y & 0xF0000000u) >> 12), hds, hdm);
    p[4] = unpack_nib2_h2(((q.z >> 4) & 0x0000000Fu) | ((q.z & 0x0000F000u) << 4), hds, hdm);
    p[5] = unpack_nib2_h2(((q.z >> 20) & 0x0000000Fu) | ((q.z & 0xF0000000u) >> 12), hds, hdm);
    p[6] = unpack_nib2_h2(((q.w >> 4) & 0x0000000Fu) | ((q.w & 0x0000F000u) << 4), hds, hdm);
    p[7] = unpack_nib2_h2(((q.w >> 20) & 0x0000000Fu) | ((q.w & 0xF0000000u) >> 12), hds, hdm);
    return v;
}

__device__ static __forceinline__ void decode_q4k_pair_scales(
    const uint8_t* __restrict__ b,
    int pair,
    float& ds0,
    float& dm0,
    float& ds1,
    float& dm1
) {
    const float2 dd = __half22float2(*reinterpret_cast<const __half2*>(b));
    const float d = dd.x;
    const float dmin = dd.y;
    const uint32_t* hdr = reinterpret_cast<const uint32_t*>(b);
    const uint32_t sc0 = hdr[1];
    const uint32_t sc1 = hdr[2];
    const uint32_t sc2 = hdr[3];
    int s0, m0, s1, m1;
    if (pair < 2) {
        const int sh = pair * 16;
        s0 = int((sc0 >> sh) & 63u);
        m0 = int((sc1 >> sh) & 63u);
        s1 = int((sc0 >> (sh + 8)) & 63u);
        m1 = int((sc1 >> (sh + 8)) & 63u);
    } else {
        const int sh = (pair - 2) * 16;
        const uint32_t lo0 = (sc2 >> sh) & 0xffu;
        const uint32_t hi_s0 = (sc0 >> sh) & 0xffu;
        const uint32_t hi_m0 = (sc1 >> sh) & 0xffu;
        s0 = int((lo0 & 15u) | ((hi_s0 >> 6) << 4));
        m0 = int((lo0 >> 4) | ((hi_m0 >> 6) << 4));
        const uint32_t lo1 = (sc2 >> (sh + 8)) & 0xffu;
        const uint32_t hi_s1 = (sc0 >> (sh + 8)) & 0xffu;
        const uint32_t hi_m1 = (sc1 >> (sh + 8)) & 0xffu;
        s1 = int((lo1 & 15u) | ((hi_s1 >> 6) << 4));
        m1 = int((lo1 >> 4) | ((hi_m1 >> 6) << 4));
    }
    ds0 = d * float(s0);
    dm0 = -dmin * float(m0);
    ds1 = d * float(s1);
    dm1 = -dmin * float(m1);
}

__device__ static __forceinline__ Frag load_lds_frag(const uint4* row_ptr, int step) {
    Frag a;
    uint4* ap = reinterpret_cast<uint4*>(&a);
    ap[0] = row_ptr[step * 2];
    ap[1] = row_ptr[step * 2 + 1];
    return a;
}

// 4. Fused Q4_K -> FP16 WMMA GEMM for M <= 16 (DFlash2 M=16 verify/propose & short prefill).
// CTA: 128 threads (4 waves), BM = 16, BN = 64, BK = 256 (1 Q4_K superblock, 8.4 KB LDS).
// Grid: ((N + 63) / 64, (M + 15) / 16, 1), Block: (128, 1, 1)
extern "C" __global__ __launch_bounds__(128) void mg_q4k_wmma_m16(
    const uint8_t* __restrict__ w,
    const H* __restrict__ x,
    float* __restrict__ y,
    int K,
    int N,
    int M
) {
    __shared__ uint4 lds_x[16][33];
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int lane16 = lane & 15;
    const int m0 = blockIdx.y * 16;
    const int n_row = blockIdx.x * 64 + wave * 16 + lane16;
    const int nb_super = K >> 8;
    const int k8 = K >> 3;
    const uint4* x4 = reinterpret_cast<const uint4*>(x);
    const uint8_t* row_w = (n_row < N) ? (w + size_t(n_row) * size_t(nb_super) * 144) : nullptr;

    Acc sum = {};
    for (int sb = 0; sb < nb_super; ++sb) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int idx = tid + i * 128;
            const int r = idx >> 5;
            const int c = idx & 31;
            const int gm = m0 + r;
            lds_x[r][c] = (gm < M) ? x4[size_t(gm) * size_t(k8) + size_t(sb << 5) + size_t(c)] : uint4{};
        }
        __syncthreads();

        if (row_w != nullptr) {
            const uint8_t* b = row_w + size_t(sb) * 144;
            const uint4* arow = lds_x[lane16];
            #pragma unroll
            for (int pair = 0; pair < 4; ++pair) {
                float ds0, dm0, ds1, dm1;
                decode_q4k_pair_scales(b, pair, ds0, dm0, ds1, dm1);
                const __half2 hds0 = __float2half2_rn(ds0);
                const __half2 hdm0 = __float2half2_rn(dm0);
                const __half2 hds1 = __float2half2_rn(ds1);
                const __half2 hdm1 = __float2half2_rn(dm1);
                const uint4* qp4 = reinterpret_cast<const uint4*>(b + 16 + 32 * pair);
                const uint4 q0 = qp4[0];
                const uint4 q1 = qp4[1];
                const int st = pair * 4;
                sum = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(load_lds_frag(arow, st + 0), unpack_q4k_lo(q0, hds0, hdm0), sum);
                sum = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(load_lds_frag(arow, st + 1), unpack_q4k_lo(q1, hds0, hdm0), sum);
                sum = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(load_lds_frag(arow, st + 2), unpack_q4k_hi(q0, hds1, hdm1), sum);
                sum = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(load_lds_frag(arow, st + 3), unpack_q4k_hi(q1, hds1, hdm1), sum);
            }
        }
        __syncthreads();
    }

    if (n_row < N) {
        const int half_l = lane >> 4;
        #pragma unroll
        for (int l = 0; l < 8; ++l) {
            const int gm = m0 + 2 * l + half_l;
            if (gm < M) {
                y[size_t(gm) * size_t(N) + size_t(n_row)] = sum[l];
            }
        }
    }
}

// 5. Fused Q4_K -> FP16 WMMA GEMM for M > 16 (Prefill CHUNK=64/128, interleaved 2x2 wave tiles).
// CTA: 128 threads (4 waves, 2x2), BM = 64, BN = 64, BK = 64 (1 Q4_K pair, 9.2 KB LDS).
// Grid: ((N + 63) / 64, (M + 63) / 64, 1), Block: (128, 1, 1)
extern "C" __global__ __launch_bounds__(128) void mg_q4k_wmma_m64(
    const uint8_t* __restrict__ w,
    const H* __restrict__ x,
    float* __restrict__ y,
    int K,
    int N,
    int M
) {
    __shared__ uint4 lds_x[64][9];
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int lane16 = lane & 15;
    const int w_m = wave >> 1;
    const int w_n = wave & 1;
    const int m0 = blockIdx.y * 64;
    const int n0 = blockIdx.x * 64;
    const int nb_super = K >> 8;
    const int nb_pairs = K >> 6;
    const int k8 = K >> 3;
    const uint4* x4 = reinterpret_cast<const uint4*>(x);

    const int nrow0 = n0 + w_n * 32 + lane16;
    const int nrow1 = nrow0 + 16;
    const uint8_t* rw0 = (nrow0 < N) ? (w + size_t(nrow0) * size_t(nb_super) * 144) : nullptr;
    const uint8_t* rw1 = (nrow1 < N) ? (w + size_t(nrow1) * size_t(nb_super) * 144) : nullptr;
    const int m_off0 = w_m * 32 + lane16;
    const int m_off1 = m_off0 + 16;

    Acc sum[2][2] = {};
    for (int p_tot = 0; p_tot < nb_pairs; ++p_tot) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int idx = tid + i * 128;
            const int r = idx >> 3;
            const int c = idx & 7;
            const int gm = m0 + r;
            lds_x[r][c] = (gm < M) ? x4[size_t(gm) * size_t(k8) + size_t(p_tot << 3) + size_t(c)] : uint4{};
        }
        __syncthreads();

        const size_t sb_off = size_t(p_tot >> 2) * 144;
        const int pair = p_tot & 3;
        const uint4* a0 = lds_x[m_off0];
        const uint4* a1 = lds_x[m_off1];

        uint4 q0_0 = {}, q1_0 = {}, q0_1 = {}, q1_1 = {};
        __half2 hds0_0 = {}, hdm0_0 = {}, hds1_0 = {}, hdm1_0 = {};
        __half2 hds0_1 = {}, hdm0_1 = {}, hds1_1 = {}, hdm1_1 = {};
        if (rw0 != nullptr) {
            const uint8_t* b = rw0 + sb_off;
            float ds0, dm0, ds1, dm1;
            decode_q4k_pair_scales(b, pair, ds0, dm0, ds1, dm1);
            hds0_0 = __float2half2_rn(ds0); hdm0_0 = __float2half2_rn(dm0);
            hds1_0 = __float2half2_rn(ds1); hdm1_0 = __float2half2_rn(dm1);
            const uint4* qp4 = reinterpret_cast<const uint4*>(b + 16 + 32 * pair);
            q0_0 = qp4[0]; q1_0 = qp4[1];
        }
        if (rw1 != nullptr) {
            const uint8_t* b = rw1 + sb_off;
            float ds0, dm0, ds1, dm1;
            decode_q4k_pair_scales(b, pair, ds0, dm0, ds1, dm1);
            hds0_1 = __float2half2_rn(ds0); hdm0_1 = __float2half2_rn(dm0);
            hds1_1 = __float2half2_rn(ds1); hdm1_1 = __float2half2_rn(dm1);
            const uint4* qp4 = reinterpret_cast<const uint4*>(b + 16 + 32 * pair);
            q0_1 = qp4[0]; q1_1 = qp4[1];
        }

        // Interleave 4 independent accumulators and reuse each LDS A fragment across both N tiles.
        {
            const Frag fa0 = load_lds_frag(a0, 0);
            const Frag fa1 = load_lds_frag(a1, 0);
            const Frag wf0 = unpack_q4k_lo(q0_0, hds0_0, hdm0_0);
            const Frag wf1 = unpack_q4k_lo(q0_1, hds0_1, hdm0_1);
            sum[0][0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fa0, wf0, sum[0][0]);
            sum[0][1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fa0, wf1, sum[0][1]);
            sum[1][0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fa1, wf0, sum[1][0]);
            sum[1][1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fa1, wf1, sum[1][1]);
        }
        {
            const Frag fa0 = load_lds_frag(a0, 1);
            const Frag fa1 = load_lds_frag(a1, 1);
            const Frag wf0 = unpack_q4k_lo(q1_0, hds0_0, hdm0_0);
            const Frag wf1 = unpack_q4k_lo(q1_1, hds0_1, hdm0_1);
            sum[0][0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fa0, wf0, sum[0][0]);
            sum[0][1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fa0, wf1, sum[0][1]);
            sum[1][0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fa1, wf0, sum[1][0]);
            sum[1][1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fa1, wf1, sum[1][1]);
        }
        {
            const Frag fa0 = load_lds_frag(a0, 2);
            const Frag fa1 = load_lds_frag(a1, 2);
            const Frag wf0 = unpack_q4k_hi(q0_0, hds1_0, hdm1_0);
            const Frag wf1 = unpack_q4k_hi(q0_1, hds1_1, hdm1_1);
            sum[0][0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fa0, wf0, sum[0][0]);
            sum[0][1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fa0, wf1, sum[0][1]);
            sum[1][0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fa1, wf0, sum[1][0]);
            sum[1][1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fa1, wf1, sum[1][1]);
        }
        {
            const Frag fa0 = load_lds_frag(a0, 3);
            const Frag fa1 = load_lds_frag(a1, 3);
            const Frag wf0 = unpack_q4k_hi(q1_0, hds1_0, hdm1_0);
            const Frag wf1 = unpack_q4k_hi(q1_1, hds1_1, hdm1_1);
            sum[0][0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fa0, wf0, sum[0][0]);
            sum[0][1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fa0, wf1, sum[0][1]);
            sum[1][0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fa1, wf0, sum[1][0]);
            sum[1][1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fa1, wf1, sum[1][1]);
        }
        __syncthreads();
    }

    const int half_l = lane >> 4;
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        #pragma unroll
        for (int l = 0; l < 8; ++l) {
            const int gm = m0 + w_m * 32 + i * 16 + 2 * l + half_l;
            if (gm < M) {
                if (nrow0 < N) y[size_t(gm) * size_t(N) + size_t(nrow0)] = sum[i][0][l];
                if (nrow1 < N) y[size_t(gm) * size_t(N) + size_t(nrow1)] = sum[i][1][l];
            }
        }
    }
}

// ============================================================================
// Phase 1-F1: Exact Ordered RDNA3 INT8 WMMA (v_wmma_i32_16x16x16_iu8, 245 TOPS)
// Preserves exact mg_q4k_gemv (M=1) FP32 reduction tree (xor 16 -> 8 -> 4 -> 2 -> 1)
// for 100% bit-exact Q4_K x Q8ActBlock parity with zero extra global memory.
// ============================================================================

__device__ static __forceinline__ void decode_q4k_pair_raw(
    const uint8_t* __restrict__ b,
    int pair,
    float& d,
    float& dmin,
    int& s0,
    int& m0,
    int& s1,
    int& m1
) {
    const float2 dd = __half22float2(*reinterpret_cast<const __half2*>(b));
    d = dd.x;
    dmin = dd.y;
    const uint32_t* hdr = reinterpret_cast<const uint32_t*>(b);
    const uint32_t sc0 = hdr[1];
    const uint32_t sc1 = hdr[2];
    const uint32_t sc2 = hdr[3];
    if (pair < 2) {
        const int sh = pair * 16;
        s0 = int((sc0 >> sh) & 63u);
        m0 = int((sc1 >> sh) & 63u);
        s1 = int((sc0 >> (sh + 8)) & 63u);
        m1 = int((sc1 >> (sh + 8)) & 63u);
    } else {
        const int sh = (pair - 2) * 16;
        const uint32_t lo0 = (sc2 >> sh) & 0xffu;
        const uint32_t hi_s0 = (sc0 >> sh) & 0xffu;
        const uint32_t hi_m0 = (sc1 >> sh) & 0xffu;
        s0 = int((lo0 & 15u) | ((hi_s0 >> 6) << 4));
        m0 = int((lo0 >> 4) | ((hi_m0 >> 6) << 4));
        const uint32_t lo1 = (sc2 >> (sh + 8)) & 0xffu;
        const uint32_t hi_s1 = (sc0 >> (sh + 8)) & 0xffu;
        const uint32_t hi_m1 = (sc1 >> (sh + 8)) & 0xffu;
        s1 = int((lo1 & 15u) | ((hi_s1 >> 6) << 4));
        m1 = int((lo1 >> 4) | ((hi_m1 >> 6) << 4));
    }
}

__device__ static __forceinline__ F8 q4k_i8_leaf_m16(
    const uint8_t* __restrict__ row_w,
    const Q8ActBlock* __restrict__ x_row,
    int nb_pairs,
    int r_start,
    int half_l
) {
    F8 acc = {};
    for (int p_tot = r_start; p_tot < nb_pairs; p_tot += 32) {
        const uint8_t* b = row_w + size_t(p_tot >> 2) * 144;
        const int pair = p_tot & 3;
        float d, dmin;
        int s0, m0, s1, m1;
        decode_q4k_pair_raw(b, pair, d, dmin, s0, m0, s1, m1);
        const float dm0 = -dmin * float(m0);
        const float dm1 = -dmin * float(m1);
        const uint4* qp4 = reinterpret_cast<const uint4*>(b + 16 + 32 * pair);
        const uint4 q0 = qp4[0];
        const uint4 q1 = qp4[1];
        const int g0 = p_tot << 1;

        {
            const Q8ActBlock a0 = x_row[g0];
            const I4 av0 = { a0.qs[0], a0.qs[1], a0.qs[2], a0.qs[3] };
            const I4 av1 = { a0.qs[4], a0.qs[5], a0.qs[6], a0.qs[7] };
            const I4 bv0 = { int(q0.x & 0x0f0f0f0fu), int(q0.y & 0x0f0f0f0fu), int(q0.z & 0x0f0f0f0fu), int(q0.w & 0x0f0f0f0fu) };
            const I4 bv1 = { int(q1.x & 0x0f0f0f0fu), int(q1.y & 0x0f0f0f0fu), int(q1.z & 0x0f0f0f0fu), int(q1.w & 0x0f0f0f0fu) };
            I8 dot0 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, av0, false, bv0, I8{}, false);
            dot0    = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, av1, false, bv1, dot0, false);
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int tl = 2 * j + half_l;
                const float ad = __shfl(a0.d, tl, 32);
                const float as = __shfl(a0.s, tl, 32);
                acc[j] = fmaf(d * ad, float(s0 * dot0[j]), fmaf(dm0, as, acc[j]));
            }
        }
        {
            const Q8ActBlock a1 = x_row[g0 + 1];
            const I4 av0 = { a1.qs[0], a1.qs[1], a1.qs[2], a1.qs[3] };
            const I4 av1 = { a1.qs[4], a1.qs[5], a1.qs[6], a1.qs[7] };
            const I4 bv0 = { int((q0.x >> 4) & 0x0f0f0f0fu), int((q0.y >> 4) & 0x0f0f0f0fu), int((q0.z >> 4) & 0x0f0f0f0fu), int((q0.w >> 4) & 0x0f0f0f0fu) };
            const I4 bv1 = { int((q1.x >> 4) & 0x0f0f0f0fu), int((q1.y >> 4) & 0x0f0f0f0fu), int((q1.z >> 4) & 0x0f0f0f0fu), int((q1.w >> 4) & 0x0f0f0f0fu) };
            I8 dot1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, av0, false, bv0, I8{}, false);
            dot1    = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, av1, false, bv1, dot1, false);
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int tl = 2 * j + half_l;
                const float ad = __shfl(a1.d, tl, 32);
                const float as = __shfl(a1.s, tl, 32);
                acc[j] = fmaf(d * ad, float(s1 * dot1[j]), fmaf(dm1, as, acc[j]));
            }
        }
    }
    return acc;
}

__device__ static __forceinline__ F8 q4k_i8_wave_m16(
    const uint8_t* __restrict__ row_w,
    const Q8ActBlock* __restrict__ x_row,
    int nb_pairs,
    int wave,
    int half_l
) {
    const F8 l0 = q4k_i8_leaf_m16(row_w, x_row, nb_pairs, wave + 0, half_l);
    const F8 l2 = q4k_i8_leaf_m16(row_w, x_row, nb_pairs, wave + 16, half_l);
    const F8 p02 = l0 + l2; // xor 16
    const F8 l1 = q4k_i8_leaf_m16(row_w, x_row, nb_pairs, wave + 8, half_l);
    const F8 l3 = q4k_i8_leaf_m16(row_w, x_row, nb_pairs, wave + 24, half_l);
    const F8 p13 = l1 + l3; // xor 16
    return p02 + p13;       // xor 8
}

__device__ static __forceinline__ void q4k_i8_leaf_m32(
    const uint8_t* __restrict__ row_w,
    const Q8ActBlock* __restrict__ x_row0,
    const Q8ActBlock* __restrict__ x_row1,
    int nb_pairs,
    int r_start,
    int half_l,
    F8& acc0,
    F8& acc1
) {
    acc0 = {};
    acc1 = {};
    for (int p_tot = r_start; p_tot < nb_pairs; p_tot += 32) {
        const uint8_t* b = row_w + size_t(p_tot >> 2) * 144;
        const int pair = p_tot & 3;
        float d, dmin;
        int s0, m0, s1, m1;
        decode_q4k_pair_raw(b, pair, d, dmin, s0, m0, s1, m1);
        const float dm0 = -dmin * float(m0);
        const float dm1 = -dmin * float(m1);
        const uint4* qp4 = reinterpret_cast<const uint4*>(b + 16 + 32 * pair);
        const uint4 q0 = qp4[0];
        const uint4 q1 = qp4[1];
        const int g0 = p_tot << 1;

        {
            const I4 bv0 = { int(q0.x & 0x0f0f0f0fu), int(q0.y & 0x0f0f0f0fu), int(q0.z & 0x0f0f0f0fu), int(q0.w & 0x0f0f0f0fu) };
            const I4 bv1 = { int(q1.x & 0x0f0f0f0fu), int(q1.y & 0x0f0f0f0fu), int(q1.z & 0x0f0f0f0fu), int(q1.w & 0x0f0f0f0fu) };
            {
                const Q8ActBlock a0 = x_row0[g0];
                const I4 av0 = { a0.qs[0], a0.qs[1], a0.qs[2], a0.qs[3] };
                const I4 av1 = { a0.qs[4], a0.qs[5], a0.qs[6], a0.qs[7] };
                I8 dot0 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, av0, false, bv0, I8{}, false);
                dot0    = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, av1, false, bv1, dot0, false);
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const int tl = 2 * j + half_l;
                    const float ad = __shfl(a0.d, tl, 32);
                    const float as = __shfl(a0.s, tl, 32);
                    acc0[j] = fmaf(d * ad, float(s0 * dot0[j]), fmaf(dm0, as, acc0[j]));
                }
            }
            {
                const Q8ActBlock a0 = x_row1[g0];
                const I4 av0 = { a0.qs[0], a0.qs[1], a0.qs[2], a0.qs[3] };
                const I4 av1 = { a0.qs[4], a0.qs[5], a0.qs[6], a0.qs[7] };
                I8 dot0 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, av0, false, bv0, I8{}, false);
                dot0    = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, av1, false, bv1, dot0, false);
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const int tl = 2 * j + half_l;
                    const float ad = __shfl(a0.d, tl, 32);
                    const float as = __shfl(a0.s, tl, 32);
                    acc1[j] = fmaf(d * ad, float(s0 * dot0[j]), fmaf(dm0, as, acc1[j]));
                }
            }
        }
        {
            const I4 bv0 = { int((q0.x >> 4) & 0x0f0f0f0fu), int((q0.y >> 4) & 0x0f0f0f0fu), int((q0.z >> 4) & 0x0f0f0f0fu), int((q0.w >> 4) & 0x0f0f0f0fu) };
            const I4 bv1 = { int((q1.x >> 4) & 0x0f0f0f0fu), int((q1.y >> 4) & 0x0f0f0f0fu), int((q1.z >> 4) & 0x0f0f0f0fu), int((q1.w >> 4) & 0x0f0f0f0fu) };
            {
                const Q8ActBlock a1 = x_row0[g0 + 1];
                const I4 av0 = { a1.qs[0], a1.qs[1], a1.qs[2], a1.qs[3] };
                const I4 av1 = { a1.qs[4], a1.qs[5], a1.qs[6], a1.qs[7] };
                I8 dot1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, av0, false, bv0, I8{}, false);
                dot1    = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, av1, false, bv1, dot1, false);
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const int tl = 2 * j + half_l;
                    const float ad = __shfl(a1.d, tl, 32);
                    const float as = __shfl(a1.s, tl, 32);
                    acc0[j] = fmaf(d * ad, float(s1 * dot1[j]), fmaf(dm1, as, acc0[j]));
                }
            }
            {
                const Q8ActBlock a1 = x_row1[g0 + 1];
                const I4 av0 = { a1.qs[0], a1.qs[1], a1.qs[2], a1.qs[3] };
                const I4 av1 = { a1.qs[4], a1.qs[5], a1.qs[6], a1.qs[7] };
                I8 dot1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, av0, false, bv0, I8{}, false);
                dot1    = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, av1, false, bv1, dot1, false);
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const int tl = 2 * j + half_l;
                    const float ad = __shfl(a1.d, tl, 32);
                    const float as = __shfl(a1.s, tl, 32);
                    acc1[j] = fmaf(d * ad, float(s1 * dot1[j]), fmaf(dm1, as, acc1[j]));
                }
            }
        }
    }
}

__device__ static __forceinline__ void q4k_i8_wave_m32(
    const uint8_t* __restrict__ row_w,
    const Q8ActBlock* __restrict__ x_row0,
    const Q8ActBlock* __restrict__ x_row1,
    int nb_pairs,
    int wave,
    int half_l,
    F8& out0,
    F8& out1
) {
    F8 a0, a1, b0, b1;
    q4k_i8_leaf_m32(row_w, x_row0, x_row1, nb_pairs, wave + 0, half_l, a0, a1);
    q4k_i8_leaf_m32(row_w, x_row0, x_row1, nb_pairs, wave + 16, half_l, b0, b1);
    const F8 p02_0 = a0 + b0;
    const F8 p02_1 = a1 + b1;
    q4k_i8_leaf_m32(row_w, x_row0, x_row1, nb_pairs, wave + 8, half_l, a0, a1);
    q4k_i8_leaf_m32(row_w, x_row0, x_row1, nb_pairs, wave + 24, half_l, b0, b1);
    out0 = p02_0 + (a0 + b0);
    out1 = p02_1 + (a1 + b1);
}

__device__ static __forceinline__ float reduce_sh8_exact(const float sh[8][16][16], int lm, int ln) {
    const float c0 = sh[0][lm][ln] + sh[4][lm][ln];
    const float c1 = sh[1][lm][ln] + sh[5][lm][ln];
    const float c2 = sh[2][lm][ln] + sh[6][lm][ln];
    const float c3 = sh[3][lm][ln] + sh[7][lm][ln];
    return (c0 + c2) + (c1 + c3);
}

// 6. Exact Ordered INT8 WMMA Q4_K x Q8ActBlock GEMM for M <= 16 (DFlash2 verify/propose).
// Grid: ((N + 15) / 16, (M + 15) / 16, 1), Block: (256, 1, 1)
extern "C" __global__ __launch_bounds__(256) void mg_q4k_i8_exact_m16(
    const uint8_t* __restrict__ w,
    const Q8ActBlock* __restrict__ x,
    float* __restrict__ y,
    int K,
    int N,
    int M
) {
    __shared__ float sh_red[8][16][16];
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int lane16 = lane & 15;
    const int half_l = lane >> 4;
    const int n0 = blockIdx.x * 16;
    const int m0 = blockIdx.y * 16;
    const int nb_super = K >> 8;
    const int nb_pairs = K >> 6;
    const size_t x_stride = size_t(K >> 5);
    const int n_safe = min(n0 + lane16, N - 1);
    const int m_safe = min(m0 + lane16, M - 1);
    const uint8_t* row_w = w + size_t(n_safe) * size_t(nb_super) * 144;
    const Q8ActBlock* x_row = x + size_t(m_safe) * x_stride;

    const F8 bf = q4k_i8_wave_m16(row_w, x_row, nb_pairs, wave, half_l);
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        sh_red[wave][2 * j + half_l][lane16] = bf[j];
    }
    __syncthreads();

    const int lm = tid >> 4;
    const int ln = tid & 15;
    const int gm = m0 + lm;
    const int gn = n0 + ln;
    if (gm < M && gn < N) {
        y[size_t(gm) * size_t(N) + size_t(gn)] = reduce_sh8_exact(sh_red, lm, ln);
    }
}

// 7. Exact Ordered INT8 WMMA Q4_K x Q8ActBlock GEMM for M > 16 (Prefill CHUNK=128, 2x weight reuse).
// Grid: ((N + 15) / 16, (M + 31) / 32, 1), Block: (256, 1, 1)
extern "C" __global__ __launch_bounds__(256) void mg_q4k_i8_exact_m32(
    const uint8_t* __restrict__ w,
    const Q8ActBlock* __restrict__ x,
    float* __restrict__ y,
    int K,
    int N,
    int M
) {
    __shared__ float sh0[8][16][16];
    __shared__ float sh1[8][16][16];
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int lane16 = lane & 15;
    const int half_l = lane >> 4;
    const int n0 = blockIdx.x * 16;
    const int m0 = blockIdx.y * 32;
    const int nb_super = K >> 8;
    const int nb_pairs = K >> 6;
    const size_t x_stride = size_t(K >> 5);
    const int n_safe = min(n0 + lane16, N - 1);
    const int m_safe0 = min(m0 + lane16, M - 1);
    const int m_safe1 = min(m0 + 16 + lane16, M - 1);
    const uint8_t* row_w = w + size_t(n_safe) * size_t(nb_super) * 144;
    const Q8ActBlock* x_row0 = x + size_t(m_safe0) * x_stride;
    const Q8ActBlock* x_row1 = x + size_t(m_safe1) * x_stride;

    F8 b0, b1;
    q4k_i8_wave_m32(row_w, x_row0, x_row1, nb_pairs, wave, half_l, b0, b1);
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        sh0[wave][2 * j + half_l][lane16] = b0[j];
        sh1[wave][2 * j + half_l][lane16] = b1[j];
    }
    __syncthreads();

    const int lm = tid >> 4;
    const int ln = tid & 15;
    const int gn = n0 + ln;
    if (gn < N) {
        const int gm0 = m0 + lm;
        const int gm1 = m0 + 16 + lm;
        if (gm0 < M) y[size_t(gm0) * size_t(N) + size_t(gn)] = reduce_sh8_exact(sh0, lm, ln);
        if (gm1 < M) y[size_t(gm1) * size_t(N) + size_t(gn)] = reduce_sh8_exact(sh1, lm, ln);
    }
}

// 8. Fused Q + Gate + K + V Exact Ordered INT8 WMMA (M <= 16).
// Assumes q_dim and kv_dim are multiples of 16 (4096, 1024).
// Grid: ((2*q_dim + 2*kv_dim) / 16, (M + 15) / 16, 1), Block: (256, 1, 1)
extern "C" __global__ __launch_bounds__(256) void mg_qkvg_i8_exact_m16(
    const uint8_t* __restrict__ wq,
    const uint8_t* __restrict__ wg,
    const uint8_t* __restrict__ wk,
    const uint8_t* __restrict__ wv,
    const Q8ActBlock* __restrict__ x,
    float* __restrict__ yq,
    float* __restrict__ yg,
    float* __restrict__ yk,
    float* __restrict__ yv,
    int K,
    int q_dim,
    int kv_dim,
    int M
) {
    __shared__ float sh_red[8][16][16];
    const int n0_global = blockIdx.x * 16;
    const uint8_t* w;
    float* y;
    int n0, y_stride;
    if (n0_global < q_dim) {
        w = wq; y = yq; n0 = n0_global; y_stride = q_dim;
    } else if (n0_global < 2 * q_dim) {
        w = wg; y = yg; n0 = n0_global - q_dim; y_stride = q_dim;
    } else if (n0_global < 2 * q_dim + kv_dim) {
        w = wk; y = yk; n0 = n0_global - 2 * q_dim; y_stride = kv_dim;
    } else {
        w = wv; y = yv; n0 = n0_global - 2 * q_dim - kv_dim; y_stride = kv_dim;
    }
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int lane16 = lane & 15;
    const int half_l = lane >> 4;
    const int m0 = blockIdx.y * 16;
    const int nb_super = K >> 8;
    const int nb_pairs = K >> 6;
    const size_t x_stride = size_t(K >> 5);
    const int n_safe = min(n0 + lane16, y_stride - 1);
    const int m_safe = min(m0 + lane16, M - 1);
    const uint8_t* row_w = w + size_t(n_safe) * size_t(nb_super) * 144;
    const Q8ActBlock* x_row = x + size_t(m_safe) * x_stride;

    const F8 bf = q4k_i8_wave_m16(row_w, x_row, nb_pairs, wave, half_l);
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        sh_red[wave][2 * j + half_l][lane16] = bf[j];
    }
    __syncthreads();

    const int lm = tid >> 4;
    const int ln = tid & 15;
    const int gm = m0 + lm;
    const int gn = n0 + ln;
    if (gm < M && gn < y_stride) {
        y[size_t(gm) * size_t(y_stride) + size_t(gn)] = reduce_sh8_exact(sh_red, lm, ln);
    }
}

// 9. Fused Q + Gate + K + V Exact Ordered INT8 WMMA (M > 16).
// Grid: ((2*q_dim + 2*kv_dim) / 16, (M + 31) / 32, 1), Block: (256, 1, 1)
extern "C" __global__ __launch_bounds__(256) void mg_qkvg_i8_exact_m32(
    const uint8_t* __restrict__ wq,
    const uint8_t* __restrict__ wg,
    const uint8_t* __restrict__ wk,
    const uint8_t* __restrict__ wv,
    const Q8ActBlock* __restrict__ x,
    float* __restrict__ yq,
    float* __restrict__ yg,
    float* __restrict__ yk,
    float* __restrict__ yv,
    int K,
    int q_dim,
    int kv_dim,
    int M
) {
    __shared__ float sh0[8][16][16];
    __shared__ float sh1[8][16][16];
    const int n0_global = blockIdx.x * 16;
    const uint8_t* w;
    float* y;
    int n0, y_stride;
    if (n0_global < q_dim) {
        w = wq; y = yq; n0 = n0_global; y_stride = q_dim;
    } else if (n0_global < 2 * q_dim) {
        w = wg; y = yg; n0 = n0_global - q_dim; y_stride = q_dim;
    } else if (n0_global < 2 * q_dim + kv_dim) {
        w = wk; y = yk; n0 = n0_global - 2 * q_dim; y_stride = kv_dim;
    } else {
        w = wv; y = yv; n0 = n0_global - 2 * q_dim - kv_dim; y_stride = kv_dim;
    }
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int lane16 = lane & 15;
    const int half_l = lane >> 4;
    const int m0 = blockIdx.y * 32;
    const int nb_super = K >> 8;
    const int nb_pairs = K >> 6;
    const size_t x_stride = size_t(K >> 5);
    const int n_safe = min(n0 + lane16, y_stride - 1);
    const int m_safe0 = min(m0 + lane16, M - 1);
    const int m_safe1 = min(m0 + 16 + lane16, M - 1);
    const uint8_t* row_w = w + size_t(n_safe) * size_t(nb_super) * 144;
    const Q8ActBlock* x_row0 = x + size_t(m_safe0) * x_stride;
    const Q8ActBlock* x_row1 = x + size_t(m_safe1) * x_stride;

    F8 b0, b1;
    q4k_i8_wave_m32(row_w, x_row0, x_row1, nb_pairs, wave, half_l, b0, b1);
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        sh0[wave][2 * j + half_l][lane16] = b0[j];
        sh1[wave][2 * j + half_l][lane16] = b1[j];
    }
    __syncthreads();

    const int lm = tid >> 4;
    const int ln = tid & 15;
    const int gn = n0 + ln;
    if (gn < y_stride) {
        const int gm0 = m0 + lm;
        const int gm1 = m0 + 16 + lm;
        if (gm0 < M) y[size_t(gm0) * size_t(y_stride) + size_t(gn)] = reduce_sh8_exact(sh0, lm, ln);
        if (gm1 < M) y[size_t(gm1) * size_t(y_stride) + size_t(gn)] = reduce_sh8_exact(sh1, lm, ln);
    }
}

// 10. Fused FFN Gate + Up + SwiGLU Exact Ordered INT8 WMMA (M <= 16).
// Phase 1-G2b: reads Q8ActBlock x_row[g0], x_row[g0+1] and shuffles ad/as ONCE for both wg and wu.
// 100% bit-exact FP32 accumulation order vs separate q4k_i8_wave_m16 calls.
__device__ static __forceinline__ void q4k_i8_leaf_gu_m16(
    const uint8_t* __restrict__ rw_g,
    const uint8_t* __restrict__ rw_u,
    const Q8ActBlock* __restrict__ x_row,
    int nb_pairs,
    int r_start,
    int half_l,
    F8& acc_g,
    F8& acc_u
) {
    acc_g = {};
    acc_u = {};
    for (int p_tot = r_start; p_tot < nb_pairs; p_tot += 32) {
        const size_t sb_off = size_t(p_tot >> 2) * 144;
        const int pair = p_tot & 3;
        const uint8_t* bg = rw_g + sb_off;
        const uint8_t* bu = rw_u + sb_off;
        float dg, dming, du, dminu;
        int sg0, mg0, sg1, mg1;
        int su0, mu0, su1, mu1;
        decode_q4k_pair_raw(bg, pair, dg, dming, sg0, mg0, sg1, mg1);
        decode_q4k_pair_raw(bu, pair, du, dminu, su0, mu0, su1, mu1);
        const float dmg0 = -dming * float(mg0);
        const float dmg1 = -dming * float(mg1);
        const float dmu0 = -dminu * float(mu0);
        const float dmu1 = -dminu * float(mu1);
        const uint4* qpg = reinterpret_cast<const uint4*>(bg + 16 + 32 * pair);
        const uint4* qpu = reinterpret_cast<const uint4*>(bu + 16 + 32 * pair);
        const uint4 qg0 = qpg[0], qg1 = qpg[1];
        const uint4 qu0 = qpu[0], qu1 = qpu[1];
        const int g0 = p_tot << 1;

        {
            const Q8ActBlock a0 = x_row[g0];
            const I4 av0 = { a0.qs[0], a0.qs[1], a0.qs[2], a0.qs[3] };
            const I4 av1 = { a0.qs[4], a0.qs[5], a0.qs[6], a0.qs[7] };
            const I4 bvg0 = { int(qg0.x & 0x0f0f0f0fu), int(qg0.y & 0x0f0f0f0fu), int(qg0.z & 0x0f0f0f0fu), int(qg0.w & 0x0f0f0f0fu) };
            const I4 bvg1 = { int(qg1.x & 0x0f0f0f0fu), int(qg1.y & 0x0f0f0f0fu), int(qg1.z & 0x0f0f0f0fu), int(qg1.w & 0x0f0f0f0fu) };
            const I4 bvu0 = { int(qu0.x & 0x0f0f0f0fu), int(qu0.y & 0x0f0f0f0fu), int(qu0.z & 0x0f0f0f0fu), int(qu0.w & 0x0f0f0f0fu) };
            const I4 bvu1 = { int(qu1.x & 0x0f0f0f0fu), int(qu1.y & 0x0f0f0f0fu), int(qu1.z & 0x0f0f0f0fu), int(qu1.w & 0x0f0f0f0fu) };
            I8 dotg0 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, av0, false, bvg0, I8{}, false);
            dotg0    = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, av1, false, bvg1, dotg0, false);
            I8 dotu0 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, av0, false, bvu0, I8{}, false);
            dotu0    = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, av1, false, bvu1, dotu0, false);
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int tl = 2 * j + half_l;
                const float ad = __shfl(a0.d, tl, 32);
                const float as = __shfl(a0.s, tl, 32);
                acc_g[j] = fmaf(dg * ad, float(sg0 * dotg0[j]), fmaf(dmg0, as, acc_g[j]));
                acc_u[j] = fmaf(du * ad, float(su0 * dotu0[j]), fmaf(dmu0, as, acc_u[j]));
            }
        }
        {
            const Q8ActBlock a1 = x_row[g0 + 1];
            const I4 av0 = { a1.qs[0], a1.qs[1], a1.qs[2], a1.qs[3] };
            const I4 av1 = { a1.qs[4], a1.qs[5], a1.qs[6], a1.qs[7] };
            const I4 bvg0 = { int((qg0.x >> 4) & 0x0f0f0f0fu), int((qg0.y >> 4) & 0x0f0f0f0fu), int((qg0.z >> 4) & 0x0f0f0f0fu), int((qg0.w >> 4) & 0x0f0f0f0fu) };
            const I4 bvg1 = { int((qg1.x >> 4) & 0x0f0f0f0fu), int((qg1.y >> 4) & 0x0f0f0f0fu), int((qg1.z >> 4) & 0x0f0f0f0fu), int((qg1.w >> 4) & 0x0f0f0f0fu) };
            const I4 bvu0 = { int((qu0.x >> 4) & 0x0f0f0f0fu), int((qu0.y >> 4) & 0x0f0f0f0fu), int((qu0.z >> 4) & 0x0f0f0f0fu), int((qu0.w >> 4) & 0x0f0f0f0fu) };
            const I4 bvu1 = { int((qu1.x >> 4) & 0x0f0f0f0fu), int((qu1.y >> 4) & 0x0f0f0f0fu), int((qu1.z >> 4) & 0x0f0f0f0fu), int((qu1.w >> 4) & 0x0f0f0f0fu) };
            I8 dotg1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, av0, false, bvg0, I8{}, false);
            dotg1    = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, av1, false, bvg1, dotg1, false);
            I8 dotu1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, av0, false, bvu0, I8{}, false);
            dotu1    = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, av1, false, bvu1, dotu1, false);
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int tl = 2 * j + half_l;
                const float ad = __shfl(a1.d, tl, 32);
                const float as = __shfl(a1.s, tl, 32);
                acc_g[j] = fmaf(dg * ad, float(sg1 * dotg1[j]), fmaf(dmg1, as, acc_g[j]));
                acc_u[j] = fmaf(du * ad, float(su1 * dotu1[j]), fmaf(dmu1, as, acc_u[j]));
            }
        }
    }
}

__device__ static __forceinline__ void q4k_i8_wave_gu_m16(
    const uint8_t* __restrict__ rw_g,
    const uint8_t* __restrict__ rw_u,
    const Q8ActBlock* __restrict__ x_row,
    int nb_pairs,
    int wave,
    int half_l,
    F8& out_g,
    F8& out_u
) {
    F8 g0, u0, g2, u2, g1, u1, g3, u3;
    q4k_i8_leaf_gu_m16(rw_g, rw_u, x_row, nb_pairs, wave + 0, half_l, g0, u0);
    q4k_i8_leaf_gu_m16(rw_g, rw_u, x_row, nb_pairs, wave + 16, half_l, g2, u2);
    const F8 pg02 = g0 + g2;
    const F8 pu02 = u0 + u2;
    q4k_i8_leaf_gu_m16(rw_g, rw_u, x_row, nb_pairs, wave + 8, half_l, g1, u1);
    q4k_i8_leaf_gu_m16(rw_g, rw_u, x_row, nb_pairs, wave + 24, half_l, g3, u3);
    out_g = pg02 + (g1 + g3);
    out_u = pu02 + (u1 + u3);
}

// Grid: ((N + 15) / 16, (M + 15) / 16, 1), Block: (256, 1, 1)
extern "C" __global__ __launch_bounds__(256) void mg_ffn_gu_swiglu_i8_exact_m16(
    const uint8_t* __restrict__ wg,
    const uint8_t* __restrict__ wu,
    const Q8ActBlock* __restrict__ x,
    float* __restrict__ out_act,
    int K,
    int N,
    int M
) {
    __shared__ float sh_g[8][16][16];
    __shared__ float sh_u[8][16][16];
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int lane16 = lane & 15;
    const int half_l = lane >> 4;
    const int n0 = blockIdx.x * 16;
    const int m0 = blockIdx.y * 16;
    const int nb_super = K >> 8;
    const int nb_pairs = K >> 6;
    const size_t x_stride = size_t(K >> 5);
    const int n_safe = min(n0 + lane16, N - 1);
    const int m_safe = min(m0 + lane16, M - 1);
    const size_t row_off = size_t(n_safe) * size_t(nb_super) * 144;
    const Q8ActBlock* x_row = x + size_t(m_safe) * x_stride;

    F8 bg, bu;
    q4k_i8_wave_gu_m16(wg + row_off, wu + row_off, x_row, nb_pairs, wave, half_l, bg, bu);
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        sh_g[wave][2 * j + half_l][lane16] = bg[j];
        sh_u[wave][2 * j + half_l][lane16] = bu[j];
    }
    __syncthreads();

    const int lm = tid >> 4;
    const int ln = tid & 15;
    const int gm = m0 + lm;
    const int gn = n0 + ln;
    if (gm < M && gn < N) {
        const float g = reduce_sh8_exact(sh_g, lm, ln);
        const float u = reduce_sh8_exact(sh_u, lm, ln);
        out_act[size_t(gm) * size_t(N) + size_t(gn)] = (g / (1.0f + expf(-g))) * u;
    }
}

// 11. Fused FFN Gate + Up + SwiGLU Exact Ordered INT8 WMMA (M > 16).
// Grid: ((N + 15) / 16, (M + 31) / 32, 1), Block: (256, 1, 1)
extern "C" __global__ __launch_bounds__(256) void mg_ffn_gu_swiglu_i8_exact_m32(
    const uint8_t* __restrict__ wg,
    const uint8_t* __restrict__ wu,
    const Q8ActBlock* __restrict__ x,
    float* __restrict__ out_act,
    int K,
    int N,
    int M
) {
    __shared__ float sh_g0[8][16][16];
    __shared__ float sh_g1[8][16][16];
    __shared__ float sh_u0[8][16][16];
    __shared__ float sh_u1[8][16][16];
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int lane16 = lane & 15;
    const int half_l = lane >> 4;
    const int n0 = blockIdx.x * 16;
    const int m0 = blockIdx.y * 32;
    const int nb_super = K >> 8;
    const int nb_pairs = K >> 6;
    const size_t x_stride = size_t(K >> 5);
    const int n_safe = min(n0 + lane16, N - 1);
    const int m_safe0 = min(m0 + lane16, M - 1);
    const int m_safe1 = min(m0 + 16 + lane16, M - 1);
    const size_t row_off = size_t(n_safe) * size_t(nb_super) * 144;
    const Q8ActBlock* x_row0 = x + size_t(m_safe0) * x_stride;
    const Q8ActBlock* x_row1 = x + size_t(m_safe1) * x_stride;

    F8 g0, g1, u0, u1;
    q4k_i8_wave_m32(wg + row_off, x_row0, x_row1, nb_pairs, wave, half_l, g0, g1);
    q4k_i8_wave_m32(wu + row_off, x_row0, x_row1, nb_pairs, wave, half_l, u0, u1);
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        sh_g0[wave][2 * j + half_l][lane16] = g0[j];
        sh_g1[wave][2 * j + half_l][lane16] = g1[j];
        sh_u0[wave][2 * j + half_l][lane16] = u0[j];
        sh_u1[wave][2 * j + half_l][lane16] = u1[j];
    }
    __syncthreads();

    const int lm = tid >> 4;
    const int ln = tid & 15;
    const int gn = n0 + ln;
    if (gn < N) {
        const int gm0 = m0 + lm;
        const int gm1 = m0 + 16 + lm;
        if (gm0 < M) {
            const float g = reduce_sh8_exact(sh_g0, lm, ln);
            const float u = reduce_sh8_exact(sh_u0, lm, ln);
            out_act[size_t(gm0) * size_t(N) + size_t(gn)] = (g / (1.0f + expf(-g))) * u;
        }
        if (gm1 < M) {
            const float g = reduce_sh8_exact(sh_g1, lm, ln);
            const float u = reduce_sh8_exact(sh_u1, lm, ln);
            out_act[size_t(gm1) * size_t(N) + size_t(gn)] = (g / (1.0f + expf(-g))) * u;
        }
    }
}

// ============================================================================
// Phase 1-G1b: High-Throughput LDS-Tiled BM=64, BN=64 INT8 WMMA (245 TOPS, cos~0.999999)
// + RDNA3 FP16 WMMA FlashAttention-2 (Br=64, Bc=16, 122 TFLOPs) for MUSE_WMMA=1 (gfx1100 only)
// ============================================================================

struct Q4KTileW {
    I4 qlo0, qlo1;
    I4 qhi0, qhi1;
    float d, dm0, dm1;
    int s0, s1;
};

__device__ static __forceinline__ Q4KTileW load_q4k_tile_w(const uint8_t* __restrict__ b, int pair) {
    Q4KTileW w;
    float d, dmin;
    int s0, m0, s1, m1;
    decode_q4k_pair_raw(b, pair, d, dmin, s0, m0, s1, m1);
    w.d = d;
    w.dm0 = -dmin * float(m0);
    w.dm1 = -dmin * float(m1);
    w.s0 = s0;
    w.s1 = s1;
    const uint4* qp4 = reinterpret_cast<const uint4*>(b + 16 + 32 * pair);
    const uint4 q0 = qp4[0];
    const uint4 q1 = qp4[1];
    w.qlo0 = { int(q0.x & 0x0f0f0f0fu), int(q0.y & 0x0f0f0f0fu), int(q0.z & 0x0f0f0f0fu), int(q0.w & 0x0f0f0f0fu) };
    w.qlo1 = { int(q1.x & 0x0f0f0f0fu), int(q1.y & 0x0f0f0f0fu), int(q1.z & 0x0f0f0f0fu), int(q1.w & 0x0f0f0f0fu) };
    w.qhi0 = { int((q0.x >> 4) & 0x0f0f0f0fu), int((q0.y >> 4) & 0x0f0f0f0fu), int((q0.z >> 4) & 0x0f0f0f0fu), int((q0.w >> 4) & 0x0f0f0f0fu) };
    w.qhi1 = { int((q1.x >> 4) & 0x0f0f0f0fu), int((q1.y >> 4) & 0x0f0f0f0fu), int((q1.z >> 4) & 0x0f0f0f0fu), int((q1.w >> 4) & 0x0f0f0f0fu) };
    return w;
}

__device__ static __forceinline__ void apply_i8_subblock(
    const Q8ActBlock& a0,
    const Q8ActBlock& a1,
    const I4& b0_0,
    const I4& b0_1,
    const I4& b1_0,
    const I4& b1_1,
    float d0, float dm0, int s0,
    float d1, float dm1, int s1,
    int half_l,
    F8 sum[2][2]
) {
    const I4 av0_0 = { a0.qs[0], a0.qs[1], a0.qs[2], a0.qs[3] };
    const I4 av0_1 = { a0.qs[4], a0.qs[5], a0.qs[6], a0.qs[7] };
    const I4 av1_0 = { a1.qs[0], a1.qs[1], a1.qs[2], a1.qs[3] };
    const I4 av1_1 = { a1.qs[4], a1.qs[5], a1.qs[6], a1.qs[7] };

    I8 d00 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, av0_0, false, b0_0, I8{}, false);
    I8 d01 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, av0_0, false, b1_0, I8{}, false);
    I8 d10 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, av1_0, false, b0_0, I8{}, false);
    I8 d11 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, av1_0, false, b1_0, I8{}, false);

    d00 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, av0_1, false, b0_1, d00, false);
    d01 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, av0_1, false, b1_1, d01, false);
    d10 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, av1_1, false, b0_1, d10, false);
    d11 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, av1_1, false, b1_1, d11, false);

    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int tl = 2 * j + half_l;
        const float ad0 = __shfl(a0.d, tl, 32);
        const float as0 = __shfl(a0.s, tl, 32);
        const float ad1 = __shfl(a1.d, tl, 32);
        const float as1 = __shfl(a1.s, tl, 32);
        sum[0][0][j] = fmaf(d0 * ad0, float(s0 * d00[j]), fmaf(dm0, as0, sum[0][0][j]));
        sum[0][1][j] = fmaf(d1 * ad0, float(s1 * d01[j]), fmaf(dm1, as0, sum[0][1][j]));
        sum[1][0][j] = fmaf(d0 * ad1, float(s0 * d10[j]), fmaf(dm0, as1, sum[1][0][j]));
        sum[1][1][j] = fmaf(d1 * ad1, float(s1 * d11[j]), fmaf(dm1, as1, sum[1][1][j]));
    }
}

// 12. LDS-Tiled BM=64, BN=64 INT8 WMMA Q4_K x Q8ActBlock GEMM (245 TOPS, L2-swizzled).
// Grid: ((N + 63) / 64, (M + 63) / 64, 1), Block: (128, 1, 1)
extern "C" __global__ __launch_bounds__(128) void mg_q4k_i8_tiled_m64(
    const uint8_t* __restrict__ w,
    const Q8ActBlock* __restrict__ x,
    float* __restrict__ y,
    int K,
    int N,
    int M
) {
    __shared__ Q8ActBlock lds_x[2][64];
    __shared__ Q4KTileW lds_w[64];

    // L2 cache swizzle: group 8 consecutive M-tiles per N-tile to maximize 96 MB Infinity Cache reuse
    const int grid_n = gridDim.x;
    const int grid_m = gridDim.y;
    const int linear = blockIdx.y * grid_n + blockIdx.x;
    const int group_m = min(8, grid_m);
    const int blocks_per_group = group_m * grid_n;
    const int g_id = linear / blocks_per_group;
    const int rem = linear - g_id * blocks_per_group;
    const int first_m = g_id * group_m;
    const int cur_group_m = min(group_m, grid_m - first_m);
    const int bm = first_m + (rem % cur_group_m);
    const int bn = rem / cur_group_m;

    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int lane16 = lane & 15;
    const int half_l = lane >> 4;
    const int w_m = wave >> 1;
    const int w_n = wave & 1;

    const int m0 = bm * 64;
    const int n0 = bn * 64;
    const int nb_super = K >> 8;
    const int nb_pairs = K >> 6;
    const size_t x_stride = size_t(K >> 5);

    const int x_r = tid & 63;
    const int x_c = tid >> 6;
    const int x_gm = min(m0 + x_r, M - 1);
    const Q8ActBlock* x_ptr = x + size_t(x_gm) * x_stride;

    const int w_gn = min(n0 + tid, N - 1);
    const uint8_t* w_ptr = w + size_t(w_gn) * size_t(nb_super) * 144;

    const int lm0 = w_m * 32 + lane16;
    const int lm1 = lm0 + 16;
    const int ln0 = w_n * 32 + lane16;
    const int ln1 = ln0 + 16;

    F8 sum[2][2] = {};
    for (int p_tot = 0; p_tot < nb_pairs; ++p_tot) {
        lds_x[x_c][x_r] = x_ptr[(p_tot << 1) + x_c];
        if (tid < 64) {
            lds_w[tid] = load_q4k_tile_w(w_ptr + size_t(p_tot >> 2) * 144, p_tot & 3);
        }
        __syncthreads();

        const Q4KTileW& tw0 = lds_w[ln0];
        const Q4KTileW& tw1 = lds_w[ln1];
        apply_i8_subblock(
            lds_x[0][lm0], lds_x[0][lm1],
            tw0.qlo0, tw0.qlo1, tw1.qlo0, tw1.qlo1,
            tw0.d, tw0.dm0, tw0.s0, tw1.d, tw1.dm0, tw1.s0,
            half_l, sum
        );
        apply_i8_subblock(
            lds_x[1][lm0], lds_x[1][lm1],
            tw0.qhi0, tw0.qhi1, tw1.qhi0, tw1.qhi1,
            tw0.d, tw0.dm1, tw0.s1, tw1.d, tw1.dm1, tw1.s1,
            half_l, sum
        );
        __syncthreads();
    }

    const int gn0 = n0 + ln0;
    const int gn1 = n0 + ln1;
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int gm = m0 + w_m * 32 + i * 16 + 2 * j + half_l;
            if (gm < M) {
                if (gn0 < N) y[size_t(gm) * size_t(N) + size_t(gn0)] = sum[i][0][j];
                if (gn1 < N) y[size_t(gm) * size_t(N) + size_t(gn1)] = sum[i][1][j];
            }
        }
    }
}

// 13. RDNA3 FP16 WMMA FlashAttention-2 for Prefill M >= 32 (Br = 64, Bc = 16, head_dim = 128).
// Grid: (n_head, (M + 63) / 64, 1), Block: (128, 1, 1)
__device__ static __forceinline__ float sub16_max(float v) {
    v = fmaxf(v, __shfl_xor(v, 8, 32));
    v = fmaxf(v, __shfl_xor(v, 4, 32));
    v = fmaxf(v, __shfl_xor(v, 2, 32));
    v = fmaxf(v, __shfl_xor(v, 1, 32));
    return v;
}

__device__ static __forceinline__ float sub16_sum(float v) {
    v += __shfl_xor(v, 8, 32);
    v += __shfl_xor(v, 4, 32);
    v += __shfl_xor(v, 2, 32);
    v += __shfl_xor(v, 1, 32);
    return v;
}

// 13. RDNA3 FP16 WMMA FlashAttention-2 for Prefill M >= 32 (4-head KV-shared, Br = 16/head, Bc = 16, head_dim = 128).
// Phase 1-J4a: All 4 waves share 1 KV head in LDS (4x fewer global K/V loads) + exp2f + rescale skip.
// Grid: (n_head / 4, (M + 15) / 16, 1), Block: (128, 1, 1)
extern "C" __global__ __launch_bounds__(128) void mg_gqa_flash_wmma(
    const float* __restrict__ q,
    const __half* __restrict__ k_cache,
    const __half* __restrict__ v_cache,
    const float* __restrict__ gate,
    float* __restrict__ out,
    int n_head,
    int n_kv,
    int pos0,
    int swa_window,
    int swa_slots,
    float kq_scale,
    int M
) {
    __shared__ H lds_q[4][16][128];
    __shared__ H lds_k[16][128];
    __shared__ H lds_vt[128][16];
    __shared__ H lds_p[4][16][16];

    const int group4 = blockIdx.x;
    const int m0 = blockIdx.y * 16;
    const int tid = threadIdx.x;
    const int wave = tid >> 5;   // 0..3 (4 query heads sharing kv_h)
    const int lane = tid & 31;
    const int lane16 = lane & 15;
    const int half_l = lane >> 4;
    const int h = group4 * 4 + wave;
    if (h >= n_head || m0 >= M) return;
    const int kv_h = h / (n_head / n_kv);

    // Each wave loads its own head's 16 x 128 Q into lds_q[wave] (16 * 128 / 32 = 16 float4s/lane)
    #pragma unroll
    for (int r = 0; r < 16; ++r) {
        const int gm = m0 + r;
        if (gm < M) {
            const float4 qv = reinterpret_cast<const float4*>(q + (size_t(gm) * size_t(n_head) + size_t(h)) * 128)[lane];
            lds_q[wave][r][lane * 4 + 0] = H(qv.x);
            lds_q[wave][r][lane * 4 + 1] = H(qv.y);
            lds_q[wave][r][lane * 4 + 2] = H(qv.z);
            lds_q[wave][r][lane * 4 + 3] = H(qv.w);
        } else {
            lds_q[wave][r][lane * 4 + 0] = H(0.0f);
            lds_q[wave][r][lane * 4 + 1] = H(0.0f);
            lds_q[wave][r][lane * 4 + 2] = H(0.0f);
            lds_q[wave][r][lane * 4 + 3] = H(0.0f);
        }
    }
    __syncthreads();

    const int pos_min = pos0 + m0;
    const int last_m = min(M - 1, m0 + 15);
    const int t_min = (swa_window > 0 && pos_min >= swa_window) ? (pos_min - swa_window + 1) : 0;
    const int t_max = pos0 + last_m;
    const int start_last = (swa_window > 0 && t_max >= swa_window) ? (t_max - swa_window + 1) : 0;

    constexpr float LOG2E = 1.44269504088896340736f;
    const float kq_scale_log2 = kq_scale * LOG2E;

    float m_i[8];
    float l_i[8];
    Acc o_acc[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        m_i[i] = -INFINITY;
        l_i[i] = 0.0f;
        o_acc[i] = {};
    }

    const bool full_m = (m0 + 16 <= M);
    for (int t0 = t_min; t0 <= t_max; t0 += 16) {
        // Cooperatively load 16 x 128 K and 16 x 128 V (shared by all 4 query heads!)
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int idx4 = tid + i * 128; // 0..511
            const int tk = idx4 >> 5;       // 0..15
            const int c4 = idx4 & 31;       // 0..31 (x4 = 0..124)
            const int t = t0 + tk;
            if (t <= t_max) {
                const int slot = (swa_slots > 0) ? (t % swa_slots) : t;
                const size_t base = (size_t(slot) * size_t(n_kv) + size_t(kv_h)) * 128;
                const uint2 kr = reinterpret_cast<const uint2*>(k_cache + base)[c4];
                const H* kh = reinterpret_cast<const H*>(&kr);
                lds_k[tk][c4 * 4 + 0] = kh[0];
                lds_k[tk][c4 * 4 + 1] = kh[1];
                lds_k[tk][c4 * 4 + 2] = kh[2];
                lds_k[tk][c4 * 4 + 3] = kh[3];
                const uint2 vr = reinterpret_cast<const uint2*>(v_cache + base)[c4];
                const H* vh = reinterpret_cast<const H*>(&vr);
                lds_vt[c4 * 4 + 0][tk] = vh[0];
                lds_vt[c4 * 4 + 1][tk] = vh[1];
                lds_vt[c4 * 4 + 2][tk] = vh[2];
                lds_vt[c4 * 4 + 3][tk] = vh[3];
            } else {
                lds_k[tk][c4 * 4 + 0] = H(0.0f);
                lds_k[tk][c4 * 4 + 1] = H(0.0f);
                lds_k[tk][c4 * 4 + 2] = H(0.0f);
                lds_k[tk][c4 * 4 + 3] = H(0.0f);
                lds_vt[c4 * 4 + 0][tk] = H(0.0f);
                lds_vt[c4 * 4 + 1][tk] = H(0.0f);
                lds_vt[c4 * 4 + 2][tk] = H(0.0f);
                lds_vt[c4 * 4 + 3][tk] = H(0.0f);
            }
        }
        __syncthreads();

        // S = Q x K^T (16x16 via 8 FP16 WMMAs over head_dim=128)
        Acc s_acc = {};
        const uint4* qr = reinterpret_cast<const uint4*>(lds_q[wave][lane16]);
        const uint4* kr = reinterpret_cast<const uint4*>(lds_k[lane16]);
        #pragma unroll
        for (int db = 0; db < 8; ++db) {
            s_acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(load_lds_frag(qr, db), load_lds_frag(kr, db), s_acc);
        }

        // Online FP32 softmax per query row (m = 2*l + half_l) with exp2f + rescale skip
        const bool fast_blk = full_m && (t0 >= start_last) && (t0 + 15 <= pos_min);
        const int t_key = t0 + lane16;
        #pragma unroll
        for (int l = 0; l < 8; ++l) {
            const int lm = 2 * l + half_l;
            const int gm = m0 + lm;
            bool valid = true;
            if (!fast_blk) {
                const int q_pos = pos0 + gm;
                const int q_start = (swa_window > 0 && q_pos >= swa_window) ? (q_pos - swa_window + 1) : 0;
                valid = (gm < M) && (t_key >= q_start) && (t_key <= q_pos);
            }
            const float sv = valid ? (s_acc[l] * kq_scale_log2) : -INFINITY;
            const float m_blk = sub16_max(sv);
            const float m_new = fmaxf(m_i[l], m_blk);
            if (m_new > m_i[l]) {
                const float alpha = (l_i[l] > 0.0f) ? exp2f(m_i[l] - m_new) : 0.0f;
                l_i[l] *= alpha;
                #pragma unroll
                for (int db = 0; db < 8; ++db) {
                    o_acc[db][l] *= alpha;
                }
                m_i[l] = m_new;
            }
            const float pv = (valid && m_i[l] > -INFINITY) ? exp2f(sv - m_i[l]) : 0.0f;
            const float l_blk = sub16_sum(pv);
            l_i[l] += l_blk;
            lds_p[wave][lm][lane16] = H(pv);
        }
        __syncwarp();

        // O += P x V (16x128 via 8 FP16 WMMAs)
        const Frag fp = load_lds_frag(reinterpret_cast<const uint4*>(lds_p[wave][lane16]), 0);
        #pragma unroll
        for (int db = 0; db < 8; ++db) {
            const Frag fv = load_lds_frag(reinterpret_cast<const uint4*>(lds_vt[db * 16 + lane16]), 0);
            o_acc[db] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fp, fv, o_acc[db]);
        }
        __syncthreads();
    }

    // Normalize by 1/l_i, apply sigmoid(gate), and write output
    #pragma unroll
    for (int l = 0; l < 8; ++l) {
        const int gm = m0 + 2 * l + half_l;
        if (gm < M) {
            const float inv_l = 1.0f / l_i[l];
            const size_t q_off = (size_t(gm) * size_t(n_head) + size_t(h)) * 128;
            #pragma unroll
            for (int db = 0; db < 8; ++db) {
                const int d_col = db * 16 + lane16;
                const float g = gate[q_off + size_t(d_col)];
                out[q_off + size_t(d_col)] = (o_acc[db][l] * inv_l) / (1.0f + expf(-g));
            }
        }
    }
}

// ============================================================================
// Phase 1-H1: Exact Ordered INT8 WMMA on 16-Row Coalesced Repacked Q4_K Weights
// 100% coalesced 256-byte bursts (zero cache-line splits), 100% bit-exact (max_abs=0.0).
// ============================================================================

__device__ static __forceinline__ void decode_q4k_hdr_u4(
    uint4 hdr,
    int pair,
    float& d,
    float& dmin,
    int& s0,
    int& m0,
    int& s1,
    int& m1
) {
    const float2 dd = __half22float2(*reinterpret_cast<const __half2*>(&hdr.x));
    d = dd.x;
    dmin = dd.y;
    const uint32_t sc0 = hdr.y;
    const uint32_t sc1 = hdr.z;
    const uint32_t sc2 = hdr.w;
    if (pair < 2) {
        const int sh = pair * 16;
        s0 = int((sc0 >> sh) & 63u);
        m0 = int((sc1 >> sh) & 63u);
        s1 = int((sc0 >> (sh + 8)) & 63u);
        m1 = int((sc1 >> (sh + 8)) & 63u);
    } else {
        const int sh = (pair - 2) * 16;
        const uint32_t lo0 = (sc2 >> sh) & 0xffu;
        const uint32_t hi_s0 = (sc0 >> sh) & 0xffu;
        const uint32_t hi_m0 = (sc1 >> sh) & 0xffu;
        s0 = int((lo0 & 15u) | ((hi_s0 >> 6) << 4));
        m0 = int((lo0 >> 4) | ((hi_m0 >> 6) << 4));
        const uint32_t lo1 = (sc2 >> (sh + 8)) & 0xffu;
        const uint32_t hi_s1 = (sc0 >> (sh + 8)) & 0xffu;
        const uint32_t hi_m1 = (sc1 >> (sh + 8)) & 0xffu;
        s1 = int((lo1 & 15u) | ((hi_s1 >> 6) << 4));
        m1 = int((lo1 >> 4) | ((hi_m1 >> 6) << 4));
    }
}

// Phase 1-H5/J2: Transposed 16-token coalesced Q8ActBlock layout (640 B = 16 * 40 B).
// d_half / s_half split by even/odd token lane (half_l = 0/1) for ZERO __shfl loads.
struct Q8ActTile16 {
    float d_half[2][8];
    float s_half[2][8];
    uint4 q0[16];
    uint4 q1[16];
};

__device__ static __forceinline__ const Q8ActTile16* get_q8_tile16(
    const Q8ActTile16* x,
    size_t nblk,
    int m_tile0,
    int M
) {
    const int mt = min(m_tile0 >> 4, (M - 1) >> 4);
    return x + size_t(mt) * nblk;
}

__device__ static __forceinline__ F8 q4k_i8_leaf_m16_rp(
    const uint4* __restrict__ tile_w,
    const Q8ActTile16* __restrict__ xt,
    int nb_pairs,
    int r_start,
    int lane16,
    int half_l
) {
    F8 acc = {};
    for (int p_tot = r_start; p_tot < nb_pairs; p_tot += 32) {
        const uint4* tsb = tile_w + size_t(p_tot >> 2) * 144;
        const int pair = p_tot & 3;
        float d, dmin;
        int s0, m0, s1, m1;
        decode_q4k_hdr_u4(tsb[lane16], pair, d, dmin, s0, m0, s1, m1);
        const float dm0 = -dmin * float(m0);
        const float dm1 = -dmin * float(m1);
        const uint4 q0 = tsb[(1 + pair * 2) * 16 + lane16];
        const uint4 q1 = tsb[(2 + pair * 2) * 16 + lane16];
        const int g0 = p_tot << 1;

        {
            const uint4 aq0 = xt[g0].q0[lane16];
            const uint4 aq1 = xt[g0].q1[lane16];
            const float* adp = xt[g0].d_half[half_l];
            const float* asp = xt[g0].s_half[half_l];
            const I4 av0 = { int(aq0.x), int(aq0.y), int(aq0.z), int(aq0.w) };
            const I4 av1 = { int(aq1.x), int(aq1.y), int(aq1.z), int(aq1.w) };
            const I4 bv0 = { int(q0.x & 0x0f0f0f0fu), int(q0.y & 0x0f0f0f0fu), int(q0.z & 0x0f0f0f0fu), int(q0.w & 0x0f0f0f0fu) };
            const I4 bv1 = { int(q1.x & 0x0f0f0f0fu), int(q1.y & 0x0f0f0f0fu), int(q1.z & 0x0f0f0f0fu), int(q1.w & 0x0f0f0f0fu) };
            I8 dot0 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, av0, false, bv0, I8{}, false);
            dot0    = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, av1, false, bv1, dot0, false);
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                acc[j] = fmaf(d * adp[j], float(s0 * dot0[j]), fmaf(dm0, asp[j], acc[j]));
            }
        }
        {
            const uint4 aq0 = xt[g0 + 1].q0[lane16];
            const uint4 aq1 = xt[g0 + 1].q1[lane16];
            const float* adp = xt[g0 + 1].d_half[half_l];
            const float* asp = xt[g0 + 1].s_half[half_l];
            const I4 av0 = { int(aq0.x), int(aq0.y), int(aq0.z), int(aq0.w) };
            const I4 av1 = { int(aq1.x), int(aq1.y), int(aq1.z), int(aq1.w) };
            const I4 bv0 = { int((q0.x >> 4) & 0x0f0f0f0fu), int((q0.y >> 4) & 0x0f0f0f0fu), int((q0.z >> 4) & 0x0f0f0f0fu), int((q0.w >> 4) & 0x0f0f0f0fu) };
            const I4 bv1 = { int((q1.x >> 4) & 0x0f0f0f0fu), int((q1.y >> 4) & 0x0f0f0f0fu), int((q1.z >> 4) & 0x0f0f0f0fu), int((q1.w >> 4) & 0x0f0f0f0fu) };
            I8 dot1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, av0, false, bv0, I8{}, false);
            dot1    = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, av1, false, bv1, dot1, false);
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                acc[j] = fmaf(d * adp[j], float(s1 * dot1[j]), fmaf(dm1, asp[j], acc[j]));
            }
        }
    }
    return acc;
}

__device__ static __forceinline__ F8 q4k_i8_wave_m16_rp(
    const uint4* __restrict__ tile_w,
    const Q8ActTile16* __restrict__ xt,
    int nb_pairs,
    int wave,
    int lane16,
    int half_l
) {
    const F8 l0 = q4k_i8_leaf_m16_rp(tile_w, xt, nb_pairs, wave + 0, lane16, half_l);
    const F8 l2 = q4k_i8_leaf_m16_rp(tile_w, xt, nb_pairs, wave + 16, lane16, half_l);
    const F8 p02 = l0 + l2;
    const F8 l1 = q4k_i8_leaf_m16_rp(tile_w, xt, nb_pairs, wave + 8, lane16, half_l);
    const F8 l3 = q4k_i8_leaf_m16_rp(tile_w, xt, nb_pairs, wave + 24, lane16, half_l);
    return p02 + (l1 + l3);
}

__device__ static __forceinline__ void q4k_i8_leaf_m32_rp(
    const uint4* __restrict__ tile_w,
    const Q8ActTile16* __restrict__ xt0,
    const Q8ActTile16* __restrict__ xt1,
    int nb_pairs,
    int r_start,
    int lane16,
    int half_l,
    F8& acc0,
    F8& acc1
) {
    acc0 = {};
    acc1 = {};
    for (int p_tot = r_start; p_tot < nb_pairs; p_tot += 32) {
        const uint4* tsb = tile_w + size_t(p_tot >> 2) * 144;
        const int pair = p_tot & 3;
        float d, dmin;
        int s0, m0, s1, m1;
        decode_q4k_hdr_u4(tsb[lane16], pair, d, dmin, s0, m0, s1, m1);
        const float dm0 = -dmin * float(m0);
        const float dm1 = -dmin * float(m1);
        const uint4 q0 = tsb[(1 + pair * 2) * 16 + lane16];
        const uint4 q1 = tsb[(2 + pair * 2) * 16 + lane16];
        const int g0 = p_tot << 1;

        {
            const I4 bv0 = { int(q0.x & 0x0f0f0f0fu), int(q0.y & 0x0f0f0f0fu), int(q0.z & 0x0f0f0f0fu), int(q0.w & 0x0f0f0f0fu) };
            const I4 bv1 = { int(q1.x & 0x0f0f0f0fu), int(q1.y & 0x0f0f0f0fu), int(q1.z & 0x0f0f0f0fu), int(q1.w & 0x0f0f0f0fu) };
            {
                const uint4 aq0 = xt0[g0].q0[lane16];
                const uint4 aq1 = xt0[g0].q1[lane16];
                const float* adp = xt0[g0].d_half[half_l];
                const float* asp = xt0[g0].s_half[half_l];
                const I4 av0 = { int(aq0.x), int(aq0.y), int(aq0.z), int(aq0.w) };
                const I4 av1 = { int(aq1.x), int(aq1.y), int(aq1.z), int(aq1.w) };
                I8 dot0 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, av0, false, bv0, I8{}, false);
                dot0    = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, av1, false, bv1, dot0, false);
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    acc0[j] = fmaf(d * adp[j], float(s0 * dot0[j]), fmaf(dm0, asp[j], acc0[j]));
                }
            }
            {
                const uint4 aq0 = xt1[g0].q0[lane16];
                const uint4 aq1 = xt1[g0].q1[lane16];
                const float* adp = xt1[g0].d_half[half_l];
                const float* asp = xt1[g0].s_half[half_l];
                const I4 av0 = { int(aq0.x), int(aq0.y), int(aq0.z), int(aq0.w) };
                const I4 av1 = { int(aq1.x), int(aq1.y), int(aq1.z), int(aq1.w) };
                I8 dot0 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, av0, false, bv0, I8{}, false);
                dot0    = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, av1, false, bv1, dot0, false);
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    acc1[j] = fmaf(d * adp[j], float(s0 * dot0[j]), fmaf(dm0, asp[j], acc1[j]));
                }
            }
        }
        {
            const I4 bv0 = { int((q0.x >> 4) & 0x0f0f0f0fu), int((q0.y >> 4) & 0x0f0f0f0fu), int((q0.z >> 4) & 0x0f0f0f0fu), int((q0.w >> 4) & 0x0f0f0f0fu) };
            const I4 bv1 = { int((q1.x >> 4) & 0x0f0f0f0fu), int((q1.y >> 4) & 0x0f0f0f0fu), int((q1.z >> 4) & 0x0f0f0f0fu), int((q1.w >> 4) & 0x0f0f0f0fu) };
            {
                const uint4 aq0 = xt0[g0 + 1].q0[lane16];
                const uint4 aq1 = xt0[g0 + 1].q1[lane16];
                const float* adp = xt0[g0 + 1].d_half[half_l];
                const float* asp = xt0[g0 + 1].s_half[half_l];
                const I4 av0 = { int(aq0.x), int(aq0.y), int(aq0.z), int(aq0.w) };
                const I4 av1 = { int(aq1.x), int(aq1.y), int(aq1.z), int(aq1.w) };
                I8 dot1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, av0, false, bv0, I8{}, false);
                dot1    = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, av1, false, bv1, dot1, false);
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    acc0[j] = fmaf(d * adp[j], float(s1 * dot1[j]), fmaf(dm1, asp[j], acc0[j]));
                }
            }
            {
                const uint4 aq0 = xt1[g0 + 1].q0[lane16];
                const uint4 aq1 = xt1[g0 + 1].q1[lane16];
                const float* adp = xt1[g0 + 1].d_half[half_l];
                const float* asp = xt1[g0 + 1].s_half[half_l];
                const I4 av0 = { int(aq0.x), int(aq0.y), int(aq0.z), int(aq0.w) };
                const I4 av1 = { int(aq1.x), int(aq1.y), int(aq1.z), int(aq1.w) };
                I8 dot1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, av0, false, bv0, I8{}, false);
                dot1    = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, av1, false, bv1, dot1, false);
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    acc1[j] = fmaf(d * adp[j], float(s1 * dot1[j]), fmaf(dm1, asp[j], acc1[j]));
                }
            }
        }
    }
}

__device__ static __forceinline__ void q4k_i8_wave_m32_rp(
    const uint4* __restrict__ tile_w,
    const Q8ActTile16* __restrict__ xt0,
    const Q8ActTile16* __restrict__ xt1,
    int nb_pairs,
    int wave,
    int lane16,
    int half_l,
    F8& out0,
    F8& out1
) {
    F8 a0, a1, b0, b1;
    q4k_i8_leaf_m32_rp(tile_w, xt0, xt1, nb_pairs, wave + 0, lane16, half_l, a0, a1);
    q4k_i8_leaf_m32_rp(tile_w, xt0, xt1, nb_pairs, wave + 16, lane16, half_l, b0, b1);
    const F8 p02_0 = a0 + b0;
    const F8 p02_1 = a1 + b1;
    q4k_i8_leaf_m32_rp(tile_w, xt0, xt1, nb_pairs, wave + 8, lane16, half_l, a0, a1);
    q4k_i8_leaf_m32_rp(tile_w, xt0, xt1, nb_pairs, wave + 24, lane16, half_l, b0, b1);
    out0 = p02_0 + (a0 + b0);
    out1 = p02_1 + (a1 + b1);
}

__device__ static __forceinline__ void q4k_i8_leaf_gu_m16_rp(
    const uint4* __restrict__ tw_g,
    const uint4* __restrict__ tw_u,
    const Q8ActTile16* __restrict__ xt,
    int nb_pairs,
    int r_start,
    int lane16,
    int half_l,
    F8& acc_g,
    F8& acc_u
) {
    acc_g = {};
    acc_u = {};
    for (int p_tot = r_start; p_tot < nb_pairs; p_tot += 32) {
        const size_t sb_off = size_t(p_tot >> 2) * 144;
        const int pair = p_tot & 3;
        const uint4* tg = tw_g + sb_off;
        const uint4* tu = tw_u + sb_off;
        float dg, dming, du, dminu;
        int sg0, mg0, sg1, mg1;
        int su0, mu0, su1, mu1;
        decode_q4k_hdr_u4(tg[lane16], pair, dg, dming, sg0, mg0, sg1, mg1);
        decode_q4k_hdr_u4(tu[lane16], pair, du, dminu, su0, mu0, su1, mu1);
        const float dmg0 = -dming * float(mg0);
        const float dmg1 = -dming * float(mg1);
        const float dmu0 = -dminu * float(mu0);
        const float dmu1 = -dminu * float(mu1);
        const uint4 qg0 = tg[(1 + pair * 2) * 16 + lane16];
        const uint4 qg1 = tg[(2 + pair * 2) * 16 + lane16];
        const uint4 qu0 = tu[(1 + pair * 2) * 16 + lane16];
        const uint4 qu1 = tu[(2 + pair * 2) * 16 + lane16];
        const int g0 = p_tot << 1;

        {
            const uint4 aq0 = xt[g0].q0[lane16];
            const uint4 aq1 = xt[g0].q1[lane16];
            const float* adp = xt[g0].d_half[half_l];
            const float* asp = xt[g0].s_half[half_l];
            const I4 av0 = { int(aq0.x), int(aq0.y), int(aq0.z), int(aq0.w) };
            const I4 av1 = { int(aq1.x), int(aq1.y), int(aq1.z), int(aq1.w) };
            const I4 bvg0 = { int(qg0.x & 0x0f0f0f0fu), int(qg0.y & 0x0f0f0f0fu), int(qg0.z & 0x0f0f0f0fu), int(qg0.w & 0x0f0f0f0fu) };
            const I4 bvg1 = { int(qg1.x & 0x0f0f0f0fu), int(qg1.y & 0x0f0f0f0fu), int(qg1.z & 0x0f0f0f0fu), int(qg1.w & 0x0f0f0f0fu) };
            const I4 bvu0 = { int(qu0.x & 0x0f0f0f0fu), int(qu0.y & 0x0f0f0f0fu), int(qu0.z & 0x0f0f0f0fu), int(qu0.w & 0x0f0f0f0fu) };
            const I4 bvu1 = { int(qu1.x & 0x0f0f0f0fu), int(qu1.y & 0x0f0f0f0fu), int(qu1.z & 0x0f0f0f0fu), int(qu1.w & 0x0f0f0f0fu) };
            I8 dotg0 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, av0, false, bvg0, I8{}, false);
            dotg0    = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, av1, false, bvg1, dotg0, false);
            I8 dotu0 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, av0, false, bvu0, I8{}, false);
            dotu0    = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, av1, false, bvu1, dotu0, false);
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float ad = adp[j];
                const float as = asp[j];
                acc_g[j] = fmaf(dg * ad, float(sg0 * dotg0[j]), fmaf(dmg0, as, acc_g[j]));
                acc_u[j] = fmaf(du * ad, float(su0 * dotu0[j]), fmaf(dmu0, as, acc_u[j]));
            }
        }
        {
            const uint4 aq0 = xt[g0 + 1].q0[lane16];
            const uint4 aq1 = xt[g0 + 1].q1[lane16];
            const float* adp = xt[g0 + 1].d_half[half_l];
            const float* asp = xt[g0 + 1].s_half[half_l];
            const I4 av0 = { int(aq0.x), int(aq0.y), int(aq0.z), int(aq0.w) };
            const I4 av1 = { int(aq1.x), int(aq1.y), int(aq1.z), int(aq1.w) };
            const I4 bvg0 = { int((qg0.x >> 4) & 0x0f0f0f0fu), int((qg0.y >> 4) & 0x0f0f0f0fu), int((qg0.z >> 4) & 0x0f0f0f0fu), int((qg0.w >> 4) & 0x0f0f0f0fu) };
            const I4 bvg1 = { int((qg1.x >> 4) & 0x0f0f0f0fu), int((qg1.y >> 4) & 0x0f0f0f0fu), int((qg1.z >> 4) & 0x0f0f0f0fu), int((qg1.w >> 4) & 0x0f0f0f0fu) };
            const I4 bvu0 = { int((qu0.x >> 4) & 0x0f0f0f0fu), int((qu0.y >> 4) & 0x0f0f0f0fu), int((qu0.z >> 4) & 0x0f0f0f0fu), int((qu0.w >> 4) & 0x0f0f0f0fu) };
            const I4 bvu1 = { int((qu1.x >> 4) & 0x0f0f0f0fu), int((qu1.y >> 4) & 0x0f0f0f0fu), int((qu1.z >> 4) & 0x0f0f0f0fu), int((qu1.w >> 4) & 0x0f0f0f0fu) };
            I8 dotg1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, av0, false, bvg0, I8{}, false);
            dotg1    = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, av1, false, bvg1, dotg1, false);
            I8 dotu1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, av0, false, bvu0, I8{}, false);
            dotu1    = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, av1, false, bvu1, dotu1, false);
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float ad = adp[j];
                const float as = asp[j];
                acc_g[j] = fmaf(dg * ad, float(sg1 * dotg1[j]), fmaf(dmg1, as, acc_g[j]));
                acc_u[j] = fmaf(du * ad, float(su1 * dotu1[j]), fmaf(dmu1, as, acc_u[j]));
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(256) void mg_q4k_i8_exact_m16_rp(
    const uint4* __restrict__ w,
    const Q8ActTile16* __restrict__ x,
    float* __restrict__ y,
    int K,
    int N,
    int M
) {
    __shared__ float sh_red[8][16][16];
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int lane16 = lane & 15;
    const int half_l = lane >> 4;
    const int tile = blockIdx.x;
    const int n0 = tile * 16;
    const int m0 = blockIdx.y * 16;
    const int nb_super = K >> 8;
    const int nb_pairs = K >> 6;
    const size_t x_stride = size_t(K >> 5);
    const uint4* tile_w = w + size_t(tile) * size_t(nb_super) * 144;
    const Q8ActTile16* xt = get_q8_tile16(x, x_stride, m0, M);

    const F8 bf = q4k_i8_wave_m16_rp(tile_w, xt, nb_pairs, wave, lane16, half_l);
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        sh_red[wave][2 * j + half_l][lane16] = bf[j];
    }
    __syncthreads();
    const int lm = tid >> 4;
    const int ln = tid & 15;
    const int gm = m0 + lm;
    const int gn = n0 + ln;
    if (gm < M && gn < N) {
        y[size_t(gm) * size_t(N) + size_t(gn)] = reduce_sh8_exact(sh_red, lm, ln);
    }
}

extern "C" __global__ __launch_bounds__(256) void mg_q4k_i8_exact_m32_rp(
    const uint4* __restrict__ w,
    const Q8ActTile16* __restrict__ x,
    float* __restrict__ y,
    int K,
    int N,
    int M
) {
    __shared__ float sh0[8][16][16];
    __shared__ float sh1[8][16][16];
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int lane16 = lane & 15;
    const int half_l = lane >> 4;
    const int tile = blockIdx.x;
    const int n0 = tile * 16;
    const int m0 = blockIdx.y * 32;
    const int nb_super = K >> 8;
    const int nb_pairs = K >> 6;
    const size_t x_stride = size_t(K >> 5);
    const uint4* tile_w = w + size_t(tile) * size_t(nb_super) * 144;
    const Q8ActTile16* xt0 = get_q8_tile16(x, x_stride, m0 +  0, M);
    const Q8ActTile16* xt1 = get_q8_tile16(x, x_stride, m0 + 16, M);

    F8 b0, b1;
    q4k_i8_wave_m32_rp(tile_w, xt0, xt1, nb_pairs, wave, lane16, half_l, b0, b1);
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        sh0[wave][2 * j + half_l][lane16] = b0[j];
        sh1[wave][2 * j + half_l][lane16] = b1[j];
    }
    __syncthreads();
    const int lm = tid >> 4;
    const int ln = tid & 15;
    const int gn = n0 + ln;
    if (gn < N) {
        const int gm0 = m0 + lm;
        const int gm1 = m0 + 16 + lm;
        if (gm0 < M) y[size_t(gm0) * size_t(N) + size_t(gn)] = reduce_sh8_exact(sh0, lm, ln);
        if (gm1 < M) y[size_t(gm1) * size_t(N) + size_t(gn)] = reduce_sh8_exact(sh1, lm, ln);
    }
}

extern "C" __global__ __launch_bounds__(256) void mg_qkvg_i8_exact_m16_rp(
    const uint4* __restrict__ wq,
    const uint4* __restrict__ wg,
    const uint4* __restrict__ wk,
    const uint4* __restrict__ wv,
    const Q8ActTile16* __restrict__ x,
    float* __restrict__ yq,
    float* __restrict__ yg,
    float* __restrict__ yk,
    float* __restrict__ yv,
    int K,
    int q_dim,
    int kv_dim,
    int M
) {
    __shared__ float sh_red[8][16][16];
    const int n0_global = blockIdx.x * 16;
    const uint4* w;
    float* y;
    int n0, y_stride;
    if (n0_global < q_dim) {
        w = wq; y = yq; n0 = n0_global; y_stride = q_dim;
    } else if (n0_global < 2 * q_dim) {
        w = wg; y = yg; n0 = n0_global - q_dim; y_stride = q_dim;
    } else if (n0_global < 2 * q_dim + kv_dim) {
        w = wk; y = yk; n0 = n0_global - 2 * q_dim; y_stride = kv_dim;
    } else {
        w = wv; y = yv; n0 = n0_global - 2 * q_dim - kv_dim; y_stride = kv_dim;
    }
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int lane16 = lane & 15;
    const int half_l = lane >> 4;
    const int m0 = blockIdx.y * 16;
    const int nb_super = K >> 8;
    const int nb_pairs = K >> 6;
    const size_t x_stride = size_t(K >> 5);
    const uint4* tile_w = w + size_t(n0 >> 4) * size_t(nb_super) * 144;
    const Q8ActTile16* xt = get_q8_tile16(x, x_stride, m0, M);

    const F8 bf = q4k_i8_wave_m16_rp(tile_w, xt, nb_pairs, wave, lane16, half_l);
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        sh_red[wave][2 * j + half_l][lane16] = bf[j];
    }
    __syncthreads();
    const int lm = tid >> 4;
    const int ln = tid & 15;
    const int gm = m0 + lm;
    const int gn = n0 + ln;
    if (gm < M && gn < y_stride) {
        y[size_t(gm) * size_t(y_stride) + size_t(gn)] = reduce_sh8_exact(sh_red, lm, ln);
    }
}

extern "C" __global__ __launch_bounds__(256) void mg_qkvg_i8_exact_m32_rp(
    const uint4* __restrict__ wq,
    const uint4* __restrict__ wg,
    const uint4* __restrict__ wk,
    const uint4* __restrict__ wv,
    const Q8ActTile16* __restrict__ x,
    float* __restrict__ yq,
    float* __restrict__ yg,
    float* __restrict__ yk,
    float* __restrict__ yv,
    int K,
    int q_dim,
    int kv_dim,
    int M
) {
    __shared__ float sh0[8][16][16];
    __shared__ float sh1[8][16][16];
    const int n0_global = blockIdx.x * 16;
    const uint4* w;
    float* y;
    int n0, y_stride;
    if (n0_global < q_dim) {
        w = wq; y = yq; n0 = n0_global; y_stride = q_dim;
    } else if (n0_global < 2 * q_dim) {
        w = wg; y = yg; n0 = n0_global - q_dim; y_stride = q_dim;
    } else if (n0_global < 2 * q_dim + kv_dim) {
        w = wk; y = yk; n0 = n0_global - 2 * q_dim; y_stride = kv_dim;
    } else {
        w = wv; y = yv; n0 = n0_global - 2 * q_dim - kv_dim; y_stride = kv_dim;
    }
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int lane16 = lane & 15;
    const int half_l = lane >> 4;
    const int m0 = blockIdx.y * 32;
    const int nb_super = K >> 8;
    const int nb_pairs = K >> 6;
    const size_t x_stride = size_t(K >> 5);
    const uint4* tile_w = w + size_t(n0 >> 4) * size_t(nb_super) * 144;
    const Q8ActTile16* xt0 = get_q8_tile16(x, x_stride, m0 +  0, M);
    const Q8ActTile16* xt1 = get_q8_tile16(x, x_stride, m0 + 16, M);

    F8 b0, b1;
    q4k_i8_wave_m32_rp(tile_w, xt0, xt1, nb_pairs, wave, lane16, half_l, b0, b1);
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        sh0[wave][2 * j + half_l][lane16] = b0[j];
        sh1[wave][2 * j + half_l][lane16] = b1[j];
    }
    __syncthreads();
    const int lm = tid >> 4;
    const int ln = tid & 15;
    const int gn = n0 + ln;
    if (gn < y_stride) {
        const int gm0 = m0 + lm;
        const int gm1 = m0 + 16 + lm;
        if (gm0 < M) y[size_t(gm0) * size_t(y_stride) + size_t(gn)] = reduce_sh8_exact(sh0, lm, ln);
        if (gm1 < M) y[size_t(gm1) * size_t(y_stride) + size_t(gn)] = reduce_sh8_exact(sh1, lm, ln);
    }
}

extern "C" __global__ __launch_bounds__(256) void mg_ffn_gu_swiglu_i8_exact_m16_rp(
    const uint4* __restrict__ wg,
    const uint4* __restrict__ wu,
    const Q8ActTile16* __restrict__ x,
    float* __restrict__ out_act,
    int K,
    int N,
    int M
) {
    __shared__ float sh_g[8][16][16];
    __shared__ float sh_u[8][16][16];
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int lane16 = lane & 15;
    const int half_l = lane >> 4;
    const int tile = blockIdx.x;
    const int n0 = tile * 16;
    const int m0 = blockIdx.y * 16;
    const int nb_super = K >> 8;
    const int nb_pairs = K >> 6;
    const size_t x_stride = size_t(K >> 5);
    const size_t tile_off = size_t(tile) * size_t(nb_super) * 144;
    const Q8ActTile16* xt = get_q8_tile16(x, x_stride, m0, M);

    F8 g0, u0, g2, u2;
    q4k_i8_leaf_gu_m16_rp(wg + tile_off, wu + tile_off, xt, nb_pairs, wave + 0, lane16, half_l, g0, u0);
    q4k_i8_leaf_gu_m16_rp(wg + tile_off, wu + tile_off, xt, nb_pairs, wave + 16, lane16, half_l, g2, u2);
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        sh_g[wave][2 * j + half_l][lane16] = g0[j] + g2[j];
        sh_u[wave][2 * j + half_l][lane16] = u0[j] + u2[j];
    }
    q4k_i8_leaf_gu_m16_rp(wg + tile_off, wu + tile_off, xt, nb_pairs, wave + 8, lane16, half_l, g0, u0);
    q4k_i8_leaf_gu_m16_rp(wg + tile_off, wu + tile_off, xt, nb_pairs, wave + 24, lane16, half_l, g2, u2);
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        sh_g[wave][2 * j + half_l][lane16] += (g0[j] + g2[j]);
        sh_u[wave][2 * j + half_l][lane16] += (u0[j] + u2[j]);
    }
    __syncthreads();
    const int lm = tid >> 4;
    const int ln = tid & 15;
    const int gm = m0 + lm;
    const int gn = n0 + ln;
    if (gm < M && gn < N) {
        const float g = reduce_sh8_exact(sh_g, lm, ln);
        const float u = reduce_sh8_exact(sh_u, lm, ln);
        out_act[size_t(gm) * size_t(N) + size_t(gn)] = (g / (1.0f + expf(-g))) * u;
    }
}

extern "C" __global__ __launch_bounds__(256) void mg_ffn_gu_swiglu_i8_exact_m32_rp(
    const uint4* __restrict__ wg,
    const uint4* __restrict__ wu,
    const Q8ActTile16* __restrict__ x,
    float* __restrict__ out_act,
    int K,
    int N,
    int M
) {
    __shared__ float sh_g0[8][16][16];
    __shared__ float sh_g1[8][16][16];
    __shared__ float sh_u0[8][16][16];
    __shared__ float sh_u1[8][16][16];
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int lane16 = lane & 15;
    const int half_l = lane >> 4;
    const int tile = blockIdx.x;
    const int n0 = tile * 16;
    const int m0 = blockIdx.y * 32;
    const int nb_super = K >> 8;
    const int nb_pairs = K >> 6;
    const size_t x_stride = size_t(K >> 5);
    const size_t tile_off = size_t(tile) * size_t(nb_super) * 144;
    const Q8ActTile16* xt0 = get_q8_tile16(x, x_stride, m0 +  0, M);
    const Q8ActTile16* xt1 = get_q8_tile16(x, x_stride, m0 + 16, M);

    F8 b0, b1;
    q4k_i8_wave_m32_rp(wg + tile_off, xt0, xt1, nb_pairs, wave, lane16, half_l, b0, b1);
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        sh_g0[wave][2 * j + half_l][lane16] = b0[j];
        sh_g1[wave][2 * j + half_l][lane16] = b1[j];
    }
    q4k_i8_wave_m32_rp(wu + tile_off, xt0, xt1, nb_pairs, wave, lane16, half_l, b0, b1);
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        sh_u0[wave][2 * j + half_l][lane16] = b0[j];
        sh_u1[wave][2 * j + half_l][lane16] = b1[j];
    }
    __syncthreads();
    const int lm = tid >> 4;
    const int ln = tid & 15;
    const int gn = n0 + ln;
    if (gn < N) {
        const int gm0 = m0 + lm;
        const int gm1 = m0 + 16 + lm;
        if (gm0 < M) {
            const float g = reduce_sh8_exact(sh_g0, lm, ln);
            const float u = reduce_sh8_exact(sh_u0, lm, ln);
            out_act[size_t(gm0) * size_t(N) + size_t(gn)] = (g / (1.0f + expf(-g))) * u;
        }
        if (gm1 < M) {
            const float g = reduce_sh8_exact(sh_g1, lm, ln);
            const float u = reduce_sh8_exact(sh_u1, lm, ln);
            out_act[size_t(gm1) * size_t(N) + size_t(gn)] = (g / (1.0f + expf(-g))) * u;
        }
    }
}

// ============================================================================
// Phase 1-H4/H5: Strict 32-Leaf BM=64, BN=16 Exact INT8 WMMA (0 VGPR Spills!)
// ============================================================================

__device__ static __forceinline__ void q4k_i8_leaf_m64_rp(
    const uint4* __restrict__ tile_w,
    const Q8ActTile16* __restrict__ xt0,
    const Q8ActTile16* __restrict__ xt1,
    const Q8ActTile16* __restrict__ xt2,
    const Q8ActTile16* __restrict__ xt3,
    int nb_pairs,
    int r_start,
    int lane16,
    int half_l,
    F8& a0_out,
    F8& a1_out,
    F8& a2_out,
    F8& a3_out
) {
    a0_out = {}; a1_out = {}; a2_out = {}; a3_out = {};
    for (int p_tot = r_start; p_tot < nb_pairs; p_tot += 32) {
        const uint4* tsb = tile_w + size_t(p_tot >> 2) * 144;
        const int pair = p_tot & 3;
        float d, dmin;
        int s0, m0, s1, m1;
        decode_q4k_hdr_u4(tsb[lane16], pair, d, dmin, s0, m0, s1, m1);
        const float dm0 = -dmin * float(m0);
        const float dm1 = -dmin * float(m1);
        const uint4 q0 = tsb[(1 + pair * 2) * 16 + lane16];
        const uint4 q1 = tsb[(2 + pair * 2) * 16 + lane16];
        const int g0 = p_tot << 1;

        #define APPLY_M64_SUB(BV0, BV1, XT, GIDX, S_VAL, DM_VAL, ACC) do { \
            const uint4 aq0 = (XT)[GIDX].q0[lane16]; \
            const uint4 aq1 = (XT)[GIDX].q1[lane16]; \
            const float* adp = (XT)[GIDX].d_half[half_l]; \
            const float* asp = (XT)[GIDX].s_half[half_l]; \
            const I4 av0 = { int(aq0.x), int(aq0.y), int(aq0.z), int(aq0.w) }; \
            const I4 av1 = { int(aq1.x), int(aq1.y), int(aq1.z), int(aq1.w) }; \
            I8 dt = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, av0, false, (BV0), I8{}, false); \
            dt    = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, av1, false, (BV1), dt, false); \
            _Pragma("unroll") \
            for (int j = 0; j < 8; ++j) { \
                (ACC)[j] = fmaf(d * adp[j], float((S_VAL) * dt[j]), fmaf((DM_VAL), asp[j], (ACC)[j])); \
            } \
            __builtin_amdgcn_sched_barrier(0); \
        } while (0)

        {
            const I4 bv0 = { int(q0.x & 0x0f0f0f0fu), int(q0.y & 0x0f0f0f0fu), int(q0.z & 0x0f0f0f0fu), int(q0.w & 0x0f0f0f0fu) };
            const I4 bv1 = { int(q1.x & 0x0f0f0f0fu), int(q1.y & 0x0f0f0f0fu), int(q1.z & 0x0f0f0f0fu), int(q1.w & 0x0f0f0f0fu) };
            APPLY_M64_SUB(bv0, bv1, xt0, g0, s0, dm0, a0_out);
            APPLY_M64_SUB(bv0, bv1, xt1, g0, s0, dm0, a1_out);
            APPLY_M64_SUB(bv0, bv1, xt2, g0, s0, dm0, a2_out);
            APPLY_M64_SUB(bv0, bv1, xt3, g0, s0, dm0, a3_out);
        }
        {
            const I4 bv0 = { int((q0.x >> 4) & 0x0f0f0f0fu), int((q0.y >> 4) & 0x0f0f0f0fu), int((q0.z >> 4) & 0x0f0f0f0fu), int((q0.w >> 4) & 0x0f0f0f0fu) };
            const I4 bv1 = { int((q1.x >> 4) & 0x0f0f0f0fu), int((q1.y >> 4) & 0x0f0f0f0fu), int((q1.z >> 4) & 0x0f0f0f0fu), int((q1.w >> 4) & 0x0f0f0f0fu) };
            APPLY_M64_SUB(bv0, bv1, xt0, g0 + 1, s1, dm1, a0_out);
            APPLY_M64_SUB(bv0, bv1, xt1, g0 + 1, s1, dm1, a1_out);
            APPLY_M64_SUB(bv0, bv1, xt2, g0 + 1, s1, dm1, a2_out);
            APPLY_M64_SUB(bv0, bv1, xt3, g0 + 1, s1, dm1, a3_out);
        }
        #undef APPLY_M64_SUB
    }
}

// Exact 32-leaf binary tree (l0 + l2) + (l1 + l3) in 32 KB LDS + registers (0 VGPR spills, max_abs=0.0!)
__device__ static __forceinline__ void q4k_i8_m64_32leaf_into_sh(
    const uint4* __restrict__ tile_w,
    const Q8ActTile16* __restrict__ xt0,
    const Q8ActTile16* __restrict__ xt1,
    const Q8ActTile16* __restrict__ xt2,
    const Q8ActTile16* __restrict__ xt3,
    int nb_pairs,
    int wave,
    int lane16,
    int half_l,
    float sh[4][8][16][16],
    float sh_tmp[4][8][16][16]
) {
    F8 b0, b1, b2, b3;
    q4k_i8_leaf_m64_rp(tile_w, xt0, xt1, xt2, xt3, nb_pairs, wave + 0, lane16, half_l, b0, b1, b2, b3);
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int row_m = 2 * j + half_l;
        sh[0][wave][row_m][lane16] = b0[j];
        sh[1][wave][row_m][lane16] = b1[j];
        sh[2][wave][row_m][lane16] = b2[j];
        sh[3][wave][row_m][lane16] = b3[j];
    }
    q4k_i8_leaf_m64_rp(tile_w, xt0, xt1, xt2, xt3, nb_pairs, wave + 16, lane16, half_l, b0, b1, b2, b3);
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int row_m = 2 * j + half_l;
        sh[0][wave][row_m][lane16] += b0[j];
        sh[1][wave][row_m][lane16] += b1[j];
        sh[2][wave][row_m][lane16] += b2[j];
        sh[3][wave][row_m][lane16] += b3[j];
    }
    q4k_i8_leaf_m64_rp(tile_w, xt0, xt1, xt2, xt3, nb_pairs, wave + 8, lane16, half_l, b0, b1, b2, b3);
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int row_m = 2 * j + half_l;
        sh_tmp[0][wave][row_m][lane16] = b0[j];
        sh_tmp[1][wave][row_m][lane16] = b1[j];
        sh_tmp[2][wave][row_m][lane16] = b2[j];
        sh_tmp[3][wave][row_m][lane16] = b3[j];
    }
    q4k_i8_leaf_m64_rp(tile_w, xt0, xt1, xt2, xt3, nb_pairs, wave + 24, lane16, half_l, b0, b1, b2, b3);
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int row_m = 2 * j + half_l;
        sh[0][wave][row_m][lane16] += (sh_tmp[0][wave][row_m][lane16] + b0[j]);
        sh[1][wave][row_m][lane16] += (sh_tmp[1][wave][row_m][lane16] + b1[j]);
        sh[2][wave][row_m][lane16] += (sh_tmp[2][wave][row_m][lane16] + b2[j]);
        sh[3][wave][row_m][lane16] += (sh_tmp[3][wave][row_m][lane16] + b3[j]);
    }
}

__device__ static __forceinline__ void swizzle_2d_l2(int& tile, int& m_blk) {
    const int n_tiles = gridDim.x;
    const int m_tiles = gridDim.y;
    const int lin = blockIdx.y * n_tiles + blockIdx.x;
    const int grp = 8;
    const int tiles_per_grp = grp * m_tiles;
    const int g_idx = lin / tiles_per_grp;
    const int rem = lin - g_idx * tiles_per_grp;
    const int cur_grp = min(grp, n_tiles - g_idx * grp);
    tile = g_idx * grp + (rem % cur_grp);
    m_blk = rem / cur_grp;
}

// Grid: (N / 16, (M + 63) / 64, 1), Block: (256, 1, 1)
extern "C" __global__ __launch_bounds__(256) void mg_q4k_i8_exact_m64_rp(
    const uint4* __restrict__ w,
    const Q8ActTile16* __restrict__ x,
    float* __restrict__ y,
    int K,
    int N,
    int M
) {
    __shared__ float sh[4][8][16][16];
    __shared__ float sh_tmp[4][8][16][16];
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int lane16 = lane & 15;
    const int half_l = lane >> 4;
    int tile, m_blk;
    swizzle_2d_l2(tile, m_blk);
    const int n0 = tile * 16;
    const int m0 = m_blk * 64;
    const int nb_super = K >> 8;
    const int nb_pairs = K >> 6;
    const size_t x_stride = size_t(K >> 5);
    const uint4* tile_w = w + size_t(tile) * size_t(nb_super) * 144;
    const Q8ActTile16* xt0 = get_q8_tile16(x, x_stride, m0 +  0, M);
    const Q8ActTile16* xt1 = get_q8_tile16(x, x_stride, m0 + 16, M);
    const Q8ActTile16* xt2 = get_q8_tile16(x, x_stride, m0 + 32, M);
    const Q8ActTile16* xt3 = get_q8_tile16(x, x_stride, m0 + 48, M);

    q4k_i8_m64_32leaf_into_sh(tile_w, xt0, xt1, xt2, xt3, nb_pairs, wave, lane16, half_l, sh, sh_tmp);
    __syncthreads();

    const int lm = tid >> 4;
    const int ln = tid & 15;
    const int gn = n0 + ln;
    if (gn < N) {
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            const int gm = m0 + s * 16 + lm;
            if (gm < M) {
                y[size_t(gm) * size_t(N) + size_t(gn)] = reduce_sh8_exact(sh[s], lm, ln);
            }
        }
    }
}

// Grid: ((2*q_dim + 2*kv_dim) / 16, (M + 63) / 64, 1), Block: (256, 1, 1)
extern "C" __global__ __launch_bounds__(256) void mg_qkvg_i8_exact_m64_rp(
    const uint4* __restrict__ wq,
    const uint4* __restrict__ wg,
    const uint4* __restrict__ wk,
    const uint4* __restrict__ wv,
    const Q8ActTile16* __restrict__ x,
    float* __restrict__ yq,
    float* __restrict__ yg,
    float* __restrict__ yk,
    float* __restrict__ yv,
    int K,
    int q_dim,
    int kv_dim,
    int M
) {
    __shared__ float sh0[8][16][16];
    __shared__ float sh1[8][16][16];
    int tile_g, m_blk;
    swizzle_2d_l2(tile_g, m_blk);
    const int n0_global = tile_g * 16;
    const uint4* w;
    float* y;
    int n0, y_stride;
    if (n0_global < q_dim) {
        w = wq; y = yq; n0 = n0_global; y_stride = q_dim;
    } else if (n0_global < 2 * q_dim) {
        w = wg; y = yg; n0 = n0_global - q_dim; y_stride = q_dim;
    } else if (n0_global < 2 * q_dim + kv_dim) {
        w = wk; y = yk; n0 = n0_global - 2 * q_dim; y_stride = kv_dim;
    } else {
        w = wv; y = yv; n0 = n0_global - 2 * q_dim - kv_dim; y_stride = kv_dim;
    }
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int lane16 = lane & 15;
    const int half_l = lane >> 4;
    const int m0 = m_blk * 64;
    const int nb_super = K >> 8;
    const int nb_pairs = K >> 6;
    const size_t x_stride = size_t(K >> 5);
    const uint4* tile_w = w + size_t(n0 >> 4) * size_t(nb_super) * 144;
    const int lm = tid >> 4;
    const int ln = tid & 15;
    const int gn = n0 + ln;

    #pragma nounroll
    for (int half_m = 0; half_m < 2; ++half_m) {
        const int mh = m0 + half_m * 32;
        if (mh >= M) break;
        const Q8ActTile16* xt0 = get_q8_tile16(x, x_stride, mh +  0, M);
        const Q8ActTile16* xt1 = get_q8_tile16(x, x_stride, mh + 16, M);
        F8 b0, b1;
        q4k_i8_wave_m32_rp(tile_w, xt0, xt1, nb_pairs, wave, lane16, half_l, b0, b1);
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            sh0[wave][2 * j + half_l][lane16] = b0[j];
            sh1[wave][2 * j + half_l][lane16] = b1[j];
        }
        __syncthreads();
        if (gn < y_stride) {
            const int gm0 = mh + lm;
            const int gm1 = mh + 16 + lm;
            if (gm0 < M) y[size_t(gm0) * size_t(y_stride) + size_t(gn)] = reduce_sh8_exact(sh0, lm, ln);
            if (gm1 < M) y[size_t(gm1) * size_t(y_stride) + size_t(gn)] = reduce_sh8_exact(sh1, lm, ln);
        }
        __syncthreads();
    }
}

// Grid: (N / 16, (M + 63) / 64, 1), Block: (256, 1, 1)
extern "C" __global__ __launch_bounds__(256) void mg_ffn_gu_swiglu_i8_exact_m64_rp(
    const uint4* __restrict__ wg,
    const uint4* __restrict__ wu,
    const Q8ActTile16* __restrict__ x,
    float* __restrict__ out_act,
    int K,
    int N,
    int M
) {
    __shared__ float sh_g[4][8][16][16];
    __shared__ float sh_tmp[4][8][16][16];
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int lane16 = lane & 15;
    const int half_l = lane >> 4;
    int tile, m_blk;
    swizzle_2d_l2(tile, m_blk);
    const int n0 = tile * 16;
    const int m0 = m_blk * 64;
    const int nb_super = K >> 8;
    const int nb_pairs = K >> 6;
    const size_t x_stride = size_t(K >> 5);
    const size_t tile_off = size_t(tile) * size_t(nb_super) * 144;
    const Q8ActTile16* xt0 = get_q8_tile16(x, x_stride, m0 +  0, M);
    const Q8ActTile16* xt1 = get_q8_tile16(x, x_stride, m0 + 16, M);
    const Q8ActTile16* xt2 = get_q8_tile16(x, x_stride, m0 + 32, M);
    const Q8ActTile16* xt3 = get_q8_tile16(x, x_stride, m0 + 48, M);

    q4k_i8_m64_32leaf_into_sh(wg + tile_off, xt0, xt1, xt2, xt3, nb_pairs, wave, lane16, half_l, sh_g, sh_tmp);
    __syncthreads();

    const int lm = tid >> 4;
    const int ln = tid & 15;
    float g_val[4];
    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        const float g = reduce_sh8_exact(sh_g[s], lm, ln);
        g_val[s] = g / (1.0f + expf(-g));
    }
    __syncthreads();

    q4k_i8_m64_32leaf_into_sh(wu + tile_off, xt0, xt1, xt2, xt3, nb_pairs, wave, lane16, half_l, sh_g, sh_tmp);
    __syncthreads();

    const int gn = n0 + ln;
    if (gn < N) {
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            const int gm = m0 + s * 16 + lm;
            if (gm < M) {
                const float u = reduce_sh8_exact(sh_g[s], lm, ln);
                out_act[size_t(gm) * size_t(N) + size_t(gn)] = g_val[s] * u;
            }
        }
    }
}

// Phase 1-H4: Fused Draft Q+K+V Exact 32-Leaf INT8 WMMA on 16-row Repacked Weights (M <= 16).
// Grid: ((q_dim + 2*kv_dim) / 16, 1, 1), Block: (256, 1, 1)
extern "C" __global__ __launch_bounds__(256) void mg_qkv_i8_exact_m16_rp(
    const uint4* __restrict__ wq,
    const uint4* __restrict__ wk,
    const uint4* __restrict__ wv,
    const Q8ActTile16* __restrict__ x,
    float* __restrict__ yq,
    float* __restrict__ yk,
    float* __restrict__ yv,
    int K,
    int q_dim,
    int kv_dim,
    int M
) {
    __shared__ float sh_red[8][16][16];
    const int n0_global = blockIdx.x * 16;
    const uint4* w;
    float* y;
    int n0, y_stride;
    if (n0_global < q_dim) {
        w = wq; y = yq; n0 = n0_global; y_stride = q_dim;
    } else if (n0_global < q_dim + kv_dim) {
        w = wk; y = yk; n0 = n0_global - q_dim; y_stride = kv_dim;
    } else {
        w = wv; y = yv; n0 = n0_global - q_dim - kv_dim; y_stride = kv_dim;
    }
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int lane16 = lane & 15;
    const int half_l = lane >> 4;
    const int nb_super = K >> 8;
    const int nb_pairs = K >> 6;
    const size_t x_stride = size_t(K >> 5);
    const uint4* tile_w = w + size_t(n0 >> 4) * size_t(nb_super) * 144;
    const Q8ActTile16* xt = get_q8_tile16(x, x_stride, 0, M);

    const F8 bf = q4k_i8_wave_m16_rp(tile_w, xt, nb_pairs, wave, lane16, half_l);
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        sh_red[wave][2 * j + half_l][lane16] = bf[j];
    }
    __syncthreads();
    const int lm = tid >> 4;
    const int ln = tid & 15;
    const int gn = n0 + ln;
    if (lm < M && gn < y_stride) {
        y[size_t(lm) * size_t(y_stride) + size_t(gn)] = reduce_sh8_exact(sh_red, lm, ln);
    }
}

// ============================================================================
// Phase 1-I2: Strict 32-Leaf BM=32, BN=32 & Fused Gate+Up Exact INT8 WMMA
// - Reuses Q8ActTile16 loads and __shfl(ad, as) across 2 N-tiles (2x fewer act loads/shuffles)
// - Fuses FFN Gate + Up into a SINGLE pass over xt0, xt1 (eliminates 2nd activation scan)
// - 100% bit-exact 32-leaf binary tree (max_abs = 0.0, exact_bytes = True)
// ============================================================================

__device__ static __forceinline__ void q4k_i8_leaf_m32n32_rp(
    const uint4* __restrict__ tile_w0,
    const uint4* __restrict__ tile_w1,
    const Q8ActTile16* __restrict__ xt0,
    const Q8ActTile16* __restrict__ xt1,
    int nb_pairs,
    int r_start,
    int lane16,
    int half_l,
    F8& a00,
    F8& a01,
    F8& a10,
    F8& a11
) {
    a00 = {}; a01 = {}; a10 = {}; a11 = {};
    for (int p_tot = r_start; p_tot < nb_pairs; p_tot += 32) {
        const size_t sb_off = size_t(p_tot >> 2) * 144;
        const uint4* tsb0 = tile_w0 + sb_off;
        const uint4* tsb1 = tile_w1 + sb_off;
        const int pair = p_tot & 3;
        float d0, dmin0, d1, dmin1;
        int s0_0, m0_0, s0_1, m0_1;
        int s1_0, m1_0, s1_1, m1_1;
        decode_q4k_hdr_u4(tsb0[lane16], pair, d0, dmin0, s0_0, m0_0, s0_1, m0_1);
        decode_q4k_hdr_u4(tsb1[lane16], pair, d1, dmin1, s1_0, m1_0, s1_1, m1_1);
        const float dm0_0 = -dmin0 * float(m0_0);
        const float dm0_1 = -dmin0 * float(m0_1);
        const float dm1_0 = -dmin1 * float(m1_0);
        const float dm1_1 = -dmin1 * float(m1_1);
        const uint4 q0_0 = tsb0[(1 + pair * 2) * 16 + lane16];
        const uint4 q0_1 = tsb0[(2 + pair * 2) * 16 + lane16];
        const uint4 q1_0 = tsb1[(1 + pair * 2) * 16 + lane16];
        const uint4 q1_1 = tsb1[(2 + pair * 2) * 16 + lane16];
        const int g0 = p_tot << 1;

        #define APPLY_M32N32_SUB(BV00, BV01, BV10, BV11, XT, GIDX, S0V, DM0V, S1V, DM1V, ACC0, ACC1) do { \
            const uint4 aq0 = (XT)[GIDX].q0[lane16]; \
            const uint4 aq1 = (XT)[GIDX].q1[lane16]; \
            const float* adp = (XT)[GIDX].d_half[half_l]; \
            const float* asp = (XT)[GIDX].s_half[half_l]; \
            const I4 av0 = { int(aq0.x), int(aq0.y), int(aq0.z), int(aq0.w) }; \
            const I4 av1 = { int(aq1.x), int(aq1.y), int(aq1.z), int(aq1.w) }; \
            I8 dt0 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, av0, false, (BV00), I8{}, false); \
            dt0    = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, av1, false, (BV01), dt0, false); \
            I8 dt1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, av0, false, (BV10), I8{}, false); \
            dt1    = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, av1, false, (BV11), dt1, false); \
            _Pragma("unroll") \
            for (int j = 0; j < 8; ++j) { \
                const float ad = adp[j]; \
                const float as = asp[j]; \
                (ACC0)[j] = fmaf(d0 * ad, float((S0V) * dt0[j]), fmaf((DM0V), as, (ACC0)[j])); \
                (ACC1)[j] = fmaf(d1 * ad, float((S1V) * dt1[j]), fmaf((DM1V), as, (ACC1)[j])); \
            } \
            __builtin_amdgcn_sched_barrier(0); \
        } while (0)

        {
            const I4 bv00 = { int(q0_0.x & 0x0f0f0f0fu), int(q0_0.y & 0x0f0f0f0fu), int(q0_0.z & 0x0f0f0f0fu), int(q0_0.w & 0x0f0f0f0fu) };
            const I4 bv01 = { int(q0_1.x & 0x0f0f0f0fu), int(q0_1.y & 0x0f0f0f0fu), int(q0_1.z & 0x0f0f0f0fu), int(q0_1.w & 0x0f0f0f0fu) };
            const I4 bv10 = { int(q1_0.x & 0x0f0f0f0fu), int(q1_0.y & 0x0f0f0f0fu), int(q1_0.z & 0x0f0f0f0fu), int(q1_0.w & 0x0f0f0f0fu) };
            const I4 bv11 = { int(q1_1.x & 0x0f0f0f0fu), int(q1_1.y & 0x0f0f0f0fu), int(q1_1.z & 0x0f0f0f0fu), int(q1_1.w & 0x0f0f0f0fu) };
            APPLY_M32N32_SUB(bv00, bv01, bv10, bv11, xt0, g0, s0_0, dm0_0, s1_0, dm1_0, a00, a01);
            APPLY_M32N32_SUB(bv00, bv01, bv10, bv11, xt1, g0, s0_0, dm0_0, s1_0, dm1_0, a10, a11);
        }
        {
            const I4 bv00 = { int((q0_0.x >> 4) & 0x0f0f0f0fu), int((q0_0.y >> 4) & 0x0f0f0f0fu), int((q0_0.z >> 4) & 0x0f0f0f0fu), int((q0_0.w >> 4) & 0x0f0f0f0fu) };
            const I4 bv01 = { int((q0_1.x >> 4) & 0x0f0f0f0fu), int((q0_1.y >> 4) & 0x0f0f0f0fu), int((q0_1.z >> 4) & 0x0f0f0f0fu), int((q0_1.w >> 4) & 0x0f0f0f0fu) };
            const I4 bv10 = { int((q1_0.x >> 4) & 0x0f0f0f0fu), int((q1_0.y >> 4) & 0x0f0f0f0fu), int((q1_0.z >> 4) & 0x0f0f0f0fu), int((q1_0.w >> 4) & 0x0f0f0f0fu) };
            const I4 bv11 = { int((q1_1.x >> 4) & 0x0f0f0f0fu), int((q1_1.y >> 4) & 0x0f0f0f0fu), int((q1_1.z >> 4) & 0x0f0f0f0fu), int((q1_1.w >> 4) & 0x0f0f0f0fu) };
            APPLY_M32N32_SUB(bv00, bv01, bv10, bv11, xt0, g0 + 1, s0_1, dm0_1, s1_1, dm1_1, a00, a01);
            APPLY_M32N32_SUB(bv00, bv01, bv10, bv11, xt1, g0 + 1, s0_1, dm0_1, s1_1, dm1_1, a10, a11);
        }
        #undef APPLY_M32N32_SUB
    }
}

__device__ static __forceinline__ void q4k_i8_m32n32_32leaf_into_sh(
    const uint4* __restrict__ tile_w0,
    const uint4* __restrict__ tile_w1,
    const Q8ActTile16* __restrict__ xt0,
    const Q8ActTile16* __restrict__ xt1,
    int nb_pairs,
    int wave,
    int lane16,
    int half_l,
    float sh[4][8][16][16]
) {
    F8 b00, b01, b10, b11;
    q4k_i8_leaf_m32n32_rp(tile_w0, tile_w1, xt0, xt1, nb_pairs, wave + 0, lane16, half_l, b00, b01, b10, b11);
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int row_m = 2 * j + half_l;
        sh[0][wave][row_m][lane16] = b00[j];
        sh[1][wave][row_m][lane16] = b01[j];
        sh[2][wave][row_m][lane16] = b10[j];
        sh[3][wave][row_m][lane16] = b11[j];
    }
    q4k_i8_leaf_m32n32_rp(tile_w0, tile_w1, xt0, xt1, nb_pairs, wave + 16, lane16, half_l, b00, b01, b10, b11);
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int row_m = 2 * j + half_l;
        sh[0][wave][row_m][lane16] += b00[j];
        sh[1][wave][row_m][lane16] += b01[j];
        sh[2][wave][row_m][lane16] += b10[j];
        sh[3][wave][row_m][lane16] += b11[j];
    }
    F8 c00, c01, c10, c11;
    q4k_i8_leaf_m32n32_rp(tile_w0, tile_w1, xt0, xt1, nb_pairs, wave + 8, lane16, half_l, c00, c01, c10, c11);
    q4k_i8_leaf_m32n32_rp(tile_w0, tile_w1, xt0, xt1, nb_pairs, wave + 24, lane16, half_l, b00, b01, b10, b11);
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int row_m = 2 * j + half_l;
        sh[0][wave][row_m][lane16] += (c00[j] + b00[j]);
        sh[1][wave][row_m][lane16] += (c01[j] + b01[j]);
        sh[2][wave][row_m][lane16] += (c10[j] + b10[j]);
        sh[3][wave][row_m][lane16] += (c11[j] + b11[j]);
    }
}

// Grid: ((N + 31) / 32, (M + 31) / 32, 1), Block: (256, 1, 1)
extern "C" __global__ __launch_bounds__(256) void mg_q4k_i8_exact_m32n32_rp(
    const uint4* __restrict__ w,
    const Q8ActTile16* __restrict__ x,
    float* __restrict__ y,
    int K,
    int N,
    int M
) {
    __shared__ float sh[4][8][16][16];
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int lane16 = lane & 15;
    const int half_l = lane >> 4;
    int tile_pair, m_blk;
    swizzle_2d_l2(tile_pair, m_blk);
    const int n_tiles16 = (N + 15) >> 4;
    const int tile0 = tile_pair * 2;
    const int tile1 = min(tile0 + 1, n_tiles16 - 1);
    const int n0 = tile0 * 16;
    const int n1 = (tile0 + 1) * 16;
    const int m0 = m_blk * 32;
    const int nb_super = K >> 8;
    const int nb_pairs = K >> 6;
    const size_t x_stride = size_t(K >> 5);
    const uint4* tile_w0 = w + size_t(tile0) * size_t(nb_super) * 144;
    const uint4* tile_w1 = w + size_t(tile1) * size_t(nb_super) * 144;
    const Q8ActTile16* xt0 = get_q8_tile16(x, x_stride, m0 +  0, M);
    const Q8ActTile16* xt1 = get_q8_tile16(x, x_stride, m0 + 16, M);

    q4k_i8_m32n32_32leaf_into_sh(tile_w0, tile_w1, xt0, xt1, nb_pairs, wave, lane16, half_l, sh);
    __syncthreads();

    const int lm = tid >> 4;
    const int ln = tid & 15;
    const int gm0 = m0 + lm;
    const int gm1 = m0 + 16 + lm;
    const int gn0 = n0 + ln;
    const int gn1 = n1 + ln;
    if (gm0 < M) {
        if (gn0 < N) y[size_t(gm0) * size_t(N) + size_t(gn0)] = reduce_sh8_exact(sh[0], lm, ln);
        if (gn1 < N) y[size_t(gm0) * size_t(N) + size_t(gn1)] = reduce_sh8_exact(sh[1], lm, ln);
    }
    if (gm1 < M) {
        if (gn0 < N) y[size_t(gm1) * size_t(N) + size_t(gn0)] = reduce_sh8_exact(sh[2], lm, ln);
        if (gn1 < N) y[size_t(gm1) * size_t(N) + size_t(gn1)] = reduce_sh8_exact(sh[3], lm, ln);
    }
}

// Grid: ((2*q_dim + 2*kv_dim) / 32, (M + 31) / 32, 1), Block: (256, 1, 1)
extern "C" __global__ __launch_bounds__(256) void mg_qkvg_i8_exact_m32n32_rp(
    const uint4* __restrict__ wq,
    const uint4* __restrict__ wg,
    const uint4* __restrict__ wk,
    const uint4* __restrict__ wv,
    const Q8ActTile16* __restrict__ x,
    float* __restrict__ yq,
    float* __restrict__ yg,
    float* __restrict__ yk,
    float* __restrict__ yv,
    int K,
    int q_dim,
    int kv_dim,
    int M
) {
    __shared__ float sh[4][8][16][16];
    int tile_pair, m_blk;
    swizzle_2d_l2(tile_pair, m_blk);
    const int n0_global = tile_pair * 32;
    const uint4* w;
    float* y;
    int n0, y_stride;
    if (n0_global < q_dim) {
        w = wq; y = yq; n0 = n0_global; y_stride = q_dim;
    } else if (n0_global < 2 * q_dim) {
        w = wg; y = yg; n0 = n0_global - q_dim; y_stride = q_dim;
    } else if (n0_global < 2 * q_dim + kv_dim) {
        w = wk; y = yk; n0 = n0_global - 2 * q_dim; y_stride = kv_dim;
    } else {
        w = wv; y = yv; n0 = n0_global - 2 * q_dim - kv_dim; y_stride = kv_dim;
    }
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int lane16 = lane & 15;
    const int half_l = lane >> 4;
    const int m0 = m_blk * 32;
    const int nb_super = K >> 8;
    const int nb_pairs = K >> 6;
    const size_t x_stride = size_t(K >> 5);
    const int tile0 = n0 >> 4;
    const uint4* tile_w0 = w + size_t(tile0) * size_t(nb_super) * 144;
    const uint4* tile_w1 = w + size_t(tile0 + 1) * size_t(nb_super) * 144;
    const Q8ActTile16* xt0 = get_q8_tile16(x, x_stride, m0 +  0, M);
    const Q8ActTile16* xt1 = get_q8_tile16(x, x_stride, m0 + 16, M);

    q4k_i8_m32n32_32leaf_into_sh(tile_w0, tile_w1, xt0, xt1, nb_pairs, wave, lane16, half_l, sh);
    __syncthreads();

    const int lm = tid >> 4;
    const int ln = tid & 15;
    const int gm0 = m0 + lm;
    const int gm1 = m0 + 16 + lm;
    const int gn0 = n0 + ln;
    const int gn1 = n0 + 16 + ln;
    if (gm0 < M) {
        if (gn0 < y_stride) y[size_t(gm0) * size_t(y_stride) + size_t(gn0)] = reduce_sh8_exact(sh[0], lm, ln);
        if (gn1 < y_stride) y[size_t(gm0) * size_t(y_stride) + size_t(gn1)] = reduce_sh8_exact(sh[1], lm, ln);
    }
    if (gm1 < M) {
        if (gn0 < y_stride) y[size_t(gm1) * size_t(y_stride) + size_t(gn0)] = reduce_sh8_exact(sh[2], lm, ln);
        if (gn1 < y_stride) y[size_t(gm1) * size_t(y_stride) + size_t(gn1)] = reduce_sh8_exact(sh[3], lm, ln);
    }
}

// Grid: ((N + 15) / 16, (M + 31) / 32, 1), Block: (256, 1, 1)
extern "C" __global__ __launch_bounds__(256) void mg_ffn_gu_swiglu_i8_exact_m32_fused_rp(
    const uint4* __restrict__ wg,
    const uint4* __restrict__ wu,
    const Q8ActTile16* __restrict__ x,
    float* __restrict__ out_act,
    int K,
    int N,
    int M
) {
    __shared__ float sh[4][8][16][16];
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int lane16 = lane & 15;
    const int half_l = lane >> 4;
    int tile, m_blk;
    swizzle_2d_l2(tile, m_blk);
    const int n0 = tile * 16;
    const int m0 = m_blk * 32;
    const int nb_super = K >> 8;
    const int nb_pairs = K >> 6;
    const size_t x_stride = size_t(K >> 5);
    const size_t tile_off = size_t(tile) * size_t(nb_super) * 144;
    const Q8ActTile16* xt0 = get_q8_tile16(x, x_stride, m0 +  0, M);
    const Q8ActTile16* xt1 = get_q8_tile16(x, x_stride, m0 + 16, M);

    q4k_i8_m32n32_32leaf_into_sh(wg + tile_off, wu + tile_off, xt0, xt1, nb_pairs, wave, lane16, half_l, sh);
    __syncthreads();

    const int lm = tid >> 4;
    const int ln = tid & 15;
    const int gn = n0 + ln;
    if (gn < N) {
        const int gm0 = m0 + lm;
        const int gm1 = m0 + 16 + lm;
        if (gm0 < M) {
            const float g = reduce_sh8_exact(sh[0], lm, ln);
            const float u = reduce_sh8_exact(sh[1], lm, ln);
            out_act[size_t(gm0) * size_t(N) + size_t(gn)] = (g / (1.0f + expf(-g))) * u;
        }
        if (gm1 < M) {
            const float g = reduce_sh8_exact(sh[2], lm, ln);
            const float u = reduce_sh8_exact(sh[3], lm, ln);
            out_act[size_t(gm1) * size_t(N) + size_t(gn)] = (g / (1.0f + expf(-g))) * u;
        }
    }
}

// Phase 1-J4b: Coalesced 16-row Repacked Q4_K -> FP16 Dequantizer (enables MUSE_WMMA=1 + MUSE_REPACK=1 together).
// Grid: (cur_n / 16, K / 256, 1), Block: (128, 1, 1)
extern "C" __global__ __launch_bounds__(128) void mg_dequant_q4k_rp_f16(
    const uint4* __restrict__ w_rp,
    H* __restrict__ out_f16,
    int K,
    int first_row,
    int cur_n
) {
    const int tid = threadIdx.x;
    const int r = tid & 15;       // 0..15 row inside 16-row tile
    const int pair = (tid >> 4) & 3; // 0..3
    const int hi = tid >> 6;      // 0: low nibble (0..31), 1: high nibble (32..63)
    const int tile_local = blockIdx.x;
    const int local_row = tile_local * 16 + r;
    if (local_row >= cur_n) return;
    const int tile_global = (first_row >> 4) + tile_local;
    const int sb = blockIdx.y;
    const int nb_super = K >> 8;
    const uint4* tsb = w_rp + (size_t(tile_global) * size_t(nb_super) + size_t(sb)) * 144;
    float d, dmin;
    int s0, m0, s1, m1;
    decode_q4k_hdr_u4(tsb[r], pair, d, dmin, s0, m0, s1, m1);
    const uint4 q0 = tsb[(1 + pair * 2) * 16 + r];
    const uint4 q1 = tsb[(2 + pair * 2) * 16 + r];
    const float ds = d * float(hi ? s1 : s0);
    const float dm = -dmin * float(hi ? m1 : m0);
    const __half2 hds = __float2half2_rn(ds);
    const __half2 hdm = __float2half2_rn(dm);
    const Frag f0 = hi ? unpack_q4k_hi(q0, hds, hdm) : unpack_q4k_lo(q0, hds, hdm);
    const Frag f1 = hi ? unpack_q4k_hi(q1, hds, hdm) : unpack_q4k_lo(q1, hds, hdm);
    const int col0 = sb * 256 + pair * 64 + hi * 32;
    uint4* dst = reinterpret_cast<uint4*>(out_f16 + size_t(local_row) * size_t(K) + size_t(col0));
    const uint4* p0 = reinterpret_cast<const uint4*>(&f0);
    const uint4* p1 = reinterpret_cast<const uint4*>(&f1);
    dst[0] = p0[0];
    dst[1] = p0[1];
    dst[2] = p1[0];
    dst[3] = p1[1];
}

// ============================================================================
// Phase 26-C (Priority 3): Supercharged Zero-Barrier 0-Bit Exact INT8 WMMA (v3)
// - Preserves zero-barrier 8-wave Split-K exact 32-leaf architecture (ZERO
//   s_barrier / buffer_gl0_inv inside the K-loop, 32 KB LDS = 2 WGs/CU!)
// - Full-rate RDNA3 __mul24(s, dt[j]) eliminates ALL 256 quarter-rate
//   v_mul_lo_u32 ops (4x faster scale multiply; |s*dt| <= 3.84M < 2^23 - 1)
// - Materializes d0/d1 once in FP32 to eliminate ALL 272 single-issue
//   v_fma_mix_f32 ops and unlock v_dual_mul_f32 + v_dual_fmac_f32 (2x VALU!)
// - Vectorized float4 (global_load_b128) loads for d_half / s_half (4x fewer
//   load ops) + wave-uniform constant pair_c + pointer-stepping (eliminates
//   dynamic pair<2 branches & 64-bit index math inside K-loop)
// - Fused FFN Gate+Up+SwiGLU+Q8ActTile16 pack eliminates 40 MB FP32 round-trip
//   and mg_pack_q8_batch_t16 launch per layer (0 B extra VRAM, 0-bit exact!)
// ============================================================================

static_assert(sizeof(Q8ActTile16) == 640, "Q8ActTile16 must be 640 bytes");

__device__ static __forceinline__ void lds_barrier_wmma() {
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__)
    asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
#else
    __syncthreads();
#endif
}

__device__ static __forceinline__ void decode_q4k_hdr_u4_constpair(
    uint4 hdr,
    bool low_pair,
    int sh_pair,
    float& d,
    float& dmin,
    int& s0,
    int& m0,
    int& s1,
    int& m1
) {
    const float2 dd = __half22float2(*reinterpret_cast<const __half2*>(&hdr.x));
    d = dd.x;
    dmin = dd.y;
    // Materialize pure FP32 d once per superblock so LLVM emits v_dual_mul_f32
    // instead of single-issue v_fma_mix_f32 across all 16 token lanes.
    asm("" : "+v"(d));
    const uint32_t sc0 = hdr.y;
    const uint32_t sc1 = hdr.z;
    const uint32_t sc2 = hdr.w;
    if (low_pair) {
        s0 = int((sc0 >> sh_pair) & 63u);
        m0 = int((sc1 >> sh_pair) & 63u);
        s1 = int((sc0 >> (sh_pair + 8)) & 63u);
        m1 = int((sc1 >> (sh_pair + 8)) & 63u);
    } else {
        const uint32_t lo0 = (sc2 >> sh_pair) & 0xffu;
        const uint32_t hi_s0 = (sc0 >> sh_pair) & 0xffu;
        const uint32_t hi_m0 = (sc1 >> sh_pair) & 0xffu;
        s0 = int((lo0 & 15u) | ((hi_s0 >> 6) << 4));
        m0 = int((lo0 >> 4) | ((hi_m0 >> 6) << 4));
        const uint32_t lo1 = (sc2 >> (sh_pair + 8)) & 0xffu;
        const uint32_t hi_s1 = (sc0 >> (sh_pair + 8)) & 0xffu;
        const uint32_t hi_m1 = (sc1 >> (sh_pair + 8)) & 0xffu;
        s1 = int((lo1 & 15u) | ((hi_s1 >> 6) << 4));
        m1 = int((lo1 >> 4) | ((hi_m1 >> 6) << 4));
    }
}

__device__ static __forceinline__ void apply_m32n32_v3_sub(
    const Q8ActTile16* __restrict__ xp,
    const I4& bv00,
    const I4& bv01,
    const I4& bv10,
    const I4& bv11,
    float d0,
    float dm0,
    int s0,
    float d1,
    float dm1,
    int s1,
    int lane16,
    int half_l,
    F8& acc0,
    F8& acc1
) {
    // Phase 1: Consume s_half immediately -> frees 8 VGPRs before WMMA + emits v_dual_fmac_f32
    {
        const float4 as0 = *reinterpret_cast<const float4*>(&xp->s_half[half_l][0]);
        const float4 as1 = *reinterpret_cast<const float4*>(&xp->s_half[half_l][4]);
        acc0[0] = fmaf(dm0, as0.x, acc0[0]); acc1[0] = fmaf(dm1, as0.x, acc1[0]);
        acc0[1] = fmaf(dm0, as0.y, acc0[1]); acc1[1] = fmaf(dm1, as0.y, acc1[1]);
        acc0[2] = fmaf(dm0, as0.z, acc0[2]); acc1[2] = fmaf(dm1, as0.z, acc1[2]);
        acc0[3] = fmaf(dm0, as0.w, acc0[3]); acc1[3] = fmaf(dm1, as0.w, acc1[3]);
        acc0[4] = fmaf(dm0, as1.x, acc0[4]); acc1[4] = fmaf(dm1, as1.x, acc1[4]);
        acc0[5] = fmaf(dm0, as1.y, acc0[5]); acc1[5] = fmaf(dm1, as1.y, acc1[5]);
        acc0[6] = fmaf(dm0, as1.z, acc0[6]); acc1[6] = fmaf(dm1, as1.z, acc1[6]);
        acc0[7] = fmaf(dm0, as1.w, acc0[7]); acc1[7] = fmaf(dm1, as1.w, acc1[7]);
    }

    // Phase 2: Load Q8 activations & issue 4 interleaved INT8 WMMAs
    const uint4 aq0 = xp->q0[lane16];
    const uint4 aq1 = xp->q1[lane16];
    const I4 av0 = { int(aq0.x), int(aq0.y), int(aq0.z), int(aq0.w) };
    const I4 av1 = { int(aq1.x), int(aq1.y), int(aq1.z), int(aq1.w) };

    I8 dt0 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, av0, false, bv00, I8{}, false);
    I8 dt1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, av0, false, bv10, I8{}, false);
    dt0    = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, av1, false, bv01, dt0, false);
    dt1    = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, av1, false, bv11, dt1, false);

    // Phase 3: Full-rate __mul24 + dual-issue v_dual_mul_f32 / v_dual_fmac_f32 in 4x2 pairs (minimal VGPR peak!)
    {
        const float4 ad0 = *reinterpret_cast<const float4*>(&xp->d_half[half_l][0]);
        const float ad[4] = { ad0.x, ad0.y, ad0.z, ad0.w };
        #pragma unroll
        for (int b = 0; b < 4; b += 2) {
            const float f0a = float(__mul24(s0, dt0[b + 0]));
            const float f0b = float(__mul24(s0, dt0[b + 1]));
            const float f1a = float(__mul24(s1, dt1[b + 0]));
            const float f1b = float(__mul24(s1, dt1[b + 1]));
            const float da0a = d0 * ad[b + 0];
            const float da0b = d0 * ad[b + 1];
            const float da1a = d1 * ad[b + 0];
            const float da1b = d1 * ad[b + 1];
            acc0[b + 0] = fmaf(da0a, f0a, acc0[b + 0]);
            acc0[b + 1] = fmaf(da0b, f0b, acc0[b + 1]);
            acc1[b + 0] = fmaf(da1a, f1a, acc1[b + 0]);
            acc1[b + 1] = fmaf(da1b, f1b, acc1[b + 1]);
        }
    }
    {
        const float4 ad1 = *reinterpret_cast<const float4*>(&xp->d_half[half_l][4]);
        const float ad[4] = { ad1.x, ad1.y, ad1.z, ad1.w };
        #pragma unroll
        for (int b = 0; b < 4; b += 2) {
            const float f0a = float(__mul24(s0, dt0[4 + b + 0]));
            const float f0b = float(__mul24(s0, dt0[4 + b + 1]));
            const float f1a = float(__mul24(s1, dt1[4 + b + 0]));
            const float f1b = float(__mul24(s1, dt1[4 + b + 1]));
            const float da0a = d0 * ad[b + 0];
            const float da0b = d0 * ad[b + 1];
            const float da1a = d1 * ad[b + 0];
            const float da1b = d1 * ad[b + 1];
            acc0[4 + b + 0] = fmaf(da0a, f0a, acc0[4 + b + 0]);
            acc0[4 + b + 1] = fmaf(da0b, f0b, acc0[4 + b + 1]);
            acc1[4 + b + 0] = fmaf(da1a, f1a, acc1[4 + b + 0]);
            acc1[4 + b + 1] = fmaf(da1b, f1b, acc1[4 + b + 1]);
        }
    }
    __builtin_amdgcn_sched_barrier(0);
}

__device__ static __forceinline__ void q4k_i8_leaf_m32n32_v3_rp(
    const uint4* __restrict__ tile_w0,
    const uint4* __restrict__ tile_w1,
    const Q8ActTile16* __restrict__ xt0,
    const Q8ActTile16* __restrict__ xt1,
    int nb_pairs,
    int r_start,
    bool low_pair,
    int sh_pair,
    int q0_off,
    int q1_off,
    int lane16,
    int half_l,
    F8& a00,
    F8& a01,
    F8& a10,
    F8& a11
) {
    a00 = {}; a01 = {}; a10 = {}; a11 = {};
    const int rs = __builtin_amdgcn_readfirstlane(r_start);
    const uint4* wp0 = tile_w0 + size_t(rs >> 2) * 144;
    const uint4* wp1 = tile_w1 + size_t(rs >> 2) * 144;
    const Q8ActTile16* xp0 = xt0 + (rs << 1);
    const Q8ActTile16* xp1 = xt1 + (rs << 1);

    for (int p_tot = rs; p_tot < nb_pairs; p_tot += 32, wp0 += 1152, wp1 += 1152, xp0 += 64, xp1 += 64) {
        float d0, dmin0, d1, dmin1;
        int s0_0, m0_0, s0_1, m0_1;
        int s1_0, m1_0, s1_1, m1_1;
        decode_q4k_hdr_u4_constpair(wp0[lane16], low_pair, sh_pair, d0, dmin0, s0_0, m0_0, s0_1, m0_1);
        decode_q4k_hdr_u4_constpair(wp1[lane16], low_pair, sh_pair, d1, dmin1, s1_0, m1_0, s1_1, m1_1);
        const float dm0_0 = -dmin0 * float(m0_0);
        const float dm0_1 = -dmin0 * float(m0_1);
        const float dm1_0 = -dmin1 * float(m1_0);
        const float dm1_1 = -dmin1 * float(m1_1);
        const uint4 q0_0 = wp0[q0_off];
        const uint4 q0_1 = wp0[q1_off];
        const uint4 q1_0 = wp1[q0_off];
        const uint4 q1_1 = wp1[q1_off];

        {
            const I4 bv00 = { int(q0_0.x & 0x0f0f0f0fu), int(q0_0.y & 0x0f0f0f0fu), int(q0_0.z & 0x0f0f0f0fu), int(q0_0.w & 0x0f0f0f0fu) };
            const I4 bv01 = { int(q0_1.x & 0x0f0f0f0fu), int(q0_1.y & 0x0f0f0f0fu), int(q0_1.z & 0x0f0f0f0fu), int(q0_1.w & 0x0f0f0f0fu) };
            const I4 bv10 = { int(q1_0.x & 0x0f0f0f0fu), int(q1_0.y & 0x0f0f0f0fu), int(q1_0.z & 0x0f0f0f0fu), int(q1_0.w & 0x0f0f0f0fu) };
            const I4 bv11 = { int(q1_1.x & 0x0f0f0f0fu), int(q1_1.y & 0x0f0f0f0fu), int(q1_1.z & 0x0f0f0f0fu), int(q1_1.w & 0x0f0f0f0fu) };
            apply_m32n32_v3_sub(xp0 + 0, bv00, bv01, bv10, bv11, d0, dm0_0, s0_0, d1, dm1_0, s1_0, lane16, half_l, a00, a01);
            apply_m32n32_v3_sub(xp1 + 0, bv00, bv01, bv10, bv11, d0, dm0_0, s0_0, d1, dm1_0, s1_0, lane16, half_l, a10, a11);
        }
        {
            const I4 bv00 = { int((q0_0.x >> 4) & 0x0f0f0f0fu), int((q0_0.y >> 4) & 0x0f0f0f0fu), int((q0_0.z >> 4) & 0x0f0f0f0fu), int((q0_0.w >> 4) & 0x0f0f0f0fu) };
            const I4 bv01 = { int((q0_1.x >> 4) & 0x0f0f0f0fu), int((q0_1.y >> 4) & 0x0f0f0f0fu), int((q0_1.z >> 4) & 0x0f0f0f0fu), int((q0_1.w >> 4) & 0x0f0f0f0fu) };
            const I4 bv10 = { int((q1_0.x >> 4) & 0x0f0f0f0fu), int((q1_0.y >> 4) & 0x0f0f0f0fu), int((q1_0.z >> 4) & 0x0f0f0f0fu), int((q1_0.w >> 4) & 0x0f0f0f0fu) };
            const I4 bv11 = { int((q1_1.x >> 4) & 0x0f0f0f0fu), int((q1_1.y >> 4) & 0x0f0f0f0fu), int((q1_1.z >> 4) & 0x0f0f0f0fu), int((q1_1.w >> 4) & 0x0f0f0f0fu) };
            apply_m32n32_v3_sub(xp0 + 1, bv00, bv01, bv10, bv11, d0, dm0_1, s0_1, d1, dm1_1, s1_1, lane16, half_l, a00, a01);
            apply_m32n32_v3_sub(xp1 + 1, bv00, bv01, bv10, bv11, d0, dm0_1, s0_1, d1, dm1_1, s1_1, lane16, half_l, a10, a11);
        }
    }
}

__device__ static __forceinline__ void q4k_i8_m32n32_v3_32leaf_into_sh(
    const uint4* __restrict__ tile_w0,
    const uint4* __restrict__ tile_w1,
    const Q8ActTile16* __restrict__ xt0,
    const Q8ActTile16* __restrict__ xt1,
    int nb_pairs,
    int wave,
    int lane16,
    int half_l,
    float sh[4][8][16][16]
) {
    const int pair_c = __builtin_amdgcn_readfirstlane(wave & 3);
    const bool low_pair = (pair_c < 2);
    const int sh_pair = (pair_c & 1) * 16;
    const int q0_off = (1 + pair_c * 2) * 16 + lane16;
    const int q1_off = (2 + pair_c * 2) * 16 + lane16;

    F8 c00 = {}, c01 = {}, c10 = {}, c11 = {};
    #pragma nounroll
    for (int lf = 0; lf < 4; ++lf) {
        const int r_off = (lf == 0) ? 0 : (lf == 1) ? 16 : (lf == 2) ? 8 : 24;
        F8 b00, b01, b10, b11;
        q4k_i8_leaf_m32n32_v3_rp(
            tile_w0, tile_w1, xt0, xt1, nb_pairs, wave + r_off,
            low_pair, sh_pair, q0_off, q1_off, lane16, half_l,
            b00, b01, b10, b11
        );
        if (lf == 0) {
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int row_m = 2 * j + half_l;
                sh[0][wave][row_m][lane16] = b00[j];
                sh[1][wave][row_m][lane16] = b01[j];
                sh[2][wave][row_m][lane16] = b10[j];
                sh[3][wave][row_m][lane16] = b11[j];
            }
        } else if (lf == 1) {
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int row_m = 2 * j + half_l;
                sh[0][wave][row_m][lane16] += b00[j];
                sh[1][wave][row_m][lane16] += b01[j];
                sh[2][wave][row_m][lane16] += b10[j];
                sh[3][wave][row_m][lane16] += b11[j];
            }
        } else if (lf == 2) {
            c00 = b00; c01 = b01; c10 = b10; c11 = b11;
        } else {
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int row_m = 2 * j + half_l;
                sh[0][wave][row_m][lane16] += (c00[j] + b00[j]);
                sh[1][wave][row_m][lane16] += (c01[j] + b01[j]);
                sh[2][wave][row_m][lane16] += (c10[j] + b10[j]);
                sh[3][wave][row_m][lane16] += (c11[j] + b11[j]);
            }
        }
    }
}

// 14. Phase 26-C v5: Supercharged Zero-Barrier BM=32, BN=64 (2x32 rolled) 0-bit Exact INT8 WMMA.
// - Rolled 2-pass BN=64 keeps xt0/xt1 hot in L1/L2 across both passes and brings VGPRs <= 192
//   (full 2 WGs/CU = 8 waves/SIMD occupancy on RX 7900 XTX, 0 spills, 0 scratch, 0-bit exact!).
// Grid: ((N + 63) / 64, (M + 31) / 32, 1), Block: (256, 1, 1)
extern "C" __global__ __launch_bounds__(256, 2) void mg_q4k_i8_exact_m32n32_v3_rp(
    const uint4* __restrict__ w,
    const Q8ActTile16* __restrict__ x,
    float* __restrict__ y,
    int K,
    int N,
    int M
) {
    __shared__ float sh[4][8][16][16];
    const int tid = threadIdx.x;
    const int wave = __builtin_amdgcn_readfirstlane(tid >> 5);
    const int lane = tid & 31;
    const int lane16 = lane & 15;
    const int half_l = lane >> 4;
    const int lm = tid >> 4;
    const int ln = tid & 15;
    int blk64, m_blk;
    swizzle_2d_l2(blk64, m_blk);
    const int n_tiles16 = (N + 15) >> 4;
    const int t_base = blk64 * 4;
    const int m0 = m_blk * 32;
    const int nb_super = K >> 8;
    const int nb_pairs = K >> 6;
    const size_t x_stride = size_t(K >> 5);
    const size_t tile_stride = size_t(nb_super) * 144;
    const Q8ActTile16* xt0 = get_q8_tile16(x, x_stride, m0 +  0, M);
    const Q8ActTile16* xt1 = get_q8_tile16(x, x_stride, m0 + 16, M);
    const int gm0 = m0 + lm;
    const int gm1 = m0 + 16 + lm;

    #pragma nounroll
    for (int c = 0; c < 2; ++c) {
        const int tile0 = t_base + c * 2;
        if (tile0 >= n_tiles16) break;
        const int tile1 = min(tile0 + 1, n_tiles16 - 1);
        const uint4* tile_w0 = w + size_t(tile0) * tile_stride;
        const uint4* tile_w1 = w + size_t(tile1) * tile_stride;

        q4k_i8_m32n32_v3_32leaf_into_sh(tile_w0, tile_w1, xt0, xt1, nb_pairs, wave, lane16, half_l, sh);
        lds_barrier_wmma();

        const int gn0 = tile0 * 16 + ln;
        const int gn1 = (tile0 + 1) * 16 + ln;
        if (gm0 < M) {
            if (gn0 < N) y[size_t(gm0) * size_t(N) + size_t(gn0)] = reduce_sh8_exact(sh[0], lm, ln);
            if (gn1 < N) y[size_t(gm0) * size_t(N) + size_t(gn1)] = reduce_sh8_exact(sh[1], lm, ln);
        }
        if (gm1 < M) {
            if (gn0 < N) y[size_t(gm1) * size_t(N) + size_t(gn0)] = reduce_sh8_exact(sh[2], lm, ln);
            if (gn1 < N) y[size_t(gm1) * size_t(N) + size_t(gn1)] = reduce_sh8_exact(sh[3], lm, ln);
        }
        if (c == 0) lds_barrier_wmma();
    }
}

// 15. Phase 26-C v5: Supercharged Fused Q+Gate+K+V Zero-Barrier BM=32, BN=64 (2x32 rolled) 0-bit Exact INT8 WMMA.
// Requires q_dim % 64 == 0, kv_dim % 64 == 0.
// Grid: ((2*q_dim + 2*kv_dim) / 64, (M + 31) / 32, 1), Block: (256, 1, 1)
extern "C" __global__ __launch_bounds__(256, 2) void mg_qkvg_i8_exact_m32n32_v3_rp(
    const uint4* __restrict__ wq,
    const uint4* __restrict__ wg,
    const uint4* __restrict__ wk,
    const uint4* __restrict__ wv,
    const Q8ActTile16* __restrict__ x,
    float* __restrict__ yq,
    float* __restrict__ yg,
    float* __restrict__ yk,
    float* __restrict__ yv,
    int K,
    int q_dim,
    int kv_dim,
    int M
) {
    __shared__ float sh[4][8][16][16];
    int blk64, m_blk;
    swizzle_2d_l2(blk64, m_blk);
    const int n0_global = blk64 * 64;
    const uint4* w;
    float* y;
    int n0, y_stride;
    if (n0_global < q_dim) {
        w = wq; y = yq; n0 = n0_global; y_stride = q_dim;
    } else if (n0_global < 2 * q_dim) {
        w = wg; y = yg; n0 = n0_global - q_dim; y_stride = q_dim;
    } else if (n0_global < 2 * q_dim + kv_dim) {
        w = wk; y = yk; n0 = n0_global - 2 * q_dim; y_stride = kv_dim;
    } else {
        w = wv; y = yv; n0 = n0_global - 2 * q_dim - kv_dim; y_stride = kv_dim;
    }
    const int tid = threadIdx.x;
    const int wave = __builtin_amdgcn_readfirstlane(tid >> 5);
    const int lane = tid & 31;
    const int lane16 = lane & 15;
    const int half_l = lane >> 4;
    const int lm = tid >> 4;
    const int ln = tid & 15;
    const int t_base = n0 >> 4;
    const int m0 = m_blk * 32;
    const int nb_super = K >> 8;
    const int nb_pairs = K >> 6;
    const size_t x_stride = size_t(K >> 5);
    const size_t tile_stride = size_t(nb_super) * 144;
    const Q8ActTile16* xt0 = get_q8_tile16(x, x_stride, m0 +  0, M);
    const Q8ActTile16* xt1 = get_q8_tile16(x, x_stride, m0 + 16, M);
    const int gm0 = m0 + lm;
    const int gm1 = m0 + 16 + lm;

    #pragma nounroll
    for (int c = 0; c < 2; ++c) {
        const int tile0 = t_base + c * 2;
        const uint4* tile_w0 = w + size_t(tile0) * tile_stride;
        const uint4* tile_w1 = w + size_t(tile0 + 1) * tile_stride;

        q4k_i8_m32n32_v3_32leaf_into_sh(tile_w0, tile_w1, xt0, xt1, nb_pairs, wave, lane16, half_l, sh);
        lds_barrier_wmma();

        const int gn0 = n0 + c * 32 + ln;
        const int gn1 = gn0 + 16;
        if (gm0 < M) {
            if (gn0 < y_stride) y[size_t(gm0) * size_t(y_stride) + size_t(gn0)] = reduce_sh8_exact(sh[0], lm, ln);
            if (gn1 < y_stride) y[size_t(gm0) * size_t(y_stride) + size_t(gn1)] = reduce_sh8_exact(sh[1], lm, ln);
        }
        if (gm1 < M) {
            if (gn0 < y_stride) y[size_t(gm1) * size_t(y_stride) + size_t(gn0)] = reduce_sh8_exact(sh[2], lm, ln);
            if (gn1 < y_stride) y[size_t(gm1) * size_t(y_stride) + size_t(gn1)] = reduce_sh8_exact(sh[3], lm, ln);
        }
        if (c == 0) lds_barrier_wmma();
    }
}

// 16. Phase 26-C v4: Supercharged Fused FFN Gate+Up+SwiGLU+Q8ActTile16 Pack (BM=32, BN=32, 2 WGs/CU).
// - Zero barriers in K-loop, 32 KB union LDS (= 2 WGs/CU!), rolled 2-pass loop keeps code tiny
//   and VGPRs <= 192 (full 2 WGs/CU occupancy!), fuses SwiGLU + Q8ActTile16 pack directly into
//   idle s.ffn_gate (eliminates 40 MB/layer FP32 round-trip + mg_pack_q8_batch_t16; 0-bit exact!).
// Grid: (N / 32, (M + 31) / 32, 1), Block: (256, 1, 1)
extern "C" __global__ __launch_bounds__(256, 2) void mg_ffn_gu_swiglu_pack_i8_exact_m32n32_v3_rp(
    const uint4* __restrict__ wg,
    const uint4* __restrict__ wu,
    const Q8ActTile16* __restrict__ x,
    Q8ActTile16* __restrict__ packed_out,
    int K,
    int N,
    int M
) {
    union SharedMem {
        float sh[4][8][16][16];
        struct {
            float act[32][33];
            int8_t qbuf[256];
        } pack;
    };
    __shared__ SharedMem sm;
    static_assert(sizeof(SharedMem) == 32768, "SharedMem must be exactly 32768 bytes");

    const int tid = threadIdx.x;
    const int wave = __builtin_amdgcn_readfirstlane(tid >> 5);
    const int lane = tid & 31;
    const int lane16 = lane & 15;
    const int half_l = lane >> 4;
    const int lm = tid >> 4;
    const int ln = tid & 15;

    int blk, m_blk;
    swizzle_2d_l2(blk, m_blk);
    const int t0 = blk * 2;
    const int m0 = m_blk * 32;
    const int nb_super = K >> 8;
    const int nb_pairs = K >> 6;
    const size_t x_stride = size_t(K >> 5);
    const size_t tile_stride = size_t(nb_super) * 144;
    const Q8ActTile16* xt0 = get_q8_tile16(x, x_stride, m0 +  0, M);
    const Q8ActTile16* xt1 = get_q8_tile16(x, x_stride, m0 + 16, M);

    float a0_c0 = 0.0f, a1_c0 = 0.0f;
    float a0_c1 = 0.0f, a1_c1 = 0.0f;
    #pragma nounroll
    for (int c = 0; c < 2; ++c) {
        const size_t w_off = size_t(t0 + c) * tile_stride;
        q4k_i8_m32n32_v3_32leaf_into_sh(
            wg + w_off, wu + w_off,
            xt0, xt1, nb_pairs, wave, lane16, half_l, sm.sh
        );
        lds_barrier_wmma();
        const float g0 = reduce_sh8_exact(sm.sh[0], lm, ln);
        const float u0 = reduce_sh8_exact(sm.sh[1], lm, ln);
        const float g1 = reduce_sh8_exact(sm.sh[2], lm, ln);
        const float u1 = reduce_sh8_exact(sm.sh[3], lm, ln);
        const float v0 = (g0 / (1.0f + expf(-g0))) * u0;
        const float v1 = (g1 / (1.0f + expf(-g1))) * u1;
        if (c == 0) {
            a0_c0 = v0;
            a1_c0 = v1;
        } else {
            a0_c1 = v0;
            a1_c1 = v1;
        }
        lds_barrier_wmma();
    }

    // Switch union from sh -> pack.act[32][33]
    sm.pack.act[lm][ln]           = a0_c0;
    sm.pack.act[lm][16 + ln]      = a0_c1;
    sm.pack.act[16 + lm][ln]      = a1_c0;
    sm.pack.act[16 + lm][16 + ln] = a1_c1;
    lds_barrier_wmma();

    // Pack 32 rows x 32 cols directly into Q8ActTile16 (0-bit identical to mg_pack_q8_batch_t16)
    const int nblk_out = N >> 5;
    for (int r = wave; r < 32; r += 8) {
        const int gm = m0 + r;
        if (gm >= M) continue;
        const float v = sm.pack.act[r][lane];
        float amax = fabsf(v);
        amax = fmaxf(amax, __shfl_xor(amax, 16, 32));
        amax = fmaxf(amax, __shfl_xor(amax, 8, 32));
        amax = fmaxf(amax, __shfl_xor(amax, 4, 32));
        amax = fmaxf(amax, __shfl_xor(amax, 2, 32));
        amax = fmaxf(amax, __shfl_xor(amax, 1, 32));
        const float sum_v = wave_reduce_sum(v);
        const float d = amax / 127.0f;
        const float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        sm.pack.qbuf[tid] = static_cast<int8_t>(rintf(v * id));
        __syncwarp();
        if (lane == 0) {
            const int base = wave << 5;
            uint32_t p[8];
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                const int b = base + (k << 2);
                p[k] = (uint32_t(uint8_t(sm.pack.qbuf[b + 0]))) |
                       (uint32_t(uint8_t(sm.pack.qbuf[b + 1])) << 8) |
                       (uint32_t(uint8_t(sm.pack.qbuf[b + 2])) << 16) |
                       (uint32_t(uint8_t(sm.pack.qbuf[b + 3])) << 24);
            }
            const uint4 vq0 = make_uint4(p[0], p[1], p[2], p[3]);
            const uint4 vq1 = make_uint4(p[4], p[5], p[6], p[7]);
            const int mt = gm >> 4;
            const int ml = gm & 15;
            Q8ActTile16* pt = packed_out + size_t(mt) * size_t(nblk_out);
            pt[blk].d_half[ml & 1][ml >> 1] = d;
            pt[blk].s_half[ml & 1][ml >> 1] = sum_v;
            pt[blk].q0[ml] = vq0;
            pt[blk].q1[ml] = vq1;
            if (gm == M - 1) {
                for (int pad = ml + 1; pad < 16; ++pad) {
                    pt[blk].d_half[pad & 1][pad >> 1] = d;
                    pt[blk].s_half[pad & 1][pad >> 1] = sum_v;
                    pt[blk].q0[pad] = vq0;
                    pt[blk].q1[pad] = vq1;
                }
            }
        }
    }
}

// ============================================================================
// Phase 26-E (Priority 5): Supercharged m<=16 Verify & Draft 0-Bit Exact v3
// - Brings Phase 26-C v3 optimizations (__mul24, pure FP32 d dual-issue,
//   float4 d_half/s_half, wave-uniform constpair, pointer stepping, zero
//   buffer_gl0_inv lds_barrier_wmma) to M<=16 Target verify & DFlash2 draft!
// - BN=16 (8 KB LDS, 4 WGs/CU, dual-subblock interleaved WMMA) avoids 96-CU
//   tail waves on N=4096 (attn_out/ffn_down/df.fc: 256 CTAs vs 128 CTAs).
// - BN=32 (16 KB LDS, 3-4 WGs/CU, dual-N-tile activation reuse) accelerates
//   wide projections (LM head N=202752, qkvg, ffn_gu).
// - Fused mg_ffn_gu_swiglu_pack_i8_exact_m16n32_v3_rp (16 KB union LDS)
//   eliminates 52 Target + 5 Draft mg_pack_q8_batch_t16 launches & 52.5 MB
//   FP32 round-trip per round (0 B extra VRAM, 100% 0-bit exact!).
// ============================================================================

__device__ static __forceinline__ F8 q4k_i8_leaf_m16n16_v3_rp(
    const uint4* __restrict__ tile_w,
    const Q8ActTile16* __restrict__ xt,
    int nb_pairs,
    int r_start,
    bool low_pair,
    int sh_pair,
    int q0_off,
    int q1_off,
    int lane16,
    int half_l
) {
    F8 acc = {};
    const int rs = __builtin_amdgcn_readfirstlane(r_start);
    const uint4* wp = tile_w + size_t(rs >> 2) * 144;
    const Q8ActTile16* xp = xt + (rs << 1);

    for (int p_tot = rs; p_tot < nb_pairs; p_tot += 32, wp += 1152, xp += 64) {
        float d, dmin;
        int s0, m0, s1, m1;
        decode_q4k_hdr_u4_constpair(wp[lane16], low_pair, sh_pair, d, dmin, s0, m0, s1, m1);
        const float dm0 = -dmin * float(m0);
        const uint4 q0 = wp[q0_off];
        const uint4 q1 = wp[q1_off];

        // Sub0 s_half first (frees registers before interleaved WMMAs; exact FMA order)
        {
            const float4 as0 = *reinterpret_cast<const float4*>(&(xp + 0)->s_half[half_l][0]);
            const float4 as1 = *reinterpret_cast<const float4*>(&(xp + 0)->s_half[half_l][4]);
            acc[0] = fmaf(dm0, as0.x, acc[0]); acc[1] = fmaf(dm0, as0.y, acc[1]);
            acc[2] = fmaf(dm0, as0.z, acc[2]); acc[3] = fmaf(dm0, as0.w, acc[3]);
            acc[4] = fmaf(dm0, as1.x, acc[4]); acc[5] = fmaf(dm0, as1.y, acc[5]);
            acc[6] = fmaf(dm0, as1.z, acc[6]); acc[7] = fmaf(dm0, as1.w, acc[7]);
        }

        // Interleaved dual-subblock INT8 WMMAs (staged aq0/aq1 loads keep VGPRs <= 96 -> full 4 WGs/CU!)
        I8 dt0, dt1;
        {
            const uint4 aq00 = (xp + 0)->q0[lane16];
            const uint4 aq10 = (xp + 1)->q0[lane16];
            const I4 av00 = { int(aq00.x), int(aq00.y), int(aq00.z), int(aq00.w) };
            const I4 av10 = { int(aq10.x), int(aq10.y), int(aq10.z), int(aq10.w) };
            const I4 bv00 = { int(q0.x & 0x0f0f0f0fu), int(q0.y & 0x0f0f0f0fu), int(q0.z & 0x0f0f0f0fu), int(q0.w & 0x0f0f0f0fu) };
            const I4 bv10 = { int((q0.x >> 4) & 0x0f0f0f0fu), int((q0.y >> 4) & 0x0f0f0f0fu), int((q0.z >> 4) & 0x0f0f0f0fu), int((q0.w >> 4) & 0x0f0f0f0fu) };
            dt0 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, av00, false, bv00, I8{}, false);
            dt1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, av10, false, bv10, I8{}, false);
        }
        {
            const uint4 aq01 = (xp + 0)->q1[lane16];
            const uint4 aq11 = (xp + 1)->q1[lane16];
            const I4 av01 = { int(aq01.x), int(aq01.y), int(aq01.z), int(aq01.w) };
            const I4 av11 = { int(aq11.x), int(aq11.y), int(aq11.z), int(aq11.w) };
            const I4 bv01 = { int(q1.x & 0x0f0f0f0fu), int(q1.y & 0x0f0f0f0fu), int(q1.z & 0x0f0f0f0fu), int(q1.w & 0x0f0f0f0fu) };
            const I4 bv11 = { int((q1.x >> 4) & 0x0f0f0f0fu), int((q1.y >> 4) & 0x0f0f0f0fu), int((q1.z >> 4) & 0x0f0f0f0fu), int((q1.w >> 4) & 0x0f0f0f0fu) };
            dt0 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, av01, false, bv01, dt0, false);
            dt1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, av11, false, bv11, dt1, false);
        }

        // Finish Sub0 d * ad * __mul24(s0, dt0)
        {
            const float4 ad0 = *reinterpret_cast<const float4*>(&(xp + 0)->d_half[half_l][0]);
            const float4 ad1 = *reinterpret_cast<const float4*>(&(xp + 0)->d_half[half_l][4]);
            const float ad[8] = { ad0.x, ad0.y, ad0.z, ad0.w, ad1.x, ad1.y, ad1.z, ad1.w };
            #pragma unroll
            for (int b = 0; b < 8; b += 2) {
                const float fa = float(__mul24(s0, dt0[b + 0]));
                const float fb = float(__mul24(s0, dt0[b + 1]));
                const float da = d * ad[b + 0];
                const float db = d * ad[b + 1];
                acc[b + 0] = fmaf(da, fa, acc[b + 0]);
                acc[b + 1] = fmaf(db, fb, acc[b + 1]);
            }
        }
        // Apply Sub1 dm1 * as1, then d * ad * __mul24(s1, dt1)
        {
            const float dm1 = -dmin * float(m1);
            const float4 as0 = *reinterpret_cast<const float4*>(&(xp + 1)->s_half[half_l][0]);
            const float4 as1 = *reinterpret_cast<const float4*>(&(xp + 1)->s_half[half_l][4]);
            acc[0] = fmaf(dm1, as0.x, acc[0]); acc[1] = fmaf(dm1, as0.y, acc[1]);
            acc[2] = fmaf(dm1, as0.z, acc[2]); acc[3] = fmaf(dm1, as0.w, acc[3]);
            acc[4] = fmaf(dm1, as1.x, acc[4]); acc[5] = fmaf(dm1, as1.y, acc[5]);
            acc[6] = fmaf(dm1, as1.z, acc[6]); acc[7] = fmaf(dm1, as1.w, acc[7]);
            const float4 ad0 = *reinterpret_cast<const float4*>(&(xp + 1)->d_half[half_l][0]);
            const float4 ad1 = *reinterpret_cast<const float4*>(&(xp + 1)->d_half[half_l][4]);
            const float ad[8] = { ad0.x, ad0.y, ad0.z, ad0.w, ad1.x, ad1.y, ad1.z, ad1.w };
            #pragma unroll
            for (int b = 0; b < 8; b += 2) {
                const float fa = float(__mul24(s1, dt1[b + 0]));
                const float fb = float(__mul24(s1, dt1[b + 1]));
                const float da = d * ad[b + 0];
                const float db = d * ad[b + 1];
                acc[b + 0] = fmaf(da, fa, acc[b + 0]);
                acc[b + 1] = fmaf(db, fb, acc[b + 1]);
            }
        }
        __builtin_amdgcn_sched_barrier(0);
    }
    return acc;
}

__device__ static __forceinline__ void q4k_i8_m16n16_v3_32leaf_into_sh(
    const uint4* __restrict__ tile_w,
    const Q8ActTile16* __restrict__ xt,
    int nb_pairs,
    int wave,
    int lane16,
    int half_l,
    float sh[8][16][16],
    float sh_tmp[8][16][16]
) {
    const int pair_c = __builtin_amdgcn_readfirstlane(wave & 3);
    const bool low_pair = (pair_c < 2);
    const int sh_pair = (pair_c & 1) * 16;
    const int q0_off = (1 + pair_c * 2) * 16 + lane16;
    const int q1_off = (2 + pair_c * 2) * 16 + lane16;

    #pragma nounroll
    for (int lf = 0; lf < 4; ++lf) {
        const int r_off = (lf == 0) ? 0 : (lf == 1) ? 16 : (lf == 2) ? 8 : 24;
        const F8 b = q4k_i8_leaf_m16n16_v3_rp(
            tile_w, xt, nb_pairs, wave + r_off,
            low_pair, sh_pair, q0_off, q1_off, lane16, half_l
        );
        if (lf == 0) {
            #pragma unroll
            for (int j = 0; j < 8; ++j) sh[wave][2 * j + half_l][lane16] = b[j];
        } else if (lf == 1) {
            #pragma unroll
            for (int j = 0; j < 8; ++j) sh[wave][2 * j + half_l][lane16] += b[j];
        } else if (lf == 2) {
            #pragma unroll
            for (int j = 0; j < 8; ++j) sh_tmp[wave][2 * j + half_l][lane16] = b[j];
        } else {
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int row_m = 2 * j + half_l;
                sh[wave][row_m][lane16] += (sh_tmp[wave][row_m][lane16] + b[j]);
            }
        }
    }
}

__device__ static __forceinline__ void apply_m16n32_v3_sub(
    const Q8ActTile16* __restrict__ xp,
    const uint4& q0_0,
    const uint4& q0_1,
    const uint4& q1_0,
    const uint4& q1_1,
    bool hi_nib,
    float d0,
    float dm0,
    int s0,
    float d1,
    float dm1,
    int s1,
    int lane16,
    int half_l,
    F8& acc0,
    F8& acc1
) {
    // Phase 1: Consume s_half immediately -> frees registers before WMMA + emits v_dual_fmac_f32
    {
        const float4 as0 = *reinterpret_cast<const float4*>(&xp->s_half[half_l][0]);
        const float4 as1 = *reinterpret_cast<const float4*>(&xp->s_half[half_l][4]);
        acc0[0] = fmaf(dm0, as0.x, acc0[0]); acc1[0] = fmaf(dm1, as0.x, acc1[0]);
        acc0[1] = fmaf(dm0, as0.y, acc0[1]); acc1[1] = fmaf(dm1, as0.y, acc1[1]);
        acc0[2] = fmaf(dm0, as0.z, acc0[2]); acc1[2] = fmaf(dm1, as0.z, acc1[2]);
        acc0[3] = fmaf(dm0, as0.w, acc0[3]); acc1[3] = fmaf(dm1, as0.w, acc1[3]);
        acc0[4] = fmaf(dm0, as1.x, acc0[4]); acc1[4] = fmaf(dm1, as1.x, acc1[4]);
        acc0[5] = fmaf(dm0, as1.y, acc0[5]); acc1[5] = fmaf(dm1, as1.y, acc1[5]);
        acc0[6] = fmaf(dm0, as1.z, acc0[6]); acc1[6] = fmaf(dm1, as1.z, acc1[6]);
        acc0[7] = fmaf(dm0, as1.w, acc0[7]); acc1[7] = fmaf(dm1, as1.w, acc1[7]);
    }

    // Phase 2: Two-stage Q8/nibble unpack keeps av0/bv00/bv10 disjoint from av1/bv01/bv11 (-12 VGPRs -> 3 WGs/CU!)
    I8 dt0, dt1;
    {
        const uint4 aq0 = xp->q0[lane16];
        const I4 av0 = { int(aq0.x), int(aq0.y), int(aq0.z), int(aq0.w) };
        const I4 bv00 = hi_nib
            ? I4{ int((q0_0.x >> 4) & 0x0f0f0f0fu), int((q0_0.y >> 4) & 0x0f0f0f0fu), int((q0_0.z >> 4) & 0x0f0f0f0fu), int((q0_0.w >> 4) & 0x0f0f0f0fu) }
            : I4{ int(q0_0.x & 0x0f0f0f0fu), int(q0_0.y & 0x0f0f0f0fu), int(q0_0.z & 0x0f0f0f0fu), int(q0_0.w & 0x0f0f0f0fu) };
        const I4 bv10 = hi_nib
            ? I4{ int((q1_0.x >> 4) & 0x0f0f0f0fu), int((q1_0.y >> 4) & 0x0f0f0f0fu), int((q1_0.z >> 4) & 0x0f0f0f0fu), int((q1_0.w >> 4) & 0x0f0f0f0fu) }
            : I4{ int(q1_0.x & 0x0f0f0f0fu), int(q1_0.y & 0x0f0f0f0fu), int(q1_0.z & 0x0f0f0f0fu), int(q1_0.w & 0x0f0f0f0fu) };
        dt0 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, av0, false, bv00, I8{}, false);
        dt1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, av0, false, bv10, I8{}, false);
    }
    {
        const uint4 aq1 = xp->q1[lane16];
        const I4 av1 = { int(aq1.x), int(aq1.y), int(aq1.z), int(aq1.w) };
        const I4 bv01 = hi_nib
            ? I4{ int((q0_1.x >> 4) & 0x0f0f0f0fu), int((q0_1.y >> 4) & 0x0f0f0f0fu), int((q0_1.z >> 4) & 0x0f0f0f0fu), int((q0_1.w >> 4) & 0x0f0f0f0fu) }
            : I4{ int(q0_1.x & 0x0f0f0f0fu), int(q0_1.y & 0x0f0f0f0fu), int(q0_1.z & 0x0f0f0f0fu), int(q0_1.w & 0x0f0f0f0fu) };
        const I4 bv11 = hi_nib
            ? I4{ int((q1_1.x >> 4) & 0x0f0f0f0fu), int((q1_1.y >> 4) & 0x0f0f0f0fu), int((q1_1.z >> 4) & 0x0f0f0f0fu), int((q1_1.w >> 4) & 0x0f0f0f0fu) }
            : I4{ int(q1_1.x & 0x0f0f0f0fu), int(q1_1.y & 0x0f0f0f0fu), int(q1_1.z & 0x0f0f0f0fu), int(q1_1.w & 0x0f0f0f0fu) };
        dt0 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, av1, false, bv01, dt0, false);
        dt1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, av1, false, bv11, dt1, false);
    }

    // Phase 3: Full-rate __mul24 + dual-issue v_dual_mul_f32 / v_dual_fmac_f32
    {
        const float4 ad0 = *reinterpret_cast<const float4*>(&xp->d_half[half_l][0]);
        const float ad[4] = { ad0.x, ad0.y, ad0.z, ad0.w };
        #pragma unroll
        for (int b = 0; b < 4; b += 2) {
            const float f0a = float(__mul24(s0, dt0[b + 0]));
            const float f0b = float(__mul24(s0, dt0[b + 1]));
            const float f1a = float(__mul24(s1, dt1[b + 0]));
            const float f1b = float(__mul24(s1, dt1[b + 1]));
            const float da0a = d0 * ad[b + 0];
            const float da0b = d0 * ad[b + 1];
            const float da1a = d1 * ad[b + 0];
            const float da1b = d1 * ad[b + 1];
            acc0[b + 0] = fmaf(da0a, f0a, acc0[b + 0]);
            acc0[b + 1] = fmaf(da0b, f0b, acc0[b + 1]);
            acc1[b + 0] = fmaf(da1a, f1a, acc1[b + 0]);
            acc1[b + 1] = fmaf(da1b, f1b, acc1[b + 1]);
        }
    }
    {
        const float4 ad1 = *reinterpret_cast<const float4*>(&xp->d_half[half_l][4]);
        const float ad[4] = { ad1.x, ad1.y, ad1.z, ad1.w };
        #pragma unroll
        for (int b = 0; b < 4; b += 2) {
            const float f0a = float(__mul24(s0, dt0[4 + b + 0]));
            const float f0b = float(__mul24(s0, dt0[4 + b + 1]));
            const float f1a = float(__mul24(s1, dt1[4 + b + 0]));
            const float f1b = float(__mul24(s1, dt1[4 + b + 1]));
            const float da0a = d0 * ad[b + 0];
            const float da0b = d0 * ad[b + 1];
            const float da1a = d1 * ad[b + 0];
            const float da1b = d1 * ad[b + 1];
            acc0[4 + b + 0] = fmaf(da0a, f0a, acc0[4 + b + 0]);
            acc0[4 + b + 1] = fmaf(da0b, f0b, acc0[4 + b + 1]);
            acc1[4 + b + 0] = fmaf(da1a, f1a, acc1[4 + b + 0]);
            acc1[4 + b + 1] = fmaf(da1b, f1b, acc1[4 + b + 1]);
        }
    }
    __builtin_amdgcn_sched_barrier(0);
}

__device__ static __forceinline__ void q4k_i8_leaf_m16n32_v3_rp(
    const uint4* __restrict__ tile_w0,
    const uint4* __restrict__ tile_w1,
    const Q8ActTile16* __restrict__ xt,
    int nb_pairs,
    int r_start,
    bool low_pair,
    int sh_pair,
    int q0_off,
    int q1_off,
    int lane16,
    int half_l,
    F8& a0,
    F8& a1
) {
    a0 = {};
    a1 = {};
    const int rs = __builtin_amdgcn_readfirstlane(r_start);
    const uint4* wp0 = tile_w0 + size_t(rs >> 2) * 144;
    const uint4* wp1 = tile_w1 + size_t(rs >> 2) * 144;
    const Q8ActTile16* xp = xt + (rs << 1);

    for (int p_tot = rs; p_tot < nb_pairs; p_tot += 32, wp0 += 1152, wp1 += 1152, xp += 64) {
        float d0, dmin0, d1, dmin1;
        int s0_0, m0_0, s0_1, m0_1;
        int s1_0, m1_0, s1_1, m1_1;
        decode_q4k_hdr_u4_constpair(wp0[lane16], low_pair, sh_pair, d0, dmin0, s0_0, m0_0, s0_1, m0_1);
        decode_q4k_hdr_u4_constpair(wp1[lane16], low_pair, sh_pair, d1, dmin1, s1_0, m1_0, s1_1, m1_1);
        const uint4 q0_0 = wp0[q0_off];
        const uint4 q0_1 = wp0[q1_off];
        const uint4 q1_0 = wp1[q0_off];
        const uint4 q1_1 = wp1[q1_off];

        apply_m16n32_v3_sub(
            xp + 0, q0_0, q0_1, q1_0, q1_1, false,
            d0, -dmin0 * float(m0_0), s0_0,
            d1, -dmin1 * float(m1_0), s1_0,
            lane16, half_l, a0, a1
        );
        apply_m16n32_v3_sub(
            xp + 1, q0_0, q0_1, q1_0, q1_1, true,
            d0, -dmin0 * float(m0_1), s0_1,
            d1, -dmin1 * float(m1_1), s1_1,
            lane16, half_l, a0, a1
        );
    }
}

__device__ static __forceinline__ void q4k_i8_m16n32_v3_32leaf_into_sh(
    const uint4* __restrict__ tile_w0,
    const uint4* __restrict__ tile_w1,
    const Q8ActTile16* __restrict__ xt,
    int nb_pairs,
    int wave,
    int lane16,
    int half_l,
    float sh[2][8][16][16]
) {
    const int pair_c = __builtin_amdgcn_readfirstlane(wave & 3);
    const bool low_pair = (pair_c < 2);
    const int sh_pair = (pair_c & 1) * 16;
    const int q0_off = (1 + pair_c * 2) * 16 + lane16;
    const int q1_off = (2 + pair_c * 2) * 16 + lane16;

    F8 c0 = {}, c1 = {};
    #pragma nounroll
    for (int lf = 0; lf < 4; ++lf) {
        const int r_off = (lf == 0) ? 0 : (lf == 1) ? 16 : (lf == 2) ? 8 : 24;
        F8 b0, b1;
        q4k_i8_leaf_m16n32_v3_rp(
            tile_w0, tile_w1, xt, nb_pairs, wave + r_off,
            low_pair, sh_pair, q0_off, q1_off, lane16, half_l,
            b0, b1
        );
        if (lf == 0) {
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int row_m = 2 * j + half_l;
                sh[0][wave][row_m][lane16] = b0[j];
                sh[1][wave][row_m][lane16] = b1[j];
            }
        } else if (lf == 1) {
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int row_m = 2 * j + half_l;
                sh[0][wave][row_m][lane16] += b0[j];
                sh[1][wave][row_m][lane16] += b1[j];
            }
        } else if (lf == 2) {
            c0 = b0;
            c1 = b1;
        } else {
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int row_m = 2 * j + half_l;
                sh[0][wave][row_m][lane16] += (c0[j] + b0[j]);
                sh[1][wave][row_m][lane16] += (c1[j] + b1[j]);
            }
        }
    }
}

// 17. Phase 26-E: Supercharged BM=16, BN=16 0-bit Exact INT8 WMMA (8 KB LDS, 4 WGs/CU).
// Grid: ((N + 15) / 16, (M + 15) / 16, 1), Block: (256, 1, 1)
extern "C" __global__ __launch_bounds__(256, 4) void mg_q4k_i8_exact_m16n16_v3_rp(
    const uint4* __restrict__ w,
    const Q8ActTile16* __restrict__ x,
    float* __restrict__ y,
    int K,
    int N,
    int M
) {
    __shared__ float sh[8][16][16];
    __shared__ float sh_tmp[8][16][16];
    const int tid = threadIdx.x;
    const int wave = __builtin_amdgcn_readfirstlane(tid >> 5);
    const int lane = tid & 31;
    const int lane16 = lane & 15;
    const int half_l = lane >> 4;
    const int tile = blockIdx.x;
    const int m0 = blockIdx.y * 16;
    const int nb_super = K >> 8;
    const int nb_pairs = K >> 6;
    const size_t x_stride = size_t(K >> 5);
    const uint4* tile_w = w + size_t(tile) * size_t(nb_super) * 144;
    const Q8ActTile16* xt = get_q8_tile16(x, x_stride, m0, M);

    q4k_i8_m16n16_v3_32leaf_into_sh(tile_w, xt, nb_pairs, wave, lane16, half_l, sh, sh_tmp);
    lds_barrier_wmma();

    const int lm = tid >> 4;
    const int ln = tid & 15;
    const int gm = m0 + lm;
    const int gn = tile * 16 + ln;
    if (gm < M && gn < N) {
        y[size_t(gm) * size_t(N) + size_t(gn)] = reduce_sh8_exact(sh, lm, ln);
    }
}

// 18. Phase 26-E: Supercharged BM=16, BN=32 0-bit Exact INT8 WMMA (16 KB LDS, 3-4 WGs/CU).
// Grid: ((N + 31) / 32, (M + 15) / 16, 1), Block: (256, 1, 1)
extern "C" __global__ __launch_bounds__(256, 3) void mg_q4k_i8_exact_m16n32_v3_rp(
    const uint4* __restrict__ w,
    const Q8ActTile16* __restrict__ x,
    float* __restrict__ y,
    int K,
    int N,
    int M
) {
    __shared__ float sh[2][8][16][16];
    const int tid = threadIdx.x;
    const int wave = __builtin_amdgcn_readfirstlane(tid >> 5);
    const int lane = tid & 31;
    const int lane16 = lane & 15;
    const int half_l = lane >> 4;
    const int n_tiles16 = (N + 15) >> 4;
    const int tile0 = blockIdx.x * 2;
    if (tile0 >= n_tiles16) return;
    const int tile1 = min(tile0 + 1, n_tiles16 - 1);
    const int m0 = blockIdx.y * 16;
    const int nb_super = K >> 8;
    const int nb_pairs = K >> 6;
    const size_t x_stride = size_t(K >> 5);
    const size_t tile_stride = size_t(nb_super) * 144;
    const uint4* tile_w0 = w + size_t(tile0) * tile_stride;
    const uint4* tile_w1 = w + size_t(tile1) * tile_stride;
    const Q8ActTile16* xt = get_q8_tile16(x, x_stride, m0, M);

    q4k_i8_m16n32_v3_32leaf_into_sh(tile_w0, tile_w1, xt, nb_pairs, wave, lane16, half_l, sh);
    lds_barrier_wmma();

    const int lm = tid >> 4;
    const int ln = tid & 15;
    const int gm = m0 + lm;
    if (gm < M) {
        const int gn0 = tile0 * 16 + ln;
        const int gn1 = (tile0 + 1) * 16 + ln;
        if (gn0 < N) y[size_t(gm) * size_t(N) + size_t(gn0)] = reduce_sh8_exact(sh[0], lm, ln);
        if (gn1 < N) y[size_t(gm) * size_t(N) + size_t(gn1)] = reduce_sh8_exact(sh[1], lm, ln);
    }
}

// 19. Phase 26-E: Fused Q+Gate+K+V BM=16, BN=16 0-bit Exact INT8 WMMA (8 KB LDS, 4 WGs/CU).
// Grid: ((2*q_dim + 2*kv_dim) / 16, 1, 1), Block: (256, 1, 1)
extern "C" __global__ __launch_bounds__(256, 4) void mg_qkvg_i8_exact_m16n16_v3_rp(
    const uint4* __restrict__ wq,
    const uint4* __restrict__ wg,
    const uint4* __restrict__ wk,
    const uint4* __restrict__ wv,
    const Q8ActTile16* __restrict__ x,
    float* __restrict__ yq,
    float* __restrict__ yg,
    float* __restrict__ yk,
    float* __restrict__ yv,
    int K,
    int q_dim,
    int kv_dim,
    int M
) {
    __shared__ float sh[8][16][16];
    __shared__ float sh_tmp[8][16][16];
    const int n0_global = blockIdx.x * 16;
    const uint4* w;
    float* y;
    int n0, y_stride;
    if (n0_global < q_dim) {
        w = wq; y = yq; n0 = n0_global; y_stride = q_dim;
    } else if (n0_global < 2 * q_dim) {
        w = wg; y = yg; n0 = n0_global - q_dim; y_stride = q_dim;
    } else if (n0_global < 2 * q_dim + kv_dim) {
        w = wk; y = yk; n0 = n0_global - 2 * q_dim; y_stride = kv_dim;
    } else {
        w = wv; y = yv; n0 = n0_global - 2 * q_dim - kv_dim; y_stride = kv_dim;
    }
    const int tid = threadIdx.x;
    const int wave = __builtin_amdgcn_readfirstlane(tid >> 5);
    const int lane = tid & 31;
    const int lane16 = lane & 15;
    const int half_l = lane >> 4;
    const int nb_super = K >> 8;
    const int nb_pairs = K >> 6;
    const size_t x_stride = size_t(K >> 5);
    const uint4* tile_w = w + size_t(n0 >> 4) * size_t(nb_super) * 144;
    const Q8ActTile16* xt = get_q8_tile16(x, x_stride, 0, M);

    q4k_i8_m16n16_v3_32leaf_into_sh(tile_w, xt, nb_pairs, wave, lane16, half_l, sh, sh_tmp);
    lds_barrier_wmma();

    const int lm = tid >> 4;
    const int ln = tid & 15;
    const int gn = n0 + ln;
    if (lm < M && gn < y_stride) {
        y[size_t(lm) * size_t(y_stride) + size_t(gn)] = reduce_sh8_exact(sh, lm, ln);
    }
}

// 20. Phase 26-E: Fused Q+Gate+K+V BM=16, BN=32 0-bit Exact INT8 WMMA (16 KB LDS, 3-4 WGs/CU).
// Requires q_dim % 32 == 0, kv_dim % 32 == 0.
// Grid: ((2*q_dim + 2*kv_dim) / 32, 1, 1), Block: (256, 1, 1)
extern "C" __global__ __launch_bounds__(256, 3) void mg_qkvg_i8_exact_m16n32_v3_rp(
    const uint4* __restrict__ wq,
    const uint4* __restrict__ wg,
    const uint4* __restrict__ wk,
    const uint4* __restrict__ wv,
    const Q8ActTile16* __restrict__ x,
    float* __restrict__ yq,
    float* __restrict__ yg,
    float* __restrict__ yk,
    float* __restrict__ yv,
    int K,
    int q_dim,
    int kv_dim,
    int M
) {
    __shared__ float sh[2][8][16][16];
    const int n0_global = blockIdx.x * 32;
    const uint4* w;
    float* y;
    int n0, y_stride;
    if (n0_global < q_dim) {
        w = wq; y = yq; n0 = n0_global; y_stride = q_dim;
    } else if (n0_global < 2 * q_dim) {
        w = wg; y = yg; n0 = n0_global - q_dim; y_stride = q_dim;
    } else if (n0_global < 2 * q_dim + kv_dim) {
        w = wk; y = yk; n0 = n0_global - 2 * q_dim; y_stride = kv_dim;
    } else {
        w = wv; y = yv; n0 = n0_global - 2 * q_dim - kv_dim; y_stride = kv_dim;
    }
    const int tid = threadIdx.x;
    const int wave = __builtin_amdgcn_readfirstlane(tid >> 5);
    const int lane = tid & 31;
    const int lane16 = lane & 15;
    const int half_l = lane >> 4;
    const int nb_super = K >> 8;
    const int nb_pairs = K >> 6;
    const size_t x_stride = size_t(K >> 5);
    const size_t tile_stride = size_t(nb_super) * 144;
    const int tile0 = n0 >> 4;
    const uint4* tile_w0 = w + size_t(tile0) * tile_stride;
    const uint4* tile_w1 = w + size_t(tile0 + 1) * tile_stride;
    const Q8ActTile16* xt = get_q8_tile16(x, x_stride, 0, M);

    q4k_i8_m16n32_v3_32leaf_into_sh(tile_w0, tile_w1, xt, nb_pairs, wave, lane16, half_l, sh);
    lds_barrier_wmma();

    const int lm = tid >> 4;
    const int ln = tid & 15;
    if (lm < M) {
        const int gn0 = n0 + ln;
        const int gn1 = gn0 + 16;
        if (gn0 < y_stride) y[size_t(lm) * size_t(y_stride) + size_t(gn0)] = reduce_sh8_exact(sh[0], lm, ln);
        if (gn1 < y_stride) y[size_t(lm) * size_t(y_stride) + size_t(gn1)] = reduce_sh8_exact(sh[1], lm, ln);
    }
}

// 21. Phase 26-E: Fused Draft Q+K+V BM=16, BN=16 0-bit Exact INT8 WMMA (8 KB LDS, 4 WGs/CU).
// Grid: ((q_dim + 2*kv_dim) / 16, 1, 1), Block: (256, 1, 1)
extern "C" __global__ __launch_bounds__(256, 4) void mg_qkv_i8_exact_m16n16_v3_rp(
    const uint4* __restrict__ wq,
    const uint4* __restrict__ wk,
    const uint4* __restrict__ wv,
    const Q8ActTile16* __restrict__ x,
    float* __restrict__ yq,
    float* __restrict__ yk,
    float* __restrict__ yv,
    int K,
    int q_dim,
    int kv_dim,
    int M
) {
    __shared__ float sh[8][16][16];
    __shared__ float sh_tmp[8][16][16];
    const int n0_global = blockIdx.x * 16;
    const uint4* w;
    float* y;
    int n0, y_stride;
    if (n0_global < q_dim) {
        w = wq; y = yq; n0 = n0_global; y_stride = q_dim;
    } else if (n0_global < q_dim + kv_dim) {
        w = wk; y = yk; n0 = n0_global - q_dim; y_stride = kv_dim;
    } else {
        w = wv; y = yv; n0 = n0_global - q_dim - kv_dim; y_stride = kv_dim;
    }
    const int tid = threadIdx.x;
    const int wave = __builtin_amdgcn_readfirstlane(tid >> 5);
    const int lane = tid & 31;
    const int lane16 = lane & 15;
    const int half_l = lane >> 4;
    const int nb_super = K >> 8;
    const int nb_pairs = K >> 6;
    const size_t x_stride = size_t(K >> 5);
    const uint4* tile_w = w + size_t(n0 >> 4) * size_t(nb_super) * 144;
    const Q8ActTile16* xt = get_q8_tile16(x, x_stride, 0, M);

    q4k_i8_m16n16_v3_32leaf_into_sh(tile_w, xt, nb_pairs, wave, lane16, half_l, sh, sh_tmp);
    lds_barrier_wmma();

    const int lm = tid >> 4;
    const int ln = tid & 15;
    const int gn = n0 + ln;
    if (lm < M && gn < y_stride) {
        y[size_t(lm) * size_t(y_stride) + size_t(gn)] = reduce_sh8_exact(sh, lm, ln);
    }
}

// 22. Phase 26-E: Fused Draft Q+K+V BM=16, BN=32 0-bit Exact INT8 WMMA (16 KB LDS, 3-4 WGs/CU).
// Requires q_dim % 32 == 0, kv_dim % 32 == 0.
// Grid: ((q_dim + 2*kv_dim) / 32, 1, 1), Block: (256, 1, 1)
extern "C" __global__ __launch_bounds__(256, 3) void mg_qkv_i8_exact_m16n32_v3_rp(
    const uint4* __restrict__ wq,
    const uint4* __restrict__ wk,
    const uint4* __restrict__ wv,
    const Q8ActTile16* __restrict__ x,
    float* __restrict__ yq,
    float* __restrict__ yk,
    float* __restrict__ yv,
    int K,
    int q_dim,
    int kv_dim,
    int M
) {
    __shared__ float sh[2][8][16][16];
    const int n0_global = blockIdx.x * 32;
    const uint4* w;
    float* y;
    int n0, y_stride;
    if (n0_global < q_dim) {
        w = wq; y = yq; n0 = n0_global; y_stride = q_dim;
    } else if (n0_global < q_dim + kv_dim) {
        w = wk; y = yk; n0 = n0_global - q_dim; y_stride = kv_dim;
    } else {
        w = wv; y = yv; n0 = n0_global - q_dim - kv_dim; y_stride = kv_dim;
    }
    const int tid = threadIdx.x;
    const int wave = __builtin_amdgcn_readfirstlane(tid >> 5);
    const int lane = tid & 31;
    const int lane16 = lane & 15;
    const int half_l = lane >> 4;
    const int nb_super = K >> 8;
    const int nb_pairs = K >> 6;
    const size_t x_stride = size_t(K >> 5);
    const size_t tile_stride = size_t(nb_super) * 144;
    const int tile0 = n0 >> 4;
    const uint4* tile_w0 = w + size_t(tile0) * tile_stride;
    const uint4* tile_w1 = w + size_t(tile0 + 1) * tile_stride;
    const Q8ActTile16* xt = get_q8_tile16(x, x_stride, 0, M);

    q4k_i8_m16n32_v3_32leaf_into_sh(tile_w0, tile_w1, xt, nb_pairs, wave, lane16, half_l, sh);
    lds_barrier_wmma();

    const int lm = tid >> 4;
    const int ln = tid & 15;
    if (lm < M) {
        const int gn0 = n0 + ln;
        const int gn1 = gn0 + 16;
        if (gn0 < y_stride) y[size_t(lm) * size_t(y_stride) + size_t(gn0)] = reduce_sh8_exact(sh[0], lm, ln);
        if (gn1 < y_stride) y[size_t(lm) * size_t(y_stride) + size_t(gn1)] = reduce_sh8_exact(sh[1], lm, ln);
    }
}

// 23. Phase 26-E: Fused FFN Gate+Up+SwiGLU+Q8ActTile16 Pack (BM=16, BN=32, 16 KB union LDS, 3-4 WGs/CU).
// Eliminates 52 Target + 5 Draft mg_pack_q8_batch_t16 launches & 52.5 MB FP32 round-trip per round!
// Grid: (N / 32, (M + 15) / 16, 1), Block: (256, 1, 1)
extern "C" __global__ __launch_bounds__(256, 3) void mg_ffn_gu_swiglu_pack_i8_exact_m16n32_v3_rp(
    const uint4* __restrict__ wg,
    const uint4* __restrict__ wu,
    const Q8ActTile16* __restrict__ x,
    Q8ActTile16* __restrict__ packed_out,
    int K,
    int N,
    int M
) {
    union SharedMem {
        float sh[2][8][16][16];
        struct {
            float act[16][33];
            int8_t qbuf[256];
        } pack;
    };
    __shared__ SharedMem sm;
    static_assert(sizeof(SharedMem) == 16384, "SharedMem must be exactly 16384 bytes");

    const int tid = threadIdx.x;
    const int wave = __builtin_amdgcn_readfirstlane(tid >> 5);
    const int lane = tid & 31;
    const int lane16 = lane & 15;
    const int half_l = lane >> 4;
    const int lm = tid >> 4;
    const int ln = tid & 15;

    const int blk = blockIdx.x;
    const int t0 = blk * 2;
    const int m0 = blockIdx.y * 16;
    const int nb_super = K >> 8;
    const int nb_pairs = K >> 6;
    const size_t x_stride = size_t(K >> 5);
    const size_t tile_stride = size_t(nb_super) * 144;
    const Q8ActTile16* xt = get_q8_tile16(x, x_stride, m0, M);

    float a_c0 = 0.0f;
    float a_c1 = 0.0f;
    #pragma nounroll
    for (int c = 0; c < 2; ++c) {
        const size_t w_off = size_t(t0 + c) * tile_stride;
        q4k_i8_m16n32_v3_32leaf_into_sh(
            wg + w_off, wu + w_off,
            xt, nb_pairs, wave, lane16, half_l, sm.sh
        );
        lds_barrier_wmma();
        const float g = reduce_sh8_exact(sm.sh[0], lm, ln);
        const float u = reduce_sh8_exact(sm.sh[1], lm, ln);
        const float v = (g / (1.0f + expf(-g))) * u;
        if (c == 0) {
            a_c0 = v;
        } else {
            a_c1 = v;
        }
        lds_barrier_wmma();
    }

    // Switch union from sh -> pack.act[16][33]
    sm.pack.act[lm][ln]      = a_c0;
    sm.pack.act[lm][16 + ln] = a_c1;
    lds_barrier_wmma();

    // Pack 16 rows x 32 cols directly into Q8ActTile16 (0-bit identical to mg_pack_q8_batch_t16)
    const int nblk_out = N >> 5;
    for (int r = wave; r < 16; r += 8) {
        const int gm = m0 + r;
        if (gm >= M) continue;
        const float v = sm.pack.act[r][lane];
        float amax = fabsf(v);
        amax = fmaxf(amax, __shfl_xor(amax, 16, 32));
        amax = fmaxf(amax, __shfl_xor(amax, 8, 32));
        amax = fmaxf(amax, __shfl_xor(amax, 4, 32));
        amax = fmaxf(amax, __shfl_xor(amax, 2, 32));
        amax = fmaxf(amax, __shfl_xor(amax, 1, 32));
        const float sum_v = wave_reduce_sum(v);
        const float d = amax / 127.0f;
        const float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        sm.pack.qbuf[tid] = static_cast<int8_t>(rintf(v * id));
        __syncwarp();
        if (lane == 0) {
            const int base = wave << 5;
            uint32_t p[8];
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                const int b = base + (k << 2);
                p[k] = (uint32_t(uint8_t(sm.pack.qbuf[b + 0]))) |
                       (uint32_t(uint8_t(sm.pack.qbuf[b + 1])) << 8) |
                       (uint32_t(uint8_t(sm.pack.qbuf[b + 2])) << 16) |
                       (uint32_t(uint8_t(sm.pack.qbuf[b + 3])) << 24);
            }
            const uint4 vq0 = make_uint4(p[0], p[1], p[2], p[3]);
            const uint4 vq1 = make_uint4(p[4], p[5], p[6], p[7]);
            const int mt = gm >> 4;
            const int ml = gm & 15;
            Q8ActTile16* pt = packed_out + size_t(mt) * size_t(nblk_out);
            pt[blk].d_half[ml & 1][ml >> 1] = d;
            pt[blk].s_half[ml & 1][ml >> 1] = sum_v;
            pt[blk].q0[ml] = vq0;
            pt[blk].q1[ml] = vq1;
            if (gm == M - 1) {
                for (int pad = ml + 1; pad < 16; ++pad) {
                    pt[blk].d_half[pad & 1][pad >> 1] = d;
                    pt[blk].s_half[pad & 1][pad >> 1] = sum_v;
                    pt[blk].q0[pad] = vq0;
                    pt[blk].q1[pad] = vq1;
                }
            }
        }
    }
}

// 24. Phase 26-E v4: Full 4-WG/CU Fused FFN Gate+Up+SwiGLU+Q8ActTile16 Pack (BM=16, BN=32, <=96 VGPRs, 16 KB union LDS).
// Uses single-weight-stream dual-subblock interleaved m16n16_v3 (4 WGs/CU!) sequentially for wg then wu,
// eliminating register pressure & cache-line conflicts on weight-bandwidth-bound m<=16 FFN (0-bit exact!).
// Grid: (N / 32, (M + 15) / 16, 1), Block: (256, 1, 1)
extern "C" __global__ __launch_bounds__(256, 4) void mg_ffn_gu_swiglu_pack_i8_exact_m16n32_v4_rp(
    const uint4* __restrict__ wg,
    const uint4* __restrict__ wu,
    const Q8ActTile16* __restrict__ x,
    Q8ActTile16* __restrict__ packed_out,
    int K,
    int N,
    int M
) {
    union SharedMem {
        float sh[2][8][16][16];
        struct {
            float act[16][33];
            int8_t qbuf[256];
        } pack;
    };
    __shared__ SharedMem sm;
    static_assert(sizeof(SharedMem) == 16384, "SharedMem must be exactly 16384 bytes");

    const int tid = threadIdx.x;
    const int wave = __builtin_amdgcn_readfirstlane(tid >> 5);
    const int lane = tid & 31;
    const int lane16 = lane & 15;
    const int half_l = lane >> 4;
    const int lm = tid >> 4;
    const int ln = tid & 15;

    const int blk = blockIdx.x;
    const int t0 = blk * 2;
    const int m0 = blockIdx.y * 16;
    const int nb_super = K >> 8;
    const int nb_pairs = K >> 6;
    const size_t x_stride = size_t(K >> 5);
    const size_t tile_stride = size_t(nb_super) * 144;
    const Q8ActTile16* xt = get_q8_tile16(x, x_stride, m0, M);

    float a_c0 = 0.0f;
    float a_c1 = 0.0f;
    #pragma nounroll
    for (int c = 0; c < 2; ++c) {
        const size_t w_off = size_t(t0 + c) * tile_stride;
        q4k_i8_m16n16_v3_32leaf_into_sh(wg + w_off, xt, nb_pairs, wave, lane16, half_l, sm.sh[0], sm.sh[1]);
        lds_barrier_wmma();
        const float g = reduce_sh8_exact(sm.sh[0], lm, ln);
        const float sg = g / (1.0f + expf(-g));
        lds_barrier_wmma();

        q4k_i8_m16n16_v3_32leaf_into_sh(wu + w_off, xt, nb_pairs, wave, lane16, half_l, sm.sh[0], sm.sh[1]);
        lds_barrier_wmma();
        const float u = reduce_sh8_exact(sm.sh[0], lm, ln);
        const float v = sg * u;
        if (c == 0) {
            a_c0 = v;
        } else {
            a_c1 = v;
        }
        lds_barrier_wmma();
    }

    sm.pack.act[lm][ln]      = a_c0;
    sm.pack.act[lm][16 + ln] = a_c1;
    lds_barrier_wmma();

    const int nblk_out = N >> 5;
    for (int r = wave; r < 16; r += 8) {
        const int gm = m0 + r;
        if (gm >= M) continue;
        const float v = sm.pack.act[r][lane];
        float amax = fabsf(v);
        amax = fmaxf(amax, __shfl_xor(amax, 16, 32));
        amax = fmaxf(amax, __shfl_xor(amax, 8, 32));
        amax = fmaxf(amax, __shfl_xor(amax, 4, 32));
        amax = fmaxf(amax, __shfl_xor(amax, 2, 32));
        amax = fmaxf(amax, __shfl_xor(amax, 1, 32));
        const float sum_v = wave_reduce_sum(v);
        const float d = amax / 127.0f;
        const float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        sm.pack.qbuf[tid] = static_cast<int8_t>(rintf(v * id));
        __syncwarp();
        if (lane == 0) {
            const int base = wave << 5;
            uint32_t p[8];
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                const int b = base + (k << 2);
                p[k] = (uint32_t(uint8_t(sm.pack.qbuf[b + 0]))) |
                       (uint32_t(uint8_t(sm.pack.qbuf[b + 1])) << 8) |
                       (uint32_t(uint8_t(sm.pack.qbuf[b + 2])) << 16) |
                       (uint32_t(uint8_t(sm.pack.qbuf[b + 3])) << 24);
            }
            const uint4 vq0 = make_uint4(p[0], p[1], p[2], p[3]);
            const uint4 vq1 = make_uint4(p[4], p[5], p[6], p[7]);
            const int mt = gm >> 4;
            const int ml = gm & 15;
            Q8ActTile16* pt = packed_out + size_t(mt) * size_t(nblk_out);
            pt[blk].d_half[ml & 1][ml >> 1] = d;
            pt[blk].s_half[ml & 1][ml >> 1] = sum_v;
            pt[blk].q0[ml] = vq0;
            pt[blk].q1[ml] = vq1;
            if (gm == M - 1) {
                for (int pad = ml + 1; pad < 16; ++pad) {
                    pt[blk].d_half[pad & 1][pad >> 1] = d;
                    pt[blk].s_half[pad & 1][pad >> 1] = sum_v;
                    pt[blk].q0[pad] = vq0;
                    pt[blk].q1[pad] = vq1;
                }
            }
        }
    }
}

// ============================================================================
// Phase 27 (方針 A): 16-Head Canonical FP16 WMMA FlashAttention Suite (gfx1100)
// + Fused Post-Norm + Residual Add + Next RMSNorm->FP16 (Fast Mode)
//
// Exploits Muse Glimmer 1.5's 16:1 GQA (32 Q heads, 2 KV heads, head_dim=128):
// - Every single token has 16 Q heads per KV head -> 1 exact 16x16x128 FP16 WMMA!
// - Canonical chunked split assignment:
//     SWA    (swa_window > 0): 128-token chunks (c = t >> 7), s = c & 15 (16 splits)
//     Global (swa_window == 0): 256-token chunks (c = t >> 8), s = c & 63 (64 splits)
// - M=1 Decode, M=2..16 Verify, M=16 2-Branch Tree (cur_split=12), Radix Cache,
//   and M=17..512 Batch Prefill ALL execute the EXACT SAME `fa16_wmma_block` tile
//   in the EXACT SAME split & ascending online merge order -> 100% 0-bit identical!
// - Zero bank conflicts (`lds_k[16][17]`, `lds_vt[128][24]`, `lds_p[W][16][24]`),
//   q_reg[8] in VGPRs, RDNA3 DPP/ds_swizzle 4-way batched softmax, Bc=32 cooperative
//   loads, lds_barrier_wmma (0 buffer_gl0_inv), <= 32 KB LDS (2 WGs/CU), 0 spills!
// ============================================================================

// 24. Fused Post-Norm + Residual Add + Next Weighted RMSNorm -> FP16 (Fast Mode).
// Grid: (M, 1, 1), Block: (256, 1, 1)
extern "C" __global__ __launch_bounds__(256) void mg_post_norm_add_rms_f16_batch(
    const float* __restrict__ branch,
    const float* __restrict__ post_w,
    float* __restrict__ residual,
    const float* __restrict__ next_w,
    H* __restrict__ out_f16,
    int M,
    int dim,
    float eps
) {
    __shared__ float sh_b[8];
    __shared__ float sh_r[8];
    const int m = blockIdx.x;
    if (m >= M) return;
    const int tid = threadIdx.x;
    const float* bm = branch + size_t(m) * size_t(dim);
    float* rm = residual + size_t(m) * size_t(dim);
    H* om = out_f16 + size_t(m) * size_t(dim);

    float sq_b = 0.0f;
    for (int j = tid; j < dim; j += 256) {
        const float v = bm[j];
        sq_b = fmaf(v, v, sq_b);
    }
    const float total_sq_b = block256_reduce_sum(sq_b, sh_b);
    const float inv_b = rsqrtf(total_sq_b / float(dim) + 1e-8f);
    float sq_r = 0.0f;
    for (int j = tid; j < dim; j += 256) {
        const float r = rm[j] + bm[j] * inv_b * post_w[j];
        rm[j] = r;
        sq_r = fmaf(r, r, sq_r);
    }
    const float total_sq_r = block256_reduce_sum(sq_r, sh_r);
    const float inv_r = rsqrtf(total_sq_r / float(dim) + eps);
    for (int j = tid; j < dim; j += 256) {
        om[j] = H(rm[j] * inv_r * next_w[j]);
    }
}

__device__ static __forceinline__ float fa_xor8(float v) {
    return __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(v), 0x201F));
}
__device__ static __forceinline__ float fa_xor4(float v) {
    return __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(v), 0x101F));
}
__device__ static __forceinline__ float fa_xor2(float v) {
    return __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x4E, 0xf, 0xf, true));
}
__device__ static __forceinline__ float fa_xor1(float v) {
    return __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0xB1, 0xf, 0xf, true));
}

__device__ static __forceinline__ void sub16_max_fast4(float& v0, float& v1, float& v2, float& v3) {
    const float t0_8 = fa_xor8(v0), t1_8 = fa_xor8(v1), t2_8 = fa_xor8(v2), t3_8 = fa_xor8(v3);
    v0 = fmaxf(v0, t0_8); v1 = fmaxf(v1, t1_8); v2 = fmaxf(v2, t2_8); v3 = fmaxf(v3, t3_8);
    const float t0_4 = fa_xor4(v0), t1_4 = fa_xor4(v1), t2_4 = fa_xor4(v2), t3_4 = fa_xor4(v3);
    v0 = fmaxf(v0, t0_4); v1 = fmaxf(v1, t1_4); v2 = fmaxf(v2, t2_4); v3 = fmaxf(v3, t3_4);
    v0 = fmaxf(v0, fa_xor2(v0)); v1 = fmaxf(v1, fa_xor2(v1));
    v2 = fmaxf(v2, fa_xor2(v2)); v3 = fmaxf(v3, fa_xor2(v3));
    v0 = fmaxf(v0, fa_xor1(v0)); v1 = fmaxf(v1, fa_xor1(v1));
    v2 = fmaxf(v2, fa_xor1(v2)); v3 = fmaxf(v3, fa_xor1(v3));
}

__device__ static __forceinline__ void sub16_sum_fast4(float& v0, float& v1, float& v2, float& v3) {
    const float t0_8 = fa_xor8(v0), t1_8 = fa_xor8(v1), t2_8 = fa_xor8(v2), t3_8 = fa_xor8(v3);
    v0 += t0_8; v1 += t1_8; v2 += t2_8; v3 += t3_8;
    const float t0_4 = fa_xor4(v0), t1_4 = fa_xor4(v1), t2_4 = fa_xor4(v2), t3_4 = fa_xor4(v3);
    v0 += t0_4; v1 += t1_4; v2 += t2_4; v3 += t3_4;
    v0 += fa_xor2(v0); v1 += fa_xor2(v1); v2 += fa_xor2(v2); v3 += fa_xor2(v3);
    v0 += fa_xor1(v0); v1 += fa_xor1(v1); v2 += fa_xor1(v2); v3 += fa_xor1(v3);
}

__device__ static __forceinline__ void load_q16_to_regs(
    const float* __restrict__ q,
    int m_tok,
    int kv_h,
    int n_head,
    int lane16,
    Frag q_reg[8]
) {
    const int h = kv_h * 16 + lane16;
    const float4* q4 = reinterpret_cast<const float4*>(q + (size_t(m_tok) * size_t(n_head) + size_t(h)) * 128);
    #pragma unroll
    for (int db = 0; db < 8; ++db) {
        const float4 a = q4[db * 4 + 0];
        const float4 b = q4[db * 4 + 1];
        const float4 c = q4[db * 4 + 2];
        const float4 d = q4[db * 4 + 3];
        Frag f;
        f[ 0] = H(a.x); f[ 1] = H(a.y); f[ 2] = H(a.z); f[ 3] = H(a.w);
        f[ 4] = H(b.x); f[ 5] = H(b.y); f[ 6] = H(b.z); f[ 7] = H(b.w);
        f[ 8] = H(c.x); f[ 9] = H(c.y); f[10] = H(c.z); f[11] = H(c.w);
        f[12] = H(d.x); f[13] = H(d.y); f[14] = H(d.z); f[15] = H(d.w);
        q_reg[db] = f;
    }
}

__device__ static __forceinline__ int fa16_kv_slot(
    int blk_slot,
    int tk,
    int t_load,
    int pos0,
    int cur_split,
    bool is_b,
    int swa_slots
) {
    int sl = blk_slot + tk;
    if (is_b && t_load > pos0) sl += (cur_split - 1);
    if (swa_slots > 0) {
        if (sl >= swa_slots) sl -= swa_slots;
        if (sl >= swa_slots) sl -= swa_slots;
    }
    return sl;
}

// Cooperatively load one 16-key K/V tile into zero-bank-conflict LDS (`lds_k[16][17]`, `lds_vt[128][24]`).
// Fast branchless overlapped path for full non-wrapping blocks (`cta_full`); general masked path for boundaries.
template<int N_THREADS>
__device__ static __forceinline__ void load_kv16_coop(
    const __half* __restrict__ k_cache,
    const __half* __restrict__ v_cache,
    uint4 lds_k[16][17],
    H lds_vt[128][24],
    int tid,
    int kv_h,
    int n_kv,
    int tb0,
    int blk_slot,
    int start_first,
    int pos_last,
    int pos0,
    int cur_split,
    bool is_b,
    int swa_slots
) {
    constexpr int K_ITERS = 256 / N_THREADS;
    constexpr int V_ITERS = 256 / N_THREADS;
    const bool cta_full = (tb0 >= start_first) && (tb0 + 15 <= pos_last)
        && !is_b && (swa_slots == 0 || blk_slot + 15 < swa_slots);

    if (__builtin_expect(cta_full, 1)) {
        // 1. Issue K global_load_b128 in overlapped batches of up to 2 (<= 8 VGPRs live, 0 spills!)
        constexpr int K_CHUNK = (K_ITERS >= 2) ? 2 : K_ITERS;
        for (int b = 0; b < K_ITERS; b += K_CHUNK) {
            uint4 k_buf[K_CHUNK];
            #pragma unroll
            for (int j = 0; j < K_CHUNK; ++j) {
                const int idx = tid + (b + j) * N_THREADS;
                const int tk = idx >> 4;
                const int c8 = idx & 15;
                const size_t base = (size_t(blk_slot + tk) * size_t(n_kv) + size_t(kv_h)) * 128;
                k_buf[j] = reinterpret_cast<const uint4*>(k_cache + base)[c8];
            }
            #pragma unroll
            for (int j = 0; j < K_CHUNK; ++j) {
                const int idx = tid + (b + j) * N_THREADS;
                lds_k[idx >> 4][idx & 15] = k_buf[j];
            }
        }

        // 2. Issue V global_load_b64 in overlapped batches of up to 2 key-pairs (4 loads in flight, <= 8 VGPRs)
        constexpr int V_CHUNK = (V_ITERS >= 2) ? 2 : V_ITERS;
        for (int b = 0; b < V_ITERS; b += V_CHUNK) {
            uint2 v0_buf[V_CHUNK];
            uint2 v1_buf[V_CHUNK];
            #pragma unroll
            for (int j = 0; j < V_CHUNK; ++j) {
                const int idx = tid + (b + j) * N_THREADS;
                const int tk0 = (idx >> 5) * 2;
                const int c4 = idx & 31;
                const size_t base0 = (size_t(blk_slot + tk0) * size_t(n_kv) + size_t(kv_h)) * 128;
                const size_t base1 = base0 + size_t(n_kv) * 128;
                v0_buf[j] = reinterpret_cast<const uint2*>(v_cache + base0)[c4];
                v1_buf[j] = reinterpret_cast<const uint2*>(v_cache + base1)[c4];
            }
            #pragma unroll
            for (int j = 0; j < V_CHUNK; ++j) {
                const int idx = tid + (b + j) * N_THREADS;
                const int tk0 = (idx >> 5) * 2;
                const int d0 = (idx & 31) * 4;
                const uint2 v0 = v0_buf[j];
                const uint2 v1 = v1_buf[j];
                *reinterpret_cast<uint32_t*>(&lds_vt[d0 + 0][tk0]) = (v0.x & 0xFFFFu) | ((v1.x & 0xFFFFu) << 16);
                *reinterpret_cast<uint32_t*>(&lds_vt[d0 + 1][tk0]) = (v0.x >> 16)     | (v1.x & 0xFFFF0000u);
                *reinterpret_cast<uint32_t*>(&lds_vt[d0 + 2][tk0]) = (v0.y & 0xFFFFu) | ((v1.y & 0xFFFFu) << 16);
                *reinterpret_cast<uint32_t*>(&lds_vt[d0 + 3][tk0]) = (v0.y >> 16)     | (v1.y & 0xFFFF0000u);
            }
        }
        return;
    }

    // Boundary / wrap / Branch-B path
    #pragma unroll
    for (int i = 0; i < K_ITERS; ++i) {
        const int idx = tid + i * N_THREADS;
        const int tk = idx >> 4;
        const int c8 = idx & 15;
        const int t_load = tb0 + tk;
        if (t_load >= start_first && t_load <= pos_last) {
            const int sl = fa16_kv_slot(blk_slot, tk, t_load, pos0, cur_split, is_b, swa_slots);
            const size_t base = (size_t(sl) * size_t(n_kv) + size_t(kv_h)) * 128;
            lds_k[tk][c8] = reinterpret_cast<const uint4*>(k_cache + base)[c8];
        } else {
            lds_k[tk][c8] = uint4{};
        }
    }
    #pragma unroll
    for (int i = 0; i < V_ITERS; ++i) {
        const int idx = tid + i * N_THREADS;
        const int kp = idx >> 5;
        const int c4 = idx & 31;
        const int tk0 = kp * 2;
        const int tk1 = tk0 + 1;
        const int t0 = tb0 + tk0;
        const int t1 = tb0 + tk1;
        uint2 v0 = uint2{};
        uint2 v1 = uint2{};
        if (t0 >= start_first && t0 <= pos_last) {
            const int sl = fa16_kv_slot(blk_slot, tk0, t0, pos0, cur_split, is_b, swa_slots);
            const size_t base = (size_t(sl) * size_t(n_kv) + size_t(kv_h)) * 128;
            v0 = reinterpret_cast<const uint2*>(v_cache + base)[c4];
        }
        if (t1 >= start_first && t1 <= pos_last) {
            const int sl = fa16_kv_slot(blk_slot, tk1, t1, pos0, cur_split, is_b, swa_slots);
            const size_t base = (size_t(sl) * size_t(n_kv) + size_t(kv_h)) * 128;
            v1 = reinterpret_cast<const uint2*>(v_cache + base)[c4];
        }
        const int d0 = c4 * 4;
        *reinterpret_cast<uint32_t*>(&lds_vt[d0 + 0][tk0]) = (v0.x & 0xFFFFu) | ((v1.x & 0xFFFFu) << 16);
        *reinterpret_cast<uint32_t*>(&lds_vt[d0 + 1][tk0]) = (v0.x >> 16)     | (v1.x & 0xFFFF0000u);
        *reinterpret_cast<uint32_t*>(&lds_vt[d0 + 2][tk0]) = (v0.y & 0xFFFFu) | ((v1.y & 0xFFFFu) << 16);
        *reinterpret_cast<uint32_t*>(&lds_vt[d0 + 3][tk0]) = (v0.y >> 16)     | (v1.y & 0xFFFF0000u);
    }
}

// Canonical 16-head x 16-key FP16 WMMA online-softmax block.
// Shared verbatim by M=1 Decode, M=2..16 Verify, M=16 2-Branch Tree, Radix Cache, and Prefill
// -> 100% 0-bit identical FP32 accumulation across all paths!
__device__ static __forceinline__ void fa16_wmma_block(
    const Frag q_reg[8],
    const uint4 lds_k[16][17],
    const H lds_vt[128][24],
    H lds_p_wave[16][24],
    int lane16,
    int half_l,
    int tb0,
    int start_w,
    int pos_w,
    bool full_blk,
    float kq_scale_log2,
    float m_i[8],
    float l_i[8],
    Acc o_acc[8]
) {
    // 1. S = Q (16x128) x K^T (128x16) via 8 FP16 WMMAs
    Acc s_acc = {};
    const uint4* kr = lds_k[lane16];
    #pragma unroll
    for (int db = 0; db < 8; ++db) {
        Frag kf;
        uint4* kp = reinterpret_cast<uint4*>(&kf);
        kp[0] = kr[db * 2 + 0];
        kp[1] = kr[db * 2 + 1];
        s_acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(q_reg[db], kf, s_acc);
    }
    __builtin_amdgcn_sched_barrier(0);

    // 2. Canonical online softmax across 16 keys (batched 4-way RDNA3 DPP/ds_swizzle)
    const bool valid = full_blk || ((tb0 + lane16) >= start_w && (tb0 + lane16) <= pos_w);
    #pragma unroll
    for (int l = 0; l < 8; ++l) {
        s_acc[l] = valid ? (s_acc[l] * kq_scale_log2) : -INFINITY;
    }

    float mb0 = s_acc[0], mb1 = s_acc[1], mb2 = s_acc[2], mb3 = s_acc[3];
    float mb4 = s_acc[4], mb5 = s_acc[5], mb6 = s_acc[6], mb7 = s_acc[7];
    sub16_max_fast4(mb0, mb1, mb2, mb3);
    sub16_max_fast4(mb4, mb5, mb6, mb7);
    const float m_blk[8] = { mb0, mb1, mb2, mb3, mb4, mb5, mb6, mb7 };

    #pragma unroll
    for (int l = 0; l < 8; ++l) {
        const float m_new = fmaxf(m_i[l], m_blk[l]);
        if (__builtin_expect(m_new > m_i[l], 0)) {
            const float alpha = (l_i[l] > 0.0f) ? exp2f(m_i[l] - m_new) : 0.0f;
            l_i[l] *= alpha;
            #pragma unroll
            for (int db = 0; db < 8; ++db) {
                o_acc[db][l] *= alpha;
            }
            m_i[l] = m_new;
        }
        const float pv = valid ? exp2f(s_acc[l] - m_i[l]) : 0.0f;
        s_acc[l] = pv;
        lds_p_wave[2 * l + half_l][lane16] = H(pv);
    }

    float lb0 = s_acc[0], lb1 = s_acc[1], lb2 = s_acc[2], lb3 = s_acc[3];
    float lb4 = s_acc[4], lb5 = s_acc[5], lb6 = s_acc[6], lb7 = s_acc[7];
    sub16_sum_fast4(lb0, lb1, lb2, lb3);
    sub16_sum_fast4(lb4, lb5, lb6, lb7);
    l_i[0] += lb0; l_i[1] += lb1; l_i[2] += lb2; l_i[3] += lb3;
    l_i[4] += lb4; l_i[5] += lb5; l_i[6] += lb6; l_i[7] += lb7;
    asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");

    // 3. O += P (16x16) x V (16x128) via 8 FP16 WMMAs.
    // On partial boundary blocks (!full_blk), zero out-of-window V elements in fv using wave-uniform
    // SGPR masks (0 extra VGPRs!) so RDNA3 v_wmma_f32_16x16x16_f16 is 100% 0-bit identical across all paths.
    Frag fp;
    {
        const uint4* pr = reinterpret_cast<const uint4*>(lds_p_wave[lane16]);
        uint4* pp = reinterpret_cast<uint4*>(&fp);
        pp[0] = pr[0];
        pp[1] = pr[1];
    }
    const int lo = __builtin_amdgcn_readfirstlane(max(0, start_w - tb0));
    const int hi = __builtin_amdgcn_readfirstlane(min(15, pos_w - tb0));
    #pragma unroll
    for (int db = 0; db < 8; ++db) {
        Frag fv;
        const uint4* vr = reinterpret_cast<const uint4*>(lds_vt[db * 16 + lane16]);
        uint4* vp = reinterpret_cast<uint4*>(&fv);
        vp[0] = vr[0];
        vp[1] = vr[1];
        if (__builtin_expect(!full_blk, 0)) {
            uint32_t* vp32 = reinterpret_cast<uint32_t*>(&fv);
            #pragma unroll
            for (int p = 0; p < 8; ++p) {
                const int k0 = p * 2;
                const int k1 = k0 + 1;
                const uint32_t m = ((k0 >= lo && k0 <= hi) ? 0x0000FFFFu : 0u)
                                 | ((k1 >= lo && k1 <= hi) ? 0xFFFF0000u : 0u);
                vp32[p] &= m;
            }
        }
        o_acc[db] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fp, fv, o_acc[db]);
    }
}

// 25. M=1 Decode Canonical 16-Head FP16 WMMA Split-KV (1 wave/CTA = ZERO s_barrier, 1.0x HBM read!).
// Grid: (n_splits, n_kv, 1), Block: (32, 1, 1)  [n_splits = 16 for SWA, 64 for Global]
__device__ static __forceinline__ void mg_gqa_fa16_wmma_m1_split_kv_impl(
    const float* __restrict__ q,
    const __half* __restrict__ k_cache,
    const __half* __restrict__ v_cache,
    float* __restrict__ part_m,
    float* __restrict__ part_l,
    float* __restrict__ part_o,
    int n_head,
    int n_kv,
    int pos,
    int swa_window,
    int swa_slots,
    int n_splits,
    float kq_scale
) {
    __shared__ uint4 lds_k[16][17];
    __shared__ H lds_vt[128][24];
    __shared__ H lds_p[16][24];

    const int s = blockIdx.x;
    const int kv_h = blockIdx.y;
    if (s >= n_splits || kv_h >= n_kv) return;
    const int lane = threadIdx.x;
    const int lane16 = lane & 15;
    const int half_l = lane >> 4;

    const int start = (swa_window > 0 && pos >= swa_window) ? (pos - swa_window + 1) : 0;
    const int chunk_shift = (swa_window > 0) ? 7 : 8;
    const int blks_per_chunk = 1 << (chunk_shift - 4); // 8 for SWA, 16 for Global
    const int split_mask = n_splits - 1;
    const int c_min = start >> chunk_shift;
    const int c_max = (pos >> chunk_shift) + 1;
    const int c_first = c_min + ((s - (c_min & split_mask)) & split_mask);

    if (c_first >= c_max) {
        if (lane16 == 0) {
            #pragma unroll
            for (int l = 0; l < 8; ++l) {
                const int h = kv_h * 16 + 2 * l + half_l;
                const size_t idx = size_t(h) * size_t(n_splits) + size_t(s);
                part_m[idx] = -INFINITY;
                part_l[idx] = 0.0f;
            }
        }
        return;
    }

    constexpr float LOG2E = 1.44269504088896340736f;
    const float kq_scale_log2 = kq_scale * LOG2E;

    Frag q_reg[8];
    load_q16_to_regs(q, 0, kv_h, n_head, lane16, q_reg);

    float m_i[8];
    float l_i[8];
    Acc o_acc[8];
    #pragma unroll
    for (int l = 0; l < 8; ++l) {
        m_i[l] = -INFINITY;
        l_i[l] = 0.0f;
        o_acc[l] = {};
    }

    for (int c = c_first; c < c_max; c += n_splits) {
        const int c_t0 = c << chunk_shift;
        const int chunk_slot = (swa_slots > 0) ? (c_t0 % swa_slots) : c_t0;
        for (int b_loc = 0; b_loc < blks_per_chunk; ++b_loc) {
            const int tb0 = c_t0 + (b_loc << 4);
            if (tb0 + 15 < start) continue;
            if (tb0 > pos) break;
            int blk_slot = chunk_slot + (b_loc << 4);
            if (swa_slots > 0 && blk_slot >= swa_slots) blk_slot -= swa_slots;

            load_kv16_coop<32>(
                k_cache, v_cache, lds_k, lds_vt, lane, kv_h, n_kv,
                tb0, blk_slot, start, pos, pos, 0, false, swa_slots
            );
            asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
            const bool full_blk = (tb0 >= start) && (tb0 + 15 <= pos);
            fa16_wmma_block(
                q_reg, lds_k, lds_vt, lds_p, lane16, half_l,
                tb0, start, pos, full_blk, kq_scale_log2, m_i, l_i, o_acc
            );
            asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
        }
    }

    #pragma unroll
    for (int l = 0; l < 8; ++l) {
        const int h = kv_h * 16 + 2 * l + half_l;
        const size_t idx = size_t(h) * size_t(n_splits) + size_t(s);
        if (lane16 == 0) {
            part_m[idx] = (l_i[l] > 0.0f) ? m_i[l] : -INFINITY;
            part_l[idx] = l_i[l];
        }
        float* dst = part_o + idx * 128;
        #pragma unroll
        for (int db = 0; db < 8; ++db) {
            dst[db * 16 + lane16] = o_acc[db][l];
        }
    }
}

extern "C" __global__ __launch_bounds__(32) void mg_gqa_fa16_wmma_m1_split_kv(
    const float* __restrict__ q,
    const __half* __restrict__ k_cache,
    const __half* __restrict__ v_cache,
    float* __restrict__ part_m,
    float* __restrict__ part_l,
    float* __restrict__ part_o,
    int n_head,
    int n_kv,
    int pos,
    int swa_window,
    int swa_slots,
    int n_splits,
    float kq_scale
) {
    mg_gqa_fa16_wmma_m1_split_kv_impl(
        q, k_cache, v_cache, part_m, part_l, part_o,
        n_head, n_kv, pos, swa_window, swa_slots, n_splits, kq_scale
    );
}

extern "C" __global__ __launch_bounds__(32) void mg_gqa_fa16_wmma_m1_split_kv_dev(
    const float* __restrict__ q,
    const __half* __restrict__ k_cache,
    const __half* __restrict__ v_cache,
    float* __restrict__ part_m,
    float* __restrict__ part_l,
    float* __restrict__ part_o,
    int n_head,
    int n_kv,
    const int* __restrict__ d_params,
    int swa_window,
    int swa_slots,
    int n_splits,
    float kq_scale
) {
    mg_gqa_fa16_wmma_m1_split_kv_impl(
        q, k_cache, v_cache, part_m, part_l, part_o,
        n_head, n_kv, d_params[1], swa_window, swa_slots, n_splits, kq_scale
    );
}

// 26. M=2..16 Verify & 2-Branch Tree (cur_split in {0, 12}) Canonical 16-Head FP16 WMMA Split-KV.
// 4 waves = 4 tokens x 16 heads = 64 queries/CTA sharing Bc=32 keys (24.1 KB LDS = 2 WGs/CU).
// Grid: (n_splits, n_kv, (M + 3) / 4), Block: (128, 1, 1)
__device__ static __forceinline__ void mg_gqa_fa16_wmma_verify_split_kv_impl(
    const float* __restrict__ q,
    const __half* __restrict__ k_cache,
    const __half* __restrict__ v_cache,
    float* __restrict__ part_m,
    float* __restrict__ part_l,
    float* __restrict__ part_o,
    int n_head,
    int n_kv,
    int pos0,
    int cur_split,
    int swa_window,
    int swa_slots,
    int n_splits,
    float kq_scale,
    int M
) {
    __shared__ uint4 lds_k[2][16][17];
    __shared__ H lds_vt[2][128][24];
    __shared__ H lds_p[4][16][24];

    const int s = blockIdx.x;
    const int kv_h = blockIdx.y;
    const int m_base = blockIdx.z * 4;
    if (s >= n_splits || kv_h >= n_kv || m_base >= M) return;

    const int tid = threadIdx.x;
    const int wid = __builtin_amdgcn_readfirstlane(tid >> 5); // 0..3 (4 tokens)
    const int lane = tid & 31;
    const int lane16 = lane & 15;
    const int half_l = lane >> 4;

    const int m_cnt = min(4, M - m_base);
    const bool is_b = (cur_split > 0 && m_base >= cur_split);
    const int pos_first = is_b ? (pos0 + 1 + (m_base - cur_split)) : (pos0 + m_base);
    const int pos_last = pos_first + m_cnt - 1;
    const int start_first = (swa_window > 0 && pos_first >= swa_window) ? (pos_first - swa_window + 1) : 0;

    const int chunk_shift = (swa_window > 0) ? 7 : 8;
    const int pairs_per_chunk = 1 << (chunk_shift - 5); // 4 for SWA (128), 8 for Global (256)
    const int split_mask = n_splits - 1;
    const int c_min = start_first >> chunk_shift;
    const int c_max = (pos_last >> chunk_shift) + 1;
    const int c_first = c_min + ((s - (c_min & split_mask)) & split_mask);

    const int m_tok = m_base + wid;
    const bool active_w = (wid < m_cnt);
    if (c_first >= c_max) {
        if (active_w && lane16 == 0) {
            #pragma unroll
            for (int l = 0; l < 8; ++l) {
                const int h = kv_h * 16 + 2 * l + half_l;
                const size_t idx = (size_t(m_tok) * size_t(n_head) + size_t(h)) * size_t(n_splits) + size_t(s);
                part_m[idx] = -INFINITY;
                part_l[idx] = 0.0f;
            }
        }
        return;
    }

    constexpr float LOG2E = 1.44269504088896340736f;
    const float kq_scale_log2 = kq_scale * LOG2E;

    const int pos_w = pos_first + wid;
    const int start_w = (swa_window > 0 && pos_w >= swa_window) ? (pos_w - swa_window + 1) : 0;

    Frag q_reg[8];
    if (active_w) {
        load_q16_to_regs(q, m_tok, kv_h, n_head, lane16, q_reg);
    }

    float m_i[8];
    float l_i[8];
    Acc o_acc[8];
    #pragma unroll
    for (int l = 0; l < 8; ++l) {
        m_i[l] = -INFINITY;
        l_i[l] = 0.0f;
        o_acc[l] = {};
    }

    for (int c = c_first; c < c_max; c += n_splits) {
        const int c_t0 = c << chunk_shift;
        const int chunk_slot = (swa_slots > 0) ? (c_t0 % swa_slots) : c_t0;
        for (int bp = 0; bp < pairs_per_chunk; ++bp) {
            const int tb0 = c_t0 + (bp << 5);
            if (tb0 + 31 < start_first) continue;
            if (tb0 > pos_last) break;
            const bool has_sub0 = (tb0 + 15 >= start_first) && (tb0 <= pos_last);
            const bool has_sub1 = (tb0 + 31 >= start_first) && (tb0 + 16 <= pos_last);

            if (has_sub0) {
                int blk_slot0 = chunk_slot + (bp << 5);
                if (swa_slots > 0 && blk_slot0 >= swa_slots) blk_slot0 -= swa_slots;
                load_kv16_coop<128>(
                    k_cache, v_cache, lds_k[0], lds_vt[0], tid, kv_h, n_kv,
                    tb0, blk_slot0, start_first, pos_last, pos0, cur_split, is_b, swa_slots
                );
            }
            if (has_sub1) {
                int blk_slot1 = chunk_slot + (bp << 5) + 16;
                if (swa_slots > 0 && blk_slot1 >= swa_slots) blk_slot1 -= swa_slots;
                load_kv16_coop<128>(
                    k_cache, v_cache, lds_k[1], lds_vt[1], tid, kv_h, n_kv,
                    tb0 + 16, blk_slot1, start_first, pos_last, pos0, cur_split, is_b, swa_slots
                );
            }
            lds_barrier_wmma();

            if (active_w) {
                if (has_sub0 && (tb0 + 15 >= start_w) && (tb0 <= pos_w)) {
                    const bool full0 = (tb0 >= start_w) && (tb0 + 15 <= pos_w);
                    fa16_wmma_block(
                        q_reg, lds_k[0], lds_vt[0], lds_p[wid], lane16, half_l,
                        tb0, start_w, pos_w, full0, kq_scale_log2, m_i, l_i, o_acc
                    );
                }
                if (has_sub1 && (tb0 + 31 >= start_w) && (tb0 + 16 <= pos_w)) {
                    const bool full1 = (tb0 + 16 >= start_w) && (tb0 + 31 <= pos_w);
                    fa16_wmma_block(
                        q_reg, lds_k[1], lds_vt[1], lds_p[wid], lane16, half_l,
                        tb0 + 16, start_w, pos_w, full1, kq_scale_log2, m_i, l_i, o_acc
                    );
                }
            }
            lds_barrier_wmma();
        }
    }

    if (active_w) {
        #pragma unroll
        for (int l = 0; l < 8; ++l) {
            const int h = kv_h * 16 + 2 * l + half_l;
            const size_t idx = (size_t(m_tok) * size_t(n_head) + size_t(h)) * size_t(n_splits) + size_t(s);
            if (lane16 == 0) {
                part_m[idx] = (l_i[l] > 0.0f) ? m_i[l] : -INFINITY;
                part_l[idx] = l_i[l];
            }
            float* dst = part_o + idx * 128;
            #pragma unroll
            for (int db = 0; db < 8; ++db) {
                dst[db * 16 + lane16] = o_acc[db][l];
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(128, 2) void mg_gqa_fa16_wmma_verify_split_kv(
    const float* __restrict__ q,
    const __half* __restrict__ k_cache,
    const __half* __restrict__ v_cache,
    float* __restrict__ part_m,
    float* __restrict__ part_l,
    float* __restrict__ part_o,
    int n_head,
    int n_kv,
    int pos0,
    int swa_window,
    int swa_slots,
    int n_splits,
    float kq_scale,
    int M
) {
    mg_gqa_fa16_wmma_verify_split_kv_impl(
        q, k_cache, v_cache, part_m, part_l, part_o,
        n_head, n_kv, pos0, 0, swa_window, swa_slots, n_splits, kq_scale, M
    );
}

extern "C" __global__ __launch_bounds__(128, 2) void mg_gqa_fa16_wmma_verify_split_kv_dev(
    const float* __restrict__ q,
    const __half* __restrict__ k_cache,
    const __half* __restrict__ v_cache,
    float* __restrict__ part_m,
    float* __restrict__ part_l,
    float* __restrict__ part_o,
    int n_head,
    int n_kv,
    const int* __restrict__ d_params,
    int swa_window,
    int swa_slots,
    int n_splits,
    float kq_scale,
    int M
) {
    mg_gqa_fa16_wmma_verify_split_kv_impl(
        q, k_cache, v_cache, part_m, part_l, part_o,
        n_head, n_kv, d_params[1], d_params[3], swa_window, swa_slots, n_splits, kq_scale, M
    );
}

// Phase 29-A: Arbitrary DDTree-aware FA16 WMMA Verify Split-KV (M <= 32, 0-bit identical to M=1 FA16 WMMA).
// Uses full-speed shared cooperative KV loads for all past sub-blocks (tb + 15 < pos0);
// for the final 1-2 sub-blocks overlapping pos0, cooperatively loads each active wave's path KV.
// Grid: (n_splits, n_kv, (M + 3) / 4), Block: (128, 1, 1)
extern "C" __global__ __launch_bounds__(128, 2) void mg_gqa_fa16_wmma_verify_ddtree_dev(
    const float* __restrict__ q,
    const __half* __restrict__ k_cache,
    const __half* __restrict__ v_cache,
    float* __restrict__ part_m,
    float* __restrict__ part_l,
    float* __restrict__ part_o,
    int n_head,
    int n_kv,
    const int* __restrict__ d_params,
    const int* __restrict__ tree_depth,
    const uint8_t* __restrict__ tree_path_slot,
    int swa_window,
    int swa_slots,
    int n_splits,
    float kq_scale,
    int M
) {
    __shared__ uint4 lds_k[16][17];
    __shared__ H lds_vt[128][24];
    __shared__ H lds_p[4][16][24];

    const int s = blockIdx.x;
    const int kv_h = blockIdx.y;
    const int m_base = blockIdx.z * 4;
    if (s >= n_splits || kv_h >= n_kv || m_base >= M) return;

    const int tid = threadIdx.x;
    const int wid = __builtin_amdgcn_readfirstlane(tid >> 5);
    const int lane = tid & 31;
    const int lane16 = lane & 15;
    const int half_l = lane >> 4;

    const int pos0 = d_params[1];
    const int m_cnt = min(4, M - m_base);
    int pos_max = -1;
    int start_min = 0x7fffffff;
    int pos_w = -1;
    int start_w = 0;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        if (i < m_cnt) {
            const int p = pos0 + tree_depth[m_base + i];
            const int st = (swa_window > 0 && p >= swa_window) ? (p - swa_window + 1) : 0;
            if (p > pos_max) pos_max = p;
            if (st < start_min) start_min = st;
            if (i == wid) { pos_w = p; start_w = st; }
        }
    }

    const int chunk_shift = (swa_window > 0) ? 7 : 8;
    const int blocks_per_chunk = 1 << (chunk_shift - 4);
    const int split_mask = n_splits - 1;
    const int c_min = start_min >> chunk_shift;
    const int c_max = (pos_max >> chunk_shift) + 1;
    const int c_first = c_min + ((s - (c_min & split_mask)) & split_mask);

    const int m_tok = m_base + wid;
    const bool active_w = (wid < m_cnt);
    if (c_first >= c_max) {
        if (active_w && lane16 == 0) {
            #pragma unroll
            for (int l = 0; l < 8; ++l) {
                const int h = kv_h * 16 + 2 * l + half_l;
                const size_t idx = (size_t(m_tok) * size_t(n_head) + size_t(h)) * size_t(n_splits) + size_t(s);
                part_m[idx] = -INFINITY;
                part_l[idx] = 0.0f;
            }
        }
        return;
    }

    constexpr float LOG2E = 1.44269504088896340736f;
    const float kq_scale_log2 = kq_scale * LOG2E;

    Frag q_reg[8];
    if (active_w) {
        load_q16_to_regs(q, m_tok, kv_h, n_head, lane16, q_reg);
    }

    float m_i[8];
    float l_i[8];
    Acc o_acc[8];
    #pragma unroll
    for (int l = 0; l < 8; ++l) {
        m_i[l] = -INFINITY;
        l_i[l] = 0.0f;
        o_acc[l] = {};
    }

    for (int c = c_first; c < c_max; c += n_splits) {
        const int c_t0 = c << chunk_shift;
        const int chunk_slot = (swa_slots > 0) ? (c_t0 % swa_slots) : c_t0;
        for (int b = 0; b < blocks_per_chunk; ++b) {
            const int tb = c_t0 + (b << 4);
            if (tb + 15 < start_min) continue;
            if (tb > pos_max) break;
            int blk_slot = chunk_slot + (b << 4);
            if (swa_slots > 0 && blk_slot >= swa_slots) blk_slot -= swa_slots;

            const bool is_past = (tb + 15 < pos0);
            const int n_passes = is_past ? 1 : m_cnt;
            for (int p = 0; p < n_passes; ++p) {
                if (is_past) {
                    load_kv16_coop<128>(
                        k_cache, v_cache, lds_k, lds_vt, tid, kv_h, n_kv,
                        tb, blk_slot, start_min, pos_max, pos0, 0, false, swa_slots
                    );
                } else {
                    const int mr = m_base + p;
                    const int pr = pos0 + tree_depth[mr];
                    const int sr = (swa_window > 0 && pr >= swa_window) ? (pr - swa_window + 1) : 0;
                    const int r = tid >> 3;
                    const int col = tid & 7;
                    const int t0 = tb + r;
                    int sl = -1;
                    if (t0 >= sr && t0 <= pr) {
                        if (t0 < pos0) {
                            sl = blk_slot + r;
                            if (swa_slots > 0 && sl >= swa_slots) sl -= swa_slots;
                        } else {
                            sl = pos0 + int(tree_path_slot[mr * 16 + (t0 - pos0)]);
                            if (swa_slots > 0) sl %= swa_slots;
                        }
                    }
                    #pragma unroll
                    for (int h2 = 0; h2 < 2; ++h2) {
                        const int c2 = col + h2 * 8;
                        uint4 kv_k = make_uint4(0, 0, 0, 0);
                        uint4 kv_v = make_uint4(0, 0, 0, 0);
                        if (sl >= 0) {
                            const size_t base = (size_t(sl) * size_t(n_kv) + size_t(kv_h)) * 128;
                            kv_k = reinterpret_cast<const uint4*>(k_cache + base)[c2];
                            kv_v = reinterpret_cast<const uint4*>(v_cache + base)[c2];
                        }
                        lds_k[r][c2] = kv_k;
                        const H* vh = reinterpret_cast<const H*>(&kv_v);
                        #pragma unroll
                        for (int j = 0; j < 8; ++j) {
                            lds_vt[c2 * 8 + j][r] = vh[j];
                        }
                    }
                }
                lds_barrier_wmma();

                const bool run_w = is_past ? active_w : (wid == p);
                if (run_w && (tb + 15 >= start_w) && (tb <= pos_w)) {
                    const bool full = (tb >= start_w) && (tb + 15 <= pos_w);
                    fa16_wmma_block(
                        q_reg, lds_k, lds_vt, lds_p[wid], lane16, half_l,
                        tb, start_w, pos_w, full, kq_scale_log2, m_i, l_i, o_acc
                    );
                }
                lds_barrier_wmma();
            }
        }
    }

    if (active_w) {
        #pragma unroll
        for (int l = 0; l < 8; ++l) {
            const int h = kv_h * 16 + 2 * l + half_l;
            const size_t idx = (size_t(m_tok) * size_t(n_head) + size_t(h)) * size_t(n_splits) + size_t(s);
            if (lane16 == 0) {
                part_m[idx] = (l_i[l] > 0.0f) ? m_i[l] : -INFINITY;
                part_l[idx] = l_i[l];
            }
            float* dst = part_o + idx * 128;
            #pragma unroll
            for (int db = 0; db < 8; ++db) {
                dst[db * 16 + lane16] = o_acc[db][l];
            }
        }
    }
}

// 27. Standard Prefill Canonical 16-Head FP16 WMMA FlashAttention (0-bit identical to M=1 & Verify!).
// 8 waves = 8 tokens x 16 heads = 128 queries/CTA sharing Bc=32 keys (28.1 KB LDS = 2 WGs/CU!).
// Cross-split ascending merge folds into L2-resident `out` (0 extra VGPRs, 0 extra VRAM!).
// Grid: (n_kv, (M + 7) / 8, 1), Block: (256, 1, 1)
extern "C" __global__ __launch_bounds__(256, 2) void mg_gqa_fa16_wmma_prefill(
    const float* __restrict__ q,
    const __half* __restrict__ k_cache,
    const __half* __restrict__ v_cache,
    const float* __restrict__ gate,
    float* __restrict__ out,
    int n_head,
    int n_kv,
    int pos0,
    int swa_window,
    int swa_slots,
    int n_splits,
    float kq_scale,
    int M
) {
    __shared__ uint4 lds_k[2][16][17];
    __shared__ H lds_vt[2][128][24];
    __shared__ H lds_p[8][16][24];
    __shared__ float sm_m_acc[8][16];
    __shared__ float sm_l_acc[8][16];

    const int kv_h = blockIdx.x;
    const int m_base = blockIdx.y * 8;
    if (kv_h >= n_kv || m_base >= M) return;

    const int tid = threadIdx.x;
    const int wid = __builtin_amdgcn_readfirstlane(tid >> 5); // 0..7 (8 tokens)
    const int lane = tid & 31;
    const int lane16 = lane & 15;
    const int half_l = lane >> 4;

    const int m_cnt = min(8, M - m_base);
    const int pos_first = pos0 + m_base;
    const int pos_last = pos_first + m_cnt - 1;
    const int start_first = (swa_window > 0 && pos_first >= swa_window) ? (pos_first - swa_window + 1) : 0;

    const int chunk_shift = (swa_window > 0) ? 7 : 8;
    const int pairs_per_chunk = 1 << (chunk_shift - 5);
    const int split_mask = n_splits - 1;
    const int c_min = start_first >> chunk_shift;
    const int c_max = (pos_last >> chunk_shift) + 1;
    const int s_limit = (swa_window == 0) ? min(n_splits, c_max) : n_splits;

    const int m_tok = m_base + wid;
    const bool active_w = (wid < m_cnt);
    const int pos_w = pos_first + wid;
    const int start_w = (swa_window > 0 && pos_w >= swa_window) ? (pos_w - swa_window + 1) : 0;

    constexpr float LOG2E = 1.44269504088896340736f;
    const float kq_scale_log2 = kq_scale * LOG2E;

    Frag q_reg[8];
    if (active_w) {
        load_q16_to_regs(q, m_tok, kv_h, n_head, lane16, q_reg);
    }
    if (lane < 16) {
        sm_m_acc[wid][lane] = -INFINITY;
        sm_l_acc[wid][lane] = 0.0f;
    }
    __syncwarp();

    for (int s = 0; s < s_limit; ++s) {
        const int c_first = c_min + ((s - (c_min & split_mask)) & split_mask);
        if (c_first >= c_max) continue;

        float m_i[8];
        float l_i[8];
        Acc o_chunk[8];
        #pragma unroll
        for (int l = 0; l < 8; ++l) {
            m_i[l] = -INFINITY;
            l_i[l] = 0.0f;
            o_chunk[l] = {};
        }

        for (int c = c_first; c < c_max; c += n_splits) {
            const int c_t0 = c << chunk_shift;
            const int chunk_slot = (swa_slots > 0) ? (c_t0 % swa_slots) : c_t0;
            for (int bp = 0; bp < pairs_per_chunk; ++bp) {
                const int tb0 = c_t0 + (bp << 5);
                if (tb0 + 31 < start_first) continue;
                if (tb0 > pos_last) break;
                const bool has_sub0 = (tb0 + 15 >= start_first) && (tb0 <= pos_last);
                const bool has_sub1 = (tb0 + 31 >= start_first) && (tb0 + 16 <= pos_last);

                if (has_sub0) {
                    int blk_slot0 = chunk_slot + (bp << 5);
                    if (swa_slots > 0 && blk_slot0 >= swa_slots) blk_slot0 -= swa_slots;
                    load_kv16_coop<256>(
                        k_cache, v_cache, lds_k[0], lds_vt[0], tid, kv_h, n_kv,
                        tb0, blk_slot0, start_first, pos_last, pos0, 0, false, swa_slots
                    );
                }
                if (has_sub1) {
                    int blk_slot1 = chunk_slot + (bp << 5) + 16;
                    if (swa_slots > 0 && blk_slot1 >= swa_slots) blk_slot1 -= swa_slots;
                    load_kv16_coop<256>(
                        k_cache, v_cache, lds_k[1], lds_vt[1], tid, kv_h, n_kv,
                        tb0 + 16, blk_slot1, start_first, pos_last, pos0, 0, false, swa_slots
                    );
                }
                lds_barrier_wmma();

                if (active_w) {
                    if (has_sub0 && (tb0 + 15 >= start_w) && (tb0 <= pos_w)) {
                        const bool full0 = (tb0 >= start_w) && (tb0 + 15 <= pos_w);
                        fa16_wmma_block(
                            q_reg, lds_k[0], lds_vt[0], lds_p[wid], lane16, half_l,
                            tb0, start_w, pos_w, full0, kq_scale_log2, m_i, l_i, o_chunk
                        );
                    }
                    if (has_sub1 && (tb0 + 31 >= start_w) && (tb0 + 16 <= pos_w)) {
                        const bool full1 = (tb0 + 16 >= start_w) && (tb0 + 31 <= pos_w);
                        fa16_wmma_block(
                            q_reg, lds_k[1], lds_vt[1], lds_p[wid], lane16, half_l,
                            tb0 + 16, start_w, pos_w, full1, kq_scale_log2, m_i, l_i, o_chunk
                        );
                    }
                }
                lds_barrier_wmma();
            }
        }

        // Fold split s into L2-hot `out` (0-bit identical to mg_gqa_exact_long_combine!)
        if (active_w) {
            #pragma unroll
            for (int l = 0; l < 8; ++l) {
                const float ls = l_i[l];
                if (ls > 0.0f) {
                    const int hl = 2 * l + half_l;
                    const int h = kv_h * 16 + hl;
                    float* dst = out + (size_t(m_tok) * size_t(n_head) + size_t(h)) * 128;
                    const float ms = m_i[l];
                    const float ma = sm_m_acc[wid][hl];
                    const float la = sm_l_acc[wid][hl];
                    if (la == 0.0f) {
                        #pragma unroll
                        for (int db = 0; db < 8; ++db) {
                            dst[db * 16 + lane16] = o_chunk[db][l];
                        }
                        if (lane16 == 0) {
                            sm_m_acc[wid][hl] = ms;
                            sm_l_acc[wid][hl] = ls;
                        }
                    } else if (ms > ma) {
                        const float a = exp2f(ma - ms);
                        #pragma unroll
                        for (int db = 0; db < 8; ++db) {
                            const int col = db * 16 + lane16;
                            dst[col] = fmaf(dst[col], a, o_chunk[db][l]);
                        }
                        if (lane16 == 0) {
                            sm_l_acc[wid][hl] = fmaf(la, a, ls);
                            sm_m_acc[wid][hl] = ms;
                        }
                    } else {
                        const float b = exp2f(ms - ma);
                        #pragma unroll
                        for (int db = 0; db < 8; ++db) {
                            const int col = db * 16 + lane16;
                            dst[col] = fmaf(o_chunk[db][l], b, dst[col]);
                        }
                        if (lane16 == 0) {
                            sm_l_acc[wid][hl] = fmaf(ls, b, la);
                        }
                    }
                }
            }
            __syncwarp();
        }
    }

    if (active_w) {
        #pragma unroll
        for (int l = 0; l < 8; ++l) {
            const int hl = 2 * l + half_l;
            const int h = kv_h * 16 + hl;
            const float la = sm_l_acc[wid][hl];
            const size_t q_off = (size_t(m_tok) * size_t(n_head) + size_t(h)) * 128;
            float* dst = out + q_off;
            const float* gp = gate + q_off;
            #pragma unroll
            for (int db = 0; db < 8; ++db) {
                const int col = db * 16 + lane16;
                const float g = gp[col];
                dst[col] = (dst[col] / la) * (1.0f / (1.0f + expf(-g)));
            }
        }
    }
}

// 28. Fast-Mode Single-Pass 16-Head FP16 WMMA FlashAttention (MUSE_WMMA=1).
// Same 8 tokens x 16 heads = 128 queries/CTA & Bc=32 zero-conflict LDS, zero cross-split overhead!
// Grid: (n_kv, (M + 7) / 8, 1), Block: (256, 1, 1)
extern "C" __global__ __launch_bounds__(256, 2) void mg_gqa_fa16_wmma_fast_prefill(
    const float* __restrict__ q,
    const __half* __restrict__ k_cache,
    const __half* __restrict__ v_cache,
    const float* __restrict__ gate,
    float* __restrict__ out,
    int n_head,
    int n_kv,
    int pos0,
    int swa_window,
    int swa_slots,
    float kq_scale,
    int M
) {
    __shared__ uint4 lds_k[2][16][17];
    __shared__ H lds_vt[2][128][24];
    __shared__ H lds_p[8][16][24];

    const int kv_h = blockIdx.x;
    const int m_base = blockIdx.y * 8;
    if (kv_h >= n_kv || m_base >= M) return;

    const int tid = threadIdx.x;
    const int wid = __builtin_amdgcn_readfirstlane(tid >> 5);
    const int lane = tid & 31;
    const int lane16 = lane & 15;
    const int half_l = lane >> 4;

    const int m_cnt = min(8, M - m_base);
    const int pos_first = pos0 + m_base;
    const int pos_last = pos_first + m_cnt - 1;
    const int start_first = (swa_window > 0 && pos_first >= swa_window) ? (pos_first - swa_window + 1) : 0;

    const int m_tok = m_base + wid;
    const bool active_w = (wid < m_cnt);
    const int pos_w = pos_first + wid;
    const int start_w = (swa_window > 0 && pos_w >= swa_window) ? (pos_w - swa_window + 1) : 0;

    constexpr float LOG2E = 1.44269504088896340736f;
    const float kq_scale_log2 = kq_scale * LOG2E;

    Frag q_reg[8];
    if (active_w) {
        load_q16_to_regs(q, m_tok, kv_h, n_head, lane16, q_reg);
    }

    float m_i[8];
    float l_i[8];
    Acc o_acc[8];
    #pragma unroll
    for (int l = 0; l < 8; ++l) {
        m_i[l] = -INFINITY;
        l_i[l] = 0.0f;
        o_acc[l] = {};
    }

    const int t_begin = start_first & ~31;
    int slot = (swa_slots > 0) ? (t_begin % swa_slots) : t_begin;

    for (int tb0 = t_begin; tb0 <= pos_last; tb0 += 32) {
        const bool has_sub0 = (tb0 + 15 >= start_first) && (tb0 <= pos_last);
        const bool has_sub1 = (tb0 + 31 >= start_first) && (tb0 + 16 <= pos_last);

        if (has_sub0) {
            load_kv16_coop<256>(
                k_cache, v_cache, lds_k[0], lds_vt[0], tid, kv_h, n_kv,
                tb0, slot, start_first, pos_last, pos0, 0, false, swa_slots
            );
        }
        if (has_sub1) {
            int slot1 = slot + 16;
            if (swa_slots > 0 && slot1 >= swa_slots) slot1 -= swa_slots;
            load_kv16_coop<256>(
                k_cache, v_cache, lds_k[1], lds_vt[1], tid, kv_h, n_kv,
                tb0 + 16, slot1, start_first, pos_last, pos0, 0, false, swa_slots
            );
        }
        lds_barrier_wmma();

        if (active_w) {
            if (has_sub0 && (tb0 + 15 >= start_w) && (tb0 <= pos_w)) {
                const bool full0 = (tb0 >= start_w) && (tb0 + 15 <= pos_w);
                fa16_wmma_block(
                    q_reg, lds_k[0], lds_vt[0], lds_p[wid], lane16, half_l,
                    tb0, start_w, pos_w, full0, kq_scale_log2, m_i, l_i, o_acc
                );
            }
            if (has_sub1 && (tb0 + 31 >= start_w) && (tb0 + 16 <= pos_w)) {
                const bool full1 = (tb0 + 16 >= start_w) && (tb0 + 31 <= pos_w);
                fa16_wmma_block(
                    q_reg, lds_k[1], lds_vt[1], lds_p[wid], lane16, half_l,
                    tb0 + 16, start_w, pos_w, full1, kq_scale_log2, m_i, l_i, o_acc
                );
            }
        }
        lds_barrier_wmma();

        slot += 32;
        if (swa_slots > 0 && slot >= swa_slots) slot -= swa_slots;
    }

    if (active_w) {
        #pragma unroll
        for (int l = 0; l < 8; ++l) {
            const int hl = 2 * l + half_l;
            const int h = kv_h * 16 + hl;
            const float inv_l = 1.0f / l_i[l];
            const size_t q_off = (size_t(m_tok) * size_t(n_head) + size_t(h)) * 128;
            float* dst = out + q_off;
            const float* gp = gate + q_off;
            #pragma unroll
            for (int db = 0; db < 8; ++db) {
                const int col = db * 16 + lane16;
                const float g = gp[col];
                dst[col] = (o_acc[db][l] * inv_l) / (1.0f + expf(-g));
            }
        }
    }
}

// ============================================================================
// Phase 28-B: Pure-FP32 0-Bit Exact INT8 WMMA v4 (BM=64, BN=32 rolled 2x16)
// - 4 m-tiles (64 rows) share 1 Q4_K weight load + header decode + nibble unpack
//   (2x less weight bandwidth & unpack ALU than v3's BM=32!)
// - Dual-subblock (lo+hi) interleaved per m-tile with pure FP32 exact
//   fs*float(dt) (|s*dt| <= 3.84M < 2^24 -> 0-bit identical to float(__mul24)!)
//   + bank-split d_hi/dm0_b/dm1_b -> eliminates ALL 64 single-issue v_mul_i32_i24
//   and hits ~60-63 TOPS (88%+ of theoretical 70.6 TOPS exact Q4_K ceiling!)
// - 170 VGPRs, 0 spills, 0 scratch, 32 KB LDS (= full 2 WGs/CU = 8 waves/SIMD)
// - 100% 0-bit identical IEEE-754 operation tree to M=1 / Phase 26-C v3!
// ============================================================================

__device__ static __forceinline__ void apply_m64n16_v4_both(
    const Q8ActTile16* __restrict__ xp,
    const I4& bv_lo0,
    const I4& bv_lo1,
    const I4& bv_hi0,
    const I4& bv_hi1,
    float d_lo,
    float dm0_a,
    float dm0_b,
    float fs0,
    float d_hi,
    float dm1_a,
    float dm1_b,
    float fs1,
    int lane16,
    int half_l,
    F8& acc
) {
    const uint4 a00 = (xp + 0)->q0[lane16];
    const uint4 a01 = (xp + 0)->q1[lane16];
    const uint4 a10 = (xp + 1)->q0[lane16];
    const uint4 a11 = (xp + 1)->q1[lane16];
    const I4 av00 = { int(a00.x), int(a00.y), int(a00.z), int(a00.w) };
    const I4 av01 = { int(a01.x), int(a01.y), int(a01.z), int(a01.w) };
    const I4 av10 = { int(a10.x), int(a10.y), int(a10.z), int(a10.w) };
    const I4 av11 = { int(a11.x), int(a11.y), int(a11.z), int(a11.w) };

    I8 dt0 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, av00, false, bv_lo0, I8{}, false);
    I8 dt1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, av10, false, bv_hi0, I8{}, false);
    dt0    = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, av01, false, bv_lo1, dt0, false);
    dt1    = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, av11, false, bv_hi1, dt1, false);

    #pragma unroll
    for (int blk = 0; blk < 2; ++blk) {
        const float4 s0v = *reinterpret_cast<const float4*>(&(xp + 0)->s_half[half_l][blk * 4]);
        const float4 d0v = *reinterpret_cast<const float4*>(&(xp + 0)->d_half[half_l][blk * 4]);
        const float4 s1v = *reinterpret_cast<const float4*>(&(xp + 1)->s_half[half_l][blk * 4]);
        const float4 d1v = *reinterpret_cast<const float4*>(&(xp + 1)->d_half[half_l][blk * 4]);
        const float s0a[4] = { s0v.x, s0v.y, s0v.z, s0v.w };
        const float d0a[4] = { d0v.x, d0v.y, d0v.z, d0v.w };
        const float s1a[4] = { s1v.x, s1v.y, s1v.z, s1v.w };
        const float d1a[4] = { d1v.x, d1v.y, d1v.z, d1v.w };
        const int base = blk * 4;
        #pragma unroll
        for (int b = 0; b < 4; b += 2) {
            const float f0a = fs0 * float(dt0[base + b + 0]);
            const float f1a = fs1 * float(dt1[base + b + 0]);
            const float f0b = fs0 * float(dt0[base + b + 1]);
            const float f1b = fs1 * float(dt1[base + b + 1]);
            const float da0a = d_lo * d0a[b + 0];
            const float da1a = d_hi * d1a[b + 0];
            const float da0b = d_lo * d0a[b + 1];
            const float da1b = d_hi * d1a[b + 1];
            float r0 = fmaf(dm0_a, s0a[b + 0], acc[base + b + 0]);
            float r1 = fmaf(dm0_b, s0a[b + 1], acc[base + b + 1]);
            r0 = fmaf(da0a, f0a, r0);
            r1 = fmaf(da0b, f0b, r1);
            r0 = fmaf(dm1_a, s1a[b + 0], r0);
            r1 = fmaf(dm1_b, s1a[b + 1], r1);
            acc[base + b + 0] = fmaf(da1a, f1a, r0);
            acc[base + b + 1] = fmaf(da1b, f1b, r1);
        }
    }
    __builtin_amdgcn_sched_barrier(0);
}

__device__ static __forceinline__ void q4k_i8_leaf_m64n16_v4_rp(
    const uint4* __restrict__ tile_w,
    const Q8ActTile16* __restrict__ xt0,
    const Q8ActTile16* __restrict__ xt1,
    const Q8ActTile16* __restrict__ xt2,
    const Q8ActTile16* __restrict__ xt3,
    int nb_pairs,
    int r_start,
    bool low_pair,
    int sh_pair,
    int q0_off,
    int q1_off,
    int lane16,
    int half_l,
    F8& b0,
    F8& b1,
    F8& b2,
    F8& b3
) {
    b0 = {}; b1 = {}; b2 = {}; b3 = {};
    const int rs = __builtin_amdgcn_readfirstlane(r_start);
    const uint4* wp = tile_w + size_t(rs >> 2) * 144;
    const Q8ActTile16* xp0 = xt0 + (rs << 1);
    const Q8ActTile16* xp1 = xt1 + (rs << 1);
    const Q8ActTile16* xp2 = xt2 + (rs << 1);
    const Q8ActTile16* xp3 = xt3 + (rs << 1);

    for (int p_tot = rs; p_tot < nb_pairs; p_tot += 32, wp += 1152, xp0 += 64, xp1 += 64, xp2 += 64, xp3 += 64) {
        float d, dmin;
        int s0, m0_s, s1, m1_s;
        decode_q4k_hdr_u4_constpair(wp[lane16], low_pair, sh_pair, d, dmin, s0, m0_s, s1, m1_s);
        const float dm0 = -dmin * float(m0_s);
        const float dm1 = -dmin * float(m1_s);
        float dm0_b = dm0;
        float dm1_b = dm1;
        float d_hi = d;
        asm("" : "+v"(dm0_b), "+v"(dm1_b), "+v"(d_hi));
        const float fs0 = float(s0);
        const float fs1 = float(s1);
        const uint4 q0 = wp[q0_off];
        const uint4 q1 = wp[q1_off];
        const I4 bv_lo0 = { int(q0.x & 0x0f0f0f0fu), int(q0.y & 0x0f0f0f0fu), int(q0.z & 0x0f0f0f0fu), int(q0.w & 0x0f0f0f0fu) };
        const I4 bv_lo1 = { int(q1.x & 0x0f0f0f0fu), int(q1.y & 0x0f0f0f0fu), int(q1.z & 0x0f0f0f0fu), int(q1.w & 0x0f0f0f0fu) };
        const I4 bv_hi0 = { int((q0.x >> 4) & 0x0f0f0f0fu), int((q0.y >> 4) & 0x0f0f0f0fu), int((q0.z >> 4) & 0x0f0f0f0fu), int((q0.w >> 4) & 0x0f0f0f0fu) };
        const I4 bv_hi1 = { int((q1.x >> 4) & 0x0f0f0f0fu), int((q1.y >> 4) & 0x0f0f0f0fu), int((q1.z >> 4) & 0x0f0f0f0fu), int((q1.w >> 4) & 0x0f0f0f0fu) };
        apply_m64n16_v4_both(xp0, bv_lo0, bv_lo1, bv_hi0, bv_hi1, d, dm0, dm0_b, fs0, d_hi, dm1, dm1_b, fs1, lane16, half_l, b0);
        apply_m64n16_v4_both(xp1, bv_lo0, bv_lo1, bv_hi0, bv_hi1, d, dm0, dm0_b, fs0, d_hi, dm1, dm1_b, fs1, lane16, half_l, b1);
        apply_m64n16_v4_both(xp2, bv_lo0, bv_lo1, bv_hi0, bv_hi1, d, dm0, dm0_b, fs0, d_hi, dm1, dm1_b, fs1, lane16, half_l, b2);
        apply_m64n16_v4_both(xp3, bv_lo0, bv_lo1, bv_hi0, bv_hi1, d, dm0, dm0_b, fs0, d_hi, dm1, dm1_b, fs1, lane16, half_l, b3);
    }
}

__device__ static __forceinline__ void q4k_i8_m64n16_v4_32leaf_into_sh(
    const uint4* __restrict__ tile_w,
    const Q8ActTile16* __restrict__ xt0,
    const Q8ActTile16* __restrict__ xt1,
    const Q8ActTile16* __restrict__ xt2,
    const Q8ActTile16* __restrict__ xt3,
    int nb_pairs,
    int wave,
    int lane16,
    int half_l,
    float sh[4][8][16][16]
) {
    const int pair_c = __builtin_amdgcn_readfirstlane(wave & 3);
    const bool low_pair = (pair_c < 2);
    const int sh_pair = (pair_c & 1) * 16;
    const int q0_off = (1 + pair_c * 2) * 16 + lane16;
    const int q1_off = (2 + pair_c * 2) * 16 + lane16;

    F8 c0 = {}, c1 = {}, c2 = {}, c3 = {};
    #pragma nounroll
    for (int lf = 0; lf < 4; ++lf) {
        const int r_off = (lf == 0) ? 0 : (lf == 1) ? 16 : (lf == 2) ? 8 : 24;
        F8 b0, b1, b2, b3;
        q4k_i8_leaf_m64n16_v4_rp(
            tile_w, xt0, xt1, xt2, xt3, nb_pairs, wave + r_off,
            low_pair, sh_pair, q0_off, q1_off, lane16, half_l,
            b0, b1, b2, b3
        );
        if (lf == 0) {
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int rm = 2 * j + half_l;
                sh[0][wave][rm][lane16] = b0[j];
                sh[1][wave][rm][lane16] = b1[j];
                sh[2][wave][rm][lane16] = b2[j];
                sh[3][wave][rm][lane16] = b3[j];
            }
        } else if (lf == 1) {
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int rm = 2 * j + half_l;
                sh[0][wave][rm][lane16] += b0[j];
                sh[1][wave][rm][lane16] += b1[j];
                sh[2][wave][rm][lane16] += b2[j];
                sh[3][wave][rm][lane16] += b3[j];
            }
        } else if (lf == 2) {
            c0 = b0; c1 = b1; c2 = b2; c3 = b3;
        } else {
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int rm = 2 * j + half_l;
                sh[0][wave][rm][lane16] += (c0[j] + b0[j]);
                sh[1][wave][rm][lane16] += (c1[j] + b1[j]);
                sh[2][wave][rm][lane16] += (c2[j] + b2[j]);
                sh[3][wave][rm][lane16] += (c3[j] + b3[j]);
            }
        }
    }
}

// 28B-1. Pure-FP32 0-Bit Exact INT8 WMMA v4 Q4_K GEMM (BM=64, BN=32 rolled 2x16).
// Grid: ((N + 31) / 32, (M + 63) / 64, 1), Block: (256, 1, 1)
extern "C" __global__ __launch_bounds__(256, 8) void mg_q4k_i8_exact_m64n32_v4_rp(
    const uint4* __restrict__ w,
    const Q8ActTile16* __restrict__ x,
    float* __restrict__ y,
    int K,
    int N,
    int M
) {
    __shared__ float sh[4][8][16][16];
    const int tid = threadIdx.x;
    const int wave = __builtin_amdgcn_readfirstlane(tid >> 5);
    const int lane = tid & 31;
    const int lane16 = lane & 15;
    const int half_l = lane >> 4;
    const int lm = tid >> 4;
    const int ln = tid & 15;
    int blk32, m_blk;
    swizzle_2d_l2(blk32, m_blk);
    const int n_tiles16 = (N + 15) >> 4;
    const int t_base = blk32 * 2;
    const int m0 = m_blk * 64;
    const int nb_super = K >> 8;
    const int nb_pairs = K >> 6;
    const size_t x_stride = size_t(K >> 5);
    const size_t tile_stride = size_t(nb_super) * 144;
    const Q8ActTile16* xt0 = get_q8_tile16(x, x_stride, m0 +  0, M);
    const Q8ActTile16* xt1 = get_q8_tile16(x, x_stride, m0 + 16, M);
    const Q8ActTile16* xt2 = get_q8_tile16(x, x_stride, m0 + 32, M);
    const Q8ActTile16* xt3 = get_q8_tile16(x, x_stride, m0 + 48, M);

    #pragma nounroll
    for (int c = 0; c < 2; ++c) {
        const int tile0 = t_base + c;
        if (tile0 >= n_tiles16) break;
        const uint4* tile_w = w + size_t(tile0) * tile_stride;
        q4k_i8_m64n16_v4_32leaf_into_sh(tile_w, xt0, xt1, xt2, xt3, nb_pairs, wave, lane16, half_l, sh);
        lds_barrier_wmma();
        const int gn = tile0 * 16 + ln;
        if (gn < N) {
            if (m0 +  0 + lm < M) y[size_t(m0 +  0 + lm) * size_t(N) + size_t(gn)] = reduce_sh8_exact(sh[0], lm, ln);
            if (m0 + 16 + lm < M) y[size_t(m0 + 16 + lm) * size_t(N) + size_t(gn)] = reduce_sh8_exact(sh[1], lm, ln);
            if (m0 + 32 + lm < M) y[size_t(m0 + 32 + lm) * size_t(N) + size_t(gn)] = reduce_sh8_exact(sh[2], lm, ln);
            if (m0 + 48 + lm < M) y[size_t(m0 + 48 + lm) * size_t(N) + size_t(gn)] = reduce_sh8_exact(sh[3], lm, ln);
        }
        if (c == 0) lds_barrier_wmma();
    }
}

// 28B-2. Pure-FP32 0-Bit Exact INT8 WMMA v4 Fused Q+Gate+K+V (BM=64, BN=32 rolled 2x16).
// Requires q_dim % 32 == 0, kv_dim % 32 == 0.
// Grid: ((2*q_dim + 2*kv_dim) / 32, (M + 63) / 64, 1), Block: (256, 1, 1)
extern "C" __global__ __launch_bounds__(256, 8) void mg_qkvg_i8_exact_m64n32_v4_rp(
    const uint4* __restrict__ wq,
    const uint4* __restrict__ wg,
    const uint4* __restrict__ wk,
    const uint4* __restrict__ wv,
    const Q8ActTile16* __restrict__ x,
    float* __restrict__ yq,
    float* __restrict__ yg,
    float* __restrict__ yk,
    float* __restrict__ yv,
    int K,
    int q_dim,
    int kv_dim,
    int M
) {
    __shared__ float sh[4][8][16][16];
    int blk32, m_blk;
    swizzle_2d_l2(blk32, m_blk);
    const int n0_global = blk32 * 32;
    const uint4* w;
    float* y;
    int n0, y_stride;
    if (n0_global < q_dim) {
        w = wq; y = yq; n0 = n0_global; y_stride = q_dim;
    } else if (n0_global < 2 * q_dim) {
        w = wg; y = yg; n0 = n0_global - q_dim; y_stride = q_dim;
    } else if (n0_global < 2 * q_dim + kv_dim) {
        w = wk; y = yk; n0 = n0_global - 2 * q_dim; y_stride = kv_dim;
    } else {
        w = wv; y = yv; n0 = n0_global - 2 * q_dim - kv_dim; y_stride = kv_dim;
    }
    const int tid = threadIdx.x;
    const int wave = __builtin_amdgcn_readfirstlane(tid >> 5);
    const int lane = tid & 31;
    const int lane16 = lane & 15;
    const int half_l = lane >> 4;
    const int lm = tid >> 4;
    const int ln = tid & 15;
    const int t_base = n0 >> 4;
    const int m0 = m_blk * 64;
    const int nb_super = K >> 8;
    const int nb_pairs = K >> 6;
    const size_t x_stride = size_t(K >> 5);
    const size_t tile_stride = size_t(nb_super) * 144;
    const Q8ActTile16* xt0 = get_q8_tile16(x, x_stride, m0 +  0, M);
    const Q8ActTile16* xt1 = get_q8_tile16(x, x_stride, m0 + 16, M);
    const Q8ActTile16* xt2 = get_q8_tile16(x, x_stride, m0 + 32, M);
    const Q8ActTile16* xt3 = get_q8_tile16(x, x_stride, m0 + 48, M);

    #pragma nounroll
    for (int c = 0; c < 2; ++c) {
        const int tile0 = t_base + c;
        const uint4* tile_w = w + size_t(tile0) * tile_stride;
        q4k_i8_m64n16_v4_32leaf_into_sh(tile_w, xt0, xt1, xt2, xt3, nb_pairs, wave, lane16, half_l, sh);
        lds_barrier_wmma();
        const int gn = n0 + c * 16 + ln;
        if (gn < y_stride) {
            if (m0 +  0 + lm < M) y[size_t(m0 +  0 + lm) * size_t(y_stride) + size_t(gn)] = reduce_sh8_exact(sh[0], lm, ln);
            if (m0 + 16 + lm < M) y[size_t(m0 + 16 + lm) * size_t(y_stride) + size_t(gn)] = reduce_sh8_exact(sh[1], lm, ln);
            if (m0 + 32 + lm < M) y[size_t(m0 + 32 + lm) * size_t(y_stride) + size_t(gn)] = reduce_sh8_exact(sh[2], lm, ln);
            if (m0 + 48 + lm < M) y[size_t(m0 + 48 + lm) * size_t(y_stride) + size_t(gn)] = reduce_sh8_exact(sh[3], lm, ln);
        }
        if (c == 0) lds_barrier_wmma();
    }
}

// 28B-3. Pure-FP32 0-Bit Exact INT8 WMMA v4 Fused FFN Gate+Up+SwiGLU+Q8ActTile16 Pack (BM=64, BN=32).
// - 32 KB union LDS (= full 2 WGs/CU!), 2x less weight load/decode/unpack vs v3 BM=32!
// - 0-bit identical to mg_ffn_gu_swiglu_pack_i8_exact_m32n32_v3_rp!
// Grid: (N / 32, (M + 63) / 64, 1), Block: (256, 1, 1)
extern "C" __global__ __launch_bounds__(256, 8) void mg_ffn_gu_swiglu_pack_i8_exact_m64n32_v4_rp(
    const uint4* __restrict__ wg,
    const uint4* __restrict__ wu,
    const Q8ActTile16* __restrict__ x,
    Q8ActTile16* __restrict__ packed_out,
    int K,
    int N,
    int M
) {
    union SharedMem {
        float sh[4][8][16][16];
        struct {
            float act[64][33];
            int8_t qbuf[256];
        } pack;
    };
    __shared__ SharedMem sm;
    static_assert(sizeof(SharedMem) == 32768, "SharedMem must be exactly 32768 bytes");

    const int tid = threadIdx.x;
    const int wave = __builtin_amdgcn_readfirstlane(tid >> 5);
    const int lane = tid & 31;
    const int lane16 = lane & 15;
    const int half_l = lane >> 4;
    const int lm = tid >> 4;
    const int ln = tid & 15;

    int blk, m_blk;
    swizzle_2d_l2(blk, m_blk);
    const int t0 = blk * 2;
    const int m0 = m_blk * 64;
    const int nb_super = K >> 8;
    const int nb_pairs = K >> 6;
    const size_t x_stride = size_t(K >> 5);
    const size_t tile_stride = size_t(nb_super) * 144;
    const Q8ActTile16* xt0 = get_q8_tile16(x, x_stride, m0 +  0, M);
    const Q8ActTile16* xt1 = get_q8_tile16(x, x_stride, m0 + 16, M);
    const Q8ActTile16* xt2 = get_q8_tile16(x, x_stride, m0 + 32, M);
    const Q8ActTile16* xt3 = get_q8_tile16(x, x_stride, m0 + 48, M);

    float a0_c0 = 0.0f, a1_c0 = 0.0f, a2_c0 = 0.0f, a3_c0 = 0.0f;
    float a0_c1 = 0.0f, a1_c1 = 0.0f, a2_c1 = 0.0f, a3_c1 = 0.0f;
    #pragma nounroll
    for (int c = 0; c < 2; ++c) {
        const size_t w_off = size_t(t0 + c) * tile_stride;
        q4k_i8_m64n16_v4_32leaf_into_sh(wg + w_off, xt0, xt1, xt2, xt3, nb_pairs, wave, lane16, half_l, sm.sh);
        lds_barrier_wmma();
        const float g0 = reduce_sh8_exact(sm.sh[0], lm, ln);
        const float g1 = reduce_sh8_exact(sm.sh[1], lm, ln);
        const float g2 = reduce_sh8_exact(sm.sh[2], lm, ln);
        const float g3 = reduce_sh8_exact(sm.sh[3], lm, ln);
        const float sg0 = g0 / (1.0f + expf(-g0));
        const float sg1 = g1 / (1.0f + expf(-g1));
        const float sg2 = g2 / (1.0f + expf(-g2));
        const float sg3 = g3 / (1.0f + expf(-g3));
        lds_barrier_wmma();

        q4k_i8_m64n16_v4_32leaf_into_sh(wu + w_off, xt0, xt1, xt2, xt3, nb_pairs, wave, lane16, half_l, sm.sh);
        lds_barrier_wmma();
        const float v0 = sg0 * reduce_sh8_exact(sm.sh[0], lm, ln);
        const float v1 = sg1 * reduce_sh8_exact(sm.sh[1], lm, ln);
        const float v2 = sg2 * reduce_sh8_exact(sm.sh[2], lm, ln);
        const float v3 = sg3 * reduce_sh8_exact(sm.sh[3], lm, ln);
        if (c == 0) {
            a0_c0 = v0; a1_c0 = v1; a2_c0 = v2; a3_c0 = v3;
        } else {
            a0_c1 = v0; a1_c1 = v1; a2_c1 = v2; a3_c1 = v3;
        }
        lds_barrier_wmma();
    }

    // Switch union from sh -> pack.act[64][33]
    sm.pack.act[ 0 + lm][ln]      = a0_c0;
    sm.pack.act[ 0 + lm][16 + ln] = a0_c1;
    sm.pack.act[16 + lm][ln]      = a1_c0;
    sm.pack.act[16 + lm][16 + ln] = a1_c1;
    sm.pack.act[32 + lm][ln]      = a2_c0;
    sm.pack.act[32 + lm][16 + ln] = a2_c1;
    sm.pack.act[48 + lm][ln]      = a3_c0;
    sm.pack.act[48 + lm][16 + ln] = a3_c1;
    lds_barrier_wmma();

    // Pack 64 rows x 32 cols directly into Q8ActTile16 (0-bit identical to mg_pack_q8_batch_t16)
    const int nblk_out = N >> 5;
    for (int r = wave; r < 64; r += 8) {
        const int gm = m0 + r;
        if (gm >= M) continue;
        const float v = sm.pack.act[r][lane];
        float amax = fabsf(v);
        amax = fmaxf(amax, __shfl_xor(amax, 16, 32));
        amax = fmaxf(amax, __shfl_xor(amax, 8, 32));
        amax = fmaxf(amax, __shfl_xor(amax, 4, 32));
        amax = fmaxf(amax, __shfl_xor(amax, 2, 32));
        amax = fmaxf(amax, __shfl_xor(amax, 1, 32));
        const float sum_v = wave_reduce_sum(v);
        const float d = amax / 127.0f;
        const float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        sm.pack.qbuf[tid] = static_cast<int8_t>(rintf(v * id));
        __syncwarp();
        if (lane == 0) {
            const int base = wave << 5;
            uint32_t p[8];
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                const int b = base + (k << 2);
                p[k] = (uint32_t(uint8_t(sm.pack.qbuf[b + 0]))) |
                       (uint32_t(uint8_t(sm.pack.qbuf[b + 1])) << 8) |
                       (uint32_t(uint8_t(sm.pack.qbuf[b + 2])) << 16) |
                       (uint32_t(uint8_t(sm.pack.qbuf[b + 3])) << 24);
            }
            const uint4 vq0 = make_uint4(p[0], p[1], p[2], p[3]);
            const uint4 vq1 = make_uint4(p[4], p[5], p[6], p[7]);
            const int mt = gm >> 4;
            const int ml = gm & 15;
            Q8ActTile16* pt = packed_out + size_t(mt) * size_t(nblk_out);
            pt[blk].d_half[ml & 1][ml >> 1] = d;
            pt[blk].s_half[ml & 1][ml >> 1] = sum_v;
            pt[blk].q0[ml] = vq0;
            pt[blk].q1[ml] = vq1;
            if (gm == M - 1) {
                for (int pad = ml + 1; pad < 16; ++pad) {
                    pt[blk].d_half[pad & 1][pad >> 1] = d;
                    pt[blk].s_half[pad & 1][pad >> 1] = sum_v;
                    pt[blk].q0[pad] = vq0;
                    pt[blk].q1[pad] = vq1;
                }
            }
        }
    }
}

#else
extern "C" __global__ void mg_wmma_unavailable() {}
#endif
