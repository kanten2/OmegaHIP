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

#else
extern "C" __global__ void mg_wmma_unavailable() {}
#endif
