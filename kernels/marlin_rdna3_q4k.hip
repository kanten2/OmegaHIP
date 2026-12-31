// Marlin-RDNA3 (Track B): Fused Q4_K (MUSE_REPACK=1 16-row coalesced) -> FP16 WMMA GEMM.
// Strict 0-bit exact parity with mg_dequant_q4k_rp_f16 + rdna3_fp16_gemm (OP=0 and OP=3 SwiGLU->FP16).
// Zero extra resident weight VRAM, zero external BLAS, gfx1100 only (0 WMMA on RDNA4 gfx1200/1201).
// Pure C++14 compatible for standard build_hip_targets.py matrix builds.
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <stdint.h>
#include <math.h>

#if defined(__gfx1100__)

using H = _Float16;
using Frag = H __attribute__((ext_vector_type(16)));
using Acc = float __attribute__((ext_vector_type(8)));

__device__ static __forceinline__ void lds_barrier_mr() {
    asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
}

__device__ static __forceinline__ void lds_wait_mr() {
    asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
}

// XOR-swizzled LDS indexing for BK=32 (4 x uint4 per row), 0 bank conflicts.
__device__ static __forceinline__ int mr_slot(int row, int part) {
    return row * 4 + (part ^ ((row >> 1) & 3));
}

__device__ static __forceinline__ Frag mr_load_a_frag(const uint4* lds, int row, int step) {
    Frag v;
    uint4* p = reinterpret_cast<uint4*>(&v);
    p[0] = lds[mr_slot(row, 2 * step)];
    p[1] = lds[mr_slot(row, 2 * step + 1)];
    return v;
}

// 2D L2 swizzle (group of 8 N-blocks along M to maximize x_f16 L2/Infinity Cache reuse).
__device__ static __forceinline__ void mr_swizzle_2d(int& bx, int& by) {
    const int gx = gridDim.x;
    const int gy = gridDim.y;
    const int linear = blockIdx.y * gx + blockIdx.x;
    const int GROUP = 8;
    const int group_size = GROUP * gy;
    const int group_id = linear / group_size;
    const int first_x = group_id * GROUP;
    const int width = min(GROUP, gx - first_x);
    const int in_group = linear - group_id * group_size;
    bx = first_x + (in_group % width);
    by = in_group / width;
}

// Exact match to decode_q4k_hdr_u4 in muse_glimmer_wmma.hip (compile-time PAIR).
template<int PAIR>
__device__ static __forceinline__ void mr_decode_hdr_pair(
    uint4 hdr,
    __half2& hds0,
    __half2& hdm0,
    __half2& hds1,
    __half2& hdm1
) {
    const float2 dd = __half22float2(*reinterpret_cast<const __half2*>(&hdr.x));
    const float d = dd.x;
    const float dmin = dd.y;
    const uint32_t sc0 = hdr.y;
    const uint32_t sc1 = hdr.z;
    const uint32_t sc2 = hdr.w;
    int s0, m0, s1, m1;
    if (PAIR < 2) {
        const int sh = PAIR * 16;
        s0 = int((sc0 >> sh) & 63u);
        m0 = int((sc1 >> sh) & 63u);
        s1 = int((sc0 >> (sh + 8)) & 63u);
        m1 = int((sc1 >> (sh + 8)) & 63u);
    } else {
        const int sh = (PAIR - 2) * 16;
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
    hds0 = __float2half2_rn(d * float(s0));
    hdm0 = __float2half2_rn(-dmin * float(m0));
    hds1 = __float2half2_rn(d * float(s1));
    hdm1 = __float2half2_rn(-dmin * float(m1));
}

// 0-bit exact v_perm_b32 nibble-pair unpack:
// lo: 0x6400 | q_lo = 1024.0 + q_lo
// hi: 0x5400 | (q_hi << 4) = 64.0 + q_hi (zero v_lshr!)
__device__ static __forceinline__ __half2 mr_perm_nib2(uint32_t m4, uint32_t sel, __half2 hds, __half2 hdm) {
    const uint32_t bits = __builtin_amdgcn_perm(0x64006400u, m4, sel);
    const __half2 v = *reinterpret_cast<const __half2*>(&bits);
    const __half2 n = __hsub2(v, __float2half2_rn(1024.0f));
    return __hfma2(hds, n, hdm);
}

__device__ static __forceinline__ __half2 mr_perm_hi2(uint32_t m4, uint32_t sel, __half2 hds, __half2 hdm) {
    const uint32_t bits = __builtin_amdgcn_perm(0x54005400u, m4, sel);
    const __half2 v = *reinterpret_cast<const __half2*>(&bits);
    const __half2 n = __hsub2(v, __float2half2_rn(64.0f));
    return __hfma2(hds, n, hdm);
}

__device__ static __forceinline__ Frag mr_unpack_q4k_lo(uint4 q, __half2 hds, __half2 hdm) {
    Frag v;
    __half2* p = reinterpret_cast<__half2*>(&v);
    const uint32_t m0 = q.x & 0x0F0F0F0Fu;
    const uint32_t m1 = q.y & 0x0F0F0F0Fu;
    const uint32_t m2 = q.z & 0x0F0F0F0Fu;
    const uint32_t m3 = q.w & 0x0F0F0F0Fu;
    p[0] = mr_perm_nib2(m0, 0x05010500u, hds, hdm);
    p[1] = mr_perm_nib2(m0, 0x05030502u, hds, hdm);
    p[2] = mr_perm_nib2(m1, 0x05010500u, hds, hdm);
    p[3] = mr_perm_nib2(m1, 0x05030502u, hds, hdm);
    p[4] = mr_perm_nib2(m2, 0x05010500u, hds, hdm);
    p[5] = mr_perm_nib2(m2, 0x05030502u, hds, hdm);
    p[6] = mr_perm_nib2(m3, 0x05010500u, hds, hdm);
    p[7] = mr_perm_nib2(m3, 0x05030502u, hds, hdm);
    return v;
}

__device__ static __forceinline__ Frag mr_unpack_q4k_hi(uint4 q, __half2 hds, __half2 hdm) {
    Frag v;
    __half2* p = reinterpret_cast<__half2*>(&v);
    const uint32_t m0 = q.x & 0xF0F0F0F0u;
    const uint32_t m1 = q.y & 0xF0F0F0F0u;
    const uint32_t m2 = q.z & 0xF0F0F0F0u;
    const uint32_t m3 = q.w & 0xF0F0F0F0u;
    p[0] = mr_perm_hi2(m0, 0x05010500u, hds, hdm);
    p[1] = mr_perm_hi2(m0, 0x05030502u, hds, hdm);
    p[2] = mr_perm_hi2(m1, 0x05010500u, hds, hdm);
    p[3] = mr_perm_hi2(m1, 0x05030502u, hds, hdm);
    p[4] = mr_perm_hi2(m2, 0x05010500u, hds, hdm);
    p[5] = mr_perm_hi2(m2, 0x05030502u, hds, hdm);
    p[6] = mr_perm_hi2(m3, 0x05010500u, hds, hdm);
    p[7] = mr_perm_hi2(m3, 0x05030502u, hds, hdm);
    return v;
}

// ============================================================================
// Phase 1b: High-efficiency R=8, S=1 (BM=128, BN=64, WM=1, WN=4) & 1-launch FFN
// Halves wb unpacks per WMMA and streams 1 fa at a time (0 spills).
// ============================================================================
template<int PAIR>
__device__ static __forceinline__ void mr_r8s1_pair_step(
    const uint4* __restrict__ tsb,
    bool valid_n,
    const uint4* __restrict__ x4,
    uint4 lds_a[2][512],
    uint4 next_a[4],
    uint4 hdr,
    Acc sum[8],
    int sb, int total_slices, int m0, int M, int k8,
    int a_row_base, int a_part, int lane16
) {
    const int sl_lo = sb * 8 + PAIR * 2;
    const int sl_hi = sl_lo + 1;
    const int b_lo = sl_lo & 1;
    const int b_hi = sl_hi & 1;

    uint4 q0 = make_uint4(0u, 0u, 0u, 0u), q1 = make_uint4(0u, 0u, 0u, 0u);
    __half2 hds0 = __half2{}, hdm0 = __half2{}, hds1 = __half2{}, hdm1 = __half2{};
    if (valid_n) {
        q0 = tsb[(1 + PAIR * 2) * 16 + lane16];
        q1 = tsb[(2 + PAIR * 2) * 16 + lane16];
        mr_decode_hdr_pair<PAIR>(hdr, hds0, hdm0, hds1, hdm1);
    }

    {
        const int part_k = (sl_hi << 2) + a_part;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int gm = m0 + i * 32 + a_row_base;
            next_a[i] = (gm < M) ? x4[size_t(gm) * size_t(k8) + size_t(part_k)] : make_uint4(0u, 0u, 0u, 0u);
        }
    }

    {
        const uint4* pa = lds_a[b_lo];
        const Frag wb0 = mr_unpack_q4k_lo(q0, hds0, hdm0);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const Frag fa = mr_load_a_frag(pa, i * 16 + lane16, 0);
            sum[i] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fa, wb0, sum[i]);
        }
        const Frag wb1 = mr_unpack_q4k_lo(q1, hds0, hdm0);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const Frag fa = mr_load_a_frag(pa, i * 16 + lane16, 1);
            sum[i] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fa, wb1, sum[i]);
        }
    }

    #pragma unroll
    for (int i = 0; i < 4; ++i) lds_a[b_hi][mr_slot(i * 32 + a_row_base, a_part)] = next_a[i];
    lds_barrier_mr();

    if (sl_hi + 1 < total_slices) {
        const int part_k = ((sl_hi + 1) << 2) + a_part;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int gm = m0 + i * 32 + a_row_base;
            next_a[i] = (gm < M) ? x4[size_t(gm) * size_t(k8) + size_t(part_k)] : make_uint4(0u, 0u, 0u, 0u);
        }
    }

    {
        const uint4* pa = lds_a[b_hi];
        const Frag wb0 = mr_unpack_q4k_hi(q0, hds1, hdm1);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const Frag fa = mr_load_a_frag(pa, i * 16 + lane16, 0);
            sum[i] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fa, wb0, sum[i]);
        }
        const Frag wb1 = mr_unpack_q4k_hi(q1, hds1, hdm1);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const Frag fa = mr_load_a_frag(pa, i * 16 + lane16, 1);
            sum[i] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fa, wb1, sum[i]);
        }
    }

    if (sl_hi + 1 < total_slices) {
        const int b_next = (sl_hi + 1) & 1;
        #pragma unroll
        for (int i = 0; i < 4; ++i) lds_a[b_next][mr_slot(i * 32 + a_row_base, a_part)] = next_a[i];
        lds_barrier_mr();
    }
}

template<int OP>
__device__ static __forceinline__ void mr_gemm_m128n64_r8_core(
    const uint4* __restrict__ w_rp,
    const uint4* __restrict__ x4,
    float* __restrict__ y,
    const float* __restrict__ gate,
    H* __restrict__ out_f16,
    int M, int N, int K, int ldc, int offset, int bx, int by
) {
    __shared__ uint4 lds_a[2][512];
    const int tid = threadIdx.x;
    const int wave = __builtin_amdgcn_readfirstlane(tid >> 5);
    const int lane = tid & 31;
    const int lane16 = lane & 15;
    const int half_l = lane >> 4;
    const int m0 = by * 128;
    const int t_idx = bx * 4 + wave;
    const int n_tiles_total = (N + 15) >> 4;
    const bool valid_n = (t_idx < n_tiles_total);
    const int nb_super = K >> 8;
    const int k8 = K >> 3;
    const uint4* tw = w_rp + size_t(valid_n ? t_idx : 0) * size_t(nb_super) * 144;
    const int a_part = tid & 3;
    const int a_row_base = tid >> 2;

    Acc sum[8] = {};
    uint4 next_a[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int gm = m0 + i * 32 + a_row_base;
        next_a[i] = (gm < M) ? x4[size_t(gm) * size_t(k8) + size_t(a_part)] : make_uint4(0u, 0u, 0u, 0u);
        lds_a[0][mr_slot(i * 32 + a_row_base, a_part)] = next_a[i];
    }
    lds_barrier_mr();

    const int total_slices = K >> 5;
    for (int sb = 0; sb < nb_super; ++sb) {
        const uint4* tsb = tw + size_t(sb) * 144;
        const uint4 hdr = valid_n ? tsb[lane16] : make_uint4(0u, 0u, 0u, 0u);
        mr_r8s1_pair_step<0>(tsb, valid_n, x4, lds_a, next_a, hdr, sum, sb, total_slices, m0, M, k8, a_row_base, a_part, lane16);
        mr_r8s1_pair_step<1>(tsb, valid_n, x4, lds_a, next_a, hdr, sum, sb, total_slices, m0, M, k8, a_row_base, a_part, lane16);
        mr_r8s1_pair_step<2>(tsb, valid_n, x4, lds_a, next_a, hdr, sum, sb, total_slices, m0, M, k8, a_row_base, a_part, lane16);
        mr_r8s1_pair_step<3>(tsb, valid_n, x4, lds_a, next_a, hdr, sum, sb, total_slices, m0, M, k8, a_row_base, a_part, lane16);
    }

    const int col = t_idx * 16 + lane16;
    if (col < N) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            #pragma unroll
            for (int l = 0; l < 8; ++l) {
                const int row = m0 + i * 16 + 2 * l + half_l;
                if (row < M) {
                    const size_t idx = size_t(row) * size_t(ldc) + size_t(offset + col);
                    const float val = sum[i][l];
                    if (OP == 0) {
                        y[idx] = val;
                    } else {
                        const float g = gate[idx];
                        out_f16[idx] = H((g / (1.0f + expf(-g))) * val);
                    }
                }
            }
        }
    }
}

template<int PAIR>
__device__ static __forceinline__ void mr_ffn_r8s1_pair_step(
    const uint4* __restrict__ tsbg,
    const uint4* __restrict__ tsbu,
    bool valid_n,
    const uint4* __restrict__ x4,
    uint4 lds_a[2][512],
    uint4 next_a[4],
    uint4 hdr_g,
    uint4 hdr_u,
    Acc sum_g[8],
    Acc sum_u[8],
    int sb, int total_slices, int m0, int M, int k8,
    int a_row_base, int a_part, int lane16
) {
    const int sl_lo = sb * 8 + PAIR * 2;
    const int sl_hi = sl_lo + 1;
    const int b_lo = sl_lo & 1;
    const int b_hi = sl_hi & 1;

    uint4 gq0 = make_uint4(0u, 0u, 0u, 0u), gq1 = make_uint4(0u, 0u, 0u, 0u);
    uint4 uq0 = make_uint4(0u, 0u, 0u, 0u), uq1 = make_uint4(0u, 0u, 0u, 0u);
    __half2 gds0 = __half2{}, gdm0 = __half2{}, gds1 = __half2{}, gdm1 = __half2{};
    __half2 uds0 = __half2{}, udm0 = __half2{}, uds1 = __half2{}, udm1 = __half2{};
    if (valid_n) {
        gq0 = tsbg[(1 + PAIR * 2) * 16 + lane16];
        gq1 = tsbg[(2 + PAIR * 2) * 16 + lane16];
        uq0 = tsbu[(1 + PAIR * 2) * 16 + lane16];
        uq1 = tsbu[(2 + PAIR * 2) * 16 + lane16];
        mr_decode_hdr_pair<PAIR>(hdr_g, gds0, gdm0, gds1, gdm1);
        mr_decode_hdr_pair<PAIR>(hdr_u, uds0, udm0, uds1, udm1);
    }

    {
        const int part_k = (sl_hi << 2) + a_part;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int gm = m0 + i * 32 + a_row_base;
            next_a[i] = (gm < M) ? x4[size_t(gm) * size_t(k8) + size_t(part_k)] : make_uint4(0u, 0u, 0u, 0u);
        }
    }

    {
        const uint4* pa = lds_a[b_lo];
        const Frag wg0 = mr_unpack_q4k_lo(gq0, gds0, gdm0);
        const Frag wu0 = mr_unpack_q4k_lo(uq0, uds0, udm0);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const Frag fa = mr_load_a_frag(pa, i * 16 + lane16, 0);
            sum_g[i] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fa, wg0, sum_g[i]);
            sum_u[i] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fa, wu0, sum_u[i]);
        }
        const Frag wg1 = mr_unpack_q4k_lo(gq1, gds0, gdm0);
        const Frag wu1 = mr_unpack_q4k_lo(uq1, uds0, udm0);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const Frag fa = mr_load_a_frag(pa, i * 16 + lane16, 1);
            sum_g[i] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fa, wg1, sum_g[i]);
            sum_u[i] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fa, wu1, sum_u[i]);
        }
    }

    #pragma unroll
    for (int i = 0; i < 4; ++i) lds_a[b_hi][mr_slot(i * 32 + a_row_base, a_part)] = next_a[i];
    lds_barrier_mr();

    if (sl_hi + 1 < total_slices) {
        const int part_k = ((sl_hi + 1) << 2) + a_part;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int gm = m0 + i * 32 + a_row_base;
            next_a[i] = (gm < M) ? x4[size_t(gm) * size_t(k8) + size_t(part_k)] : make_uint4(0u, 0u, 0u, 0u);
        }
    }

    {
        const uint4* pa = lds_a[b_hi];
        const Frag wg0 = mr_unpack_q4k_hi(gq0, gds1, gdm1);
        const Frag wu0 = mr_unpack_q4k_hi(uq0, uds1, udm1);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const Frag fa = mr_load_a_frag(pa, i * 16 + lane16, 0);
            sum_g[i] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fa, wg0, sum_g[i]);
            sum_u[i] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fa, wu0, sum_u[i]);
        }
        const Frag wg1 = mr_unpack_q4k_hi(gq1, gds1, gdm1);
        const Frag wu1 = mr_unpack_q4k_hi(uq1, uds1, udm1);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const Frag fa = mr_load_a_frag(pa, i * 16 + lane16, 1);
            sum_g[i] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fa, wg1, sum_g[i]);
            sum_u[i] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fa, wu1, sum_u[i]);
        }
    }

    if (sl_hi + 1 < total_slices) {
        const int b_next = (sl_hi + 1) & 1;
        #pragma unroll
        for (int i = 0; i < 4; ++i) lds_a[b_next][mr_slot(i * 32 + a_row_base, a_part)] = next_a[i];
        lds_barrier_mr();
    }
}

template<int BM, int BN, int WM, int WN, int PAIR>
__device__ static __forceinline__ void mr_4w_pair_step(
    const uint4* __restrict__ w_rp,
    const uint4* __restrict__ x4,
    uint4 lds_a[2][BM * 4],
    uint4 next_a[(BM * 4 + 127) / 128],
    const uint4 hdr[BN / (WN * 16)],
    Acc sum[BM / (WM * 16)][BN / (WN * 16)],
    int sb,
    int total_slices,
    int m0,
    int M,
    int k8,
    int a_row_base,
    int a_part,
    int r_base,
    int s_base_tile,
    int n_tiles_total,
    size_t tile_stride,
    int lane16
) {
    const int R = BM / (WM * 16);
    const int S = BN / (WN * 16);
    const int A_COUNT = (BM * 4 + 127) / 128;

    const int sl_lo = sb * 8 + PAIR * 2;
    const int sl_hi = sl_lo + 1;
    const int b_lo = sl_lo & 1;
    const int b_hi = sl_hi & 1;

    uint4 q0[S], q1[S];
    __half2 hds0[S], hdm0[S], hds1[S], hdm1[S];
    #pragma unroll
    for (int j = 0; j < S; ++j) {
        const int t_idx = s_base_tile + j;
        if (t_idx < n_tiles_total) {
            const uint4* tsb = w_rp + size_t(t_idx) * tile_stride + size_t(sb) * 144;
            q0[j] = tsb[(1 + PAIR * 2) * 16 + lane16];
            q1[j] = tsb[(2 + PAIR * 2) * 16 + lane16];
            mr_decode_hdr_pair<PAIR>(hdr[j], hds0[j], hdm0[j], hds1[j], hdm1[j]);
        } else {
            q0[j] = uint4{}; q1[j] = uint4{};
            hds0[j] = __half2{}; hdm0[j] = __half2{};
            hds1[j] = __half2{}; hdm1[j] = __half2{};
        }
    }

    // Prefetch A for hi half (sl_hi)
    {
        const int part_k = (sl_hi << 2) + a_part;
        #pragma unroll
        for (int i = 0; i < A_COUNT; ++i) {
            const int row = i * 32 + a_row_base;
            if (row < BM) {
                const int gm = m0 + row;
                next_a[i] = (gm < M) ? x4[size_t(gm) * size_t(k8) + size_t(part_k)] : uint4{};
            }
        }
    }

    // Half 0 (lo nibbles)
    {
        const uint4* pa = lds_a[b_lo];
        Frag fa[R];
        #pragma unroll
        for (int i = 0; i < R; ++i) fa[i] = mr_load_a_frag(pa, r_base + i * 16 + lane16, 0);
        #pragma unroll
        for (int j = 0; j < S; ++j) {
            const Frag wb = mr_unpack_q4k_lo(q0[j], hds0[j], hdm0[j]);
            #pragma unroll
            for (int i = 0; i < R; ++i) {
                sum[i][j] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fa[i], wb, sum[i][j]);
            }
        }
        #pragma unroll
        for (int i = 0; i < R; ++i) fa[i] = mr_load_a_frag(pa, r_base + i * 16 + lane16, 1);
        #pragma unroll
        for (int j = 0; j < S; ++j) {
            const Frag wb = mr_unpack_q4k_lo(q1[j], hds0[j], hdm0[j]);
            #pragma unroll
            for (int i = 0; i < R; ++i) {
                sum[i][j] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fa[i], wb, sum[i][j]);
            }
        }
    }

    // Store hi A into lds_a[b_hi]
    #pragma unroll
    for (int i = 0; i < A_COUNT; ++i) {
        const int row = i * 32 + a_row_base;
        if (row < BM) lds_a[b_hi][mr_slot(row, a_part)] = next_a[i];
    }
    lds_barrier_mr();

    // Prefetch next lo A (sl_hi + 1)
    if (sl_hi + 1 < total_slices) {
        const int part_k = ((sl_hi + 1) << 2) + a_part;
        #pragma unroll
        for (int i = 0; i < A_COUNT; ++i) {
            const int row = i * 32 + a_row_base;
            if (row < BM) {
                const int gm = m0 + row;
                next_a[i] = (gm < M) ? x4[size_t(gm) * size_t(k8) + size_t(part_k)] : uint4{};
            }
        }
    }

    // Half 1 (hi nibbles)
    {
        const uint4* pa = lds_a[b_hi];
        Frag fa[R];
        #pragma unroll
        for (int i = 0; i < R; ++i) fa[i] = mr_load_a_frag(pa, r_base + i * 16 + lane16, 0);
        #pragma unroll
        for (int j = 0; j < S; ++j) {
            const Frag wb = mr_unpack_q4k_hi(q0[j], hds1[j], hdm1[j]);
            #pragma unroll
            for (int i = 0; i < R; ++i) {
                sum[i][j] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fa[i], wb, sum[i][j]);
            }
        }
        #pragma unroll
        for (int i = 0; i < R; ++i) fa[i] = mr_load_a_frag(pa, r_base + i * 16 + lane16, 1);
        #pragma unroll
        for (int j = 0; j < S; ++j) {
            const Frag wb = mr_unpack_q4k_hi(q1[j], hds1[j], hdm1[j]);
            #pragma unroll
            for (int i = 0; i < R; ++i) {
                sum[i][j] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fa[i], wb, sum[i][j]);
            }
        }
    }

    if (sl_hi + 1 < total_slices) {
        const int b_next = (sl_hi + 1) & 1;
        #pragma unroll
        for (int i = 0; i < A_COUNT; ++i) {
            const int row = i * 32 + a_row_base;
            if (row < BM) lds_a[b_next][mr_slot(row, a_part)] = next_a[i];
        }
        lds_barrier_mr();
    }
}

template<int BM, int BN, int WM, int WN, int OP>
__device__ static __forceinline__ void mr_gemm_4w_core(
    const uint4* __restrict__ w_rp,
    const uint4* __restrict__ x4,
    float* __restrict__ y,
    const float* __restrict__ gate,
    H* __restrict__ out_f16,
    int M,
    int N,
    int K,
    int ldc,
    int offset,
    int bx,
    int by
) {
    static_assert(WM * WN == 4, "4 waves per CTA");
    const int R = BM / (WM * 16);
    const int S = BN / (WN * 16);
    const int A_SIZE = BM * 4;
    const int A_COUNT = (A_SIZE + 127) / 128;

    __shared__ uint4 lds_a[2][A_SIZE];

    const int tid = threadIdx.x;
    const int wave = __builtin_amdgcn_readfirstlane(tid >> 5);
    const int lane = tid & 31;
    const int lane16 = lane & 15;
    const int half_l = lane >> 4;
    const int w_m = wave / WN;
    const int w_n = wave % WN;

    const int m0 = by * BM;
    const int n0 = bx * BN;
    const int r_base = w_m * R * 16;
    const int s_base_tile = (n0 >> 4) + w_n * S;
    const int n_tiles_total = (N + 15) >> 4;
    const int nb_super = K >> 8;
    const int k8 = K >> 3;
    const size_t tile_stride = size_t(nb_super) * 144;

    const int a_part = tid & 3;
    const int a_row_base = tid >> 2;

    Acc sum[R][S] = {};
    uint4 next_a[A_COUNT];

    // Prime buffer 0 with k_slice32 = 0
    #pragma unroll
    for (int i = 0; i < A_COUNT; ++i) {
        const int row = i * 32 + a_row_base;
        if (row < BM) {
            const int gm = m0 + row;
            next_a[i] = (gm < M) ? x4[size_t(gm) * size_t(k8) + size_t(a_part)] : uint4{};
            lds_a[0][mr_slot(row, a_part)] = next_a[i];
        }
    }
    lds_barrier_mr();

    const int total_slices = K >> 5;
    for (int sb = 0; sb < nb_super; ++sb) {
        uint4 hdr[S];
        #pragma unroll
        for (int j = 0; j < S; ++j) {
            const int t_idx = s_base_tile + j;
            hdr[j] = (t_idx < n_tiles_total)
                ? w_rp[size_t(t_idx) * tile_stride + size_t(sb) * 144 + size_t(lane16)]
                : uint4{};
        }
        mr_4w_pair_step<BM, BN, WM, WN, 0>(w_rp, x4, lds_a, next_a, hdr, sum, sb, total_slices, m0, M, k8, a_row_base, a_part, r_base, s_base_tile, n_tiles_total, tile_stride, lane16);
        mr_4w_pair_step<BM, BN, WM, WN, 1>(w_rp, x4, lds_a, next_a, hdr, sum, sb, total_slices, m0, M, k8, a_row_base, a_part, r_base, s_base_tile, n_tiles_total, tile_stride, lane16);
        mr_4w_pair_step<BM, BN, WM, WN, 2>(w_rp, x4, lds_a, next_a, hdr, sum, sb, total_slices, m0, M, k8, a_row_base, a_part, r_base, s_base_tile, n_tiles_total, tile_stride, lane16);
        mr_4w_pair_step<BM, BN, WM, WN, 3>(w_rp, x4, lds_a, next_a, hdr, sum, sb, total_slices, m0, M, k8, a_row_base, a_part, r_base, s_base_tile, n_tiles_total, tile_stride, lane16);
    }

    #pragma unroll
    for (int i = 0; i < R; ++i) {
        #pragma unroll
        for (int j = 0; j < S; ++j) {
            const int col = (s_base_tile + j) * 16 + lane16;
            if (col < N) {
                #pragma unroll
                for (int l = 0; l < 8; ++l) {
                    const int row = m0 + r_base + i * 16 + 2 * l + half_l;
                    if (row < M) {
                        const size_t idx = size_t(row) * size_t(ldc) + size_t(offset + col);
                        const float val = sum[i][j][l];
                        if (OP == 0) {
                            y[idx] = val;
                        } else {
                            const float g = gate[idx];
                            out_f16[idx] = H((g / (1.0f + expf(-g))) * val);
                        }
                    }
                }
            }
        }
    }
}

// 1-Wave Zero-Barrier (32-thread) Kernel for M <= 16 / narrow N (BM=16, BN=16, 2 KiB LDS)
template<int PAIR>
__device__ static __forceinline__ void mr_1w_pair_step(
    const uint4* __restrict__ tsb,
    const uint4* __restrict__ x4,
    uint4 lds_a[2][64],
    uint4 hdr,
    Acc& sum,
    int sb,
    int total_slices,
    int m0,
    int M,
    int k8,
    int a_row0,
    int a_row1,
    int a_part,
    int lane16
) {
    const int sl_lo = sb * 8 + PAIR * 2;
    const int sl_hi = sl_lo + 1;
    const int b_lo = sl_lo & 1;
    const int b_hi = sl_hi & 1;

    const uint4 q0 = tsb[(1 + PAIR * 2) * 16 + lane16];
    const uint4 q1 = tsb[(2 + PAIR * 2) * 16 + lane16];
    __half2 hds0, hdm0, hds1, hdm1;
    mr_decode_hdr_pair<PAIR>(hdr, hds0, hdm0, hds1, hdm1);

    const int pk_hi = (sl_hi << 2) + a_part;
    const uint4 na0_hi = (m0 + a_row0 < M) ? x4[size_t(m0 + a_row0) * size_t(k8) + size_t(pk_hi)] : uint4{};
    const uint4 na1_hi = (m0 + a_row1 < M) ? x4[size_t(m0 + a_row1) * size_t(k8) + size_t(pk_hi)] : uint4{};

    {
        const uint4* pa = lds_a[b_lo];
        const Frag fa0 = mr_load_a_frag(pa, lane16, 0);
        const Frag fa1 = mr_load_a_frag(pa, lane16, 1);
        sum = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fa0, mr_unpack_q4k_lo(q0, hds0, hdm0), sum);
        sum = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fa1, mr_unpack_q4k_lo(q1, hds0, hdm0), sum);
    }
    lds_a[b_hi][mr_slot(a_row0, a_part)] = na0_hi;
    lds_a[b_hi][mr_slot(a_row1, a_part)] = na1_hi;
    lds_wait_mr();

    uint4 na0_nx = uint4{}, na1_nx = uint4{};
    if (sl_hi + 1 < total_slices) {
        const int pk_nx = ((sl_hi + 1) << 2) + a_part;
        na0_nx = (m0 + a_row0 < M) ? x4[size_t(m0 + a_row0) * size_t(k8) + size_t(pk_nx)] : uint4{};
        na1_nx = (m0 + a_row1 < M) ? x4[size_t(m0 + a_row1) * size_t(k8) + size_t(pk_nx)] : uint4{};
    }
    {
        const uint4* pa = lds_a[b_hi];
        const Frag fa0 = mr_load_a_frag(pa, lane16, 0);
        const Frag fa1 = mr_load_a_frag(pa, lane16, 1);
        sum = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fa0, mr_unpack_q4k_hi(q0, hds1, hdm1), sum);
        sum = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(fa1, mr_unpack_q4k_hi(q1, hds1, hdm1), sum);
    }
    if (sl_hi + 1 < total_slices) {
        const int bn = (sl_hi + 1) & 1;
        lds_a[bn][mr_slot(a_row0, a_part)] = na0_nx;
        lds_a[bn][mr_slot(a_row1, a_part)] = na1_nx;
        lds_wait_mr();
    }
}

template<int OP>
__device__ static __forceinline__ void mr_gemm_m16n16_w1_core(
    const uint4* __restrict__ w_rp,
    const uint4* __restrict__ x4,
    float* __restrict__ y,
    const float* __restrict__ gate,
    H* __restrict__ out_f16,
    int M, int N, int K, int ldc, int offset, int tile_n, int m0
) {
    __shared__ uint4 lds_a[2][64];
    const int lane = threadIdx.x;
    const int lane16 = lane & 15;
    const int half_l = lane >> 4;
    const int a_part = lane & 3;
    const int a_row0 = lane >> 2;
    const int a_row1 = a_row0 + 8;

    const int nb_super = K >> 8;
    const int k8 = K >> 3;
    const size_t tile_stride = size_t(nb_super) * 144;
    const uint4* tw = w_rp + size_t(tile_n) * tile_stride;

    Acc sum = {};
    const int total_slices = K >> 5;
    lds_a[0][mr_slot(a_row0, a_part)] = (m0 + a_row0 < M) ? x4[size_t(m0 + a_row0) * size_t(k8) + size_t(a_part)] : uint4{};
    lds_a[0][mr_slot(a_row1, a_part)] = (m0 + a_row1 < M) ? x4[size_t(m0 + a_row1) * size_t(k8) + size_t(a_part)] : uint4{};
    lds_wait_mr();

    for (int sb = 0; sb < nb_super; ++sb) {
        const uint4* tsb = tw + size_t(sb) * 144;
        const uint4 hdr = tsb[lane16];
        mr_1w_pair_step<0>(tsb, x4, lds_a, hdr, sum, sb, total_slices, m0, M, k8, a_row0, a_row1, a_part, lane16);
        mr_1w_pair_step<1>(tsb, x4, lds_a, hdr, sum, sb, total_slices, m0, M, k8, a_row0, a_row1, a_part, lane16);
        mr_1w_pair_step<2>(tsb, x4, lds_a, hdr, sum, sb, total_slices, m0, M, k8, a_row0, a_row1, a_part, lane16);
        mr_1w_pair_step<3>(tsb, x4, lds_a, hdr, sum, sb, total_slices, m0, M, k8, a_row0, a_row1, a_part, lane16);
    }

    const int col = tile_n * 16 + lane16;
    if (col < N) {
        #pragma unroll
        for (int l = 0; l < 8; ++l) {
            const int row = m0 + 2 * l + half_l;
            if (row < M) {
                const size_t idx = size_t(row) * size_t(ldc) + size_t(offset + col);
                const float val = sum[l];
                if (OP == 0) {
                    y[idx] = val;
                } else {
                    const float g = gate[idx];
                    out_f16[idx] = H((g / (1.0f + expf(-g))) * val);
                }
            }
        }
    }
}

// ============================================================================
// Exported Entrypoints
// ============================================================================
#define EXPORT_4W(NAME, BM, BN, WM, WN) \
extern "C" __global__ __launch_bounds__(128) void mr_q4k_##NAME( \
    const uint4* __restrict__ w_rp, const uint4* __restrict__ x4, float* __restrict__ y, \
    int M, int N, int K, int ldc, int offset) { \
    int bx, by; mr_swizzle_2d(bx, by); \
    mr_gemm_4w_core<BM, BN, WM, WN, 0>(w_rp, x4, y, nullptr, nullptr, M, N, K, ldc, offset, bx, by); \
} \
extern "C" __global__ __launch_bounds__(128) void mr_q4k_##NAME##_swiglu_f16( \
    const uint4* __restrict__ w_rp, const uint4* __restrict__ x4, const float* __restrict__ gate, H* __restrict__ out_f16, \
    int M, int N, int K, int ldc, int offset) { \
    int bx, by; mr_swizzle_2d(bx, by); \
    mr_gemm_4w_core<BM, BN, WM, WN, 3>(w_rp, x4, nullptr, gate, out_f16, M, N, K, ldc, offset, bx, by); \
}

extern "C" __global__ __launch_bounds__(128, 4) void mr_q4k_m128n64(
    const uint4* __restrict__ w_rp, const uint4* __restrict__ x4, float* __restrict__ y,
    int M, int N, int K, int ldc, int offset) {
    int bx, by; mr_swizzle_2d(bx, by);
    mr_gemm_m128n64_r8_core<0>(w_rp, x4, y, nullptr, nullptr, M, N, K, ldc, offset, bx, by);
}
extern "C" __global__ __launch_bounds__(128, 4) void mr_q4k_m128n64_swiglu_f16(
    const uint4* __restrict__ w_rp, const uint4* __restrict__ x4, const float* __restrict__ gate, H* __restrict__ out_f16,
    int M, int N, int K, int ldc, int offset) {
    int bx, by; mr_swizzle_2d(bx, by);
    mr_gemm_m128n64_r8_core<3>(w_rp, x4, nullptr, gate, out_f16, M, N, K, ldc, offset, bx, by);
}
extern "C" __global__ __launch_bounds__(128, 1) void mr_ffn_gu_swiglu_f16_m128n64_r8(
    const uint4* __restrict__ wg_rp,
    const uint4* __restrict__ wu_rp,
    const uint4* __restrict__ x4,
    H* __restrict__ out_f16,
    int M, int N, int K
) {
    int bx, by; mr_swizzle_2d(bx, by);
    __shared__ uint4 lds_a[2][512];
    const int tid = threadIdx.x;
    const int wave = __builtin_amdgcn_readfirstlane(tid >> 5);
    const int lane = tid & 31;
    const int lane16 = lane & 15;
    const int half_l = lane >> 4;
    const int m0 = by * 128;
    const int t_idx = bx * 4 + wave;
    const int n_tiles_total = (N + 15) >> 4;
    const bool valid_n = (t_idx < n_tiles_total);
    const int nb_super = K >> 8;
    const int k8 = K >> 3;
    const size_t tile_off = size_t(valid_n ? t_idx : 0) * size_t(nb_super) * 144;
    const uint4* twg = wg_rp + tile_off;
    const uint4* twu = wu_rp + tile_off;
    const int a_part = tid & 3;
    const int a_row_base = tid >> 2;

    Acc sum_g[8] = {}, sum_u[8] = {};
    uint4 next_a[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int gm = m0 + i * 32 + a_row_base;
        next_a[i] = (gm < M) ? x4[size_t(gm) * size_t(k8) + size_t(a_part)] : make_uint4(0u, 0u, 0u, 0u);
        lds_a[0][mr_slot(i * 32 + a_row_base, a_part)] = next_a[i];
    }
    lds_barrier_mr();

    const int total_slices = K >> 5;
    for (int sb = 0; sb < nb_super; ++sb) {
        const uint4* tsbg = twg + size_t(sb) * 144;
        const uint4* tsbu = twu + size_t(sb) * 144;
        const uint4 hdr_g = valid_n ? tsbg[lane16] : make_uint4(0u, 0u, 0u, 0u);
        const uint4 hdr_u = valid_n ? tsbu[lane16] : make_uint4(0u, 0u, 0u, 0u);
        mr_ffn_r8s1_pair_step<0>(tsbg, tsbu, valid_n, x4, lds_a, next_a, hdr_g, hdr_u, sum_g, sum_u, sb, total_slices, m0, M, k8, a_row_base, a_part, lane16);
        mr_ffn_r8s1_pair_step<1>(tsbg, tsbu, valid_n, x4, lds_a, next_a, hdr_g, hdr_u, sum_g, sum_u, sb, total_slices, m0, M, k8, a_row_base, a_part, lane16);
        mr_ffn_r8s1_pair_step<2>(tsbg, tsbu, valid_n, x4, lds_a, next_a, hdr_g, hdr_u, sum_g, sum_u, sb, total_slices, m0, M, k8, a_row_base, a_part, lane16);
        mr_ffn_r8s1_pair_step<3>(tsbg, tsbu, valid_n, x4, lds_a, next_a, hdr_g, hdr_u, sum_g, sum_u, sb, total_slices, m0, M, k8, a_row_base, a_part, lane16);
    }

    const int col = t_idx * 16 + lane16;
    if (col < N) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            #pragma unroll
            for (int l = 0; l < 8; ++l) {
                const int row = m0 + i * 16 + 2 * l + half_l;
                if (row < M) {
                    const float g = sum_g[i][l];
                    const float u = sum_u[i][l];
                    out_f16[size_t(row) * size_t(N) + size_t(col)] = H((g / (1.0f + expf(-g))) * u);
                }
            }
        }
    }
}

EXPORT_4W(m64n64,   64, 64, 2, 2)
EXPORT_4W(m32n64,   32, 64, 1, 4)
EXPORT_4W(m16n64,   16, 64, 1, 4)

extern "C" __global__ __launch_bounds__(32) void mr_q4k_m16n16_w1(
    const uint4* __restrict__ w_rp, const uint4* __restrict__ x4, float* __restrict__ y,
    int M, int N, int K, int ldc, int offset
) {
    mr_gemm_m16n16_w1_core<0>(w_rp, x4, y, nullptr, nullptr, M, N, K, ldc, offset, blockIdx.x, blockIdx.y * 16);
}

extern "C" __global__ __launch_bounds__(32) void mr_q4k_m16n16_w1_swiglu_f16(
    const uint4* __restrict__ w_rp, const uint4* __restrict__ x4, const float* __restrict__ gate, H* __restrict__ out_f16,
    int M, int N, int K, int ldc, int offset
) {
    mr_gemm_m16n16_w1_core<3>(w_rp, x4, nullptr, gate, out_f16, M, N, K, ldc, offset, blockIdx.x, blockIdx.y * 16);
}

// Fused Q+Gate+K+V 1-launch (requires q_dim % 64 == 0, kv_dim % 64 == 0 for 4w)
#define EXPORT_QKVG_4W(NAME, BM, WM, WN) \
extern "C" __global__ __launch_bounds__(128) void mr_qkvg_q4k_##NAME( \
    const uint4* __restrict__ wq, const uint4* __restrict__ wg, \
    const uint4* __restrict__ wk, const uint4* __restrict__ wv, \
    const uint4* __restrict__ x4, \
    float* __restrict__ yq, float* __restrict__ yg, \
    float* __restrict__ yk, float* __restrict__ yv, \
    int M, int K, int q_dim, int kv_dim) { \
    int bx, by; mr_swizzle_2d(bx, by); \
    const int n0_g = bx * 64; \
    const uint4* w; float* y; int local_bx; int N; \
    if (n0_g < q_dim) { \
        w = wq; y = yq; local_bx = bx; N = q_dim; \
    } else if (n0_g < 2 * q_dim) { \
        w = wg; y = yg; local_bx = (n0_g - q_dim) >> 6; N = q_dim; \
    } else if (n0_g < 2 * q_dim + kv_dim) { \
        w = wk; y = yk; local_bx = (n0_g - 2 * q_dim) >> 6; N = kv_dim; \
    } else { \
        w = wv; y = yv; local_bx = (n0_g - 2 * q_dim - kv_dim) >> 6; N = kv_dim; \
    } \
    mr_gemm_4w_core<BM, 64, WM, WN, 0>(w, x4, y, nullptr, nullptr, M, N, K, N, 0, local_bx, by); \
}

extern "C" __global__ __launch_bounds__(128, 4) void mr_qkvg_q4k_m128n64(
    const uint4* __restrict__ wq, const uint4* __restrict__ wg,
    const uint4* __restrict__ wk, const uint4* __restrict__ wv,
    const uint4* __restrict__ x4,
    float* __restrict__ yq, float* __restrict__ yg,
    float* __restrict__ yk, float* __restrict__ yv,
    int M, int K, int q_dim, int kv_dim) {
    int bx, by; mr_swizzle_2d(bx, by);
    const int n0_g = bx * 64;
    const uint4* w; float* y; int local_bx; int N;
    if (n0_g < q_dim) {
        w = wq; y = yq; local_bx = bx; N = q_dim;
    } else if (n0_g < 2 * q_dim) {
        w = wg; y = yg; local_bx = (n0_g - q_dim) >> 6; N = q_dim;
    } else if (n0_g < 2 * q_dim + kv_dim) {
        w = wk; y = yk; local_bx = (n0_g - 2 * q_dim) >> 6; N = kv_dim;
    } else {
        w = wv; y = yv; local_bx = (n0_g - 2 * q_dim - kv_dim) >> 6; N = kv_dim;
    }
    mr_gemm_m128n64_r8_core<0>(w, x4, y, nullptr, nullptr, M, N, K, N, 0, local_bx, by);
}
EXPORT_QKVG_4W(m32n64,   32, 1, 4)
EXPORT_QKVG_4W(m16n64,   16, 1, 4)

// ============================================================================
// Phase 4: Raw GGUF Q4_K (fmt=12, 144 B/sb) & Q6_K (fmt=14, 210 B/sb) Fused
// Online-Dequant + FP16 WMMA GEMM (Zero repacking, 0 extra VRAM, 0-bit exact
// parity with rdna3_fp16_gemm dequant_12/dequant_14 + gemm_128x128{,_res,_swiglu}).
// ============================================================================
__device__ static __forceinline__ uint32_t mr_load_u32_u8(const unsigned char* p) {
    uint32_t v;
    __builtin_memcpy(&v, p, sizeof(v));
    return v;
}

__device__ static __forceinline__ float mr_load_f16_scale(const unsigned char* p) {
    uint16_t bits;
    __builtin_memcpy(&bits, p, sizeof(bits));
    H h;
    __builtin_memcpy(&h, &bits, sizeof(h));
    return float(h);
}

// 0-bit exact match to rdna3_fp16_gemm.hip dequant_12 (Q4_K, 144 B/256 elems, 16-byte aligned!)
// Unpacks 16 nibbles (lo or hi) from one uint4 using exact FP32 H(ds * float(q) + bias).
__device__ static __forceinline__ Frag mr_raw_q4k_unpack16(uint4 q, int sh, float ds, float bias) {
    Frag b;
    const uint32_t u[4] = { q.x, q.y, q.z, q.w };
    #pragma unroll
    for (int w = 0; w < 4; ++w) {
        const uint32_t v = u[w] >> sh;
        b[4 * w + 0] = H(ds * float((v      ) & 15u) + bias);
        b[4 * w + 1] = H(ds * float((v >>  8) & 15u) + bias);
        b[4 * w + 2] = H(ds * float((v >> 16) & 15u) + bias);
        b[4 * w + 3] = H(ds * float((v >> 24) & 15u) + bias);
    }
    return b;
}

template<int PAIR>
__device__ static __forceinline__ void mr_raw_q4k_hdr_pair(
    uint4 hdr, float& ds0, float& bias0, float& ds1, float& bias1
) {
    const float2 dd = __half22float2(*reinterpret_cast<const __half2*>(&hdr.x));
    const float d = dd.x;
    const float dmin = dd.y;
    const uint32_t sc0 = hdr.y;
    const uint32_t sc1 = hdr.z;
    const uint32_t sc2 = hdr.w;
    int s0, m0, s1, m1;
    if (PAIR < 2) {
        const int sh = PAIR * 16;
        s0 = int((sc0 >> sh) & 63u);
        m0 = int((sc1 >> sh) & 63u);
        s1 = int((sc0 >> (sh + 8)) & 63u);
        m1 = int((sc1 >> (sh + 8)) & 63u);
    } else {
        const int sh = (PAIR - 2) * 16;
        const uint32_t lo0 = (sc2 >> sh) & 0xffu;
        const uint32_t hi_s0 = (sc0 >> sh) & 0xffu;
        const uint32_t hi_m0 = (sc1 >> sh) & 0xffu;
        s0 = int((lo0 & 15u) + 16u * (hi_s0 >> 6));
        m0 = int((lo0 >> 4) + 16u * (hi_m0 >> 6));
        const uint32_t lo1 = (sc2 >> (sh + 8)) & 0xffu;
        const uint32_t hi_s1 = (sc0 >> (sh + 8)) & 0xffu;
        const uint32_t hi_m1 = (sc1 >> (sh + 8)) & 0xffu;
        s1 = int((lo1 & 15u) + 16u * (hi_s1 >> 6));
        m1 = int((lo1 >> 4) + 16u * (hi_m1 >> 6));
    }
    ds0 = d * float(s0);
    bias0 = -dmin * float(m0);
    ds1 = d * float(s1);
    bias1 = -dmin * float(m1);
}

template<int R, int S, int A_LOADS, int A_SIZE>
__device__ static __forceinline__ void mr_raw_slice_wmma_advance(
    const uint4* __restrict__ a,
    uint4 buf_a[2][A_SIZE],
    Acc sum[R][S],
    const Frag w0[S],
    const Frag w1[S],
    int sl, int total_slices, int y0, int m, int k8,
    int a_row_base, int a_part, int r_off, int lane16
) {
    const int cur_buf = sl & 1;
    const int nxt_buf = cur_buf ^ 1;
    const int nxt_sl = sl + 1;
    uint4 next_a[A_LOADS];
    if (nxt_sl < total_slices) {
        const int part_k = nxt_sl * 4 + a_part;
        #pragma unroll
        for (int i = 0; i < A_LOADS; ++i) {
            const int gm = y0 + i * 32 + a_row_base;
            next_a[i] = (gm < m) ? a[size_t(gm) * size_t(k8) + size_t(part_k)] : make_uint4(0u, 0u, 0u, 0u);
        }
    }
    const uint4* lds_cur = buf_a[cur_buf];
    #pragma unroll
    for (int i = 0; i < R; ++i) {
        const Frag va0 = mr_load_a_frag(lds_cur, r_off + 16 * i + lane16, 0);
        #pragma unroll
        for (int j = 0; j < S; ++j) {
            sum[i][j] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(va0, w0[j], sum[i][j]);
        }
    }
    #pragma unroll
    for (int i = 0; i < R; ++i) {
        const Frag va1 = mr_load_a_frag(lds_cur, r_off + 16 * i + lane16, 1);
        #pragma unroll
        for (int j = 0; j < S; ++j) {
            sum[i][j] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(va1, w1[j], sum[i][j]);
        }
    }
    if (nxt_sl < total_slices) {
        #pragma unroll
        for (int i = 0; i < A_LOADS; ++i) {
            buf_a[nxt_buf][mr_slot(i * 32 + a_row_base, a_part)] = next_a[i];
        }
        lds_barrier_mr();
    }
}

template<int PAIR, int R, int S, int A_LOADS, int A_SIZE>
__device__ static __forceinline__ void mr_raw_q4k_pair_step(
    const uint4* w_sb[S],
    const bool w_valid[S],
    const uint4 hdr[S],
    const uint4* __restrict__ a,
    uint4 buf_a[2][A_SIZE],
    Acc sum[R][S],
    int sb, int total_slices, int y0, int m, int k8,
    int a_row_base, int a_part, int r_off, int lane16
) {
    uint4 q0[S], q1[S];
    float ds0[S], bias0[S], ds1[S], bias1[S];
    #pragma unroll
    for (int j = 0; j < S; ++j) {
        if (w_valid[j]) {
            q0[j] = w_sb[j][1 + 2 * PAIR];
            q1[j] = w_sb[j][2 + 2 * PAIR];
            mr_raw_q4k_hdr_pair<PAIR>(hdr[j], ds0[j], bias0[j], ds1[j], bias1[j]);
        } else {
            q0[j] = make_uint4(0u, 0u, 0u, 0u);
            q1[j] = make_uint4(0u, 0u, 0u, 0u);
            ds0[j] = bias0[j] = ds1[j] = bias1[j] = 0.0f;
        }
    }
    Frag w0[S], w1[S];
    #pragma unroll
    for (int j = 0; j < S; ++j) {
        if (w_valid[j]) {
            w0[j] = mr_raw_q4k_unpack16(q0[j], 0, ds0[j], bias0[j]);
            w1[j] = mr_raw_q4k_unpack16(q1[j], 0, ds0[j], bias0[j]);
        } else {
            w0[j] = Frag{}; w1[j] = Frag{};
        }
    }
    mr_raw_slice_wmma_advance<R, S, A_LOADS, A_SIZE>(
        a, buf_a, sum, w0, w1, sb * 8 + 2 * PAIR, total_slices, y0, m, k8, a_row_base, a_part, r_off, lane16);

    #pragma unroll
    for (int j = 0; j < S; ++j) {
        if (w_valid[j]) {
            w0[j] = mr_raw_q4k_unpack16(q0[j], 4, ds1[j], bias1[j]);
            w1[j] = mr_raw_q4k_unpack16(q1[j], 4, ds1[j], bias1[j]);
        } else {
            w0[j] = Frag{}; w1[j] = Frag{};
        }
    }
    mr_raw_slice_wmma_advance<R, S, A_LOADS, A_SIZE>(
        a, buf_a, sum, w0, w1, sb * 8 + 2 * PAIR + 1, total_slices, y0, m, k8, a_row_base, a_part, r_off, lane16);
}

// 0-bit exact Q6_K unpack for 16 elems from preloaded ql/qh words
__device__ static __forceinline__ Frag mr_raw_q6k_unpack16(
    const uint32_t ql[4], const uint32_t qh[4], int ql_sh, int qh_sh, float ds
) {
    Frag b;
    #pragma unroll
    for (int w = 0; w < 4; ++w) {
        const uint32_t l = ql[w] >> ql_sh;
        const uint32_t h = qh[w] >> qh_sh;
        b[4 * w + 0] = H(ds * float(int(((l      ) & 15u) | (((h      ) & 3u) << 4)) - 32) + 0.0f);
        b[4 * w + 1] = H(ds * float(int(((l >>  8) & 15u) | (((h >>  8) & 3u) << 4)) - 32) + 0.0f);
        b[4 * w + 2] = H(ds * float(int(((l >> 16) & 15u) | (((h >> 16) & 3u) << 4)) - 32) + 0.0f);
        b[4 * w + 3] = H(ds * float(int(((l >> 24) & 15u) | (((h >> 24) & 3u) << 4)) - 32) + 0.0f);
    }
    return b;
}

template<int HALF_N, int R, int S, int A_LOADS, int A_SIZE>
__device__ static __forceinline__ void mr_raw_q6k_half_step(
    const unsigned char* w_sb[S],
    const bool w_valid[S],
    const float d_val[S],
    const uint4* __restrict__ a,
    uint4 buf_a[2][A_SIZE],
    Acc sum[R][S],
    int sb, int total_slices, int y0, int m, int k8,
    int a_row_base, int a_part, int r_off, int lane16
) {
    // Preload qh[32] (8 u32s) ONCE per half (reused across all 4 quads!); load ql per quad to keep 0 VGPR spills.
    uint32_t qh0[S][4], qh1[S][4];
    uint32_t sc_u[S][2];
    #pragma unroll
    for (int j = 0; j < S; ++j) {
        if (w_valid[j]) {
            const unsigned char* p = w_sb[j];
            const unsigned char* qhp = p + 128 + 32 * HALF_N;
            sc_u[j][0] = mr_load_u32_u8(p + 192 + 8 * HALF_N);
            sc_u[j][1] = mr_load_u32_u8(p + 196 + 8 * HALF_N);
            #pragma unroll
            for (int w = 0; w < 4; ++w) {
                qh0[j][w] = mr_load_u32_u8(qhp + 4 * w);
                qh1[j][w] = mr_load_u32_u8(qhp + 16 + 4 * w);
            }
        }
    }

    Frag w0[S], w1[S];
    // Quad 0: ql_a, ql_sh=0, qh_sh=0, sc[0], sc[1]
    #pragma unroll
    for (int j = 0; j < S; ++j) {
        if (w_valid[j]) {
            const unsigned char* qla = w_sb[j] + 64 * HALF_N;
            uint32_t ql0[4], ql1[4];
            #pragma unroll
            for (int w = 0; w < 4; ++w) { ql0[w] = mr_load_u32_u8(qla + 4 * w); ql1[w] = mr_load_u32_u8(qla + 16 + 4 * w); }
            const float ds0 = d_val[j] * float(int(static_cast<signed char>(sc_u[j][0] & 0xffu)));
            const float ds1 = d_val[j] * float(int(static_cast<signed char>((sc_u[j][0] >> 8) & 0xffu)));
            w0[j] = mr_raw_q6k_unpack16(ql0, qh0[j], 0, 0, ds0);
            w1[j] = mr_raw_q6k_unpack16(ql1, qh1[j], 0, 0, ds1);
        } else { w0[j] = Frag{}; w1[j] = Frag{}; }
    }
    mr_raw_slice_wmma_advance<R, S, A_LOADS, A_SIZE>(
        a, buf_a, sum, w0, w1, sb * 8 + HALF_N * 4 + 0, total_slices, y0, m, k8, a_row_base, a_part, r_off, lane16);

    // Quad 1: ql_b, ql_sh=0, qh_sh=2, sc[2], sc[3]
    #pragma unroll
    for (int j = 0; j < S; ++j) {
        if (w_valid[j]) {
            const unsigned char* qlb = w_sb[j] + 64 * HALF_N + 32;
            uint32_t ql0[4], ql1[4];
            #pragma unroll
            for (int w = 0; w < 4; ++w) { ql0[w] = mr_load_u32_u8(qlb + 4 * w); ql1[w] = mr_load_u32_u8(qlb + 16 + 4 * w); }
            const float ds0 = d_val[j] * float(int(static_cast<signed char>((sc_u[j][0] >> 16) & 0xffu)));
            const float ds1 = d_val[j] * float(int(static_cast<signed char>((sc_u[j][0] >> 24) & 0xffu)));
            w0[j] = mr_raw_q6k_unpack16(ql0, qh0[j], 0, 2, ds0);
            w1[j] = mr_raw_q6k_unpack16(ql1, qh1[j], 0, 2, ds1);
        } else { w0[j] = Frag{}; w1[j] = Frag{}; }
    }
    mr_raw_slice_wmma_advance<R, S, A_LOADS, A_SIZE>(
        a, buf_a, sum, w0, w1, sb * 8 + HALF_N * 4 + 1, total_slices, y0, m, k8, a_row_base, a_part, r_off, lane16);

    // Quad 2: ql_a, ql_sh=4, qh_sh=4, sc[4], sc[5]
    #pragma unroll
    for (int j = 0; j < S; ++j) {
        if (w_valid[j]) {
            const unsigned char* qla = w_sb[j] + 64 * HALF_N;
            uint32_t ql0[4], ql1[4];
            #pragma unroll
            for (int w = 0; w < 4; ++w) { ql0[w] = mr_load_u32_u8(qla + 4 * w); ql1[w] = mr_load_u32_u8(qla + 16 + 4 * w); }
            const float ds0 = d_val[j] * float(int(static_cast<signed char>(sc_u[j][1] & 0xffu)));
            const float ds1 = d_val[j] * float(int(static_cast<signed char>((sc_u[j][1] >> 8) & 0xffu)));
            w0[j] = mr_raw_q6k_unpack16(ql0, qh0[j], 4, 4, ds0);
            w1[j] = mr_raw_q6k_unpack16(ql1, qh1[j], 4, 4, ds1);
        } else { w0[j] = Frag{}; w1[j] = Frag{}; }
    }
    mr_raw_slice_wmma_advance<R, S, A_LOADS, A_SIZE>(
        a, buf_a, sum, w0, w1, sb * 8 + HALF_N * 4 + 2, total_slices, y0, m, k8, a_row_base, a_part, r_off, lane16);

    // Quad 3: ql_b, ql_sh=4, qh_sh=6, sc[6], sc[7]
    #pragma unroll
    for (int j = 0; j < S; ++j) {
        if (w_valid[j]) {
            const unsigned char* qlb = w_sb[j] + 64 * HALF_N + 32;
            uint32_t ql0[4], ql1[4];
            #pragma unroll
            for (int w = 0; w < 4; ++w) { ql0[w] = mr_load_u32_u8(qlb + 4 * w); ql1[w] = mr_load_u32_u8(qlb + 16 + 4 * w); }
            const float ds0 = d_val[j] * float(int(static_cast<signed char>((sc_u[j][1] >> 16) & 0xffu)));
            const float ds1 = d_val[j] * float(int(static_cast<signed char>((sc_u[j][1] >> 24) & 0xffu)));
            w0[j] = mr_raw_q6k_unpack16(ql0, qh0[j], 4, 6, ds0);
            w1[j] = mr_raw_q6k_unpack16(ql1, qh1[j], 4, 6, ds1);
        } else { w0[j] = Frag{}; w1[j] = Frag{}; }
    }
    mr_raw_slice_wmma_advance<R, S, A_LOADS, A_SIZE>(
        a, buf_a, sum, w0, w1, sb * 8 + HALF_N * 4 + 3, total_slices, y0, m, k8, a_row_base, a_part, r_off, lane16);
}

template<int FMT, int BM, int BN, int OP>
__device__ __forceinline__ void mr_raw_gemm_4w_core(
    const unsigned char* __restrict__ w,
    const uint4* __restrict__ a,
    float* __restrict__ c,
    const float* __restrict__ res,
    int m, int n, int k, int ldc, int offset,
    int bx, int by
) {
    constexpr int R = BM / 32;
    constexpr int S = BN / 32;
    constexpr int A_SIZE = BM * 4;
    constexpr int A_LOADS = BM / 32;
    constexpr size_t BLK_BYTES = (FMT == 12) ? 144u : 210u;

    __shared__ uint4 buf_a[2][A_SIZE];
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int lane16 = lane & 15;
    const int half_l = lane >> 4;
    const int wave = tid >> 5;
    const int x0 = bx * BN;
    const int y0 = by * BM;
    const int r_off = (wave >> 1) * R * 16;
    const int s_off = (wave & 1) * S * 16;
    const int nb_super = k >> 8;
    const int k8 = k >> 3;

    Acc sum[R][S] = {};
    const int a_row_base = tid >> 2;
    const int a_part = tid & 3;
    const int total_slices = k >> 5;

    // Preload slice 0 of A into LDS buf 0
    uint4 init_a[A_LOADS];
    #pragma unroll
    for (int i = 0; i < A_LOADS; ++i) {
        const int gm = y0 + i * 32 + a_row_base;
        init_a[i] = (gm < m) ? a[size_t(gm) * size_t(k8) + size_t(a_part)] : make_uint4(0u, 0u, 0u, 0u);
    }
    #pragma unroll
    for (int i = 0; i < A_LOADS; ++i) {
        buf_a[0][mr_slot(i * 32 + a_row_base, a_part)] = init_a[i];
    }
    lds_barrier_mr();

    const size_t row_stride = size_t(nb_super) * BLK_BYTES;
    const unsigned char* w_row[S];
    bool w_valid[S];
    #pragma unroll
    for (int j = 0; j < S; ++j) {
        const int gn = x0 + s_off + 16 * j + lane16;
        w_valid[j] = (gn < n);
        w_row[j] = w + size_t(w_valid[j] ? gn : 0) * row_stride;
    }

    for (int sb = 0; sb < nb_super; ++sb) {
        if (FMT == 12) {
            const uint4* w_sb[S];
            uint4 hdr[S];
            #pragma unroll
            for (int j = 0; j < S; ++j) {
                w_sb[j] = reinterpret_cast<const uint4*>(w_row[j] + size_t(sb) * 144u);
                hdr[j] = w_valid[j] ? w_sb[j][0] : make_uint4(0u, 0u, 0u, 0u);
            }
            mr_raw_q4k_pair_step<0, R, S, A_LOADS, A_SIZE>(w_sb, w_valid, hdr, a, buf_a, sum, sb, total_slices, y0, m, k8, a_row_base, a_part, r_off, lane16);
            mr_raw_q4k_pair_step<1, R, S, A_LOADS, A_SIZE>(w_sb, w_valid, hdr, a, buf_a, sum, sb, total_slices, y0, m, k8, a_row_base, a_part, r_off, lane16);
            mr_raw_q4k_pair_step<2, R, S, A_LOADS, A_SIZE>(w_sb, w_valid, hdr, a, buf_a, sum, sb, total_slices, y0, m, k8, a_row_base, a_part, r_off, lane16);
            mr_raw_q4k_pair_step<3, R, S, A_LOADS, A_SIZE>(w_sb, w_valid, hdr, a, buf_a, sum, sb, total_slices, y0, m, k8, a_row_base, a_part, r_off, lane16);
        } else {
            const unsigned char* w_sb[S];
            float d_val[S];
            #pragma unroll
            for (int j = 0; j < S; ++j) {
                w_sb[j] = w_row[j] + size_t(sb) * 210u;
                d_val[j] = w_valid[j] ? mr_load_f16_scale(w_sb[j] + 208) : 0.0f;
            }
            mr_raw_q6k_half_step<0, R, S, A_LOADS, A_SIZE>(w_sb, w_valid, d_val, a, buf_a, sum, sb, total_slices, y0, m, k8, a_row_base, a_part, r_off, lane16);
            mr_raw_q6k_half_step<1, R, S, A_LOADS, A_SIZE>(w_sb, w_valid, d_val, a, buf_a, sum, sb, total_slices, y0, m, k8, a_row_base, a_part, r_off, lane16);
        }
    }

    #pragma unroll
    for (int i = 0; i < R; ++i) {
        #pragma unroll
        for (int j = 0; j < S; ++j) {
            const int col = x0 + s_off + j * 16 + lane16;
            if (col < n) {
                #pragma unroll
                for (int l = 0; l < 8; ++l) {
                    const int row = y0 + r_off + i * 16 + 2 * l + half_l;
                    if (row < m) {
                        const size_t idx = size_t(row) * size_t(ldc) + size_t(offset + col);
                        const float val = sum[i][j][l];
                        if (OP == 0) {
                            c[idx] = val;
                        } else if (OP == 1) {
                            c[idx] = res[idx] + val;
                        } else {
                            const float gv = c[idx];
                            c[idx] = (gv / (1.0f + expf(-gv))) * val;
                        }
                    }
                }
            }
        }
    }
}

#define EXPORT_RAW_4W(PREFIX, FMT, BM, BN) \
extern "C" __global__ __launch_bounds__(128) void mr_raw_##PREFIX##_m##BM##n##BN( \
    const unsigned char* __restrict__ w, const uint4* __restrict__ a, float* __restrict__ c, \
    int m, int n, int k, int ldc, int offset) { \
    int bx, by; mr_swizzle_2d(bx, by); \
    mr_raw_gemm_4w_core<FMT, BM, BN, 0>(w, a, c, nullptr, m, n, k, ldc, offset, bx, by); \
} \
extern "C" __global__ __launch_bounds__(128) void mr_raw_##PREFIX##_m##BM##n##BN##_res( \
    const unsigned char* __restrict__ w, const uint4* __restrict__ a, float* __restrict__ c, \
    const float* __restrict__ res, int m, int n, int k, int ldc, int offset) { \
    int bx, by; mr_swizzle_2d(bx, by); \
    mr_raw_gemm_4w_core<FMT, BM, BN, 1>(w, a, c, res, m, n, k, ldc, offset, bx, by); \
} \
extern "C" __global__ __launch_bounds__(128) void mr_raw_##PREFIX##_m##BM##n##BN##_swiglu( \
    const unsigned char* __restrict__ w, const uint4* __restrict__ a, float* __restrict__ c, \
    int m, int n, int k, int ldc, int offset) { \
    int bx, by; mr_swizzle_2d(bx, by); \
    mr_raw_gemm_4w_core<FMT, BM, BN, 2>(w, a, c, nullptr, m, n, k, ldc, offset, bx, by); \
}

EXPORT_RAW_4W(q4k, 12, 128, 64)
EXPORT_RAW_4W(q4k, 12,  64, 64)
EXPORT_RAW_4W(q6k, 14, 128, 64)
EXPORT_RAW_4W(q6k, 14,  64, 64)

// ============================================================================
// Track C Phase C1: Qwen4-35B-A3B Fast MoE (64-token tile + coalesced-LDS down_q4k
// + high-occupancy uint2/lds_barrier gu_iq4xs_fused, 0 spills, 0 extra VRAM)
// ============================================================================
struct MrQ8ActBlock {
    float d;
    int sum_qs;
    int qs[8];
};
using MrI4 = int __attribute__((ext_vector_type(4)));
using MrI8 = int __attribute__((ext_vector_type(8)));
using MrF8 = float __attribute__((ext_vector_type(8)));

__device__ static __forceinline__ uint32_t mr_iq4_lookup(uint32_t idx) {
    const uint32_t sel = idx & 0x07070707u;
    const uint32_t lo = __builtin_amdgcn_perm(0xf6eaddcfu, 0xbfad9881u, sel);
    const uint32_t hi = __builtin_amdgcn_perm(0x71594535u, 0x26190d01u, sel);
    const uint32_t mask = ((idx >> 3) & 0x01010101u) * 255u;
    return (hi & mask) | (lo & ~mask);
}

template<int Tiles>
__device__ static __forceinline__ void mr_down_q4k_fast_v3_impl(
    const unsigned char* __restrict__ w, const MrQ8ActBlock* __restrict__ x, float* __restrict__ out,
    uint4* s_w, MrQ8ActBlock s_x[2][64], int valid
) {
    const int N = 2048, NB = 16;
    const int id = threadIdx.x, wave = id >> 5, l = id & 31, hi = l >> 4;
    const int r_local = wave * 16 + (l & 15);
    const int r = blockIdx.x * 64 + r_local;

    const uint4* w_slab = reinterpret_cast<const uint4*>(w + size_t(blockIdx.x * 64) * 288);
    #pragma unroll 1
    for (int i = 0; i < 9; ++i) s_w[i * 128 + id] = w_slab[i * 128 + id];

    const int n_u32 = valid * 10;
    uint64_t ld_pack = 0; int ld_n = 0;
    for (int idx = id; idx < n_u32; idx += 128) {
        ld_pack |= uint64_t((idx / 10) | ((idx % 10) << 6)) << (ld_n * 10);
        ++ld_n;
    }
    auto stage_x = [&](int buf, int t) {
        for (int i = 0; i < ld_n; ++i) {
            const int p = int((ld_pack >> (i * 10)) & 1023u);
            const int tok = p & 63, wi = p >> 6;
            reinterpret_cast<uint32_t*>(&s_x[buf][tok])[wi] =
                reinterpret_cast<const uint32_t*>(&x[tok * NB + t])[wi];
        }
    };
    stage_x(0, 0);
    lds_barrier_mr();

    MrF8 total[Tiles];
    #pragma unroll
    for (int a = 0; a < Tiles; ++a) total[a] = MrF8{};

    const unsigned char* row_base = reinterpret_cast<const unsigned char*>(s_w) + r_local * 288;
    #pragma unroll 1
    for (int blk = 0; blk < 2; ++blk) {
        const unsigned char* b = row_base + blk * 144;
        const unsigned char* sc = b + 4;
        const float bd = mr_load_f16_scale(b), bm = mr_load_f16_scale(b + 2);
        #pragma unroll 1
        for (int pair = 0; pair < 4; ++pair) {
            const uint32_t q0 = *reinterpret_cast<const uint32_t*>(b + 16 + pair * 32 + 0);
            const uint32_t q1 = *reinterpret_cast<const uint32_t*>(b + 16 + pair * 32 + 4);
            const uint32_t q2 = *reinterpret_cast<const uint32_t*>(b + 16 + pair * 32 + 8);
            const uint32_t q3 = *reinterpret_cast<const uint32_t*>(b + 16 + pair * 32 + 12);
            const uint32_t q4 = *reinterpret_cast<const uint32_t*>(b + 16 + pair * 32 + 16);
            const uint32_t q5 = *reinterpret_cast<const uint32_t*>(b + 16 + pair * 32 + 20);
            const uint32_t q6 = *reinterpret_cast<const uint32_t*>(b + 16 + pair * 32 + 24);
            const uint32_t q7 = *reinterpret_cast<const uint32_t*>(b + 16 + pair * 32 + 28);
            #pragma unroll 1
            for (int p = 0; p < 2; ++p) {
                const int g = pair * 2 + p;
                const int t = blk * 8 + g;
                const int cur = t & 1, nxt = cur ^ 1;
                if (t + 1 < NB) stage_x(nxt, t + 1);
                const int scale = g < 4 ? (sc[g] & 63) : ((sc[4 + g] & 15) | ((sc[g - 4] >> 6) << 4));
                const int mn = g < 4 ? (sc[g + 4] & 63) : ((sc[4 + g] >> 4) | ((sc[g] >> 6) << 4));
                const float ds = bd * float(scale);
                const float dm = -bm * float(mn);
                const int sh = p * 4;
                MrI4 bv0 = {int((q0 >> sh) & 0x0f0f0f0fu), int((q1 >> sh) & 0x0f0f0f0fu), int((q2 >> sh) & 0x0f0f0f0fu), int((q3 >> sh) & 0x0f0f0f0fu)};
                MrI4 bv1 = {int((q4 >> sh) & 0x0f0f0f0fu), int((q5 >> sh) & 0x0f0f0f0fu), int((q6 >> sh) & 0x0f0f0f0fu), int((q7 >> sh) & 0x0f0f0f0fu)};
                #pragma unroll
                for (int a = 0; a < Tiles; ++a) {
                    const int tok = min(16 * a + (l & 15), valid - 1);
                    const MrQ8ActBlock& act = s_x[cur][tok];
                    MrI4 av0 = {act.qs[0], act.qs[1], act.qs[2], act.qs[3]};
                    MrI4 av1 = {act.qs[4], act.qs[5], act.qs[6], act.qs[7]};
                    MrI8 dot = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, av0, false, bv0, MrI8{}, false);
                    dot = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, av1, false, bv1, dot, false);
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        const MrQ8ActBlock& ra = s_x[cur][min(16 * a + 2 * j + hi, valid - 1)];
                        total[a][j] = fmaf(ra.d, fmaf(ds, float(dot[j]), dm * float(ra.sum_qs)), total[a][j]);
                    }
                }
                if (t + 1 < NB) lds_barrier_mr();
            }
        }
    }

    #pragma unroll
    for (int a = 0; a < Tiles; ++a) {
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int row_tok = 16 * a + 2 * j + hi;
            if (row_tok < valid) out[size_t(row_tok) * N + r] = total[a][j];
        }
    }
}

extern "C" __global__ __launch_bounds__(128) void down_q4k_fast_v3(
    const unsigned char* w, int fmt, const MrQ8ActBlock* in, float* out,
    int k, int n, const int* map, int stride, int slots
) {
    __shared__ uint4 s_w[1152];
    __shared__ MrQ8ActBlock s_x[2][64];
    const int p = blockIdx.z;
    if (p >= (map[3 * slots] & 65535)) return;
    const int d = map[p], e = d & 255, start = (d >> 8) & 65535, valid = d >> 24;
    w += size_t(e) * stride;
    in += size_t(start) * 16;
    out += size_t(start) * 2048;
    if (valid > 48) mr_down_q4k_fast_v3_impl<4>(w, in, out, s_w, s_x, valid);
    else if (valid > 32) mr_down_q4k_fast_v3_impl<3>(w, in, out, s_w, s_x, valid);
    else if (valid > 16) mr_down_q4k_fast_v3_impl<2>(w, in, out, s_w, s_x, valid);
    else mr_down_q4k_fast_v3_impl<1>(w, in, out, s_w, s_x, valid);
}

template<int Tiles>
__device__ static __forceinline__ void mr_gu_iq4xs_fused_fast_v3_impl(
    const unsigned char* __restrict__ wg, const unsigned char* __restrict__ wu,
    const MrQ8ActBlock* __restrict__ x, float* __restrict__ out,
    MrQ8ActBlock s_x[2][64], int valid
) {
    const int N = 512, NB = 64;
    const int id = threadIdx.x, wave = id >> 5, l = id & 31, hi = l >> 4;
    const int r = blockIdx.x * 64 + wave * 16 + (l & 15);

    const int n_u32 = valid * 10;
    uint64_t ld_pack = 0; int ld_n = 0;
    for (int idx = id; idx < n_u32; idx += 128) {
        ld_pack |= uint64_t((idx / 10) | ((idx % 10) << 6)) << (ld_n * 10);
        ++ld_n;
    }
    auto stage_x = [&](int buf, int t) {
        for (int i = 0; i < ld_n; ++i) {
            const int p = int((ld_pack >> (i * 10)) & 1023u);
            const int tok = p & 63, wi = p >> 6;
            reinterpret_cast<uint32_t*>(&s_x[buf][tok])[wi] =
                reinterpret_cast<const uint32_t*>(&x[tok * NB + t])[wi];
        }
    };
    stage_x(0, 0);
    lds_barrier_mr();

    MrF8 tot_g[Tiles], tot_u[Tiles];
    #pragma unroll
    for (int a = 0; a < Tiles; ++a) { tot_g[a] = MrF8{}; tot_u[a] = MrF8{}; }

    #pragma unroll 1
    for (int sb = 0; sb < 8; ++sb) {
        const unsigned char* bg = wg + (size_t(r) * 8 + sb) * 136;
        const unsigned char* bu = wu + (size_t(r) * 8 + sb) * 136;
        const uint2 hdrg = *reinterpret_cast<const uint2*>(bg);
        const uint2 hdru = *reinterpret_cast<const uint2*>(bu);
        const float bdg = mr_load_f16_scale(bg);
        const float bdu = mr_load_f16_scale(bu);
        const uint32_t shg = hdrg.x >> 16, shu = hdru.x >> 16;
        const uint32_t slg = hdrg.y, slu = hdru.y;

        #pragma unroll 1
        for (int g = 0; g < 8; ++g) {
            const int t = sb * 8 + g;
            const int cur = t & 1, nxt = cur ^ 1;
            if (t + 1 < NB) stage_x(nxt, t + 1);
            const uint2* qgp = reinterpret_cast<const uint2*>(bg + 8 + 16 * g);
            const uint2* qup = reinterpret_cast<const uint2*>(bu + 8 + 16 * g);
            const uint2 qg01 = qgp[0], qg23 = qgp[1];
            const uint2 qu01 = qup[0], qu23 = qup[1];
            MrI4 bvg0 = {int(mr_iq4_lookup(qg01.x)), int(mr_iq4_lookup(qg01.y)), int(mr_iq4_lookup(qg23.x)), int(mr_iq4_lookup(qg23.y))};
            MrI4 bvg1 = {int(mr_iq4_lookup(qg01.x >> 4)), int(mr_iq4_lookup(qg01.y >> 4)), int(mr_iq4_lookup(qg23.x >> 4)), int(mr_iq4_lookup(qg23.y >> 4))};
            MrI4 bvu0 = {int(mr_iq4_lookup(qu01.x)), int(mr_iq4_lookup(qu01.y)), int(mr_iq4_lookup(qu23.x)), int(mr_iq4_lookup(qu23.y))};
            MrI4 bvu1 = {int(mr_iq4_lookup(qu01.x >> 4)), int(mr_iq4_lookup(qu01.y >> 4)), int(mr_iq4_lookup(qu23.x >> 4)), int(mr_iq4_lookup(qu23.y >> 4))};
            const int scg = int((slg >> (4 * g)) & 15u) + 16 * int((shg >> (2 * g)) & 3u) - 32;
            const int scu = int((slu >> (4 * g)) & 15u) + 16 * int((shu >> (2 * g)) & 3u) - 32;
            #pragma unroll
            for (int a = 0; a < Tiles; ++a) {
                const MrQ8ActBlock& act = s_x[cur][min(16 * a + (l & 15), valid - 1)];
                MrI4 av0 = {act.qs[0], act.qs[1], act.qs[2], act.qs[3]};
                MrI4 av1 = {act.qs[4], act.qs[5], act.qs[6], act.qs[7]};
                MrI8 dg = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, av0, true, bvg0, MrI8{}, false);
                dg = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, av1, true, bvg1, dg, false);
                MrI8 du = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, av0, true, bvu0, MrI8{}, false);
                du = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, av1, true, bvu1, du, false);
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const float dd = s_x[cur][min(16 * a + 2 * j + hi, valid - 1)].d;
                    tot_g[a][j] = fmaf(bdg * dd, float(scg * dg[j]), tot_g[a][j]);
                    tot_u[a][j] = fmaf(bdu * dd, float(scu * du[j]), tot_u[a][j]);
                }
            }
            if (t + 1 < NB) lds_barrier_mr();
        }
    }

    #pragma unroll
    for (int a = 0; a < Tiles; ++a) {
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int row_tok = 16 * a + 2 * j + hi;
            if (row_tok < valid) {
                const float gv = tot_g[a][j];
                out[size_t(row_tok) * N + r] = (gv / (1.f + expf(-gv))) * tot_u[a][j];
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(128) void gu_iq4xs_fused_fast_v3(
    const unsigned char* wg, const unsigned char* wu, const MrQ8ActBlock* in, float* out,
    const int* map, int stride, int slots
) {
    __shared__ MrQ8ActBlock s_x[2][64];
    const int p = blockIdx.z;
    if (p >= (map[3 * slots] & 65535)) return;
    const int d = map[p], e = d & 255, start = (d >> 8) & 65535, valid = d >> 24;
    wg += size_t(e) * stride;
    wu += size_t(e) * stride;
    in += size_t(start) * 64;
    out += size_t(start) * 512;
    if (valid > 48) mr_gu_iq4xs_fused_fast_v3_impl<4>(wg, wu, in, out, s_x, valid);
    else if (valid > 32) mr_gu_iq4xs_fused_fast_v3_impl<3>(wg, wu, in, out, s_x, valid);
    else if (valid > 16) mr_gu_iq4xs_fused_fast_v3_impl<2>(wg, wu, in, out, s_x, valid);
    else mr_gu_iq4xs_fused_fast_v3_impl<1>(wg, wu, in, out, s_x, valid);
}

extern "C" __global__ __launch_bounds__(256) void moe_tiles_wmma_64(const int* ids, int* map, int slots) {
    __shared__ int cursor[256], wmma_cnt, small_cnt, padded;
    __shared__ uint16_t order[8192];
    const int e = threadIdx.x;
    cursor[e] = 0;
    if (!e) wmma_cnt = small_cnt = padded = 0;
    __syncthreads();
    for (int i = e; i < slots; i += 256) atomicAdd(cursor + ids[i], 1);
    __syncthreads();
    int n = cursor[e], first = n;
    for (int shift = 1; shift < 256; shift *= 2) {
        int add = e >= shift ? cursor[e - shift] : 0;
        __syncthreads();
        first += add;
        cursor[e] = first;
        __syncthreads();
    }
    first -= n;
    cursor[e] = first;
    __syncthreads();
    for (int i = e; i < slots; i += 256) order[atomicAdd(cursor + ids[i], 1)] = uint16_t(i);
    __syncthreads();
    if (n) {
        const int full64 = n / 64, rem = n % 64;
        const int extra_w = (rem >= 5) ? 1 : 0;
        const int w_tiles = full64 + extra_w;
        const int s_pad = (rem >= 1 && rem < 5) ? (rem <= 2 ? 2 : 4) : 0;
        const int alloc = full64 * 64 + (extra_w ? rem : 0) + s_pad;
        const int base = atomicAdd(&padded, alloc);
        if (w_tiles) {
            const int d0 = atomicAdd(&wmma_cnt, w_tiles);
            for (int j = 0; j < full64; ++j)
                map[d0 + j] = e | ((base + j * 64) << 8) | (64 << 24);
            if (extra_w)
                map[d0 + full64] = e | ((base + full64 * 64) << 8) | (rem << 24);
        }
        if (s_pad) {
            const int s0 = atomicAdd(&small_cnt, 1);
            map[slots - 1 - s0] = e | ((base + full64 * 64) << 8) | (s_pad << 24);
        }
        for (int i = 0; i < alloc; ++i) {
            const int slot = order[first + min(i, n - 1)];
            map[slots + base + i] = slot;
            if (i < n) map[3 * slots + 1 + slot] = base + i;
        }
    }
    __syncthreads();
    if (!e) {
        map[3 * slots] = wmma_cnt | (padded << 16);
        map[4 * slots + 1] = small_cnt;
    }
}

// ============================================================================
// Track C Phase C3: Qwen4 QSA GQA FlashAttention-2 v3 (gfx1100 FP16 WMMA)
// 8-wave (256T), BK=16, 2-barrier software-pipelined K/V prefetch, base-2 v_exp_f32,
// XOR-swizzled transposed V (0 bank conflicts), split_k=1 fused Q8_1 epilogue (0 B scratch).
// VGPR=117 (<=120), LDS=20,832 B -> 3 WGs/CU = 24 waves/CU (75% occupancy).
// Grid: (m, kv_heads=2, 1), Block: 256.
// ============================================================================
__device__ static __forceinline__ float mr_exp2f(float x) {
    float y;
    asm("v_exp_f32 %0, %1" : "=v"(y) : "v"(x));
    return y;
}

__device__ static __forceinline__ float mr_sigmoid_f32(float x) {
    return 1.0f / (1.0f + mr_exp2f(-x * 1.4426950408889634f));
}

__device__ static __forceinline__ int mr_qsa_compact_key(
    int idx, int n, const int* __restrict__ crow
) {
    if (n <= 2051) return idx;
    return idx < 2048 ? (crow[idx >> 2] * 4 + (idx & 3)) : ((n & ~3) + (idx - 2048));
}

// 0-bit exact match to qwen4-batch pack_gqa_head (QWEN_Q8_1 + QWEN_MMVQ_SUM).
__device__ static __forceinline__ void mr_pack_q8_32(
    const float* row32, MrQ8ActBlock* dst_blk, int lane
) {
    if (lane < 8) {
        const int off = lane * 4;
        const float v0 = row32[off + 0];
        const float v1 = row32[off + 1];
        const float v2 = row32[off + 2];
        const float v3 = row32[off + 3];
        float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
        amax = fmaxf(amax, __shfl_xor(amax, 4, 32));
        amax = fmaxf(amax, __shfl_xor(amax, 2, 32));
        amax = fmaxf(amax, __shfl_xor(amax, 1, 32));
        const float sc = amax / 127.0f;
        int q0 = sc ? int(roundf(v0 / sc)) : 0;
        int q1 = sc ? int(roundf(v1 / sc)) : 0;
        int q2 = sc ? int(roundf(v2 / sc)) : 0;
        int q3 = sc ? int(roundf(v3 / sc)) : 0;
        q0 = max(-127, min(127, q0));
        q1 = max(-127, min(127, q1));
        q2 = max(-127, min(127, q2));
        q3 = max(-127, min(127, q3));
        int s4 = q0 + q1 + q2 + q3;
        const int32_t packed = (q0 & 0xFF) | ((q1 & 0xFF) << 8) | ((q2 & 0xFF) << 16) | ((q3 & 0xFF) << 24);
        s4 += __shfl_xor(s4, 4, 32);
        s4 += __shfl_xor(s4, 2, 32);
        s4 += __shfl_xor(s4, 1, 32);
        dst_blk->qs[lane] = packed;
        if (lane == 0) {
            dst_blk->d = __half2float(__float2half(sc));
            dst_blk->sum_qs = s4;
        }
    }
}

__device__ static __forceinline__ void mr_pair_u4_to_h2(
    uint4 v0, uint4 v1, uint32_t out[8]
) {
    out[0] = __builtin_amdgcn_perm(v1.x, v0.x, 0x05040100u);
    out[1] = __builtin_amdgcn_perm(v1.x, v0.x, 0x07060302u);
    out[2] = __builtin_amdgcn_perm(v1.y, v0.y, 0x05040100u);
    out[3] = __builtin_amdgcn_perm(v1.y, v0.y, 0x07060302u);
    out[4] = __builtin_amdgcn_perm(v1.z, v0.z, 0x05040100u);
    out[5] = __builtin_amdgcn_perm(v1.z, v0.z, 0x07060302u);
    out[6] = __builtin_amdgcn_perm(v1.w, v0.w, 0x05040100u);
    out[7] = __builtin_amdgcn_perm(v1.w, v0.w, 0x07060302u);
}

extern "C" __global__ __launch_bounds__(256, 3) void qsa_gqa_flash_v3(
    const float* __restrict__ q, const float* __restrict__ gate,
    const __half* __restrict__ k, const __half* __restrict__ v,
    const int* __restrict__ pos, const int* __restrict__ compact_idx,
    MrQ8ActBlock* __restrict__ output, int kv_heads, int dim, float scale
) {
    __shared__ union {
        uint4 s_k[16][32];       // 8,192 B (also Q prologue + epilogue s_row)
        H s_q[8][256];           // 4,096 B
        float s_row[8][32];      // 1,024 B
    } u;
    __shared__ uint32_t s_v[64][32]; // 8,192 B: [kp*8 + sub_d][d_blk ^ (sub_d<<1)]
    __shared__ float s_qk[8][8][16]; // 4,096 B
    __shared__ H s_p[8][16];         // 256 B
    __shared__ float s_m[8];
    __shared__ float s_l[8];
    __shared__ float s_alpha[8];

    const int tok = blockIdx.x;
    const int kv = blockIdx.y;
    const int h0 = kv * 8;
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int r = lane & 15;
    const int hi = lane >> 4;
    const int n = pos[tok] + 1;
    const int active = n <= 2051 ? n : (2048 + (n & 3));
    const int total_tiles = (active + 15) >> 4;
    const int* crow = compact_idx + size_t(tok) * 512;
    const float scale_log2 = scale * 1.4426950408889634f;

    const int kr0_w = wave * 2;
    const int kr1_w = wave * 2 + 1;
    auto load_kv_pair = [&](const __half* base_ptr, int base, uint4& out0, uint4& out1) {
        const int kp0 = (base + kr0_w < active) ? mr_qsa_compact_key(base + kr0_w, n, crow) : -1;
        const int kp1 = (base + kr1_w < active) ? mr_qsa_compact_key(base + kr1_w, n, crow) : -1;
        out0 = (kp0 >= 0) ? *reinterpret_cast<const uint4*>(base_ptr + (size_t(kp0) * kv_heads + kv) * 256 + lane * 8) : uint4{0, 0, 0, 0};
        out1 = (kp1 >= 0) ? *reinterpret_cast<const uint4*>(base_ptr + (size_t(kp1) * kv_heads + kv) * 256 + lane * 8) : uint4{0, 0, 0, 0};
    };

    uint4 k_reg0, k_reg1, v_reg0, v_reg1;
    load_kv_pair(k, 0, k_reg0, k_reg1);

    for (int idx = tid; idx < 8 * 64; idx += 256) {
        const int hh = idx >> 6;
        const int d4 = (idx & 63) * 4;
        const float4 qv = *reinterpret_cast<const float4*>(q + size_t(tok * 16 + h0 + hh) * 256 + d4);
        u.s_q[hh][d4 + 0] = H(qv.x);
        u.s_q[hh][d4 + 1] = H(qv.y);
        u.s_q[hh][d4 + 2] = H(qv.z);
        u.s_q[hh][d4 + 3] = H(qv.w);
    }
    if (tid < 8) { s_m[tid] = -INFINITY; s_l[tid] = 0.f; }
    lds_barrier_mr();

    const int first = wave * 32;
    Frag qf0 = {}, qf1 = {};
    if (r < 8) {
        const uint4* qp0 = reinterpret_cast<const uint4*>(&u.s_q[r][first]);
        const uint4* qp1 = reinterpret_cast<const uint4*>(&u.s_q[r][first + 16]);
        uint4* a0 = reinterpret_cast<uint4*>(&qf0);
        uint4* a1 = reinterpret_cast<uint4*>(&qf1);
        a0[0] = qp0[0]; a0[1] = qp0[1];
        a1[0] = qp1[0]; a1[1] = qp1[1];
    }
    load_kv_pair(v, 0, v_reg0, v_reg1);
    lds_barrier_mr();

    u.s_k[kr0_w][lane ^ (kr0_w & 7)] = k_reg0;
    u.s_k[kr1_w][lane ^ (kr1_w & 7)] = k_reg1;
    lds_barrier_mr();

    Acc acc0 = {}, acc1 = {};
    const int d_blk0 = wave * 4 + (r >> 3);
    const int d_blk1 = wave * 4 + 2 + (r >> 3);
    const int sub_d = r & 7;
    const int v_col0 = d_blk0 ^ (sub_d << 1);
    const int v_col1 = d_blk1 ^ (sub_d << 1);
    const int k_swiz = r & 7;

    #pragma unroll 1
    for (int tile = 0; tile < total_tiles; ++tile) {
        const int base = tile * 16;
        const int next_base = base + 16;

        // Phase A: Issue K[tile+1], compute QK^T(tile) sequentially (<=120 VGPR).
        if (tile + 1 < total_tiles) load_kv_pair(k, next_base, k_reg0, k_reg1);
        {
            Frag kf;
            uint4* bp = reinterpret_cast<uint4*>(&kf);
            bp[0] = u.s_k[r][(wave * 4 + 0) ^ k_swiz];
            bp[1] = u.s_k[r][(wave * 4 + 1) ^ k_swiz];
            Acc qk = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(qf0, kf, Acc{});
            bp[0] = u.s_k[r][(wave * 4 + 2) ^ k_swiz];
            bp[1] = u.s_k[r][(wave * 4 + 3) ^ k_swiz];
            qk = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(qf1, kf, qk);
            #pragma unroll
            for (int i = 0; i < 4; ++i) s_qk[wave][2 * i + hi][r] = qk[i];
        }
        lds_barrier_mr();

        // Phase B: Transpose V[tile] -> s_v, base-2 Softmax, store K[tile+1] -> u.s_k.
        {
            uint32_t h2[8];
            mr_pair_u4_to_h2(v_reg0, v_reg1, h2);
            #pragma unroll
            for (int j = 0; j < 8; ++j) s_v[wave * 8 + j][lane ^ (j << 1)] = h2[j];
        }
        {
            const int w0 = hi * 4;
            float part = (s_qk[w0 + 0][wave][r] + s_qk[w0 + 1][wave][r])
                       + (s_qk[w0 + 2][wave][r] + s_qk[w0 + 3][wave][r]);
            part += __shfl_xor(part, 16, 32);
            const float s = (base + r < active) ? (part * scale_log2) : -INFINITY;
            float m_blk = s;
            m_blk = fmaxf(m_blk, __shfl_xor(m_blk, 8, 32));
            m_blk = fmaxf(m_blk, __shfl_xor(m_blk, 4, 32));
            m_blk = fmaxf(m_blk, __shfl_xor(m_blk, 2, 32));
            m_blk = fmaxf(m_blk, __shfl_xor(m_blk, 1, 32));
            const float m_old = s_m[wave];
            const float m_new = fmaxf(m_old, m_blk);
            const float alpha = (m_old == -INFINITY) ? 0.f : mr_exp2f(m_old - m_new);
            const float e = (base + r < active) ? mr_exp2f(s - m_new) : 0.f;
            float l_blk = e;
            l_blk += __shfl_xor(l_blk, 8, 32);
            l_blk += __shfl_xor(l_blk, 4, 32);
            l_blk += __shfl_xor(l_blk, 2, 32);
            l_blk += __shfl_xor(l_blk, 1, 32);
            if (hi == 0) s_p[wave][r] = H(e);
            if (lane == 0) {
                s_m[wave] = m_new;
                s_l[wave] = s_l[wave] * alpha + l_blk;
                s_alpha[wave] = alpha;
            }
        }
        if (tile + 1 < total_tiles) {
            u.s_k[kr0_w][lane ^ (kr0_w & 7)] = k_reg0;
            u.s_k[kr1_w][lane ^ (kr1_w & 7)] = k_reg1;
        }
        lds_barrier_mr();

        // Phase C: Issue V[tile+1], rescale acc, sequential PV(tile).
        if (tile + 1 < total_tiles) load_kv_pair(v, next_base, v_reg0, v_reg1);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float a = s_alpha[2 * i + hi];
            acc0[i] *= a;
            acc1[i] *= a;
        }
        Frag pf = {};
        if (r < 8) {
            const uint4* pp = reinterpret_cast<const uint4*>(&s_p[r][0]);
            uint4* ap = reinterpret_cast<uint4*>(&pf);
            ap[0] = pp[0]; ap[1] = pp[1];
        }
        {
            Frag vf;
            uint32_t* vp = reinterpret_cast<uint32_t*>(&vf);
            #pragma unroll
            for (int kp = 0; kp < 8; ++kp) vp[kp] = s_v[kp * 8 + sub_d][v_col0];
            acc0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(pf, vf, acc0);
            #pragma unroll
            for (int kp = 0; kp < 8; ++kp) vp[kp] = s_v[kp * 8 + sub_d][v_col1];
            acc1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(pf, vf, acc1);
        }
    }

    // Fused epilogue: wave-local normalize + sigmoid(gate) + Q8 pack (0 WG barriers).
    lds_barrier_mr();
    #pragma unroll
    for (int hh = 0; hh < 8; ++hh) {
        const float inv_l = (s_l[hh] > 0.f) ? (1.f / s_l[hh]) : 0.f;
        const int i = hh >> 1;
        const int gh = tok * (kv_heads * 8) + h0 + hh;
        if ((hh & 1) == hi) {
            const float g0 = gate[size_t(gh) * 256 + first + r];
            const float g1 = gate[size_t(gh) * 256 + first + 16 + r];
            u.s_row[wave][r] = (acc0[i] * inv_l) * mr_sigmoid_f32(g0);
            u.s_row[wave][16 + r] = (acc1[i] * inv_l) * mr_sigmoid_f32(g1);
        }
        __builtin_amdgcn_wave_barrier();
        mr_pack_q8_32(u.s_row[wave], output + size_t(gh) * 8 + wave, lane);
        __builtin_amdgcn_wave_barrier();
    }
}

// ============================================================================
// Track C Phase C2: Qwen4 Dense Q6_K + Q8_0 FP16 WMMA (direct Q8ActBlock input)
// Tile: BM=128 or 64, BN=64, 4 waves (128T), WM=1, WN=4, R=BM/16, S=1.
// Zero extra scratch, zero gemm_input launch, 0 __syncthreads() (lds_barrier_mr).
// ============================================================================
__device__ static __forceinline__ __half2 mr_s8x2_to_h2(uint32_t u8x4, uint32_t sel, __half2 hd) {
    const uint32_t bits = __builtin_amdgcn_perm(0x64006400u, u8x4, sel);
    const __half2 v = *reinterpret_cast<const __half2*>(&bits);
    return __hmul2(hd, __hsub2(v, __float2half2_rn(1152.0f)));
}

__device__ static __forceinline__ uint4 mr_load_q8act_u4(
    const MrQ8ActBlock* __restrict__ x, int gm, int slice, int part, int nb, int m
) {
    if (gm >= m) return make_uint4(0u, 0u, 0u, 0u);
    const MrQ8ActBlock& blk = x[size_t(gm) * size_t(nb) + size_t(slice)];
    const __half2 hd = __float2half2_rn(blk.d);
    uint2 q2;
    __builtin_memcpy(&q2, &blk.qs[part * 2], 8);
    const uint32_t u0 = q2.x ^ 0x80808080u;
    const uint32_t u1 = q2.y ^ 0x80808080u;
    __half2 h[4];
    h[0] = mr_s8x2_to_h2(u0, 0x05010500u, hd);
    h[1] = mr_s8x2_to_h2(u0, 0x05030502u, hd);
    h[2] = mr_s8x2_to_h2(u1, 0x05010500u, hd);
    h[3] = mr_s8x2_to_h2(u1, 0x05030502u, hd);
    uint4 out;
    __builtin_memcpy(&out, h, 16);
    return out;
}

__device__ static __forceinline__ Frag mr_unpack_s8x16(const uint32_t q[4], __half2 hd) {
    Frag f;
    __half2* p = reinterpret_cast<__half2*>(&f);
    #pragma unroll
    for (int w = 0; w < 4; ++w) {
        const uint32_t u = q[w] ^ 0x80808080u;
        p[2 * w + 0] = mr_s8x2_to_h2(u, 0x05010500u, hd);
        p[2 * w + 1] = mr_s8x2_to_h2(u, 0x05030502u, hd);
    }
    return f;
}

__device__ static __forceinline__ Frag mr_unpack_q6k_16_perm(
    const uint32_t ql[4], const uint32_t qh[4], int ql_sh, int qh_sh, float ds
) {
    const __half2 hds = __float2half2_rn(ds);
    const __half2 h1056 = __float2half2_rn(1056.0f);
    Frag f;
    __half2* p = reinterpret_cast<__half2*>(&f);
    #pragma unroll
    for (int w = 0; w < 4; ++w) {
        const uint32_t q6 = ((ql[w] >> ql_sh) & 0x0F0F0F0Fu) | (((qh[w] >> qh_sh) & 0x03030303u) << 4);
        const uint32_t b01 = __builtin_amdgcn_perm(0x64006400u, q6, 0x05010500u);
        const uint32_t b23 = __builtin_amdgcn_perm(0x64006400u, q6, 0x05030502u);
        p[2 * w + 0] = __hmul2(hds, __hsub2(*reinterpret_cast<const __half2*>(&b01), h1056));
        p[2 * w + 1] = __hmul2(hds, __hsub2(*reinterpret_cast<const __half2*>(&b23), h1056));
    }
    return f;
}

template<int R, int A_LOADS, int A_SIZE>
__device__ static __forceinline__ void mr_q4_slice_wmma_advance(
    const MrQ8ActBlock* __restrict__ x,
    uint4 buf_a[2][A_SIZE],
    Acc sum[R],
    const Frag& w0, const Frag& w1,
    int slice, int end_slice, int y0, int m, int nb,
    int a_row_base, int a_part, int lane16
) {
    const int cur = slice & 1;
    const int nxt = cur ^ 1;
    uint4 next_a[A_LOADS];
    if (slice + 1 < end_slice) {
        #pragma unroll
        for (int i = 0; i < A_LOADS; ++i) {
            next_a[i] = mr_load_q8act_u4(x, y0 + i * 32 + a_row_base, slice + 1, a_part, nb, m);
        }
    }
    #pragma unroll
    for (int i = 0; i < R; ++i) {
        const Frag a0 = mr_load_a_frag(buf_a[cur], i * 16 + lane16, 0);
        sum[i] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, w0, sum[i]);
    }
    #pragma unroll
    for (int i = 0; i < R; ++i) {
        const Frag a1 = mr_load_a_frag(buf_a[cur], i * 16 + lane16, 1);
        sum[i] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, w1, sum[i]);
    }
    if (slice + 1 < end_slice) {
        #pragma unroll
        for (int i = 0; i < A_LOADS; ++i) {
            buf_a[nxt][mr_slot(i * 32 + a_row_base, a_part)] = next_a[i];
        }
        lds_barrier_mr();
    }
}

template<int HALF_N, int R, int A_LOADS, int A_SIZE>
__device__ static __forceinline__ void mr_q4_q6k_half_step(
    const unsigned char* w_sb, bool w_valid, float d_val,
    const MrQ8ActBlock* __restrict__ x, uint4 buf_a[2][A_SIZE], Acc sum[R],
    int sb, int nb, int y0, int m, int a_row_base, int a_part, int lane16
) {
    uint32_t qh0[4], qh1[4], sc0 = 0u, sc1 = 0u;
    if (w_valid) {
        const unsigned char* qhp = w_sb + 128 + 32 * HALF_N;
        sc0 = mr_load_u32_u8(w_sb + 192 + 8 * HALF_N);
        sc1 = mr_load_u32_u8(w_sb + 196 + 8 * HALF_N);
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            qh0[w] = mr_load_u32_u8(qhp + 4 * w);
            qh1[w] = mr_load_u32_u8(qhp + 16 + 4 * w);
        }
    }

    auto run_quad = [&](int q_idx, int ql_off, int ql_sh, int qh_sh, uint32_t sc_word, int sc_sh) {
        const int slice = sb * 8 + HALF_N * 4 + q_idx;
        const int cur = slice & 1;
        const int nxt = cur ^ 1;
        uint4 next_a[A_LOADS];
        if (slice + 1 < nb) {
            #pragma unroll
            for (int i = 0; i < A_LOADS; ++i) {
                next_a[i] = mr_load_q8act_u4(x, y0 + i * 32 + a_row_base, slice + 1, a_part, nb, m);
            }
        }
        const unsigned char* qlp = w_sb + 64 * HALF_N + ql_off;
        {
            Frag w0 = {};
            if (w_valid) {
                uint32_t ql0[4];
                #pragma unroll
                for (int w = 0; w < 4; ++w) ql0[w] = mr_load_u32_u8(qlp + 4 * w);
                const float ds0 = d_val * float(int(static_cast<signed char>((sc_word >> sc_sh) & 0xffu)));
                w0 = mr_unpack_q6k_16_perm(ql0, qh0, ql_sh, qh_sh, ds0);
            }
            #pragma unroll
            for (int i = 0; i < R; ++i) {
                const Frag a0 = mr_load_a_frag(buf_a[cur], i * 16 + lane16, 0);
                sum[i] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, w0, sum[i]);
            }
        }
        {
            Frag w1 = {};
            if (w_valid) {
                uint32_t ql1[4];
                #pragma unroll
                for (int w = 0; w < 4; ++w) ql1[w] = mr_load_u32_u8(qlp + 16 + 4 * w);
                const float ds1 = d_val * float(int(static_cast<signed char>((sc_word >> (sc_sh + 8)) & 0xffu)));
                w1 = mr_unpack_q6k_16_perm(ql1, qh1, ql_sh, qh_sh, ds1);
            }
            #pragma unroll
            for (int i = 0; i < R; ++i) {
                const Frag a1 = mr_load_a_frag(buf_a[cur], i * 16 + lane16, 1);
                sum[i] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, w1, sum[i]);
            }
        }
        if (slice + 1 < nb) {
            #pragma unroll
            for (int i = 0; i < A_LOADS; ++i) {
                buf_a[nxt][mr_slot(i * 32 + a_row_base, a_part)] = next_a[i];
            }
            lds_barrier_mr();
        }
    };

    run_quad(0,  0, 0, 0, sc0,  0);
    run_quad(1, 32, 0, 2, sc0, 16);
    run_quad(2,  0, 4, 4, sc1,  0);
    run_quad(3, 32, 4, 6, sc1, 16);
}

template<int BM>
__device__ static __forceinline__ void mr_q4_q6k_f16_core(
    const unsigned char* __restrict__ w, const MrQ8ActBlock* __restrict__ x,
    float* __restrict__ y, int k, int n, int m
) {
    constexpr int R = BM / 16;
    constexpr int A_LOADS = BM / 32;
    constexpr int A_SIZE = BM * 4;
    __shared__ uint4 buf_a[2][A_SIZE];

    int bx, by;
    mr_swizzle_2d(bx, by);
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int lane16 = lane & 15;
    const int half_l = lane >> 4;
    const int wave = tid >> 5;
    const int x0 = bx * 64;
    const int y0 = by * BM;
    const int nb = k >> 5;
    const int nb_super = k >> 8;
    const int a_row_base = tid >> 2;
    const int a_part = tid & 3;

    #pragma unroll
    for (int i = 0; i < A_LOADS; ++i) {
        buf_a[0][mr_slot(i * 32 + a_row_base, a_part)] = mr_load_q8act_u4(x, y0 + i * 32 + a_row_base, 0, a_part, nb, m);
    }
    lds_barrier_mr();

    const int col = x0 + wave * 16 + lane16;
    const bool w_valid = (col < n);
    const unsigned char* w_row = w + size_t(w_valid ? col : 0) * size_t(nb_super) * 210u;

    Acc sum[R];
    #pragma unroll
    for (int i = 0; i < R; ++i) sum[i] = Acc{};

    #pragma unroll 1
    for (int sb = 0; sb < nb_super; ++sb) {
        const unsigned char* w_sb = w_row + size_t(sb) * 210u;
        const float d_val = w_valid ? mr_load_f16_scale(w_sb + 208) : 0.0f;
        mr_q4_q6k_half_step<0, R, A_LOADS, A_SIZE>(w_sb, w_valid, d_val, x, buf_a, sum, sb, nb, y0, m, a_row_base, a_part, lane16);
        mr_q4_q6k_half_step<1, R, A_LOADS, A_SIZE>(w_sb, w_valid, d_val, x, buf_a, sum, sb, nb, y0, m, a_row_base, a_part, lane16);
    }

    if (w_valid) {
        #pragma unroll
        for (int i = 0; i < R; ++i) {
            #pragma unroll
            for (int l = 0; l < 8; ++l) {
                const int row = y0 + i * 16 + 2 * l + half_l;
                if (row < m) y[size_t(row) * size_t(n) + size_t(col)] = sum[i][l];
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(128, 2) void mr_q4_q6k_f16_m128(
    const unsigned char* w, const MrQ8ActBlock* x, float* y, int k, int n, int m
) { mr_q4_q6k_f16_core<128>(w, x, y, k, n, m); }

extern "C" __global__ __launch_bounds__(128, 3) void mr_q4_q6k_f16_m64(
    const unsigned char* w, const MrQ8ActBlock* x, float* y, int k, int n, int m
) { mr_q4_q6k_f16_core<64>(w, x, y, k, n, m); }

template<int BM, bool SPLITK>
__device__ static __forceinline__ void mr_q4_q8_f16_core(
    const unsigned char* __restrict__ w, const MrQ8ActBlock* __restrict__ x,
    float* __restrict__ y, int k, int n, int m, int split_k
) {
    constexpr int R = BM / 16;
    constexpr int A_LOADS = BM / 32;
    constexpr int A_SIZE = BM * 4;
    __shared__ uint4 buf_a[2][A_SIZE];

    int bx, by;
    mr_swizzle_2d(bx, by);
    const int sp = SPLITK ? int(blockIdx.z) : 0;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int lane16 = lane & 15;
    const int half_l = lane >> 4;
    const int wave = tid >> 5;
    const int x0 = bx * 64;
    const int y0 = by * BM;
    const int nb = k >> 5;
    const int nb_sp = SPLITK ? (nb / split_k) : nb;
    const int b0 = sp * nb_sp;
    const int b1 = b0 + nb_sp;
    const int a_row_base = tid >> 2;
    const int a_part = tid & 3;

    #pragma unroll
    for (int i = 0; i < A_LOADS; ++i) {
        buf_a[b0 & 1][mr_slot(i * 32 + a_row_base, a_part)] = mr_load_q8act_u4(x, y0 + i * 32 + a_row_base, b0, a_part, nb, m);
    }
    lds_barrier_mr();

    const int col = x0 + wave * 16 + lane16;
    const bool w_valid = (col < n);
    const unsigned char* w_row = w + size_t(w_valid ? col : 0) * size_t(nb) * 34u;

    Acc sum[R];
    #pragma unroll
    for (int i = 0; i < R; ++i) sum[i] = Acc{};

    #pragma unroll 1
    for (int slice = b0; slice < b1; ++slice) {
        Frag w0 = {}, w1 = {};
        if (w_valid) {
            const unsigned char* p = w_row + size_t(slice) * 34u;
            const __half2 hd = __float2half2_rn(mr_load_f16_scale(p));
            uint32_t q0[4], q1[4];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                q0[j] = mr_load_u32_u8(p + 2 + 4 * j);
                q1[j] = mr_load_u32_u8(p + 18 + 4 * j);
            }
            w0 = mr_unpack_s8x16(q0, hd);
            w1 = mr_unpack_s8x16(q1, hd);
        }
        mr_q4_slice_wmma_advance<R, A_LOADS, A_SIZE>(
            x, buf_a, sum, w0, w1, slice, b1, y0, m, nb, a_row_base, a_part, lane16);
    }

    float* out_dst = SPLITK ? (y + size_t(sp) * size_t(m) * size_t(n)) : y;
    if (w_valid) {
        #pragma unroll
        for (int i = 0; i < R; ++i) {
            #pragma unroll
            for (int l = 0; l < 8; ++l) {
                const int row = y0 + i * 16 + 2 * l + half_l;
                if (row < m) out_dst[size_t(row) * size_t(n) + size_t(col)] = sum[i][l];
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(128, 2) void mr_q4_q8_f16_m128(
    const unsigned char* w, const MrQ8ActBlock* x, float* y, int k, int n, int m
) { mr_q4_q8_f16_core<128, false>(w, x, y, k, n, m, 1); }

extern "C" __global__ __launch_bounds__(128, 3) void mr_q4_q8_f16_m64(
    const unsigned char* w, const MrQ8ActBlock* x, float* y, int k, int n, int m
) { mr_q4_q8_f16_core<64, false>(w, x, y, k, n, m, 1); }

extern "C" __global__ __launch_bounds__(128, 3) void mr_q4_q8_f16_splitk_m64(
    const unsigned char* w, const MrQ8ActBlock* x, float* partials, int k, int n, int m, int split_k
) { mr_q4_q8_f16_core<64, true>(w, x, partials, k, n, m, split_k); }

__device__ static __forceinline__ Frag mr_unpack_q5k_16_perm(
    const uint32_t ql[4], const uint32_t qh[4], int ql_sh, int g, __half2 hds, __half2 hdm
) {
    const __half2 h1024 = __float2half2_rn(1024.0f);
    Frag f;
    __half2* p = reinterpret_cast<__half2*>(&f);
    #pragma unroll
    for (int w = 0; w < 4; ++w) {
        const uint32_t q5 = ((ql[w] >> ql_sh) & 0x0F0F0F0Fu) | (((qh[w] >> g) & 0x01010101u) << 4);
        const uint32_t b01 = __builtin_amdgcn_perm(0x64006400u, q5, 0x05010500u);
        const uint32_t b23 = __builtin_amdgcn_perm(0x64006400u, q5, 0x05030502u);
        p[2 * w + 0] = __hfma2(hds, __hsub2(*reinterpret_cast<const __half2*>(&b01), h1024), hdm);
        p[2 * w + 1] = __hfma2(hds, __hsub2(*reinterpret_cast<const __half2*>(&b23), h1024), hdm);
    }
    return f;
}

template<int BM>
__device__ static __forceinline__ void mr_q4_q5k_f16_core(
    const unsigned char* __restrict__ w, const MrQ8ActBlock* __restrict__ x,
    float* __restrict__ y, int k, int n, int m
) {
    constexpr int R = BM / 16;
    constexpr int A_LOADS = BM / 32;
    constexpr int A_SIZE = BM * 4;
    __shared__ uint4 buf_a[2][A_SIZE];

    int bx, by;
    mr_swizzle_2d(bx, by);
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int lane16 = lane & 15;
    const int half_l = lane >> 4;
    const int wave = tid >> 5;
    const int x0 = bx * 64;
    const int y0 = by * BM;
    const int nb = k >> 5;
    const int nb_super = k >> 8;
    const int a_row_base = tid >> 2;
    const int a_part = tid & 3;

    #pragma unroll
    for (int i = 0; i < A_LOADS; ++i) {
        buf_a[0][mr_slot(i * 32 + a_row_base, a_part)] = mr_load_q8act_u4(x, y0 + i * 32 + a_row_base, 0, a_part, nb, m);
    }
    lds_barrier_mr();

    const int col = x0 + wave * 16 + lane16;
    const bool w_valid = (col < n);
    const unsigned char* w_row = w + size_t(w_valid ? col : 0) * size_t(nb_super) * 176u;

    Acc sum[R];
    #pragma unroll
    for (int i = 0; i < R; ++i) sum[i] = Acc{};

    #pragma unroll 1
    for (int sb = 0; sb < nb_super; ++sb) {
        const unsigned char* p = w_row + size_t(sb) * 176u;
        float d = 0.0f, dmin = 0.0f;
        uint32_t sc0 = 0u, sc1 = 0u, sc2 = 0u;
        uint32_t qh0[4], qh1[4];
        if (w_valid) {
            d = mr_load_f16_scale(p);
            dmin = mr_load_f16_scale(p + 2);
            sc0 = mr_load_u32_u8(p + 4);
            sc1 = mr_load_u32_u8(p + 8);
            sc2 = mr_load_u32_u8(p + 12);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                qh0[j] = mr_load_u32_u8(p + 16 + 4 * j);
                qh1[j] = mr_load_u32_u8(p + 32 + 4 * j);
            }
        }

        #pragma unroll
        for (int g = 0; g < 8; ++g) {
            const int slice = sb * 8 + g;
            const int cur = slice & 1;
            const int nxt = cur ^ 1;
            uint4 next_a[A_LOADS];
            if (slice + 1 < nb) {
                #pragma unroll
                for (int i = 0; i < A_LOADS; ++i) {
                    next_a[i] = mr_load_q8act_u4(x, y0 + i * 32 + a_row_base, slice + 1, a_part, nb, m);
                }
            }
            int sv = 0, mv = 0;
            if (g < 4) {
                const int sh = g * 8;
                sv = int((sc0 >> sh) & 63u);
                mv = int((sc1 >> sh) & 63u);
            } else {
                const int sh = (g - 4) * 8;
                const uint32_t lo = (sc2 >> sh) & 0xffu;
                sv = int((lo & 15u) | (((sc0 >> (sh + 6)) & 3u) << 4));
                mv = int((lo >> 4) | (((sc1 >> (sh + 6)) & 3u) << 4));
            }
            const __half2 hds = __float2half2_rn(d * float(sv));
            const __half2 hdm = __float2half2_rn(-dmin * float(mv));
            const unsigned char* qlp = p + 48 + (g >> 1) * 32;
            const int ql_sh = (g & 1) * 4;
            {
                Frag w0 = {};
                if (w_valid) {
                    uint32_t ql0[4];
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) ql0[j] = mr_load_u32_u8(qlp + 4 * j);
                    w0 = mr_unpack_q5k_16_perm(ql0, qh0, ql_sh, g, hds, hdm);
                }
                #pragma unroll
                for (int i = 0; i < R; ++i) {
                    const Frag a0 = mr_load_a_frag(buf_a[cur], i * 16 + lane16, 0);
                    sum[i] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, w0, sum[i]);
                }
            }
            {
                Frag w1 = {};
                if (w_valid) {
                    uint32_t ql1[4];
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) ql1[j] = mr_load_u32_u8(qlp + 16 + 4 * j);
                    w1 = mr_unpack_q5k_16_perm(ql1, qh1, ql_sh, g, hds, hdm);
                }
                #pragma unroll
                for (int i = 0; i < R; ++i) {
                    const Frag a1 = mr_load_a_frag(buf_a[cur], i * 16 + lane16, 1);
                    sum[i] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, w1, sum[i]);
                }
            }
            if (slice + 1 < nb) {
                #pragma unroll
                for (int i = 0; i < A_LOADS; ++i) {
                    buf_a[nxt][mr_slot(i * 32 + a_row_base, a_part)] = next_a[i];
                }
                lds_barrier_mr();
            }
        }
    }

    if (w_valid) {
        #pragma unroll
        for (int i = 0; i < R; ++i) {
            #pragma unroll
            for (int l = 0; l < 8; ++l) {
                const int row = y0 + i * 16 + 2 * l + half_l;
                if (row < m) y[size_t(row) * size_t(n) + size_t(col)] = sum[i][l];
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(128, 2) void mr_q4_q5k_f16_m128(
    const unsigned char* w, const MrQ8ActBlock* x, float* y, int k, int n, int m
) { mr_q4_q5k_f16_core<128>(w, x, y, k, n, m); }

extern "C" __global__ __launch_bounds__(128, 3) void mr_q4_q5k_f16_m64(
    const unsigned char* w, const MrQ8ActBlock* x, float* y, int k, int n, int m
) { mr_q4_q5k_f16_core<64>(w, x, y, k, n, m); }

// ============================================================================
// Track D1 + D2: Qwen4 Standard-Mode (0-bit exact) Prefill Kernels (gfx1100)
// - mr_q5k_exact_d1: delta_proj_qz Q5_K (K=2048, N=12288)
// - mr_down_q4k_exact_d2: MoE down Q4_K (K=512, N=2048, valid=5..32)
// Exact 0-bit parity with i8_v2_qz_q5k and down_q4k_v2 (max_abs = 0.0, 0 bit diffs).
// Uses 1-cycle __mul24 (v_mul_i32_i24), back-to-back parity=0,1 loads/WMMAs,
// low-LDS 128T 0-s_barrier K-loop, and 2D L2 swizzle.
// ============================================================================
extern "C" __global__ __launch_bounds__(128) void mr_q5k_exact_d1(
    const unsigned char* __restrict__ w,
    const MrQ8ActBlock* __restrict__ x,
    float* __restrict__ y,
    int k, int n, int m
) {
    (void)k;
    const int K = 2048, NB = K / 32, BLOCKS = K / 256, Tiles = 2;
    const int l = threadIdx.x & 31, f = threadIdx.x >> 5;
    const int lane16 = l & 15, hi = l >> 4;
    int bx, by;
    mr_swizzle_2d(bx, by);
    const int r = bx * 16 + lane16;
    const int t = by * (16 * Tiles);
    const unsigned char* wp = w + size_t(min(r, n - 1)) * (BLOCKS * 176);

    __shared__ union {
        struct {
            uint2 meta[Tiles][2][4][2][8];
            float tree2[Tiles][4][8][32];
        } s;
        float out[4][8][32];
    } sh;

    MrF8 tree0[Tiles], tree1[Tiles], total[Tiles];

    #pragma unroll 1
    for (int step = 0; step < 8; ++step) {
        const int u = (step >> 2) | (step & 2) | ((step & 1) << 2);
        const int b0 = u >> 2, pair = u & 3;
        #pragma unroll
        for (int a = 0; a < Tiles; ++a) total[a] = MrF8{};

        #pragma unroll 1
        for (int b = b0; b < BLOCKS; b += 2) {
            const unsigned char* p = wp + b * 176;
            const unsigned char* sc = p + 4;
            const float dw = mr_load_f16_scale(p);
            const float dmin = mr_load_f16_scale(p + 2);
            const uint32_t qh0 = mr_load_u32_u8(p + 16 + 4 * f);
            const uint32_t qh1 = mr_load_u32_u8(p + 32 + 4 * f);
            const uint32_t ql0 = mr_load_u32_u8(p + 48 + pair * 32 + 4 * f);
            const uint32_t ql1 = mr_load_u32_u8(p + 64 + pair * 32 + 4 * f);

            const int g0 = 2 * pair;
            const int g1 = g0 + 1;
            const int sv0 = g0 < 4 ? (sc[g0] & 63) : ((sc[4 + g0] & 15) | ((sc[g0 - 4] >> 6) << 4));
            const int mv0 = g0 < 4 ? (sc[g0 + 4] & 63) : ((sc[4 + g0] >> 4) | ((sc[g0] >> 6) << 4));
            const int sv1 = g1 < 4 ? (sc[g1] & 63) : ((sc[4 + g1] & 15) | ((sc[g1 - 4] >> 6) << 4));
            const int mv1 = g1 < 4 ? (sc[g1 + 4] & 63) : ((sc[4 + g1] >> 4) | ((sc[g1] >> 6) << 4));

            const MrI4 bv0 = {
                int((ql0 & 0x0f0f0f0fu) | (((qh0 >> g0) & 0x01010101u) << 4)),
                int((ql1 & 0x0f0f0f0fu) | (((qh1 >> g0) & 0x01010101u) << 4)),
                0, 0
            };
            const MrI4 bv1 = {
                int(((ql0 >> 4) & 0x0f0f0f0fu) | (((qh0 >> g1) & 0x01010101u) << 4)),
                int(((ql1 >> 4) & 0x0f0f0f0fu) | (((qh1 >> g1) & 0x01010101u) << 4)),
                0, 0
            };

            MrI8 v0a[Tiles], v1a[Tiles];
            #pragma unroll
            for (int a = 0; a < Tiles; ++a) {
                const size_t base = size_t(min(t + 16 * a + lane16, m - 1)) * NB + 8 * b + g0;
                const MrQ8ActBlock& act0 = x[base];
                const MrQ8ActBlock& act1 = x[base + 1];
                const MrI4 av0 = {act0.qs[f], act0.qs[f + 4], 0, 0};
                const MrI4 av1 = {act1.qs[f], act1.qs[f + 4], 0, 0};
                int sx0 = __builtin_amdgcn_sudot4(true, 0x01010101, true, av0[0], 0, false);
                sx0 = __builtin_amdgcn_sudot4(true, 0x01010101, true, av0[1], sx0, false);
                int sx1 = __builtin_amdgcn_sudot4(true, 0x01010101, true, av1[0], 0, false);
                sx1 = __builtin_amdgcn_sudot4(true, 0x01010101, true, av1[1], sx1, false);
                if (l < 16) {
                    sh.s.meta[a][0][f][l & 1][l >> 1] = make_uint2(__float_as_uint(act0.d), uint32_t(sx0));
                    sh.s.meta[a][1][f][l & 1][l >> 1] = make_uint2(__float_as_uint(act1.d), uint32_t(sx1));
                }
                v0a[a] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, av0, false, bv0, MrI8{}, false);
                v1a[a] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, av1, false, bv1, MrI8{}, false);
            }
            __builtin_amdgcn_wave_barrier();

            #pragma unroll
            for (int a = 0; a < Tiles; ++a) {
                #pragma unroll
                for (int j = 0; j < 8; j += 2) {
                    const uint4 m0 = *reinterpret_cast<const uint4*>(&sh.s.meta[a][0][f][hi][j]);
                    const uint4 m1 = *reinterpret_cast<const uint4*>(&sh.s.meta[a][1][f][hi][j]);
                    const float dx00 = __uint_as_float(m0.x), dx01 = __uint_as_float(m0.z);
                    const int   sx00 = int(m0.y),             sx01 = int(m0.w);
                    const float dx10 = __uint_as_float(m1.x), dx11 = __uint_as_float(m1.z);
                    const int   sx10 = int(m1.y),             sx11 = int(m1.w);

                    float w0 = fmaf(dx00, float(__mul24(v0a[a][j],     sv0)), 0.0f);
                    float c0 = fmaf(dx00, float(__mul24(sx00,          mv0)), 0.0f);
                    float w1 = fmaf(dx01, float(__mul24(v0a[a][j + 1], sv0)), 0.0f);
                    float c1 = fmaf(dx01, float(__mul24(sx01,          mv0)), 0.0f);

                    w0 = fmaf(dx10, float(__mul24(v1a[a][j],     sv1)), w0);
                    c0 = fmaf(dx10, float(__mul24(sx10,          mv1)), c0);
                    w1 = fmaf(dx11, float(__mul24(v1a[a][j + 1], sv1)), w1);
                    c1 = fmaf(dx11, float(__mul24(sx11,          mv1)), c1);

                    total[a][j]     += fmaf(dw, w0, -dmin * c0);
                    total[a][j + 1] += fmaf(dw, w1, -dmin * c1);
                }
            }
            __builtin_amdgcn_wave_barrier();
        }

        #pragma unroll
        for (int a = 0; a < Tiles; ++a) {
            if (!(step & 1)) tree0[a] = total[a];
            else if (!(step & 2)) tree1[a] = tree0[a] + total[a];
            else if (!(step & 4)) {
                #pragma unroll
                for (int j = 0; j < 8; ++j)
                    sh.s.tree2[a][f][j][l] = tree1[a][j] + (tree0[a][j] + total[a][j]);
            } else {
                #pragma unroll
                for (int j = 0; j < 8; ++j)
                    total[a][j] = sh.s.tree2[a][f][j][l] + (tree1[a][j] + (tree0[a][j] + total[a][j]));
            }
        }
    }

    #pragma unroll
    for (int a = 0; a < Tiles; ++a) {
        lds_barrier_mr();
        #pragma unroll
        for (int j = 0; j < 8; ++j) sh.out[f][j][l] = total[a][j];
        lds_barrier_mr();
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int u = 2 * f + j;
            const int row_tok = t + 16 * a + 2 * u + hi;
            if (row_tok < m && r < n) {
                y[size_t(row_tok) * size_t(n) + size_t(r)] =
                    (sh.out[0][u][l] + sh.out[2][u][l]) +
                    (sh.out[1][u][l] + sh.out[3][u][l]);
            }
        }
    }
}

union MrDownExactD2Sh {
    uint2 meta[2][4][2][8];
    float out[4][8][32];
};

template<int Tiles>
__device__ static __forceinline__ void mr_down_q4k_exact_d2_impl(
    const unsigned char* __restrict__ w,
    const MrQ8ActBlock* __restrict__ x,
    float* __restrict__ out,
    MrDownExactD2Sh& sh,
    int valid
) {
    const int NB = 16, SB = 144, N = 2048;
    const int l = threadIdx.x & 31, f = threadIdx.x >> 5;
    const int lane16 = l & 15, hi = l >> 4;
    const int r = blockIdx.x * 16 + lane16;
    const unsigned char* wp = w + size_t(r) * (2 * SB);

    MrF8 tree0[Tiles], tree1[Tiles], tree2[Tiles];

    #pragma unroll 1
    for (int step = 0; step < 8; ++step) {
        const int u = (step >> 2) | (step & 2) | ((step & 1) << 2);
        const int b = u >> 2, pair = u & 3;
        const unsigned char* p = wp + b * SB;
        const unsigned char* sc = p + 4;
        const float dw = mr_load_f16_scale(p);
        const float dmin = mr_load_f16_scale(p + 2);
        const uint32_t ql0 = mr_load_u32_u8(p + 16 + pair * 32 + 4 * f);
        const uint32_t ql1 = mr_load_u32_u8(p + 32 + pair * 32 + 4 * f);

        const int g0 = 2 * pair, g1 = g0 + 1;
        const int sv0 = g0 < 4 ? (sc[g0] & 63) : ((sc[4 + g0] & 15) | ((sc[g0 - 4] >> 6) << 4));
        const int mv0 = g0 < 4 ? (sc[g0 + 4] & 63) : ((sc[4 + g0] >> 4) | ((sc[g0] >> 6) << 4));
        const int sv1 = g1 < 4 ? (sc[g1] & 63) : ((sc[4 + g1] & 15) | ((sc[g1 - 4] >> 6) << 4));
        const int mv1 = g1 < 4 ? (sc[g1 + 4] & 63) : ((sc[4 + g1] >> 4) | ((sc[g1] >> 6) << 4));
        const MrI4 bv0 = {int(ql0 & 0x0f0f0f0fu), int(ql1 & 0x0f0f0f0fu), 0, 0};
        const MrI4 bv1 = {int((ql0 >> 4) & 0x0f0f0f0fu), int((ql1 >> 4) & 0x0f0f0f0fu), 0, 0};

        #pragma unroll
        for (int a = 0; a < Tiles; ++a) {
            const int tok = min(16 * a + lane16, valid - 1);
            const MrQ8ActBlock& act0 = x[tok * NB + 8 * b + g0];
            const MrQ8ActBlock& act1 = x[tok * NB + 8 * b + g1];
            const MrI4 av0 = {act0.qs[f], act0.qs[f + 4], 0, 0};
            const MrI4 av1 = {act1.qs[f], act1.qs[f + 4], 0, 0};
            int sx0 = __builtin_amdgcn_sudot4(true, 0x01010101, true, av0[0], 0, false);
            sx0 = __builtin_amdgcn_sudot4(true, 0x01010101, true, av0[1], sx0, false);
            int sx1 = __builtin_amdgcn_sudot4(true, 0x01010101, true, av1[0], 0, false);
            sx1 = __builtin_amdgcn_sudot4(true, 0x01010101, true, av1[1], sx1, false);
            if (l < 16) {
                sh.meta[0][f][l & 1][l >> 1] = make_uint2(__float_as_uint(act0.d), uint32_t(sx0));
                sh.meta[1][f][l & 1][l >> 1] = make_uint2(__float_as_uint(act1.d), uint32_t(sx1));
            }
            const MrI8 v0 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, av0, false, bv0, MrI8{}, false);
            const MrI8 v1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, av1, false, bv1, MrI8{}, false);
            __builtin_amdgcn_wave_barrier();

            MrF8 t0;
            #pragma unroll
            for (int j = 0; j < 8; j += 2) {
                const uint4 m0 = *reinterpret_cast<const uint4*>(&sh.meta[0][f][hi][j]);
                const uint4 m1 = *reinterpret_cast<const uint4*>(&sh.meta[1][f][hi][j]);
                const float dx00 = __uint_as_float(m0.x), dx01 = __uint_as_float(m0.z);
                const int   sx00 = int(m0.y),             sx01 = int(m0.w);
                const float dx10 = __uint_as_float(m1.x), dx11 = __uint_as_float(m1.z);
                const int   sx10 = int(m1.y),             sx11 = int(m1.w);

                float w0 = fmaf(dx00, float(__mul24(v0[j],     sv0)), 0.0f);
                float c0 = fmaf(dx00, float(__mul24(sx00,      mv0)), 0.0f);
                float w1 = fmaf(dx01, float(__mul24(v0[j + 1], sv0)), 0.0f);
                float c1 = fmaf(dx01, float(__mul24(sx01,      mv0)), 0.0f);

                w0 = fmaf(dx10, float(__mul24(v1[j],     sv1)), w0);
                c0 = fmaf(dx10, float(__mul24(sx10,      mv1)), c0);
                w1 = fmaf(dx11, float(__mul24(v1[j + 1], sv1)), w1);
                c1 = fmaf(dx11, float(__mul24(sx11,      mv1)), c1);

                t0[j]     = 0.0f + fmaf(dw, w0, -dmin * c0);
                t0[j + 1] = 0.0f + fmaf(dw, w1, -dmin * c1);
            }
            __builtin_amdgcn_wave_barrier();

            if (!(step & 1)) tree0[a] = t0;
            else if (!(step & 2)) tree1[a] = tree0[a] + t0;
            else if (!(step & 4)) tree2[a] = tree1[a] + (tree0[a] + t0);
            else tree0[a] = tree2[a] + (tree1[a] + (tree0[a] + t0));
        }
    }

    #pragma unroll
    for (int a = 0; a < Tiles; ++a) {
        lds_barrier_mr();
        #pragma unroll
        for (int j = 0; j < 8; ++j) sh.out[f][j][l] = tree0[a][j];
        lds_barrier_mr();
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int u = 2 * f + j;
            const int row_tok = 16 * a + 2 * u + hi;
            if (row_tok < valid) {
                out[row_tok * N + r] =
                    (sh.out[0][u][l] + sh.out[2][u][l]) +
                    (sh.out[1][u][l] + sh.out[3][u][l]);
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(128) void mr_down_q4k_exact_d2(
    const unsigned char* w, int fmt, const MrQ8ActBlock* in, float* out,
    int k, int n, const int* map, int stride, int slots
) {
    (void)fmt; (void)k; (void)n;
    __shared__ MrDownExactD2Sh sh;
    const int p = blockIdx.z;
    if (p >= (map[3 * slots] & 65535)) return;
    const int d = map[p], e = d & 255, start = (d >> 8) & 65535, valid = d >> 24;
    w += size_t(e) * stride;
    in += size_t(start) * 16;
    out += size_t(start) * 2048;
    if (valid > 16) mr_down_q4k_exact_d2_impl<2>(w, in, out, sh, valid);
    else mr_down_q4k_exact_d2_impl<1>(w, in, out, sh, valid);
}

// ============================================================================
// Track D5 + D4: Qwen4 Standard-Mode (0-bit exact) Dense Q8_0/Q6_K & QSA Values
// - mr_q8_exact_{out,hc,k2048}_8x4: 4-row-per-wave long_dot with 2D L2 swizzle
// - mr_q8_exact_k512_d5: Tiles=2 exact Q8_0 WMMA (shared_down)
// - mr_q6k_exact_hc_d5: __mul24 + 4 KiB LDS + 2D swizzle exact Q6_K (hc_up)
// - mr_qsa_values_exact_d4: 1-barrier DB LDS + 64-dim/WG (128B V) + parallel pack
// ============================================================================
__device__ static __forceinline__ void mr_store_q8_exact_d5(float* y, int m, int n, int t, int r, float v) {
    if (t >= m || r >= n) return;
    if (n == 260) {
        v *= 0.25f;
        if (r < 256) y[size_t(t) * 256 + r] = v / (1.0f + expf(-v));
        else y[size_t(m) * 256 + size_t(t) * 4 + (r - 256)] = 2.0f * (1.0f / (1.0f + expf(-v)));
    } else {
        y[size_t(t) * size_t(n) + size_t(r)] = v;
    }
}

template<int NB, int T, int R>
__device__ static __forceinline__ void mr_long_dot_d5_impl(
    const unsigned char* __restrict__ w,
    const MrQ8ActBlock* __restrict__ x,
    float* __restrict__ y,
    int n, int m
) {
    int bx, by;
    mr_swizzle_2d(bx, by);
    const int l = threadIdx.x & 31;
    const int r = bx * (4 * R) + (threadIdx.x >> 5) * R;
    const int j = (l & 3) * 2;
    if (r >= n) return;
    const int start = by * T;
    const int t = min(start, m - T);
    float sum[T][R];
    #pragma unroll
    for (int a = 0; a < T; ++a)
        #pragma unroll
        for (int h = 0; h < R; ++h) sum[a][h] = 0.0f;

    #pragma unroll 1
    for (int wave = 0; wave < 8; ++wave) {
        float local[T][R];
        #pragma unroll
        for (int a = 0; a < T; ++a)
            #pragma unroll
            for (int h = 0; h < R; ++h) local[a][h] = 0.0f;
        #pragma unroll 1
        for (int b = wave * 8 + (l >> 2); b < NB; b += 64) {
            uint32_t lo[R], hi[R];
            float d[R];
            #pragma unroll
            for (int h = 0; h < R; ++h) {
                const unsigned char* p = w + (size_t(min(r + h, n - 1)) * NB + b) * 34;
                lo[h] = mr_load_u32_u8(p + 2 + 4 * j);
                hi[h] = mr_load_u32_u8(p + 6 + 4 * j);
                d[h] = mr_load_f16_scale(p);
            }
            #pragma unroll
            for (int a = 0; a < T; ++a) {
                const MrQ8ActBlock& v = x[size_t(t + a) * NB + b];
                const int q0 = v.qs[j], q1 = v.qs[j + 1];
                const float vd = v.d;
                #pragma unroll
                for (int h = 0; h < R; ++h) {
                    int q = __builtin_amdgcn_sudot4(true, int(lo[h]), true, q0, 0, false);
                    q = __builtin_amdgcn_sudot4(true, int(hi[h]), true, q1, q, false);
                    local[a][h] = fmaf(d[h] * vd, float(q), local[a][h]);
                }
            }
        }
        #pragma unroll
        for (int a = 0; a < T; ++a)
            #pragma unroll
            for (int h = 0; h < R; ++h) sum[a][h] += local[a][h];
    }
    #pragma unroll
    for (int a = 0; a < T; ++a) {
        #pragma unroll
        for (int h = 0; h < R; ++h) {
            float v = sum[a][h];
            #pragma unroll
            for (int s = 16; s; s >>= 1) v += __shfl_xor(v, s);
            if (!l && t + a >= start) {
                mr_store_q8_exact_d5(y, m, n, t + a, r + h, v);
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(128) void mr_q8_exact_out_8x4(const unsigned char* w, const MrQ8ActBlock* x, float* y, int k, int n, int m) {
    (void)k; mr_long_dot_d5_impl<128, 8, 4>(w, x, y, n, m);
}
extern "C" __global__ __launch_bounds__(128) void mr_q8_exact_hc_8x4(const unsigned char* w, const MrQ8ActBlock* x, float* y, int k, int n, int m) {
    (void)k; mr_long_dot_d5_impl<256, 8, 4>(w, x, y, n, m);
}
extern "C" __global__ __launch_bounds__(128) void mr_q8_exact_k2048_8x4(const unsigned char* w, const MrQ8ActBlock* x, float* y, int k, int n, int m) {
    (void)k; mr_long_dot_d5_impl<64, 8, 4>(w, x, y, n, m);
}

extern "C" __global__ __launch_bounds__(128) void mr_q8_exact_k512_d5(
    const unsigned char* __restrict__ w,
    const MrQ8ActBlock* __restrict__ x,
    float* __restrict__ y,
    int k, int n, int m
) {
    (void)k;
    const int NB = 16, Tiles = 2;
    const int l = threadIdx.x & 31, f = threadIdx.x >> 5;
    const int lane16 = l & 15, hi = l >> 4;
    int bx, by;
    mr_swizzle_2d(bx, by);
    const int r = bx * 16 + lane16;
    const int t = by * 32;
    const unsigned char* wp = w + size_t(min(r, n - 1)) * (NB * 34);

    __shared__ union {
        float d[Tiles][2][4][2][8];
        float out[4][8][32];
    } sh;

    MrF8 tree0[Tiles], tree1[Tiles], tree2[Tiles], total[Tiles];

    #pragma unroll 1
    for (int step = 0; step < 8; ++step) {
        const int u = (step >> 2) | (step & 2) | ((step & 1) << 2);
        const int b0 = u, b1 = u + 8;
        const unsigned char* p0 = wp + b0 * 34;
        const unsigned char* p1 = wp + b1 * 34;
        const float dw0 = mr_load_f16_scale(p0);
        const float dw1 = mr_load_f16_scale(p1);
        const MrI4 bv0 = {int(mr_load_u32_u8(p0 + 2 + 8 * f)), int(mr_load_u32_u8(p0 + 6 + 8 * f)), 0, 0};
        const MrI4 bv1 = {int(mr_load_u32_u8(p1 + 2 + 8 * f)), int(mr_load_u32_u8(p1 + 6 + 8 * f)), 0, 0};

        MrI8 v0a[Tiles], v1a[Tiles];
        #pragma unroll
        for (int a = 0; a < Tiles; ++a) {
            const size_t tok_base = size_t(min(t + 16 * a + lane16, m - 1)) * NB;
            const MrQ8ActBlock& act0 = x[tok_base + b0];
            const MrQ8ActBlock& act1 = x[tok_base + b1];
            const MrI4 av0 = {act0.qs[2 * f], act0.qs[2 * f + 1], 0, 0};
            const MrI4 av1 = {act1.qs[2 * f], act1.qs[2 * f + 1], 0, 0};
            if (l < 16) {
                sh.d[a][0][f][l & 1][l >> 1] = act0.d;
                sh.d[a][1][f][l & 1][l >> 1] = act1.d;
            }
            v0a[a] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, av0, true, bv0, MrI8{}, false);
            v1a[a] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, av1, true, bv1, MrI8{}, false);
        }
        __builtin_amdgcn_wave_barrier();

        #pragma unroll
        for (int a = 0; a < Tiles; ++a) {
            const float4 d0_lo = *reinterpret_cast<const float4*>(&sh.d[a][0][f][hi][0]);
            const float4 d0_hi = *reinterpret_cast<const float4*>(&sh.d[a][0][f][hi][4]);
            const float4 d1_lo = *reinterpret_cast<const float4*>(&sh.d[a][1][f][hi][0]);
            const float4 d1_hi = *reinterpret_cast<const float4*>(&sh.d[a][1][f][hi][4]);
            const float dx0[8] = {d0_lo.x, d0_lo.y, d0_lo.z, d0_lo.w, d0_hi.x, d0_hi.y, d0_hi.z, d0_hi.w};
            const float dx1[8] = {d1_lo.x, d1_lo.y, d1_lo.z, d1_lo.w, d1_hi.x, d1_hi.y, d1_hi.z, d1_hi.w};
            MrF8 loc;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float loc0 = fmaf(dw0 * dx0[j], float(v0a[a][j]), 0.0f);
                const float loc1 = fmaf(dw1 * dx1[j], float(v1a[a][j]), 0.0f);
                loc[j] = (0.0f + loc0) + loc1;
            }
            if (!(step & 1)) tree0[a] = loc;
            else if (!(step & 2)) tree1[a] = tree0[a] + loc;
            else if (!(step & 4)) tree2[a] = tree1[a] + (tree0[a] + loc);
            else total[a] = tree2[a] + (tree1[a] + (tree0[a] + loc));
        }
        __builtin_amdgcn_wave_barrier();
    }

    #pragma unroll
    for (int a = 0; a < Tiles; ++a) {
        lds_barrier_mr();
        #pragma unroll
        for (int j = 0; j < 8; ++j) sh.out[f][j][l] = total[a][j];
        lds_barrier_mr();
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int u = 2 * f + j;
            const int row_tok = t + 16 * a + 2 * u + hi;
            if (row_tok < m && r < n) {
                y[size_t(row_tok) * size_t(n) + size_t(r)] =
                    (sh.out[0][u][l] + sh.out[2][u][l]) +
                    (sh.out[1][u][l] + sh.out[3][u][l]);
            }
        }
    }
}

__device__ static __forceinline__ uint32_t mr_signed6_d5(uint32_t lo, uint32_t hi, int g) {
    const uint32_t q = ((lo >> (4 * ((g >> 1) & 1))) & 0x0f0f0f0fu)
                     | (((hi >> (2 * (g & 3))) & 0x03030303u) << 4);
    return (q + 0x60606060u) ^ 0x80808080u;
}

extern "C" __global__ __launch_bounds__(128) void mr_q6k_exact_hc_d5(
    const unsigned char* __restrict__ w,
    const MrQ8ActBlock* __restrict__ x,
    float* __restrict__ y,
    int k, int n, int m
) {
    (void)k;
    const int Tiles = 4;
    const int l = threadIdx.x & 31, f = threadIdx.x >> 5;
    const int lane16 = l & 15, hi = l >> 4;
    int bx, by;
    mr_swizzle_2d(bx, by);
    const int r = bx * 16 + lane16, t = by * 64;
    const unsigned char* wp = w + size_t(min(r, n - 1)) * 210;
    const float dw = mr_load_f16_scale(wp + 208);

    MrF8 tree0[Tiles], tree1[Tiles];
    #pragma unroll 1
    for (int step = 0; step < 4; ++step) {
        const int half_idx = step & 1, group = step >> 1;
        const uint32_t lo0 = mr_load_u32_u8(wp + 64 * half_idx + 32 * group + 8 * f);
        const uint32_t lo1 = mr_load_u32_u8(wp + 64 * half_idx + 32 * group + 8 * f + 4);
        const uint32_t hi0 = mr_load_u32_u8(wp + 128 + 32 * half_idx + 8 * f);
        const uint32_t hi1 = mr_load_u32_u8(wp + 128 + 32 * half_idx + 8 * f + 4);
        const int g0 = 4 * half_idx + group, g1 = g0 + 2;
        const MrI4 bv0 = {int(mr_signed6_d5(lo0, hi0, g0)), int(mr_signed6_d5(lo1, hi1, g0)), 0, 0};
        const MrI4 bv1 = {int(mr_signed6_d5(lo0, hi0, g1)), int(mr_signed6_d5(lo1, hi1, g1)), 0, 0};
        const int sc0 = int((signed char)wp[192 + 2 * g0 + (f >> 1)]);
        const int sc1 = int((signed char)wp[192 + 2 * g1 + (f >> 1)]);
        #pragma unroll
        for (int a = 0; a < Tiles; ++a) {
            const size_t tb = size_t(min(t + 16 * a + lane16, m - 1)) * 8;
            const MrQ8ActBlock& a0 = x[tb + g0];
            const MrQ8ActBlock& a1 = x[tb + g1];
            const MrI4 av0 = {a0.qs[2 * f], a0.qs[2 * f + 1], 0, 0};
            const MrI4 av1 = {a1.qs[2 * f], a1.qs[2 * f + 1], 0, 0};
            const MrI8 v0 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, av0, true, bv0, MrI8{}, false);
            const MrI8 v1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, av1, true, bv1, MrI8{}, false);
            MrF8 val;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float dx0 = __shfl(a0.d, 2 * j + hi);
                const float dx1 = __shfl(a1.d, 2 * j + hi);
                float pair = fmaf(dx0, float(__mul24(v0[j], sc0)), 0.0f);
                pair = fmaf(dx1, float(__mul24(v1[j], sc1)), pair);
                val[j] = fmaf(pair, dw, 0.0f) + 0.0f;
            }
            if (step == 0) tree0[a] = val;
            else if (step == 1) tree1[a] = tree0[a] + val;
            else if (step == 2) tree0[a] = val;
            else tree1[a] = tree1[a] + (tree0[a] + val);
        }
    }
    __shared__ float partial[4][8][32];
    #pragma unroll
    for (int a = 0; a < Tiles; ++a) {
        if (a > 0) lds_barrier_mr();
        #pragma unroll
        for (int j = 0; j < 8; ++j) partial[f][j][l] = tree1[a][j];
        lds_barrier_mr();
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int u = 2 * f + j;
            const int row_tok = t + 16 * a + 2 * u + hi;
            if (row_tok < m && r < n) {
                y[size_t(row_tok) * size_t(n) + size_t(r)] =
                    (partial[0][u][l] + partial[2][u][l]) +
                    (partial[1][u][l] + partial[3][u][l]);
            }
        }
    }
}

__device__ static __forceinline__ float mr_wave_reduce_sum_d4(float v) {
    #pragma unroll
    for (int off = 16; off >= 1; off >>= 1) v += __shfl_xor(v, off, 32);
    return v;
}

__device__ static __forceinline__ int32_t mr_pack_s8x4_d4(
    float v0, float v1, float v2, float v3, float sc, int& s4
) {
    const int q0 = sc ? max(-127, min(127, int(roundf(v0 / sc)))) : 0;
    const int q1 = sc ? max(-127, min(127, int(roundf(v1 / sc)))) : 0;
    const int q2 = sc ? max(-127, min(127, int(roundf(v2 / sc)))) : 0;
    const int q3 = sc ? max(-127, min(127, int(roundf(v3 / sc)))) : 0;
    s4 = q0 + q1 + q2 + q3;
    return int32_t((q0 & 0xff) | ((q1 & 0xff) << 8) | ((q2 & 0xff) << 16) | ((q3 & 0xff) << 24));
}

__device__ static __forceinline__ void mr_pack_8heads_d4(
    const float s_row[8][32], MrQ8ActBlock* output,
    int gh0, int n_blks, int d_blk, int tid
) {
    const int hh = tid >> 3;
    const int sub_lane = tid & 7;
    const int off = sub_lane * 4;
    const float v0 = s_row[hh][off + 0];
    const float v1 = s_row[hh][off + 1];
    const float v2 = s_row[hh][off + 2];
    const float v3 = s_row[hh][off + 3];
    float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
    amax = fmaxf(amax, __shfl_xor(amax, 4, 32));
    amax = fmaxf(amax, __shfl_xor(amax, 2, 32));
    amax = fmaxf(amax, __shfl_xor(amax, 1, 32));
    const float sc = amax / 127.0f;
    int s4 = 0;
    const int32_t packed = mr_pack_s8x4_d4(v0, v1, v2, v3, sc, s4);
    s4 += __shfl_xor(s4, 4, 32);
    s4 += __shfl_xor(s4, 2, 32);
    s4 += __shfl_xor(s4, 1, 32);
    MrQ8ActBlock& dst = output[size_t(gh0 + hh) * n_blks + d_blk];
    dst.qs[sub_lane] = packed;
    if (sub_lane == 0) {
        dst.d = __half2float(__float2half(sc));
        dst.sum_qs = s4;
    }
}

extern "C" __global__ __launch_bounds__(256) void mr_qsa_values_exact_d4(
    const float* __restrict__ probs, const float* __restrict__ gate,
    const __half* __restrict__ v, const int* __restrict__ pos,
    const int* __restrict__ compact_idx, MrQ8ActBlock* __restrict__ output,
    int kv_heads, int dim
) {
    __shared__ int s_kp[2][32];
    __shared__ float s_prob[2][8][33];
    __shared__ __half s_v[2][32][68];
    __shared__ float s_row[2][8][32];

    const int tok = blockIdx.x;
    const int kv = blockIdx.y;
    const int d_blk2 = blockIdx.z;
    const int heads = kv_heads * 8;
    const int d = threadIdx.x;
    const int wave = d >> 5;
    const int lane = d & 31;
    const int j = 8 * wave;
    const int first = d_blk2 * 64;
    const int gh0 = tok * heads + kv * 8;
    const int n = pos[tok] + 1;
    const int active = n <= 2051 ? n : (2048 + (n & 3));
    const float* p0 = probs + size_t(gh0) * 2056;
    const int* crow = compact_idx + size_t(tok) * 512;
    const int k_idx = d >> 3;
    const int v_sub = (d & 7) * 8;

    float acc[8][8];
    #pragma unroll
    for (int hh = 0; hh < 8; ++hh)
        #pragma unroll
        for (int r = 0; r < 8; ++r) acc[hh][r] = 0.0f;

    if (d < 32) {
        s_kp[0][d] = (d < active) ? mr_qsa_compact_key(d, n, crow) : -1;
        s_kp[1][d] = (32 + d < active) ? mr_qsa_compact_key(32 + d, n, crow) : -1;
    }
    s_prob[0][wave][lane] = (lane < active) ? p0[size_t(wave) * 2056 + lane] : 0.0f;
    lds_barrier_mr();
    {
        const int kp0 = s_kp[0][k_idx];
        if (kp0 >= 0) {
            *reinterpret_cast<uint4*>(&s_v[0][k_idx][v_sub]) =
                *reinterpret_cast<const uint4*>(v + (size_t(kp0) * kv_heads + kv) * dim + first + v_sub);
        }
    }
    lds_barrier_mr();

    int cur = 0;
    for (int base = 0; base < active; base += 32) {
        const int nxt = cur ^ 1;
        const int next_base = base + 32;
        uint4 v_nxt = make_uint4(0u, 0u, 0u, 0u);
        float p_nxt = 0.0f;
        int kp_nxt2 = -1;
        if (next_base < active) {
            const int kp1 = s_kp[nxt][k_idx];
            if (kp1 >= 0) {
                v_nxt = *reinterpret_cast<const uint4*>(v + (size_t(kp1) * kv_heads + kv) * dim + first + v_sub);
            }
            p_nxt = (next_base + lane < active) ? p0[size_t(wave) * 2056 + next_base + lane] : 0.0f;
            if (d < 32 && next_base + 32 + d < active) {
                kp_nxt2 = mr_qsa_compact_key(next_base + 32 + d, n, crow);
            }
        }

        if (base + lane < active) {
            const __half2* vp2 = reinterpret_cast<const __half2*>(&s_v[cur][lane][j]);
            const float2 v01 = __half22float2(vp2[0]);
            const float2 v23 = __half22float2(vp2[1]);
            const float2 v45 = __half22float2(vp2[2]);
            const float2 v67 = __half22float2(vp2[3]);
            #pragma unroll
            for (int hh = 0; hh < 8; ++hh) {
                const float prob = s_prob[cur][hh][lane];
                acc[hh][0] = fmaf(prob, v01.x, acc[hh][0]);
                acc[hh][1] = fmaf(prob, v01.y, acc[hh][1]);
                acc[hh][2] = fmaf(prob, v23.x, acc[hh][2]);
                acc[hh][3] = fmaf(prob, v23.y, acc[hh][3]);
                acc[hh][4] = fmaf(prob, v45.x, acc[hh][4]);
                acc[hh][5] = fmaf(prob, v45.y, acc[hh][5]);
                acc[hh][6] = fmaf(prob, v67.x, acc[hh][6]);
                acc[hh][7] = fmaf(prob, v67.y, acc[hh][7]);
            }
        }

        if (next_base < active) {
            *reinterpret_cast<uint4*>(&s_v[nxt][k_idx][v_sub]) = v_nxt;
            s_prob[nxt][wave][lane] = p_nxt;
            if (d < 32) s_kp[cur][d] = kp_nxt2;
            lds_barrier_mr();
        }
        cur = nxt;
    }

    const int blk_half = wave >> 2;
    const int j_local = (wave & 3) * 8;
    #pragma unroll
    for (int hh = 0; hh < 8; ++hh) {
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            const float s = mr_wave_reduce_sum_d4(acc[hh][r]);
            const float g = gate[size_t(gh0 + hh) * dim + first + j + r];
            if (!lane) s_row[blk_half][hh][j_local + r] = s * (1.0f / (1.0f + expf(-g)));
        }
    }
    lds_barrier_mr();
    if (d < 64) {
        mr_pack_8heads_d4(s_row[0], output, gh0, dim >> 5, d_blk2 * 2, d);
    } else if (d < 128) {
        mr_pack_8heads_d4(s_row[1], output, gh0, dim >> 5, d_blk2 * 2 + 1, d - 64);
    }
}

// ============================================================================
// Track E1: Unified Block-32 Exact Contract Prefill WMMA Kernels (gfx1100)
// - mr_q5k_b32_m64n128: Q5_K double-buffered 64x128 full-16 INT8 WMMA (delta_proj_qz)
// - mr_down_q4k_b32:    MoE Down Q4_K coalesced 18KB LDS full-16 INT8 WMMA (valid=5..64)
// 100% 0-bit exact parity with kernels/qwen4-b32.h (M=1..8, small tiles, tail fallback).
// ============================================================================
struct MrBlock5B32 {
    MrI4 q[2];
    float d;
    float m;
};

__device__ static __forceinline__ MrBlock5B32 mr_load_q5k_b32(
    const unsigned char* __restrict__ w, int r_ld, int n_sb, int b
) {
    const int sb = b >> 3;
    const int g = b & 7;
    const int pair = g >> 1;
    const int parity = g & 1;
    const unsigned char* p = w + (size_t(r_ld) * size_t(n_sb) + size_t(sb)) * 176;
    const unsigned char* sc = p + 4;
    const int sv = g < 4 ? (sc[g] & 63) : ((sc[4 + g] & 15) | ((sc[g - 4] >> 6) << 4));
    const int mv = g < 4 ? (sc[g + 4] & 63) : ((sc[4 + g] >> 4) | ((sc[g] >> 6) << 4));
    MrBlock5B32 v;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const uint32_t ql = (mr_load_u32_u8(p + 48 + pair * 32 + 4 * j) >> (parity * 4)) & 0x0f0f0f0fu;
        const uint32_t qh = ((mr_load_u32_u8(p + 16 + 4 * j) >> g) & 0x01010101u) << 4;
        v.q[j >> 2][j & 3] = int(ql | qh);
    }
    v.d = mr_load_f16_scale(p) * float(sv);
    v.m = -mr_load_f16_scale(p + 2) * float(mv);
    return v;
}

extern "C" __global__ __launch_bounds__(256) void mr_q5k_b32_m64n128(
    const unsigned char* __restrict__ w,
    const MrQ8ActBlock* __restrict__ x,
    float* __restrict__ y,
    int k, int n, int m
) {
    __shared__ MrBlock5B32 weights[2][129];
    __shared__ MrQ8ActBlock inputs[2][65];
    int bx, by;
    mr_swizzle_2d(bx, by);
    const int id = threadIdx.x;
    const int l = id & 31;
    const int f = id >> 5;
    const int hi = l >> 4;
    const int wy = f >> 2;
    const int wx = f & 3;
    const int nb = k >> 5;
    const int n_sb = k >> 8;
    const int r0 = bx * 128;
    const int t0 = by * 64;
    const bool ld_w = (id < 128);
    const bool ld_x = (id >= 128 && id < 192);
    const int r_ld = min(r0 + (id & 127), n - 1);
    const int t_ld = min(t0 + (id & 63), m - 1);

    if (ld_w) weights[0][id] = mr_load_q5k_b32(w, r_ld, n_sb, 0);
    if (ld_x) inputs[0][id - 128] = x[size_t(t_ld) * nb];
    lds_barrier_mr();

    MrF8 total[2][2];
    #pragma unroll
    for (int tm = 0; tm < 2; ++tm)
        #pragma unroll
        for (int rn = 0; rn < 2; ++rn) total[tm][rn] = MrF8{};

    #pragma unroll 1
    for (int sb = 0; sb < n_sb; ++sb) {
        MrF8 sb_acc[2][2];
        #pragma unroll
        for (int tm = 0; tm < 2; ++tm)
            #pragma unroll
            for (int rn = 0; rn < 2; ++rn) sb_acc[tm][rn] = MrF8{};

        #pragma unroll 1
        for (int g = 0; g < 8; ++g) {
            const int b = sb * 8 + g;
            const int cur = b & 1;
            const int nxt = cur ^ 1;
            if (b + 1 < nb) {
                if (ld_w) weights[nxt][id] = mr_load_q5k_b32(w, r_ld, n_sb, b + 1);
                if (ld_x) inputs[nxt][id - 128] = x[size_t(t_ld) * nb + (b + 1)];
            }
            #pragma unroll
            for (int tm = 0; tm < 2; ++tm) {
                const int a_base = wy * 32 + tm * 16;
                const MrQ8ActBlock& a = inputs[cur][a_base + (l & 15)];
                const MrI4 av0 = {a.qs[0], a.qs[1], a.qs[2], a.qs[3]};
                const MrI4 av1 = {a.qs[4], a.qs[5], a.qs[6], a.qs[7]};
                float ad[8];
                int asum[8];
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const MrQ8ActBlock& am = inputs[cur][a_base + 2 * j + hi];
                    ad[j] = am.d;
                    asum[j] = am.sum_qs;
                }
                #pragma unroll
                for (int rn = 0; rn < 2; ++rn) {
                    const MrBlock5B32& h = weights[cur][wx * 32 + rn * 16 + (l & 15)];
                    MrI8 acc = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, av0, false, h.q[0], MrI8{}, false);
                    acc = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, av1, false, h.q[1], acc, false);
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        sb_acc[tm][rn][j] = fmaf(ad[j], fmaf(h.d, float(acc[j]), h.m * float(asum[j])), sb_acc[tm][rn][j]);
                    }
                }
            }
            if (b + 1 < nb) lds_barrier_mr();
        }

        #pragma unroll
        for (int tm = 0; tm < 2; ++tm)
            #pragma unroll
            for (int rn = 0; rn < 2; ++rn)
                #pragma unroll
                for (int j = 0; j < 8; ++j) total[tm][rn][j] += sb_acc[tm][rn][j];
    }

    #pragma unroll
    for (int tm = 0; tm < 2; ++tm) {
        #pragma unroll
        for (int rn = 0; rn < 2; ++rn) {
            const int col_r = r0 + wx * 32 + rn * 16 + (l & 15);
            if (col_r < n) {
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const int row_tok = t0 + wy * 32 + tm * 16 + 2 * j + hi;
                    if (row_tok < m) {
                        y[size_t(row_tok) * size_t(n) + size_t(col_r)] = total[tm][rn][j];
                    }
                }
            }
        }
    }
}

template<int Tiles>
__device__ static __forceinline__ void mr_down_q4k_b32_impl(
    const unsigned char* __restrict__ w, const MrQ8ActBlock* __restrict__ x, float* __restrict__ out,
    uint4* s_w, MrQ8ActBlock s_x[2][64], int valid
) {
    const int N = 2048, NB = 16;
    const int id = threadIdx.x, wave = id >> 5, l = id & 31, hi = l >> 4;
    const int r_local = wave * 16 + (l & 15);
    const int r = blockIdx.x * 64 + r_local;

    const uint4* w_slab = reinterpret_cast<const uint4*>(w + size_t(blockIdx.x * 64) * 288);
    #pragma unroll 1
    for (int i = 0; i < 9; ++i) s_w[i * 128 + id] = w_slab[i * 128 + id];

    const int n_u32 = valid * 10;
    uint64_t ld_pack = 0; int ld_n = 0;
    for (int idx = id; idx < n_u32; idx += 128) {
        ld_pack |= uint64_t((idx / 10) | ((idx % 10) << 6)) << (ld_n * 10);
        ++ld_n;
    }
    auto stage_x = [&](int buf, int t) {
        for (int i = 0; i < ld_n; ++i) {
            const int p = int((ld_pack >> (i * 10)) & 1023u);
            const int tok = p & 63, wi = p >> 6;
            reinterpret_cast<uint32_t*>(&s_x[buf][tok])[wi] =
                reinterpret_cast<const uint32_t*>(&x[tok * NB + t])[wi];
        }
    };
    stage_x(0, 0);
    lds_barrier_mr();

    MrF8 total[Tiles];
    #pragma unroll
    for (int a = 0; a < Tiles; ++a) total[a] = MrF8{};

    const unsigned char* row_base = reinterpret_cast<const unsigned char*>(s_w) + r_local * 288;
    #pragma unroll 1
    for (int blk = 0; blk < 2; ++blk) {
        MrF8 sb_acc[Tiles];
        #pragma unroll
        for (int a = 0; a < Tiles; ++a) sb_acc[a] = MrF8{};

        const unsigned char* b = row_base + blk * 144;
        const unsigned char* sc = b + 4;
        const float bd = mr_load_f16_scale(b), bm = mr_load_f16_scale(b + 2);
        #pragma unroll 1
        for (int pair = 0; pair < 4; ++pair) {
            const uint32_t q0 = *reinterpret_cast<const uint32_t*>(b + 16 + pair * 32 + 0);
            const uint32_t q1 = *reinterpret_cast<const uint32_t*>(b + 16 + pair * 32 + 4);
            const uint32_t q2 = *reinterpret_cast<const uint32_t*>(b + 16 + pair * 32 + 8);
            const uint32_t q3 = *reinterpret_cast<const uint32_t*>(b + 16 + pair * 32 + 12);
            const uint32_t q4 = *reinterpret_cast<const uint32_t*>(b + 16 + pair * 32 + 16);
            const uint32_t q5 = *reinterpret_cast<const uint32_t*>(b + 16 + pair * 32 + 20);
            const uint32_t q6 = *reinterpret_cast<const uint32_t*>(b + 16 + pair * 32 + 24);
            const uint32_t q7 = *reinterpret_cast<const uint32_t*>(b + 16 + pair * 32 + 28);
            #pragma unroll 1
            for (int p = 0; p < 2; ++p) {
                const int g = pair * 2 + p;
                const int t = blk * 8 + g;
                const int cur = t & 1, nxt = cur ^ 1;
                if (t + 1 < NB) stage_x(nxt, t + 1);
                const int scale = g < 4 ? (sc[g] & 63) : ((sc[4 + g] & 15) | ((sc[g - 4] >> 6) << 4));
                const int mn = g < 4 ? (sc[g + 4] & 63) : ((sc[4 + g] >> 4) | ((sc[g] >> 6) << 4));
                const float ds = bd * float(scale);
                const float dm = -bm * float(mn);
                const int sh = p * 4;
                MrI4 bv0 = {int((q0 >> sh) & 0x0f0f0f0fu), int((q1 >> sh) & 0x0f0f0f0fu), int((q2 >> sh) & 0x0f0f0f0fu), int((q3 >> sh) & 0x0f0f0f0fu)};
                MrI4 bv1 = {int((q4 >> sh) & 0x0f0f0f0fu), int((q5 >> sh) & 0x0f0f0f0fu), int((q6 >> sh) & 0x0f0f0f0fu), int((q7 >> sh) & 0x0f0f0f0fu)};
                #pragma unroll
                for (int a = 0; a < Tiles; ++a) {
                    const int tok = min(16 * a + (l & 15), valid - 1);
                    const MrQ8ActBlock& act = s_x[cur][tok];
                    MrI4 av0 = {act.qs[0], act.qs[1], act.qs[2], act.qs[3]};
                    MrI4 av1 = {act.qs[4], act.qs[5], act.qs[6], act.qs[7]};
                    MrI8 dot = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, av0, false, bv0, MrI8{}, false);
                    dot = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, av1, false, bv1, dot, false);
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        const MrQ8ActBlock& ra = s_x[cur][min(16 * a + 2 * j + hi, valid - 1)];
                        sb_acc[a][j] = fmaf(ra.d, fmaf(ds, float(dot[j]), dm * float(ra.sum_qs)), sb_acc[a][j]);
                    }
                }
                if (t + 1 < NB) lds_barrier_mr();
            }
        }
        #pragma unroll
        for (int a = 0; a < Tiles; ++a)
            #pragma unroll
            for (int j = 0; j < 8; ++j) total[a][j] += sb_acc[a][j];
    }

    #pragma unroll
    for (int a = 0; a < Tiles; ++a) {
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int row_tok = 16 * a + 2 * j + hi;
            if (row_tok < valid) out[size_t(row_tok) * N + r] = total[a][j];
        }
    }
}

extern "C" __global__ __launch_bounds__(128) void mr_down_q4k_b32(
    const unsigned char* w, int fmt, const MrQ8ActBlock* in, float* out,
    int k, int n, const int* map, int stride, int slots
) {
    (void)fmt; (void)k; (void)n;
    __shared__ uint4 s_w[1152];
    __shared__ MrQ8ActBlock s_x[2][64];
    const int p = blockIdx.z;
    if (p >= (map[3 * slots] & 65535)) return;
    const int d = map[p], e = d & 255, start = (d >> 8) & 65535, valid = d >> 24;
    w += size_t(e) * stride;
    in += size_t(start) * 16;
    out += size_t(start) * 2048;
    if (valid > 48) mr_down_q4k_b32_impl<4>(w, in, out, s_w, s_x, valid);
    else if (valid > 32) mr_down_q4k_b32_impl<3>(w, in, out, s_w, s_x, valid);
    else if (valid > 16) mr_down_q4k_b32_impl<2>(w, in, out, s_w, s_x, valid);
    else mr_down_q4k_b32_impl<1>(w, in, out, s_w, s_x, valid);
}

// ============================================================================
// Track E2: Unified Block-32 Exact Contract Q8_0 Prefill WMMA Kernels (gfx1100)
// - mr_q8_b32_m64n128:        double-buffered 64x128 256T INT8 WMMA (delta_proj_out, output_proj, attn_q, shared_down)
// - mr_q8_b32_m64n64:         double-buffered 64x64  128T INT8 WMMA (attn_k/v, shared_gate/up)
// - mr_q8_b32_splitk_m64n64:  double-buffered 64x64  128T INT8 WMMA split_k=4 (hc_down)
// - mr_q8_b32_hc_reduce:      4-split exact sum ((p0+p1)+p2)+p3 + SiLU / 2*sigmoid
// 100% 0-bit exact parity with kernels/qwen4-b32.h (M=1..8, pairs, hc_down_split4/mN/any).
// ============================================================================
struct MrBlock8B32 {
    MrI4 q[2];
    float d;
};

__device__ static __forceinline__ MrBlock8B32 mr_load_q8_b32(
    const unsigned char* __restrict__ w, int r_ld, int nb, int b
) {
    const unsigned char* p = w + (size_t(r_ld) * size_t(nb) + size_t(b)) * 34;
    MrBlock8B32 v;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        v.q[j >> 2][j & 3] = int(mr_load_u32_u8(p + 2 + 4 * j));
    }
    v.d = mr_load_f16_scale(p);
    return v;
}

extern "C" __global__ __launch_bounds__(256) void mr_q8_b32_m64n128(
    const unsigned char* __restrict__ w,
    const MrQ8ActBlock* __restrict__ x,
    float* __restrict__ y,
    int k, int n, int m
) {
    __shared__ MrBlock8B32 weights[2][129];
    __shared__ MrQ8ActBlock inputs[2][65];
    int bx, by;
    mr_swizzle_2d(bx, by);
    const int id = threadIdx.x;
    const int l = id & 31;
    const int f = id >> 5;
    const int hi = l >> 4;
    const int wy = f >> 2;
    const int wx = f & 3;
    const int nb = k >> 5;
    const int r0 = bx * 128;
    const int t0 = by * 64;
    const bool ld_w = (id < 128);
    const bool ld_x = (id >= 128 && id < 192);
    const int r_ld = min(r0 + (id & 127), n - 1);
    const int t_ld = min(t0 + (id & 63), m - 1);

    if (ld_w) weights[0][id] = mr_load_q8_b32(w, r_ld, nb, 0);
    if (ld_x) inputs[0][id - 128] = x[size_t(t_ld) * nb];
    lds_barrier_mr();

    MrF8 total[2][2];
    #pragma unroll
    for (int tm = 0; tm < 2; ++tm)
        #pragma unroll
        for (int rn = 0; rn < 2; ++rn) total[tm][rn] = MrF8{};

    #pragma unroll 1
    for (int b = 0; b < nb; ++b) {
        const int cur = b & 1;
        const int nxt = cur ^ 1;
        if (b + 1 < nb) {
            if (ld_w) weights[nxt][id] = mr_load_q8_b32(w, r_ld, nb, b + 1);
            if (ld_x) inputs[nxt][id - 128] = x[size_t(t_ld) * nb + (b + 1)];
        }
        #pragma unroll
        for (int tm = 0; tm < 2; ++tm) {
            const int a_base = wy * 32 + tm * 16;
            const MrQ8ActBlock& a = inputs[cur][a_base + (l & 15)];
            const MrI4 av0 = {a.qs[0], a.qs[1], a.qs[2], a.qs[3]};
            const MrI4 av1 = {a.qs[4], a.qs[5], a.qs[6], a.qs[7]};
            float ad[8];
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                ad[j] = inputs[cur][a_base + 2 * j + hi].d;
            }
            #pragma unroll
            for (int rn = 0; rn < 2; ++rn) {
                const MrBlock8B32& h = weights[cur][wx * 32 + rn * 16 + (l & 15)];
                MrI8 acc = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, av0, true, h.q[0], MrI8{}, false);
                acc = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, av1, true, h.q[1], acc, false);
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    total[tm][rn][j] = fmaf(h.d * ad[j], float(acc[j]), total[tm][rn][j]);
                }
            }
        }
        if (b + 1 < nb) lds_barrier_mr();
    }

    #pragma unroll
    for (int tm = 0; tm < 2; ++tm) {
        #pragma unroll
        for (int rn = 0; rn < 2; ++rn) {
            const int col_r = r0 + wx * 32 + rn * 16 + (l & 15);
            if (col_r < n) {
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const int row_tok = t0 + wy * 32 + tm * 16 + 2 * j + hi;
                    if (row_tok < m) {
                        y[size_t(row_tok) * size_t(n) + size_t(col_r)] = total[tm][rn][j];
                    }
                }
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(128) void mr_q8_b32_m64n64(
    const unsigned char* __restrict__ w,
    const MrQ8ActBlock* __restrict__ x,
    float* __restrict__ y,
    int k, int n, int m
) {
    __shared__ MrBlock8B32 weights[2][65];
    __shared__ MrQ8ActBlock inputs[2][65];
    int bx, by;
    mr_swizzle_2d(bx, by);
    const int id = threadIdx.x;
    const int l = id & 31;
    const int f = id >> 5;
    const int hi = l >> 4;
    const int wy = f >> 1;
    const int wx = f & 1;
    const int nb = k >> 5;
    const int r0 = bx * 64;
    const int t0 = by * 64;
    const bool ld_w = (id < 64);
    const int r_ld = min(r0 + (id & 63), n - 1);
    const int t_ld = min(t0 + (id & 63), m - 1);

    if (ld_w) weights[0][id] = mr_load_q8_b32(w, r_ld, nb, 0);
    else inputs[0][id - 64] = x[size_t(t_ld) * nb];
    lds_barrier_mr();

    MrF8 total[2][2];
    #pragma unroll
    for (int tm = 0; tm < 2; ++tm)
        #pragma unroll
        for (int rn = 0; rn < 2; ++rn) total[tm][rn] = MrF8{};

    #pragma unroll 1
    for (int b = 0; b < nb; ++b) {
        const int cur = b & 1;
        const int nxt = cur ^ 1;
        if (b + 1 < nb) {
            if (ld_w) weights[nxt][id] = mr_load_q8_b32(w, r_ld, nb, b + 1);
            else inputs[nxt][id - 64] = x[size_t(t_ld) * nb + (b + 1)];
        }
        #pragma unroll
        for (int tm = 0; tm < 2; ++tm) {
            const int a_base = wy * 32 + tm * 16;
            const MrQ8ActBlock& a = inputs[cur][a_base + (l & 15)];
            const MrI4 av0 = {a.qs[0], a.qs[1], a.qs[2], a.qs[3]};
            const MrI4 av1 = {a.qs[4], a.qs[5], a.qs[6], a.qs[7]};
            float ad[8];
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                ad[j] = inputs[cur][a_base + 2 * j + hi].d;
            }
            #pragma unroll
            for (int rn = 0; rn < 2; ++rn) {
                const MrBlock8B32& h = weights[cur][wx * 32 + rn * 16 + (l & 15)];
                MrI8 acc = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, av0, true, h.q[0], MrI8{}, false);
                acc = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, av1, true, h.q[1], acc, false);
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    total[tm][rn][j] = fmaf(h.d * ad[j], float(acc[j]), total[tm][rn][j]);
                }
            }
        }
        if (b + 1 < nb) lds_barrier_mr();
    }

    #pragma unroll
    for (int tm = 0; tm < 2; ++tm) {
        #pragma unroll
        for (int rn = 0; rn < 2; ++rn) {
            const int col_r = r0 + wx * 32 + rn * 16 + (l & 15);
            if (col_r < n) {
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const int row_tok = t0 + wy * 32 + tm * 16 + 2 * j + hi;
                    if (row_tok < m) {
                        y[size_t(row_tok) * size_t(n) + size_t(col_r)] = total[tm][rn][j];
                    }
                }
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(128) void mr_q8_b32_splitk_m64n64(
    const unsigned char* __restrict__ w,
    const MrQ8ActBlock* __restrict__ x,
    float* __restrict__ partials,
    int k, int n, int m, int split_k
) {
    __shared__ MrBlock8B32 weights[2][65];
    __shared__ MrQ8ActBlock inputs[2][65];
    const int bx = blockIdx.x;
    const int by = blockIdx.y;
    const int sp = blockIdx.z;
    const int id = threadIdx.x;
    const int l = id & 31;
    const int f = id >> 5;
    const int hi = l >> 4;
    const int wy = f >> 1;
    const int wx = f & 1;
    const int nb = k >> 5;
    const int b_per = nb / split_k;
    const int b0 = sp * b_per;
    const int r0 = bx * 64;
    const int t0 = by * 64;
    const bool ld_w = (id < 64);
    const int r_ld = min(r0 + (id & 63), n - 1);
    const int t_ld = min(t0 + (id & 63), m - 1);

    if (ld_w) weights[0][id] = mr_load_q8_b32(w, r_ld, nb, b0);
    else inputs[0][id - 64] = x[size_t(t_ld) * nb + b0];
    lds_barrier_mr();

    MrF8 total[2][2];
    #pragma unroll
    for (int tm = 0; tm < 2; ++tm)
        #pragma unroll
        for (int rn = 0; rn < 2; ++rn) total[tm][rn] = MrF8{};

    #pragma unroll 1
    for (int off = 0; off < b_per; ++off) {
        const int cur = off & 1;
        const int nxt = cur ^ 1;
        if (off + 1 < b_per) {
            if (ld_w) weights[nxt][id] = mr_load_q8_b32(w, r_ld, nb, b0 + off + 1);
            else inputs[nxt][id - 64] = x[size_t(t_ld) * nb + (b0 + off + 1)];
        }
        #pragma unroll
        for (int tm = 0; tm < 2; ++tm) {
            const int a_base = wy * 32 + tm * 16;
            const MrQ8ActBlock& a = inputs[cur][a_base + (l & 15)];
            const MrI4 av0 = {a.qs[0], a.qs[1], a.qs[2], a.qs[3]};
            const MrI4 av1 = {a.qs[4], a.qs[5], a.qs[6], a.qs[7]};
            float ad[8];
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                ad[j] = inputs[cur][a_base + 2 * j + hi].d;
            }
            #pragma unroll
            for (int rn = 0; rn < 2; ++rn) {
                const MrBlock8B32& h = weights[cur][wx * 32 + rn * 16 + (l & 15)];
                MrI8 acc = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, av0, true, h.q[0], MrI8{}, false);
                acc = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, av1, true, h.q[1], acc, false);
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    total[tm][rn][j] = fmaf(h.d * ad[j], float(acc[j]), total[tm][rn][j]);
                }
            }
        }
        if (off + 1 < b_per) lds_barrier_mr();
    }

    float* out_sp = partials + size_t(sp) * size_t(m) * size_t(n);
    #pragma unroll
    for (int tm = 0; tm < 2; ++tm) {
        #pragma unroll
        for (int rn = 0; rn < 2; ++rn) {
            const int col_r = r0 + wx * 32 + rn * 16 + (l & 15);
            if (col_r < n) {
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const int row_tok = t0 + wy * 32 + tm * 16 + 2 * j + hi;
                    if (row_tok < m) {
                        out_sp[size_t(row_tok) * size_t(n) + size_t(col_r)] = total[tm][rn][j];
                    }
                }
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(256) void mr_q8_b32_hc_reduce(
    const float* __restrict__ partials, float* __restrict__ low,
    int n, int m, int split_k
) {
    const size_t total = size_t(m) * size_t(n);
    const size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    float sum = 0.0f;
    for (int sp = 0; sp < split_k; ++sp) sum += partials[size_t(sp) * total + idx];
    const int t = int(idx / n);
    const int r = int(idx % n);
    const float v = sum * 0.25f;
    const float sig = 1.0f / (1.0f + expf(-v));
    if (r < 256) {
        low[size_t(t) * 256 + size_t(r)] = v * sig;
    } else {
        low[size_t(m) * 256 + size_t(t) * 4 + size_t(r - 256)] = 2.0f * sig;
    }
}

// ============================================================================
// Track E3a: Unified Block-32 Exact Contract Q6_K Prefill WMMA Kernel (gfx1100)
// - mr_q6k_b32_m64n128: double-buffered 64x128 256T INT8 WMMA (hc_up K=256, N=8192)
// 100% 0-bit exact parity with q4_b32_q6_{wave1,m2,m3,m4,m8} & q4_b32_dense_any_q6.
// ============================================================================
struct MrBlock6B32 {
    MrI4 q[2];
    float bd;
    int sc0;
    int sc1;
};

__device__ static __forceinline__ MrBlock6B32 mr_load_q6k_b32(
    const unsigned char* __restrict__ w, int r_ld, int n_sb, int b
) {
    const int sb = b >> 3;
    const int g = b & 7;
    const int half = g >> 2;
    const int q = g & 3;
    const unsigned char* blk = w + (size_t(r_ld) * size_t(n_sb) + size_t(sb)) * 210;
    const unsigned char* ql_h = blk + half * 64;
    const unsigned char* qh_h = blk + 128 + half * 32;
    const signed char* sc_h = reinterpret_cast<const signed char*>(blk + 192 + half * 8);
    MrBlock6B32 v;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const uint32_t ql4 = (mr_load_u32_u8(ql_h + ((q & 1) * 32) + 4 * j) >> ((q >> 1) * 4)) & 0x0f0f0f0fu;
        const uint32_t qh4 = ((mr_load_u32_u8(qh_h + 4 * j) >> (q * 2)) & 0x03030303u) << 4;
        const uint32_t u6 = ql4 | qh4;
        v.q[j >> 2][j & 3] = int((u6 + 0x60606060u) ^ 0x80808080u);
    }
    v.bd = mr_load_f16_scale(blk + 208);
    v.sc0 = int(sc_h[2 * q]);
    v.sc1 = int(sc_h[2 * q + 1]);
    return v;
}

extern "C" __global__ __launch_bounds__(256) void mr_q6k_b32_m64n128(
    const unsigned char* __restrict__ w,
    const MrQ8ActBlock* __restrict__ x,
    float* __restrict__ y,
    int k, int n, int m
) {
    __shared__ MrBlock6B32 weights[2][129];
    __shared__ MrQ8ActBlock inputs[2][65];
    int bx, by;
    mr_swizzle_2d(bx, by);
    const int id = threadIdx.x;
    const int l = id & 31;
    const int f = id >> 5;
    const int hi = l >> 4;
    const int wy = f >> 2;
    const int wx = f & 3;
    const int nb = k >> 5;
    const int n_sb = k >> 8;
    const int r0 = bx * 128;
    const int t0 = by * 64;
    const bool ld_w = (id < 128);
    const bool ld_x = (id >= 128 && id < 192);
    const int r_ld = min(r0 + (id & 127), n - 1);
    const int t_ld = min(t0 + (id & 63), m - 1);

    if (ld_w) weights[0][id] = mr_load_q6k_b32(w, r_ld, n_sb, 0);
    if (ld_x) inputs[0][id - 128] = x[size_t(t_ld) * nb];
    lds_barrier_mr();

    MrF8 total[2][2];
    #pragma unroll
    for (int tm = 0; tm < 2; ++tm)
        #pragma unroll
        for (int rn = 0; rn < 2; ++rn) total[tm][rn] = MrF8{};

    #pragma unroll 1
    for (int b = 0; b < nb; ++b) {
        const int cur = b & 1;
        const int nxt = cur ^ 1;
        if (b + 1 < nb) {
            if (ld_w) weights[nxt][id] = mr_load_q6k_b32(w, r_ld, n_sb, b + 1);
            if (ld_x) inputs[nxt][id - 128] = x[size_t(t_ld) * nb + (b + 1)];
        }
        #pragma unroll
        for (int tm = 0; tm < 2; ++tm) {
            const int a_base = wy * 32 + tm * 16;
            const MrQ8ActBlock& a = inputs[cur][a_base + (l & 15)];
            const MrI4 av0 = {a.qs[0], a.qs[1], a.qs[2], a.qs[3]};
            const MrI4 av1 = {a.qs[4], a.qs[5], a.qs[6], a.qs[7]};
            float ad[8];
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                ad[j] = inputs[cur][a_base + 2 * j + hi].d;
            }
            #pragma unroll
            for (int rn = 0; rn < 2; ++rn) {
                const MrBlock6B32& h = weights[cur][wx * 32 + rn * 16 + (l & 15)];
                const MrI8 d0 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, av0, true, h.q[0], MrI8{}, false);
                const MrI8 d1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, av1, true, h.q[1], MrI8{}, false);
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const int wsum = h.sc0 * d0[j] + h.sc1 * d1[j];
                    total[tm][rn][j] = fmaf(h.bd * ad[j], float(wsum), total[tm][rn][j]);
                }
            }
        }
        if (b + 1 < nb) lds_barrier_mr();
    }

    #pragma unroll
    for (int tm = 0; tm < 2; ++tm) {
        #pragma unroll
        for (int rn = 0; rn < 2; ++rn) {
            const int col_r = r0 + wx * 32 + rn * 16 + (l & 15);
            if (col_r < n) {
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const int row_tok = t0 + wy * 32 + tm * 16 + 2 * j + hi;
                    if (row_tok < m) {
                        y[size_t(row_tok) * size_t(n) + size_t(col_r)] = total[tm][rn][j];
                    }
                }
            }
        }
    }
}

// Track E3b: Barrier-free 1-wave (16 rows/CTA, 32 CTAs/expert, 0 LDS) IQ4_XS fused gate+up+SiLU WMMA
// 100% 0-bit exact match with q4_b32_moe_gu_iq4xs + q4_product_pack across Tiles=1..4 (valid=5..64).
template<int Tiles>
__device__ static __forceinline__ void mr_gu_iq4xs_b32_w32_impl(
    const unsigned char* __restrict__ wg, const unsigned char* __restrict__ wu,
    const MrQ8ActBlock* __restrict__ x, float* __restrict__ out, int valid
) {
    const int N = 512, NB = 64;
    const int l = threadIdx.x, hi = l >> 4;
    const int r = blockIdx.x * 16 + (l & 15);

    MrF8 tot_g[Tiles], tot_u[Tiles];
    #pragma unroll
    for (int a = 0; a < Tiles; ++a) { tot_g[a] = MrF8{}; tot_u[a] = MrF8{}; }

    #pragma unroll 1
    for (int sb = 0; sb < 8; ++sb) {
        const unsigned char* bg = wg + (size_t(r) * 8 + sb) * 136;
        const unsigned char* bu = wu + (size_t(r) * 8 + sb) * 136;
        const uint2 hdrg = *reinterpret_cast<const uint2*>(bg);
        const uint2 hdru = *reinterpret_cast<const uint2*>(bu);
        const float bdg = mr_load_f16_scale(bg);
        const float bdu = mr_load_f16_scale(bu);
        const uint32_t shg = hdrg.x >> 16, shu = hdru.x >> 16;
        const uint32_t slg = hdrg.y, slu = hdru.y;

        #pragma unroll 1
        for (int g = 0; g < 8; ++g) {
            const int t = sb * 8 + g;
            const uint2* qgp = reinterpret_cast<const uint2*>(bg + 8 + 16 * g);
            const uint2* qup = reinterpret_cast<const uint2*>(bu + 8 + 16 * g);
            const uint2 qg01 = qgp[0], qg23 = qgp[1];
            const uint2 qu01 = qup[0], qu23 = qup[1];
            const MrI4 bvg0 = {int(mr_iq4_lookup(qg01.x)), int(mr_iq4_lookup(qg01.y)), int(mr_iq4_lookup(qg23.x)), int(mr_iq4_lookup(qg23.y))};
            const MrI4 bvg1 = {int(mr_iq4_lookup(qg01.x >> 4)), int(mr_iq4_lookup(qg01.y >> 4)), int(mr_iq4_lookup(qg23.x >> 4)), int(mr_iq4_lookup(qg23.y >> 4))};
            const MrI4 bvu0 = {int(mr_iq4_lookup(qu01.x)), int(mr_iq4_lookup(qu01.y)), int(mr_iq4_lookup(qu23.x)), int(mr_iq4_lookup(qu23.y))};
            const MrI4 bvu1 = {int(mr_iq4_lookup(qu01.x >> 4)), int(mr_iq4_lookup(qu01.y >> 4)), int(mr_iq4_lookup(qu23.x >> 4)), int(mr_iq4_lookup(qu23.y >> 4))};
            const int scg = int((slg >> (4 * g)) & 15u) + 16 * int((shg >> (2 * g)) & 3u) - 32;
            const int scu = int((slu >> (4 * g)) & 15u) + 16 * int((shu >> (2 * g)) & 3u) - 32;
            #pragma unroll
            for (int a = 0; a < Tiles; ++a) {
                const int tok = min(16 * a + (l & 15), valid - 1);
                const MrQ8ActBlock& act = x[tok * NB + t];
                const MrI4 av0 = {act.qs[0], act.qs[1], act.qs[2], act.qs[3]};
                const MrI4 av1 = {act.qs[4], act.qs[5], act.qs[6], act.qs[7]};
                MrI8 dg = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, av0, true, bvg0, MrI8{}, false);
                dg = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, av1, true, bvg1, dg, false);
                MrI8 du = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, av0, true, bvu0, MrI8{}, false);
                du = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, av1, true, bvu1, du, false);
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const float dd = __shfl(act.d, 2 * j + hi, 32);
                    tot_g[a][j] = fmaf(bdg * dd, float(scg * dg[j]), tot_g[a][j]);
                    tot_u[a][j] = fmaf(bdu * dd, float(scu * du[j]), tot_u[a][j]);
                }
            }
        }
    }

    #pragma unroll
    for (int a = 0; a < Tiles; ++a) {
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int row_tok = 16 * a + 2 * j + hi;
            if (row_tok < valid) {
                const float gv = tot_g[a][j];
                out[size_t(row_tok) * N + r] = (gv / (1.f + expf(-gv))) * tot_u[a][j];
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(32) void mr_gu_iq4xs_b32_w32(
    const unsigned char* wg, const unsigned char* wu, const MrQ8ActBlock* in, float* out,
    const int* map, int stride, int slots
) {
    const int p = blockIdx.z;
    if (p >= (map[3 * slots] & 65535)) return;
    const int d = map[p], e = d & 255, start = (d >> 8) & 65535, valid = d >> 24;
    wg += size_t(e) * stride;
    wu += size_t(e) * stride;
    in += size_t(start) * 64;
    out += size_t(start) * 512;
    if (valid > 48) mr_gu_iq4xs_b32_w32_impl<4>(wg, wu, in, out, valid);
    else if (valid > 32) mr_gu_iq4xs_b32_w32_impl<3>(wg, wu, in, out, valid);
    else if (valid > 16) mr_gu_iq4xs_b32_w32_impl<2>(wg, wu, in, out, valid);
    else mr_gu_iq4xs_b32_w32_impl<1>(wg, wu, in, out, valid);
}

#else
extern "C" __global__ void marlin_rdna3_unavailable() {}
#endif
