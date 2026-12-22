// gfx1100/1101/1102: each wave owns 16 rows and two/four tiles of 16 tokens.
// Phase K1: Direct 245 TOPS INT8 WMMA (wmma_i32_16x16x16_iu8) without FP16 conversion.
// Bit-exact (max_abs = 0.0) with previous FP16 integer-dot WMMA and preserves 4-wave K reduction order.
namespace q38 {
using I4 = int __attribute__((ext_vector_type(4)));
using I8 = int __attribute__((ext_vector_type(8)));
using Vec = float __attribute__((ext_vector_type(8)));
struct Group { I4 a, b; float d, offset; };

template<int F>
__device__ __forceinline__ Group expand(const uint8_t* p, int g) {
    I4 a, b;
    float d, offset = 0;
    if constexpr (F == 23) {
        const int lo = (p[4 + g / 2] >> (4 * (g & 1))) & 15;
        const int hi = (p[2 + g / 4] >> (2 * (g & 3))) & 3;
        d = load_f16_align2(p) * (lo + 16 * hi - 32);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            uint32_t packed = load_u32_unaligned(p + 8 + 16 * g + 4 * i);
            a[i] = int(iq4_lookup(packed));
            b[i] = int(iq4_lookup(packed >> 4));
        }
    } else {
        const auto* s = p + 4;
        d = load_f16_align2(p) * (g < 4 ? s[g] & 63 : (s[g + 4] & 15) | ((s[g - 4] >> 6) << 4));
        offset = load_f16_align2(p + 2) * (g < 4 ? s[g + 4] & 63 : (s[g + 4] >> 4) | ((s[g] >> 6) << 4));
        const auto* q = p + 16 + (F == 13 ? 32 : 0) + 32 * (g / 2);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            uint32_t qa = (load_u32_unaligned(q + 4 * i) >> (4 * (g & 1))) & 0x0f0f0f0fu;
            uint32_t qb = (load_u32_unaligned(q + 16 + 4 * i) >> (4 * (g & 1))) & 0x0f0f0f0fu;
            if constexpr (F == 13) {
                qa |= ((load_u32_unaligned(p + 16 + 4 * i) >> g) & 0x01010101u) << 4;
                qb |= ((load_u32_unaligned(p + 32 + 4 * i) >> g) & 0x01010101u) << 4;
            }
            a[i] = int(qa);
            b[i] = int(qb);
        }
    }
    return { a, b, d, offset };
}

// One transpose per activation block (40 B vs 64 B FP16, zero int8->FP16 conversion).
// Group the same K block across adjacent tokens for contiguous wave loads.
struct Expanded {
    I4 a, b;
    float d;
    int sum_qs;
};
extern "C" __global__ void dense_pack_half(const Q8ActBlock* src, Expanded* dst, int blocks, int m) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= m * blocks) return;
    const Q8ActBlock s = src[i];
    const I4 a = { s.qs[0], s.qs[1], s.qs[2], s.qs[3] };
    const I4 b = { s.qs[4], s.qs[5], s.qs[6], s.qs[7] };
    dst[(i % blocks) * m + i / blocks] = { a, b, s.d, s.sum_qs };
}

template<int F, bool packed = false, int tiles = 2>
__device__ __forceinline__ void project(const uint8_t* w, const Q8ActBlock* x, float* out,
    int cols, int rows, const float* residual, int op, int m, const Expanded* half_x = nullptr) {
    constexpr int stride = F == 23 ? 136 : F == 12 ? 144 : 176;
    constexpr bool b_signed = (F == 23);
    const int lane = threadIdx.x % 32, wave = threadIdx.x / 32;
    const int row = blockIdx.x * 16 + lane % 16, start = blockIdx.y * (16 * tiles);
    Vec sum[tiles] = {};
    for (int block = wave; block < cols / 256; block += 4) {
        const auto* p = w + (row * (cols / 256) + block) * stride;
        #pragma unroll 2
        for (int g = 0; g < 8; g++) {
            const Group v = expand<F>(p, g);
            #pragma unroll
            for (int t = 0; t < tiles; t++) {
                const int tok = min(start + t * 16 + lane % 16, m - 1);
                I4 ha, hb;
                float xd;
                int xsum;
                if constexpr (packed) {
                    const Expanded h = half_x[(block * 8 + g) * m + tok];
                    ha = h.a; hb = h.b; xd = h.d; xsum = h.sum_qs;
                } else {
                    const auto& src = x[tok * (cols / 32) + block * 8 + g];
                    ha = { src.qs[0], src.qs[1], src.qs[2], src.qs[3] };
                    hb = { src.qs[4], src.qs[5], src.qs[6], src.qs[7] };
                    xd = src.d; xsum = src.sum_qs;
                }
                I8 dot = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, ha, b_signed, v.a, I8{}, false);
                dot    = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, hb, b_signed, v.b, dot, false);
                #pragma unroll
                for (int i = 0; i < 8; i++) {
                    int j = 2 * i + lane / 16;
                    float z = float(dot[i]) * v.d;
                    if constexpr (F != 23) z -= v.offset * float(__shfl(xsum, j, 32));
                    sum[t][i] = fmaf(z, __shfl(xd, j, 32), sum[t][i]);
                }
            }
        }
    }
    __shared__ Vec partial[4][tiles][32];
    #pragma unroll
    for (int t = 0; t < tiles; t++) partial[wave][t][lane] = sum[t];
    __syncthreads();
    if (wave < tiles) {
        Vec v = partial[0][wave][lane] + partial[1][wave][lane] + partial[2][wave][lane] + partial[3][wave][lane];
        for (int i = 0; i < 8; i++) {
            int token = start + 16 * wave + 2 * i + lane / 16;
            if (token < m) dense_store(out, token * rows + row, v[i], residual, op);
        }
    }
}
}
#define Q38_WMMA(F) \
extern "C" __global__ DENSE_BLOCK_LIMIT void dense_wmma_##F(const uint8_t* w,const Q8ActBlock* x,float* out, \
        int cols,int rows,const float* residual,int op,int m) { \
    q38::project<F>(w,x,out,cols,rows,residual,op,m); \
}
Q38_WMMA(12)
Q38_WMMA(13)
Q38_WMMA(23)
#undef Q38_WMMA

#define Q38_WMMA(F) \
extern "C" __global__ DENSE_BLOCK_LIMIT void dense_half_##F(const uint8_t* w,const Q8ActBlock* x,float* out, \
        int cols,int rows,const float* residual,int op,int m,const q38::Expanded* expanded) { \
    q38::project<F,true>(w,x,out,cols,rows,residual,op,m,expanded); \
}
Q38_WMMA(12)
Q38_WMMA(13)
Q38_WMMA(23)
#undef Q38_WMMA


#if defined(__gfx1100__)
// Full 64-token chunks only. Reuse each expanded group across four
// tiles without changing the four-way K partition or reduction order.
#define DENSE_WIDE(F) \
extern "C" __global__ __launch_bounds__(128) void dense_wide_##F(const uint8_t* w,const Q8ActBlock* x,float* out, \
        int cols,int rows,const float* residual,int op,int m,const q38::Expanded* expanded) { \
    q38::project<F,true,4>(w,x,out,cols,rows,residual,op,m,expanded); \
}
DENSE_WIDE(12)
DENSE_WIDE(13)
DENSE_WIDE(23)
#undef DENSE_WIDE
#endif
