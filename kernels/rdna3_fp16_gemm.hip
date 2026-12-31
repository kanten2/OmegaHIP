// gfx1100 wave32. A and B are row-major with K divisible by 32.
// B holds only the current stripe. C is the full M x ldc result.
// Phase 18-A: fused residual-add / SwiGLU epilogues, vectorized 32-bit dequant, Q6_K support.
#include <hip/hip_runtime.h>
#include <math.h>
#include <stdint.h>
#if defined(__gfx1100__)
using H = _Float16;
using Frag = H __attribute__((ext_vector_type(16)));
using Acc = float __attribute__((ext_vector_type(8)));
using Pack = H __attribute__((ext_vector_type(8)));

__device__ static __forceinline__ uint32_t load_u32_u8(const unsigned char *p) {
    uint32_t v;
    __builtin_memcpy(&v, p, sizeof(v));
    return v;
}

__device__ inline int slot(int row, int part) {
    return row*4 + (part ^ ((row >> 1)&3));
}
__device__ inline Frag fragment(const uint4 *lds, int row, int step) {
    Frag v;
    uint4 *p = reinterpret_cast<uint4*>(&v);
    p[0] = lds[slot(row,2*step)];
    p[1] = lds[slot(row,2*step+1)];
    return v;
}

// OP=0: C = acc, OP=1: C = res + acc, OP=2: C = silu(C) * acc, OP=3: out_f16 = H(silu(res) * acc)
template<int BM, int BN, int OP>
__device__ __forceinline__ void product(const uint4 *a, const uint4 *b, float *c,
                                        const float *res, H *out_f16,
                                        int m, int n, int k, int ldc, int offset) {
    constexpr int size=(BM+BN)*4, count=size/128, R=BM/32, S=BN/32;
    __shared__ uint4 buf[2][size];
    const int tid=threadIdx.x, lane=tid%32, wave=tid/32;
    const int x=blockIdx.x*BN, y=blockIdx.y*BM;
    const int r=(wave/2)*R*16, s=(wave%2)*S*16;
    Acc sum[R][S]={};
    uint4 next[count];
    // Prefetch one K slice ahead. Alternate LDS halves at each barrier.
    for (int z=0;z<=k;z+=32) {
        if(z<k) {
            #pragma unroll
            for(int i=0;i<count;i++) {
                int row=i*32+tid/4, part=z/8+tid%4;
                if(i<BM/32)
                    next[i]=y+row<m?a[(y+row)*(k/8)+part]:uint4{};
                else
                    next[i]=x+row-BM<n?b[(x+row-BM)*(k/8)+part]:uint4{};
            }
        }
        if(z) {
            auto p=buf[1-((z/32)&1)];
            #pragma unroll
            for(int h=0;h<2;h++) {
                Frag w[S];
                #pragma unroll
                for(int j=0;j<S;j++) w[j]=fragment(p,BM+s+16*j+lane%16,h);
                #pragma unroll
                for(int i=0;i<R;i++) {
                    Frag v=fragment(p,r+16*i+lane%16,h);
                    #pragma unroll
                    for(int j=0;j<S;j++)
                        sum[i][j]=__builtin_amdgcn_wmma_f32_16x16x16_f16_w32(v,w[j],sum[i][j]);
                }
            }
        }
        if(z<k) {
            #pragma unroll
            for(int i=0;i<count;i++) buf[(z/32)&1][slot(i*32+tid/4,tid%4)]=next[i];
            __syncthreads();
        }
    }
    #pragma unroll
    for(int i=0;i<R;i++)
        #pragma unroll
        for(int j=0;j<S;j++)
            #pragma unroll
            for(int l=0;l<8;l++) {
                int row=y+r+i*16+2*l+lane/16, col=x+s+j*16+lane%16;
                if(row<m && col<n) {
                    const size_t idx = size_t(row)*size_t(ldc)+size_t(offset+col);
                    const float val = sum[i][j][l];
                    if constexpr (OP == 0) {
                        c[idx] = val;
                    } else if constexpr (OP == 1) {
                        c[idx] = res[idx] + val;
                    } else if constexpr (OP == 2) {
                        const float g = c[idx];
                        c[idx] = (g / (1.0f + expf(-g))) * val;
                    } else {
                        const float g = res[idx];
                        out_f16[idx] = H((g / (1.0f + expf(-g))) * val);
                    }
                }
            }
}
#define TILE_ALL(M,N) \
 extern "C" __global__ __launch_bounds__(128) void gemm_##M##x##N( \
  const uint4 *a,const uint4 *b,float *c,int m,int n,int k,int ldc,int offset) { \
  product<M,N,0>(a,b,c,nullptr,nullptr,m,n,k,ldc,offset); } \
 extern "C" __global__ __launch_bounds__(128) void gemm_##M##x##N##_res( \
  const uint4 *a,const uint4 *b,float *c,const float *res,int m,int n,int k,int ldc,int offset) { \
  product<M,N,1>(a,b,c,res,nullptr,m,n,k,ldc,offset); } \
 extern "C" __global__ __launch_bounds__(128) void gemm_##M##x##N##_swiglu( \
  const uint4 *a,const uint4 *b,float *c,int m,int n,int k,int ldc,int offset) { \
  product<M,N,2>(a,b,c,nullptr,nullptr,m,n,k,ldc,offset); } \
 extern "C" __global__ __launch_bounds__(128) void gemm_##M##x##N##_swiglu_f16( \
  const uint4 *a,const uint4 *b,const float *gate,H *out_f16,int m,int n,int k,int ldc,int offset) { \
  product<M,N,3>(a,b,nullptr,gate,out_f16,m,n,k,ldc,offset); }

TILE_ALL(64,64)
TILE_ALL(64,128)
TILE_ALL(128,128)

__device__ inline float scale(const unsigned char *p) {
    uint16_t bits;
    __builtin_memcpy(&bits, p, sizeof(bits));
    H h;
    __builtin_memcpy(&h, &bits, sizeof(h));
    return float(h);
}
__device__ constexpr signed char iq[16]={-127,-104,-83,-65,-49,-35,-22,-10,1,13,25,38,53,69,89,113};
// Each lane emits 8 adjacent values. Vectorized 32-bit loads preserve bit-exact FP16 output.
template<int F>
__device__ __forceinline__ void expand(const unsigned char *w,Pack *dst,int k,int first,int n) {
    constexpr int size=F==8?34:F==11?110:F==12?144:F==13?176:F==14?210:136;
    constexpr int packs=F==8?4:32;
    int t=blockIdx.x*128+threadIdx.x;
    if(t>=n*(k/8)) return;
    int id=t+first*(k/8), pos=(id%packs)*8, g=pos/32, j=pos%32;
    auto p=w+size_t(size)*size_t(id/packs);
    if constexpr (F == 14) {
        // Q6_K: 210 B per 256 elements (ql[128], qh[64], scales[16], d_f16[2])
        const float d = scale(p + 208);
        const int half_n = pos >> 7;          // 0 or 1
        const int rem = pos & 127;            // 0..120
        const int quad = rem >> 5;            // 0..3
        const int l = rem & 31;               // 0, 8, 16, 24
        const int sc = int(static_cast<signed char>(p[192 + (pos >> 4)]));
        const float ds = d * float(sc);
        const uint32_t ql0 = load_u32_u8(p + 64 * half_n + (quad & 1) * 32 + l);
        const uint32_t ql1 = load_u32_u8(p + 64 * half_n + (quad & 1) * 32 + l + 4);
        const uint32_t qh0 = load_u32_u8(p + 128 + 32 * half_n + l);
        const uint32_t qh1 = load_u32_u8(p + 128 + 32 * half_n + l + 4);
        const int ql_sh = (quad >> 1) * 4;
        const int qh_sh = quad * 2;
        Pack v;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            int qlo = int(((ql0 >> (8 * i)) >> ql_sh) & 15u);
            int qhi = int(((qh0 >> (8 * i)) >> qh_sh) & 3u);
            v[i] = H(ds * float((qlo | (qhi << 4)) - 32));
        }
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            int qlo = int(((ql1 >> (8 * i)) >> ql_sh) & 15u);
            int qhi = int(((qh1 >> (8 * i)) >> qh_sh) & 3u);
            v[4 + i] = H(ds * float((qlo | (qhi << 4)) - 32));
        }
        dst[t] = v;
        return;
    }
    float d=scale(p+(F==11?108:0)), bias=0;
    if constexpr (F==11) {
        int l=pos/16;
        d*=((p[96+l%8]>>(4*(l/8)))&15)+16*((p[104+l%4]>>(2*(l/4)))&3)-32;
    } else if constexpr (F==23) {
        d*=((p[4+g/2]>>(4*(g%2)))&15)+16*((p[2+g/4]>>(2*(g%4)))&3)-32;
    } else if constexpr (F!=8) {
        auto a=p+4;
        d*=g<4?a[g]&63:(a[g+4]&15)+16*(a[g-4]>>6);
        bias=-scale(p+2)*(g<4?a[g+4]&63:(a[g+4]>>4)+16*(a[g]>>6));
    }
    Pack v;
    if constexpr (F == 8) {
        const uint32_t w0 = load_u32_u8(p + 2 + j);
        const uint32_t w1 = load_u32_u8(p + 6 + j);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            v[i]     = H(d * float(static_cast<signed char>((w0 >> (8 * i)) & 0xffu)));
            v[4 + i] = H(d * float(static_cast<signed char>((w1 >> (8 * i)) & 0xffu)));
        }
    } else if constexpr (F == 11) {
        const uint32_t qs0 = load_u32_u8(p + 32 + 32 * (g / 4) + j);
        const uint32_t qs1 = load_u32_u8(p + 36 + 32 * (g / 4) + j);
        const uint32_t hm0 = load_u32_u8(p + j);
        const uint32_t hm1 = load_u32_u8(p + 4 + j);
        const int sh = 2 * (g & 3);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            int q0 = int(((qs0 >> (8 * i)) >> sh) & 3u) - 4 * (1 - int(((hm0 >> (8 * i)) >> g) & 1u));
            int q1 = int(((qs1 >> (8 * i)) >> sh) & 3u) - 4 * (1 - int(((hm1 >> (8 * i)) >> g) & 1u));
            v[i]     = H(d * float(q0));
            v[4 + i] = H(d * float(q1));
        }
    } else if constexpr (F == 23) {
        const uint32_t w0 = load_u32_u8(p + 8 + 16 * g + (j & 15));
        const uint32_t w1 = load_u32_u8(p + 12 + 16 * g + (j & 15));
        const int sh = 4 * (j >> 4);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            v[i]     = H(d * float(iq[((w0 >> (8 * i)) >> sh) & 15u]));
            v[4 + i] = H(d * float(iq[((w1 >> (8 * i)) >> sh) & 15u]));
        }
    } else if constexpr (F == 12) {
        const uint32_t w0 = load_u32_u8(p + 16 + 32 * (g / 2) + j);
        const uint32_t w1 = load_u32_u8(p + 20 + 32 * (g / 2) + j);
        const int sh = 4 * (g & 1);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            v[i]     = H(d * float(((w0 >> (8 * i)) >> sh) & 15u) + bias);
            v[4 + i] = H(d * float(((w1 >> (8 * i)) >> sh) & 15u) + bias);
        }
    } else {
        // F == 13 (Q5_K)
        const uint32_t qs0 = load_u32_u8(p + 48 + 32 * (g / 2) + j);
        const uint32_t qs1 = load_u32_u8(p + 52 + 32 * (g / 2) + j);
        const uint32_t qh0 = load_u32_u8(p + 16 + j);
        const uint32_t qh1 = load_u32_u8(p + 20 + j);
        const int sh = 4 * (g & 1);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            int q0 = int(((qs0 >> (8 * i)) >> sh) & 15u) + 16 * int(((qh0 >> (8 * i)) >> g) & 1u);
            int q1 = int(((qs1 >> (8 * i)) >> sh) & 15u) + 16 * int(((qh1 >> (8 * i)) >> g) & 1u);
            v[i]     = H(d * float(q0) + bias);
            v[4 + i] = H(d * float(q1) + bias);
        }
    }
    dst[t]=v;
}
#define EXPAND(F) extern "C" __global__ __launch_bounds__(128) void dequant_##F( \
 const unsigned char *w,Pack *dst,int k,int first,int n) {expand<F>(w,dst,k,first,n);}
EXPAND(8)
EXPAND(11)
EXPAND(12)
EXPAND(13)
EXPAND(14)
EXPAND(23)

// Keep the existing Q8 activation interface, including intermediate FFN rounding.
struct alignas(8) Act { float d; int sum; signed char q[32]; };
extern "C" __global__ __launch_bounds__(128) void gemm_input(const Act *a, Pack *dst, int total_packs) {
    int t=blockIdx.x*128+threadIdx.x;
    if (t >= total_packs) return;
    const Act& blk = a[t >> 2];
    const int base = (t & 3) << 3;
    const float d = blk.d;
    Pack v;
    #pragma unroll
    for(int i=0;i<8;i++) v[i]=H(d*float(blk.q[base+i]));
    dst[t]=v;
}

extern "C" __global__ __launch_bounds__(128) void gemm_finish(float *dst,const float *src,const float *res) {
    int i=blockIdx.x*128+threadIdx.x;
    if(res) dst[i]=res[i]+src[i];
    else {
        float g=dst[i];
        dst[i]=(g/(1.0f+expf(-g)))*src[i];
    }
}
#else
extern "C" __global__ void rdna3_gemm_unavailable() {}
#endif
