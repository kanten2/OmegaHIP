// gfx1100 wave32. A and B are row-major with K divisible by 32.
// B holds only the current stripe. C is the full M x ldc result.
#include <hip/hip_runtime.h>
#if defined(__gfx1100__)
using H = _Float16;
using Frag = H __attribute__((ext_vector_type(16)));
using Acc = float __attribute__((ext_vector_type(8)));
using Pack = H __attribute__((ext_vector_type(8)));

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

template<int BM, int BN>
__device__ __forceinline__ void product(const uint4 *a, const uint4 *b, float *c,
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
                if(row<m && col<n) c[row*ldc+offset+col]=sum[i][j][l];
            }
}
#define TILE(M,N) extern "C" __global__ __launch_bounds__(128) void gemm_##M##x##N( \
 const uint4 *a,const uint4 *b,float *c,int m,int n,int k,int ldc,int offset) { \
 product<M,N>(a,b,c,m,n,k,ldc,offset); }
TILE(64,64)
TILE(64,128)
TILE(128,64)
TILE(128,128)

__device__ inline float scale(const unsigned char *p) {
    return float(*reinterpret_cast<const H*>(p));
}
__device__ constexpr signed char iq[16]={-127,-104,-83,-65,-49,-35,-22,-10,1,13,25,38,53,69,89,113};
// Each lane emits 8 adjacent values. GGUF blocks have 2-byte alignment.
template<int F>
__device__ __forceinline__ void expand(const unsigned char *w,Pack *dst,int k,int first,int n) {
    constexpr int size=F==8?34:F==11?110:F==12?144:F==13?176:136;
    constexpr int packs=F==8?4:32;
    int t=blockIdx.x*128+threadIdx.x;
    if(t>=n*(k/8)) return;
    int id=t+first*(k/8), pos=(id%packs)*8, g=pos/32, j=pos%32;
    auto p=w+size*(id/packs);
    float d=scale(p+(F==11?108:0)), bias=0;
    if(F==11) {
        int l=pos/16;
        d*=((p[96+l%8]>>(4*(l/8)))&15)+16*((p[104+l%4]>>(2*(l/4)))&3)-32;
    } else if(F==23) {
        d*=((p[4+g/2]>>(4*(g%2)))&15)+16*((p[2+g/4]>>(2*(g%4)))&3)-32;
    } else if(F!=8) {
        auto a=p+4;
        d*=g<4?a[g]&63:(a[g+4]&15)+16*(a[g-4]>>6);
        bias=-scale(p+2)*(g<4?a[g+4]&63:(a[g+4]>>4)+16*(a[g]>>6));
    }
    Pack v;
    #pragma unroll
    for(int i=0;i<8;i++) {
        int q;
        if(F==8) q=(signed char)p[2+j+i];
        else if(F==11) q=((p[32+32*(g/4)+j+i]>>(2*(g%4)))&3)-4*(1-((p[j+i]>>g)&1));
        else if(F==23) q=iq[(p[8+16*g+j%16+i]>>(4*(j/16)))&15];
        else {
            q=(p[size-128+32*(g/2)+j+i]>>(4*(g%2)))&15;
            if(F==13) q+=16*((p[16+j+i]>>g)&1);
        }
        v[i]=H(d*q+bias);
    }
    dst[t]=v;
}
#define EXPAND(F) extern "C" __global__ __launch_bounds__(128) void dequant_##F( \
 const unsigned char *w,Pack *dst,int k,int first,int n) {expand<F>(w,dst,k,first,n);}
EXPAND(8)
EXPAND(11)
EXPAND(12)
EXPAND(13)
EXPAND(23)
// Keep the existing Q8 activation interface, including intermediate FFN rounding.
struct alignas(8) Act { float d; int sum; signed char q[32]; };
extern "C" __global__ __launch_bounds__(128) void gemm_input(const Act *a, Pack *dst) {
    int t=blockIdx.x*128+threadIdx.x;
    Pack v;
    #pragma unroll
    for(int i=0;i<8;i++) v[i]=H(a[t/4].d*a[t/4].q[8*(t%4)+i]);
    dst[t]=v;
}
// Launched on full 512-row tiles only.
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
