#include <hip/hip_runtime.h>

// Q3_K FFN only. Same activation ABI as dense_pack_half in qwen38_wmma.h.
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__)
using Half16 = _Float16 __attribute__((ext_vector_type(16)));
using I8x16 = signed char __attribute__((ext_vector_type(16)));
using Acc = float __attribute__((ext_vector_type(8)));
struct Packed { Half16 a,b; };
struct alignas(8) Act { float d; int sum; int qs[8]; };

// Fold the signed 6-bit scale into the integer code. Magnitudes <=128
// are exact in FP16, and a 32-term integer dot fits in FP32.
__device__ static inline Half16 expand(const unsigned char* p, int k) {
    int g=k/2, offset=(k%2)*16;
    int lo=(p[96+k%8]>>(4*(k/8)))&15;
    int hi=(p[104+k%4]>>(2*(k/4)))&3;
    I8x16 bits, mask;
    __builtin_memcpy(&mask,p+offset,16);
    __builtin_memcpy(&bits,p+32+32*(g/4)+offset,16);
    I8x16 q=((bits>>(2*(g%4)))&3)+(((mask>>g)&1)<<2)-4;
    return __builtin_convertvector(q,Half16)*(_Float16)(lo+16*hi-32);
}

extern "C" __global__ __launch_bounds__(128) void q3k_ffn(const unsigned char* weights,const Act* x,float* out,
    int cols,int rows,const float*,int op,int m,const Packed* packed) {
    int lane=threadIdx.x%32, wave=threadIdx.x/32;
    int row=blockIdx.x*16+lane%16, start=blockIdx.y*32;
    Acc sum[2]={};
    for(int b=wave;b<cols/256;b+=4) {
        auto p=weights+(row*(cols/256)+b)*110;
        _Float16 d;
        __builtin_memcpy(&d,p+108,2);
        #pragma unroll 2
        for(int g=0;g<8;g++) {
            Half16 a=expand(p,2*g), c=expand(p,2*g+1);
            #pragma unroll
            for(int t=0;t<2;t++) {
                int token=start+t*16+lane%16;
                auto h=packed[(8*b+g)*m+token];
                Acc dot=__builtin_amdgcn_wmma_f32_16x16x16_f16_w32(h.a,a,Acc{});
                dot=__builtin_amdgcn_wmma_f32_16x16x16_f16_w32(h.b,c,dot);
                float scale=x[token*(cols/32)+8*b+g].d;
                #pragma unroll
                for(int i=0;i<8;i++)
                    sum[t][i]=fmaf(dot[i]*float(d),__shfl(scale,2*i+lane/16,32),sum[t][i]);
            }
        }
    }
    __shared__ Acc tmp[4][2][32];
    for(int t=0;t<2;t++) tmp[wave][t][lane]=sum[t];
    __syncthreads();
    if(wave<2) {
        Acc v=tmp[0][wave][lane]+tmp[1][wave][lane]+tmp[2][wave][lane]+tmp[3][wave][lane];
        for(int i=0;i<8;i++) {
            int j=(start+16*wave+2*i+lane/16)*rows+row;
            float y=v[i];
            if(op==2) y=(out[j]/(1.0f+expf(-out[j])))*y;
            out[j]=y;
        }
    }
}
#else
// Never dispatched. Keep a valid non-WMMA code object for the ISA matrix.
extern "C" __global__ void q3k_unavailable() {}
#endif
