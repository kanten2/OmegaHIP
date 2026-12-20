// Qwen4-only helpers. The matrix product and Q8_0 decoder live in rdna3_fp16_gemm.
#include <hip/hip_runtime.h>
#if defined(__gfx1100__)
using H = _Float16;
using Pack = H __attribute__((ext_vector_type(8)));
extern "C" __global__ __launch_bounds__(128) void dequant_14(
        const unsigned char *w, Pack *dst, int k, int first, int n) {
    int t=blockIdx.x*128+threadIdx.x;
    if(t>=n*(k/8)) return;
    const unsigned char *p=w+210*((t+first*(k/8))/32);
    int pos=(t%32)*8, half_id=pos/128, group=(pos%128)/32, lane=pos%32;
    float d=float(*reinterpret_cast<const H*>(p+208)) * int((signed char)p[192+pos/16]);
    Pack v;
    #pragma unroll
    for(int i=0;i<8;i++) {
        int lo=(p[64*half_id+32*(group%2)+lane+i]>>(4*(group/2)))&15;
        int hi=(p[128+32*half_id+lane+i]>>(2*group))&3;
        v[i]=H(d*(lo+16*hi-32));
    }
    dst[t]=v;
}
// Preserve HC's split layout: all low-rank rows, then all injection gates.
extern "C" __global__ void hc_finish(const float *src,float *low,int rank,int hc,int m){
    int i=blockIdx.x*128+threadIdx.x;
    if(i>=m*(rank+hc))return;
    int row=i/(rank+hc),col=i%(rank+hc);
    float x=src[i]/hc;
    low[col<rank?row*rank+col:m*rank+row*hc+col-rank]=(col<rank?x:2.f)/(1.f+expf(-x));
}
#else
extern "C" __global__ void q4_gemm_unavailable(){}
#endif
