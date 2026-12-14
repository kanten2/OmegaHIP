#include "decode_step.h"
#include "q8_dot.h"
#include "pack_half.h"

// Width-one Q8_0 activation. The launch uses one wave32 per quantization block.
extern "C" __global__ void decode_pack_input(const float *x, Q8Block *out) {
    const int lane = threadIdx.x;
    const float v = x[blockIdx.x*32+lane];
    float peak = fabsf(v);
    for (int d=16; d; d/=2) peak=fmaxf(peak,__shfl_xor(peak,d,32));
    const float inv=peak==0.f ? 0.f : float(127.0/double(peak));
    if (!lane) out[blockIdx.x].scale=__float2half_rn(float(double(peak)/127.0));
    out[blockIdx.x].codes[lane]=(signed char)__float2int_rn(v*inv);
}

// Each workgroup finishes a K or V head. Seeds are newest first, K then V.
#ifdef INKLING_BATCH_KV
extern "C" __global__ void decode_batch_swa_kv(const float *raw,const float *committed,
        const float *kw,const float *vw,float *kv,int base,int width,float clip,const float *dynamic) {
    const int token = blockIdx.z;
    const int pos = base + token, count = min(pos, 3);
    raw += size_t(token) * 2 * width;
    kv += size_t(token) * 2 * width;
    if (dynamic) dynamic += size_t(token) * 2 * gridDim.x * 4;
#else
extern "C" __global__ void decode_append_swa_kv(const float *raw,const float *seed,
        const float *kw,const float *vw,float *kv,int count,int width,float clip,float *ring,int pos,const float *dynamic DYNAMIC_STEP) {
#ifdef INKLING_GRAPH_STEP
    pos = step->end - 1;
    count = min(pos, 3);
    kv += size_t(pos) * 2 * width;
#endif
#endif
    const int lane=threadIdx.x, head_width=blockDim.x;
    const int col=blockIdx.x*head_width+lane;
    const int channel=blockIdx.y;
    const float *weights=(channel ? vw : kw)+4*col;
    const float x=raw[channel*width+col];
    float sum=__fadd_rn(0.f,__fmul_rn(x,weights[3]));
#ifdef INKLING_BATCH_KV
    float previous[3];
#endif
    for(int lag=0;lag<count;++lag) {
        const int index=(channel*4+((pos+3-lag)&3))*width+col;
#ifdef INKLING_BATCH_KV
        const float prev = lag < token ? raw[channel*width+col-(lag+1)*2*width] : committed[index];
        previous[lag]=prev;
#else
        const float prev=seed ? seed[(channel*count+lag)*width+col] : ring[index];
        if(ring && seed) ring[index]=prev;
#endif
        sum=__fadd_rn(sum,__fmul_rn(prev,weights[2-lag]));
    }
    if(dynamic) {
        const float *coeff=dynamic+(channel*gridDim.x+blockIdx.x)*4;
        sum=__fadd_rn(sum,__fmul_rn(x,coeff[0]));
        for(int lag=0;lag<count;++lag){
#ifdef INKLING_BATCH_KV
            const float prev=previous[lag];
#else
            const int index=(channel*4+((pos+3-lag)&3))*width+col;
            const float prev=seed ? seed[(channel*count+lag)*width+col] : ring[index];
#endif
            sum=__fadd_rn(sum,__fmul_rn(prev,coeff[lag+1]));
        }
    }
#ifndef INKLING_BATCH_KV
    if(ring) ring[(channel*4+(pos&3))*width+col]=x;
#endif
    const float v=__fmul_rn(__fadd_rn(x,sum),dynamic ? (1.f/3.f) : 0.4472135901451111f);
    extern __shared__ float squares[];
    __shared__ float scale;
    squares[lane]=__fmul_rn(v,v);
    __syncthreads();
    if (!lane) {
        if(channel) {
            double total=0.;
            for(int j=0;j<head_width;++j) total+=squares[j];
            const float root=float(sqrt(double(float(total/double(head_width))+1.e-6f)));
            scale=float(1./double(root));
        } else {
            float total=0.f;
            for(int j=0;j<head_width;++j) total=__fadd_rn(total,squares[j]);
            scale=fminf(1.f,float(double(clip)/double(float(sqrt(double(total)))+1.e-6f)));
        }
    }
    __syncthreads();
    kv[channel*width+col]=__half2float(__ushort_as_half(pack_half(__fmul_rn(v,scale))));
}
