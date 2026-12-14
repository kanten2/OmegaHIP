#include <hip/hip_runtime.h>
#include "parallel_rms.h"
#include "pack_half.h"
#include "reference_situ.h"

// Build with -ffp-contract=off -fno-unsafe-math-optimizations to match the
// separate ordered score, mix and normalization kernels bit for bit.
// One workgroup owns a complete (query, candidate) row. History is planar
// [depth, token, column]. Scores follow the target's reversed history order.
extern "C" __global__ void batch_residual_mix(const float* current,const float* history,
        const float* queries,float* out0,float* out1,float* out2,float* out3,
        const float* scale,unsigned short* packed,int width,int depth,int stride,float divisor) {
    int token=blockIdx.x, query=blockIdx.y, count=gridDim.x, tid=threadIdx.x;
    current+=size_t(token)*width;
    history+=size_t(token)*width;
    queries+=query*stride;
    float* outputs[]={out0,out1,out2,out3};
    float* out=outputs[query]+size_t(token)*width;
    // Match residual_ordered's strided FP64 reduction exactly.
    double partial=0.;
    for(int col=tid;col<width;col+=blockDim.x)
        partial+=double(__fmul_rn(current[col],current[col]));
    for(int d=16;d;d/=2)partial+=__shfl_down(partial,d,32);
    __shared__ double waves[8];
    __shared__ float inv;
    if(tid%32==0)waves[tid/32]=partial;
    __syncthreads();
    if(tid==0){
        double sum=0.;
        for(int w=0;w<blockDim.x/32;w++)sum+=waves[w];
        inv=float(1./double(float(sqrt(double(float(sum/double(width))+1.e-6f)))));
    }
    __syncthreads();
    extern __shared__ __align__(16) float tmp[];
    float* probs=tmp+size_t(depth+1)*width;
    for(int state=0;state<=depth;state++){
        for(int col=tid;col<width;col+=blockDim.x){
            float v=state==depth ? __fmul_rn(current[col],inv) : history[size_t(depth-1-state)*count*width+col];
            tmp[state*width+col]=__fmul_rn(v,queries[col]);
        }
    }
    __syncthreads();
    if(tid<=depth){
        float sum=0.;
        const float* products=tmp+tid*width;
        #pragma unroll 4
        for(int col=0;col<width;col++)sum=__fadd_rn(sum,products[col]);
        probs[tid]=__fdiv_rn(sum,divisor);
    }
    __syncthreads();
    if(!tid){
        float peak=probs[0],sum=0.f;
        for(int i=1;i<=depth;i++)peak=fmaxf(peak,probs[i]);
        for(int i=0;i<=depth;i++){probs[i]=reference_exp(probs[i]-peak);sum=__fadd_rn(sum,probs[i]);}
        for(int i=0;i<=depth;i++)probs[i]=__fdiv_rn(probs[i],sum);
    }
    __syncthreads();
    for(int col=tid;col<width;col+=blockDim.x){
        float sum=0.f;
        for(int i=0;i<depth;i++)sum=__fadd_rn(sum,__fmul_rn(history[size_t(depth-1-i)*count*width+col],probs[i]));
        float v=__fadd_rn(sum,__fmul_rn(__fmul_rn(current[col],inv),probs[depth]));
        if(scale)tmp[col]=v;else out[col]=v;
    }
    if(scale){
        __syncthreads();
        float norm=parallel_rms_inverse(tmp,width);
        for(int col=tid;col<width;col+=blockDim.x){
            float v=__fmul_rn(__fmul_rn(tmp[col],norm),scale[col]);
            out[col]=v;
            packed[size_t(token)*width+col]=pack_half(v);
        }
    }
}
