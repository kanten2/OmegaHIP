#include "decode_step.h"
#include <hip/hip_runtime.h>

#include "attention_exp.h"

extern "C" __global__ void inkling_attention_softmax(const float* scores, float* probs,
        int first, int window, int elements DYNAMIC_STEP) {
#ifdef INKLING_GRAPH_STEP
    first = step->end;
    elements = min(first,window) * gridDim.x;
#endif
    const int h=blockIdx.x, t=blockIdx.y, heads=gridDim.x, lane=threadIdx.x;
    const int n=min(first+t,window);
    int offset=h*n;
    for (int i=0;i<t;++i) offset+=heads*min(first+i,window);
    extern __shared__ float tmp[];
    __shared__ float maximum, denominator;
    float m=0.f; // trailing sink score is zero
    for (int j=lane;j<n;j+=blockDim.x) m=fmaxf(m,scores[offset+j]);
    tmp[lane]=m;
    __syncthreads();
    if (lane==0) {
        for (int j=1;j<blockDim.x;++j) m=fmaxf(m,tmp[j]);
        maximum=m;
    }
    __syncthreads();
    for (int j=lane;j<=n;j+=blockDim.x)
        tmp[j]=softmax_exp((j==n?0.f:scores[offset+j])-maximum);
    __syncthreads();
    if (lane==0) {
        float sum=0.f;
        for (int j=0;j<=n;++j) sum=__fadd_rn(sum,tmp[j]);
        denominator=sum;
        probs[elements+t*heads+h]=__fdiv_rn(tmp[n],sum);
    }
    __syncthreads();
    for (int j=lane;j<n;j+=blockDim.x) probs[offset+j]=__fdiv_rn(tmp[j],denominator);
}
