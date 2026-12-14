#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include "attention_exp.h"

// One query/head per block. Each wave cooperates on one key, retaining
// unnormalized scores in LDS for probability rounding after the final tile.
extern "C" __global__ void inkling_online_attention(const float* keys, const float* queries,
    const float* table, const float* params, const float* values, float* output,
    int extent, int first, int window, int stride, int channels, int group_size, float scale) {
    const int h=blockIdx.x, t=blockIdx.y, heads=gridDim.x, tid=threadIdx.x;
    const int lane=tid%32, wave=tid/32, waves=blockDim.x/32;
    const int end=first+t, n=min(end,window);
    const float* q=queries+(t*heads+h)*channels;
    const int kv=(h/group_size)*channels;
    const float* rel=params+t*heads*17+h*16;
    const float sink=params[t*heads*17+16*heads+h];
    extern __shared__ float scores[];
    __shared__ float maximum, denominator, tile_max[4];
    if (!tid) {maximum=0.f; denominator=1.f;} // trailing sink with score zero
    __syncthreads();
    for (int start=0; start<n; start+=blockDim.x) {
        const int stop=min(n,start+int(blockDim.x));
        float m=-INFINITY;
        for (int j=start+wave; j<stop; j+=waves) {
            const float* k=keys+(end-n+j)*stride+kv;
            float dot=0.f;
            for (int c=lane;c<channels;c+=32) dot=__fadd_rn(dot,__fmul_rn(q[c],k[c]));
            for (int delta=16;delta;delta/=2) dot+=__shfl_down(dot,delta,32);
            if (!lane) {
                float bias=0.f;
                int dist=n-1-j;
                if(dist<extent) for(int c=0;c<16;++c) bias=__fadd_rn(bias,__fmul_rn(rel[c],table[dist*16+c]));
                scores[j]=__fadd_rn(__fmul_rn(dot,scale),__fadd_rn(bias,-sink));
                m=fmaxf(m,scores[j]);
            }
        }
        if (!lane) tile_max[wave]=m;
        __syncthreads();
        if (!tid) {
            float next=maximum;
            for(int w=0;w<waves;++w) next=fmaxf(next,tile_max[w]);
            denominator*=softmax_exp(maximum-next);
            maximum=next;
        }
        __syncthreads();
        float sum=start+tid<stop ? softmax_exp(scores[start+tid]-maximum) : 0.f;
        for(int delta=16;delta;delta/=2) sum+=__shfl_down(sum,delta,32);
        if(!lane) tile_max[wave]=sum;
        __syncthreads();
        if(!tid) for(int w=0;w<waves;++w) denominator+=tile_max[w];
        __syncthreads();
    }
    for(int j=tid;j<n;j+=blockDim.x)
        scores[j]=__half2float(__float2half_rn(__fdiv_rn(softmax_exp(scores[j]-maximum),denominator)));
    __syncthreads();
    for(int c=tid;c<channels;c+=blockDim.x) {
        const float* v=values+(end-n)*stride+kv+c;
        float sum=0.f;
        for(int j=0;j<n;++j) sum+=__half2float(__float2half_rn(scores[j]*v[j*stride]));
        output[(t*heads+h)*channels+c]=sum;
    }
}
