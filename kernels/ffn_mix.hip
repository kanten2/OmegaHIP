#include <hip/hip_runtime.h>
#include "ordered_rms.h"
#include "reference_situ.h"

// Snapshots use [depth, token, column] layout; score order matches Rust's reversed history.
extern "C" __global__ void ffn_mix_scores(const float *stream, const float *snapshots,
        const float *query, float *normalized, float *scores, int depth) {
    const int token=blockIdx.y, state=blockIdx.x, count=gridDim.y;
    const float *row = state==depth ? stream+token*2304 :
        snapshots+((depth-1-state)*count+token)*2304;
    const float inverse = state==depth ? ordered_rms_inverse(row) : 1.f;
    __shared__ float products[2304];
    for (int i=threadIdx.x;i<2304;i+=blockDim.x) {
        float x=row[i]*inverse;
        if (state==depth) normalized[token*2304+i]=x;
        products[i]=x*query[i];
    }
    __syncthreads();
    if (!threadIdx.x) {
        float total=0;
        for (int i=0;i<2304;++i) total=__fadd_rn(total,products[i]);
        scores[token*(depth+1)+state]=__fdiv_rn(total,48.f);
    }
}

extern "C" __global__ void ffn_mix_rows(const float *current,const float *snapshots,
        const float *scores,float *mixed,int depth) {
    const int token=blockIdx.x,count=gridDim.x;
    const float *row=scores+token*(depth+1);
    extern __shared__ float probs[];
    if (!threadIdx.x) {
        float maximum=row[0];
        for(int i=1;i<=depth;++i) maximum=fmaxf(maximum,row[i]);
        float sum=0;
        for(int i=0;i<=depth;++i) {probs[i]=reference_exp(row[i]-maximum);sum+=probs[i];}
        for(int i=0;i<=depth;++i) probs[i]=__fdiv_rn(probs[i],sum);
    }
    __syncthreads();
    for(int col=threadIdx.x;col<2304;col+=blockDim.x) {
        float sum=0;
        for(int i=0;i<depth;++i)
            sum=__fadd_rn(sum,__fmul_rn(snapshots[((depth-1-i)*count+token)*2304+col],probs[i]));
        mixed[token*2304+col]=__fadd_rn(sum,__fmul_rn(current[token*2304+col],probs[depth]));
    }
}
