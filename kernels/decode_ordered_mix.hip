#include <hip/hip_runtime.h>
#include "parallel_rms.h"
#include "reference_situ.h"

// One group owns one query. Compute all state probabilities in LDS and use
// them in the same launch; additions follow the original column/state order.
extern "C" __global__ void decode_ordered_mix(const float *current, const float *history,
        const float *queries, float *out, int width, int depth, int query_stride, float divisor) {
    const int tid = threadIdx.x, query = blockIdx.x;
    const int states = depth + 1;
    const float inv = parallel_rms_inverse(current,width);
    extern __shared__ float storage[];
    float *scores = storage + states * width;
    for (int i = tid; i < states * width; i += blockDim.x) {
        int state = i / width, c = i % width;
        float x = state == depth ? __fmul_rn(current[c],inv) : history[(depth-1-state)*width+c];
        storage[i] = __fmul_rn(x,queries[query*query_stride+c]);
    }
    __syncthreads();
    for (int state = tid; state < states; state += blockDim.x) {
        const float *products = storage + state * width;
        float total = 0.f;
        int i = 0;
        #pragma unroll 4
        for (; i+3 < width; i+=4) {
            total=__fadd_rn(total,products[i]);
            total=__fadd_rn(total,products[i+1]);
            total=__fadd_rn(total,products[i+2]);
            total=__fadd_rn(total,products[i+3]);
        }
        for (; i < width; ++i) total=__fadd_rn(total,products[i]);
        scores[state]=__fdiv_rn(total,divisor);
    }
    __syncthreads();
    if (!tid) {
        float peak=scores[0];
        for (int i=1;i<states;++i) peak=fmaxf(peak,scores[i]);
        float sum=0.f;
        for (int i=0;i<states;++i) {
            scores[i]=reference_exp(scores[i]-peak);
            sum=__fadd_rn(sum,scores[i]);
        }
        for (int i=0;i<states;++i) scores[i]=__fdiv_rn(scores[i],sum);
    }
    __syncthreads();
    for (int c=tid;c<width;c+=blockDim.x) {
        float mixed=0.f;
        for (int i=0;i<depth;++i)
            mixed=__fadd_rn(mixed,__fmul_rn(history[(depth-1-i)*width+c],scores[i]));
        out[query*width+c]=__fadd_rn(mixed,__fmul_rn(__fmul_rn(current[c],inv),scores[depth]));
    }
}

// One block per Down row. Normalize the two inputs and stage the weights
// cooperatively, then preserve the reference lane's exact FMA order.
extern "C" __global__ void decode_norm_down(const float *state, const float *message,
        const float *weight, float *rank, int width) {
    const float state_inv=parallel_rms_inverse(state,width);
    const float message_inv=parallel_rms_inverse(message,width);
    extern __shared__ float cache[];
    const int columns=2*width;
    const float *w=weight+size_t(blockIdx.x)*columns;
    for (int c=threadIdx.x;c<columns;c+=blockDim.x) {
        cache[c]=c<width ? __fmul_rn(state[c],state_inv) : __fmul_rn(message[c-width],message_inv);
        cache[columns+c]=w[c];
    }
    __syncthreads();
    if (threadIdx.x<32) {
        float sum=0.f;
        #pragma unroll 8
        for (int c=threadIdx.x;c<columns;c+=32) sum=fmaf(cache[columns+c],cache[c],sum);
        for (int delta=16;delta>=4;delta/=2) sum+=__shfl_xor(sum,delta,32);
        sum+=__shfl_xor(sum,1,32);
        sum+=__shfl_xor(sum,2,32);
        if (!threadIdx.x) rank[blockIdx.x]=sum;
    }
}
