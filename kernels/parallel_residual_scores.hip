#include <hip/hip_runtime.h>

// Launched with 256 threads on wave32. One block owns a (token, state) pair.
template<class T>
__device__ T wave_sum(T value) {
    for (int offset=16; offset; offset/=2)
        value += __shfl_down(value,offset,32);
    return value;
}

template<bool ordered>
__device__ void residual_scores(const float *stream,const float *history,const float *queries,
        float *normalized,float *scores,int depth,int columns,int queries_count,float divisor) {
    const unsigned token=blockIdx.y,state=blockIdx.x,count=gridDim.y;
    const size_t index=state==depth ? token : size_t(depth-1-state)*count+token;
    const float *row=(state==depth ? stream : history)+index*columns;
    const unsigned tid=threadIdx.x,wave=tid/32,lane=tid%32;
    __shared__ double wave_values[8];
    __shared__ float inverse;
    extern __shared__ float products[];
    if (state==depth) {
        double partial=0.;
        for (int c=tid;c<columns;c+=blockDim.x) partial+=double(__fmul_rn(row[c],row[c]));
        partial=wave_sum(partial);
        if (!lane) wave_values[wave]=partial;
        __syncthreads();
        if (!tid) {
            double sum=0.;
            for (int w=0;w<8;++w) sum+=wave_values[w];
            float mean=float(sum/double(columns));
            inverse=float(1./double(float(sqrt(double(mean+1.e-6f)))));
        }
        __syncthreads();
    }
    for (int q=0;q<queries_count;++q) {
        float partial=0;
        for (int c=tid;c<columns;c+=blockDim.x) {
            float x=state==depth ? __fmul_rn(row[c],inverse) : row[c];
            if (!q && state==depth) normalized[size_t(token)*columns+c]=x;
            float product=__fmul_rn(x,queries[size_t(q)*columns+c]);
            if constexpr (ordered) products[size_t(c)*queries_count+q]=product;
            else partial=__fadd_rn(partial,product);
        }
        if constexpr (!ordered) {
            partial=wave_sum(partial);
            if (!lane) wave_values[wave]=partial;
            __syncthreads();
            if (!wave) {
                float total=wave_sum(lane<8 ? float(wave_values[lane]) : 0.f);
                if (!lane) scores[(size_t(q)*count+token)*(depth+1)+state]=__fdiv_rn(total,divisor);
            }
            __syncthreads();
        }
    }
    if constexpr (ordered) {
        __syncthreads();
        for(int q=tid;q<queries_count;q+=blockDim.x) {
            float sum=0.f;
            for(int c=0;c<columns;++c) sum=__fadd_rn(sum,products[size_t(c)*queries_count+q]);
            scores[(size_t(q)*count+token)*(depth+1)+state]=__fdiv_rn(sum,divisor);
        }
    }
}

#define SCORE_KERNEL(name,ordered) \
extern "C" __global__ void name(const float *x,const float *history,const float *q, \
        float *normalized,float *scores,int depth,int columns,int n,float divisor) { \
    residual_scores<ordered>(x,history,q,normalized,scores,depth,columns,n,divisor); \
}
SCORE_KERNEL(residual_tree,false)
SCORE_KERNEL(residual_ordered,true)
