#include <hip/hip_runtime.h>

// One block shares the normalized state across a small bank of independent queries.
// The scratch space is reused for the ordered RMS pass and then for dot products.
extern "C" __global__ void inkling_multi_query_scores(
    const float *stream, const float *snapshots, const float *queries,
    float *normalized, float *scores, int depth, int columns, int query_count,
    float divisor) {
    const int token = blockIdx.y, count = gridDim.y, state = blockIdx.x;
    const float *row = state == depth ? stream + size_t(token)*columns :
        snapshots + (size_t(depth-1-state)*count+token)*columns;
    extern __shared__ float scratch[];
    __shared__ float inverse;
    if (state == depth) {
        for (int c=threadIdx.x; c<columns; c+=blockDim.x) scratch[c]=__fmul_rn(row[c],row[c]);
        __syncthreads();
        if (!threadIdx.x) {
            double sum=0.;
            for (int c=0;c<columns;++c) sum+=double(scratch[c]);
            float mean=float(sum/double(columns));
            float root=float(sqrt(double(mean+1.e-6f)));
            inverse=float(1.0/double(root));
        }
        __syncthreads();
    }
    for (int c=threadIdx.x;c<columns;c+=blockDim.x) {
        float x=state==depth ? __fmul_rn(row[c],inverse) : row[c];
        if (state==depth) normalized[size_t(token)*columns+c]=x;
        for (int q=0;q<query_count;++q)
            scratch[c*query_count+q]=__fmul_rn(x,queries[size_t(q)*columns+c]);
    }
    __syncthreads();
    if (threadIdx.x < query_count) {
        int q=threadIdx.x;
        float sum=0;
        for (int c=0;c<columns;++c) sum=__fadd_rn(sum,scratch[c*query_count+q]);
        scores[(size_t(q)*count+token)*(depth+1)+state]=__fdiv_rn(sum,divisor);
    }
}
