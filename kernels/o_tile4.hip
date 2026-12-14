#include "q8_dot.h"

// Same launch ABI as the fused tile4 kernel. O uses a single weight matrix.
extern "C" __global__ void inkling_o_tile4(
        const Q8Block *weights, const Q8Block *, const Q8Block *input,
        float *out, int blocks, int rows, int, int tokens) {
    const int row = (blockIdx.x * blockDim.x + threadIdx.x) / 8;
    if (row >= rows) return;
    const int lane = threadIdx.x % 8;
    const int first = blockIdx.y * 4;
    float sum[4] = {};
    for (int b=0; b<blocks; ++b) {
        const Q8Block &w = weights[row*blocks+b];
        const float scale = __half2float(w.scale);
        int codes[4];
        #pragma unroll
        for (int k=0; k<4; ++k) codes[k]=w.codes[4*lane+k];
        #pragma unroll
        for (int t=0; t<4; ++t) {
            if (first+t >= tokens) continue;
            const Q8Block &x=input[(first+t)*blocks+b];
            int dot=0;
            #pragma unroll
            for (int k=0; k<4; ++k) dot+=codes[k]*x.codes[4*lane+k];
            sum[t]=fmaf(scale*__half2float(x.scale),float(dot),sum[t]);
        }
    }
    #pragma unroll
    for (int t=0; t<4; ++t) {
        if (first+t >= tokens) continue;
        float value=reduce(sum[t]);
        if (!lane) out[(first+t)*rows+row]=value;
    }
}
