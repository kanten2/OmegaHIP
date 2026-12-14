#pragma once
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

// Eight lanes reproduce the Haswell ggml Q8_0 accumulator and reduction order.
struct Q8Block {
    __half scale;
    signed char codes[32];
};
static_assert(sizeof(Q8Block) == 34);

__device__ static float accumulate(const Q8Block &weight, int lane,
                                   const int (&activation)[4], float scale, float acc) {
    int sum = 0;
    #pragma unroll
    for (int k = 0; k < 4; ++k)
        sum += weight.codes[lane * 4 + k] * activation[k];
    return fmaf(__half2float(weight.scale) * scale, float(sum), acc);
}

__device__ static float reduce(float x) {
    x += __shfl_xor(x, 4, 8);
    x += __shfl_xor(x, 2, 8);
    return x + __shfl_xor(x, 1, 8);
}

