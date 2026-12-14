#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include "pack_half.h"

// One block normalizes one 128-channel KV head after its causal convolution.
extern "C" __global__ void inkling_prepare_value(const float *raw, const float *weights,
        const float *dynamic, float *cache, int first, int width) {
    const int lane = threadIdx.x, head = blockIdx.x, token = blockIdx.y;
    const int position = first + token;
    const int col = head * 128 + lane;
    const float *row = raw + position * width + col;
    float sum = 0;
    for (int lag = 0; lag <= min(position, 3); ++lag)
        sum = __fadd_rn(sum, __fmul_rn(row[-lag * width], weights[col * 4 + 3 - lag]));
    if (dynamic) {
        const float *d = dynamic + (token * gridDim.x + head) * 4;
        for (int lag = 0; lag <= min(position, 3); ++lag)
            sum = __fadd_rn(sum, __fmul_rn(row[-lag * width], d[lag]));
    }
    const float x = __fmul_rn(__fadd_rn(*row, sum), dynamic ? (1.f / 3.f) : 0.4472135901451111f);
    __shared__ float squared[128];
    __shared__ float inverse;
    squared[lane] = __fmul_rn(x,x);
    __syncthreads();
    if (lane == 0) {
        double total = 0;
        for (int i = 0; i < 128; ++i) total += squared[i];
        const float root = float(sqrt(double(float(total / 128.) + 1.e-6f)));
        inverse = float(1. / double(root));
    }
    __syncthreads();
    cache[position * width + col] = __half2float(__ushort_as_half(pack_half(__fmul_rn(x, inverse))));
}
