#include "decode_step.h"
#include <hip/hip_runtime.h>

// The fourth row makes the current write independent of the three committed
// rows, so an allocation failure later in the visit can fall back to the CPU.
extern "C" __global__ void decode_layer_conv(const float *x, const float *seed, float *ring,
        const float *weight, const float *residual, float *out, int count, int next DYNAMIC_STEP) {
#ifdef INKLING_GRAPH_STEP
    count = step->history_count;
    next = step->history_next;
#endif
    const int width = gridDim.x * blockDim.x;
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    float sum = __fadd_rn(0.f, __fmul_rn(x[col], weight[col*4+3]));
    for (int lag = 1; lag <= count; ++lag) {
        float *row = ring + ((next+4-lag)&3)*width;
        const float prev = seed ? seed[(count-lag)*width+col] : row[col];
        if (seed) row[col] = prev;
        sum = __fadd_rn(sum, __fmul_rn(prev,weight[col*4+3-lag]));
    }
    ring[next*width+col] = x[col];
    const float value = __fmul_rn(__fadd_rn(x[col],sum),0.4472135901451111f);
    out[col] = residual ? __fadd_rn(residual[col],value) : value;
}
