#include <hip/hip_runtime.h>
#include "ordered_rms.h"
#include "control_dot.h"
#include "reference_tanh.h"

// Down uses the original joined layout. Gain and forget read the two sources in place.
extern "C" __global__ void loop_planar_norm(const float *states, const float *messages, float *joined) {
    const int row = blockIdx.x;
    const float *src = (row % 2 ? messages : states) + (row / 2) * 2304;
    const float inverse = ordered_rms_inverse(src);
    for (int col = threadIdx.x; col < 2304; col += blockDim.x)
        joined[row * 2304 + col] = src[col] * inverse;
}

extern "C" __global__ void loop_planar_gain(const float *gain, const float *forget,
        const float *input, const float *states, const float *messages, float *out) {
    const int row = blockIdx.x * 4 + threadIdx.x / 32;
    const int lane = threadIdx.x % 32;
    const int idx = blockIdx.y * 2304 + row;
    const float *x = input + blockIdx.y * 64;
    const float a = row_dot(gain + row * 64, x, 64, lane);
    const float b = row_dot(forget + row * 64, x, 64, lane);
    if (!lane) out[idx] = (states[idx] - reference_tanh(b) * states[idx])
                        + reference_tanh(a) * messages[idx];
}
