#include <hip/hip_runtime.h>
#include "reference_tanh.h"

#include "control_dot.h"

extern "C" __global__ void inkling_control(const float *weights, const float *forget,
    const float *input, const float *source, float *out, int cols, int rows) {
    const int row = blockIdx.x * 4 + threadIdx.x / 32;
    if (row >= rows) return;
    const int token = blockIdx.y, lane = threadIdx.x % 32;
    const float *x = input + token * cols;
    const float a = row_dot(weights + row * cols, x, cols, lane);
    if (!forget) {
        if (!lane) out[token * rows + row] = a;
        return;
    }
    const float b = row_dot(forget + row * cols, x, cols, lane);
    if (!lane) {
        const float *raw = source + token * 2 * rows;
        out[token * rows + row] = (raw[row] - reference_tanh(b) * raw[row])
                                  + reference_tanh(a) * raw[rows + row];
    }
}
