#include <hip/hip_runtime.h>
#include "ordered_rms.h"

// Raw rows alternate between the state and its message for each token.
extern "C" __global__ void control_input_norm(const float *raw, float *joined) {
    const int base = blockIdx.x * 2304;
    const float inverse = ordered_rms_inverse(raw + base);
    for (int i = threadIdx.x; i < 2304; i += blockDim.x)
        joined[base+i] = raw[base+i] * inverse;
}
