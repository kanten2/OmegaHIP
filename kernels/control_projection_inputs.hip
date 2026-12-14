#include "q8_dot.h"
#include "ordered_rms.h"

// One block per token and channel. Keep the normalized FP32 rows for bias and convolution.
extern "C" __global__ void control_projection_inputs(float *rows, Q8Block *packed,
        const float *q_scale, const float *k_scale, const float *v_scale) {
    const int channel = blockIdx.y;
    const int base = (channel * gridDim.x + blockIdx.x) * 2304;
    const float *scale = channel == 0 ? q_scale : channel == 1 ? k_scale : v_scale;
    const float inverse = ordered_rms_inverse(rows + base);
    for (int col = threadIdx.x; col < 2304; col += blockDim.x) {
        const float value = (rows[base + col] * inverse) * scale[col];
        rows[base + col] = value;
        float peak = fabsf(value);
        for (int d = 16; d; d /= 2) peak = fmaxf(peak, __shfl_xor(peak, d, 32));
        const float factor = peak == 0 ? 0.f : float(127.0 / double(peak));
        auto &block = packed[(base + col) / 32];
        if (col % 32 == 0) block.scale = __float2half_rn(float(double(peak) / 127.0));
        block.codes[col % 32] = (signed char)__float2int_rn(value * factor);
    }
}

// Global attention also uses 32 BF16 projections per channel to drive the KV convolution.
extern "C" __global__ void control_conv_params(const float *rows, const unsigned short *kw,
        const unsigned short *vw, float *out, int planar) {
    const int token = blockIdx.x, channel = blockIdx.y, row = threadIdx.x;
    const float *input = rows + ((channel + 1) * gridDim.x + token) * 2304;
    const unsigned short *weights = (channel == 0 ? kw : vw) + row * 2304;
    float sum = 0;
    for (int i = 0; i < 2304; ++i)
        sum = fmaf(__uint_as_float(unsigned(weights[i]) << 16), input[i], sum);
    out[(planar ? channel * gridDim.x + token : token * 2 + channel) * 32 + row] = sum;
}
