#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include "ordered_rms.h"

#include "pack_half.h"
#include "parallel_rms.h"

static __device__ void write_normalized(float* rows, unsigned short* half_rows, const float* scale, float inverse, int width) {
    for (int i=threadIdx.x; i<width; i+=blockDim.x) {
        float value=(rows[i]*inverse)*scale[i];
        rows[i]=value;
        half_rows[i]=pack_half(value);
    }
}

// Match host-order RMSNorm: round each square to FP32 before an ordered FP64 sum.
extern "C" __global__ void normalize_ffn(float *rows, unsigned short *half_rows, const float *scale) {
    constexpr int width = 2304;
    const int base = blockIdx.x * width;
    const float inverse=ordered_rms_inverse(rows+base);
    write_normalized(rows+base, half_rows+base, scale, inverse, width);
}

extern "C" __global__ void normalize_ffn_parallel(float* rows, unsigned short* half_rows, const float* scale, int width) {
    const int base = blockIdx.x * width;
    const float inverse = parallel_rms_inverse(rows+base, width);
    write_normalized(rows+base, half_rows+base, scale, inverse, width);
}

