#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include "ordered_rms.h"

extern "C" __global__ void embed_q8(const unsigned char *weights, const unsigned *ids,
        const float *scale, float *output) {
    constexpr int width = 2304;
    const unsigned char *row = weights + size_t(ids[blockIdx.x]) * (width/32*34);
    __shared__ float values[width];
    for (int i=threadIdx.x; i<width; i+=blockDim.x) {
        const unsigned char *block = row + i/32*34;
        values[i] = float(reinterpret_cast<const signed char *>(block+2)[i%32])
                    * __half2float(*reinterpret_cast<const __half *>(block));
    }
    __syncthreads();
    const float inverse = ordered_rms_inverse(values);
    for (int i=threadIdx.x; i<width; i+=blockDim.x)
        output[blockIdx.x*width+i] = (values[i]*inverse)*scale[i];
}
