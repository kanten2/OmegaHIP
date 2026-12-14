// Input in token, PLE head, IQ4_NL block order. Each quant block holds
// a half scale followed by 16 pairs of nibbles for positions j and j+16.
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#define GGML_COMMON_IMPL_HIP
#include "ggml-common.h"

extern "C" __global__ void ple_unpack_iq4_nl(
        const unsigned char* input, float* output, unsigned blocks) {
    const unsigned idx = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned block = idx / 32, lane = idx % 32;
    if (block >= blocks) return;
    const auto* base = input + size_t(block) * 18;
    const float d = __half2float(*reinterpret_cast<const __half*>(base));
    const unsigned q = base[2 + lane % 16];
    output[idx] = d * float(kvalues_iq4nl[(q >> (4 * (lane / 16))) & 15]);
}
