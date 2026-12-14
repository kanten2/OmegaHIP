#define INKLING_BATCH_KV
#include "decode_adjacent_kv.hip"

// A rejected suffix must never change the four physical slots of a D2 ring.
// Each block row owns one of the last four accepted positions, with no alias.
extern "C" __global__ void decode_commit_conv_tail(const float *raw, float *ring,
        int base, int accepted, int width, int channels) {
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    const int i = max(0, accepted - 4) + int(blockIdx.y);
    const int channel = blockIdx.z;
    if (col >= width || i >= accepted) return;
    ring[(channel * 4 + ((base + i) & 3)) * width + col] =
        raw[(i * channels + channel) * width + col];
}
