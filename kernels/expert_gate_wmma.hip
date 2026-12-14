#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__)
#include "nvfp4_routed_split_k.cuh"
#include "nvfp4_hip.h"
using namespace rdna_nvfp4_routed;

// Each expert has a private compact list. The original slot is also the output index.
extern "C" __global__ void inkling_gate_slots(const nvfp4_matrix *bank,
        const unsigned char *base, size_t expert_stride, int slots, int *lists) {
    int expert = blockIdx.x;
    int *list = lists + size_t(expert) * (slots + 1);
    __shared__ int count;
    if (!threadIdx.x) count = 0;
    __syncthreads();
    for (int slot = threadIdx.x; slot < slots; slot += blockDim.x) {
        if (bank[slot].data == base + size_t(expert) * expert_stride)
            reinterpret_cast<uint16_t *>(list + 1)[atomicAdd(&count, 1)] = slot;
    }
    __syncthreads();
    if (!threadIdx.x) list[0] = count;
}

extern "C" __global__ void inkling_gate_wmma(const Nvfp4Block *bank,
        const int *lists, const uint16_t *input, float *out, int slots, int rows, int cols) {
    int expert = blockIdx.y;
    const int *list = lists + size_t(expert) * (slots + 1);
    __shared__ float partial[2 * 3 * 8 * 32];
    for (int first = 32 * blockIdx.z; first < list[0]; first += 32 * gridDim.z) {
        Tile tile{expert, min(32, list[0] - first), 0};
        const uint16_t *indices = reinterpret_cast<const uint16_t *>(list + 1) + first;
        if (tile.count > 16)
            project_split_tile<4,2,false>(bank,nullptr,input,nullptr,out,rows,cols,1,tile,indices,partial);
        else
            project_split_tile<4,1,false>(bank,nullptr,input,nullptr,out,rows,cols,1,tile,indices,partial);
        __syncthreads();
    }
}

#else
#include <hip/hip_runtime.h>
extern "C" __global__ void rdna4_expert_wmma_disabled() {}
#endif
