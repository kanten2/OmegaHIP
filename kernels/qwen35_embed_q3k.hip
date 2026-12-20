#include <hip/hip_runtime.h>

// One block per 256 columns and token, same launch ABI as dense_embed.
extern "C" __global__ void dense_embed_q3k(const unsigned char* w, const int* ids,
                                            float* out, int cols, int vocab) {
    const int id = ids[blockIdx.y], i = threadIdx.x, c = blockIdx.x*256+i;
    if (id < 0 || id >= vocab || c >= cols) return;
    const auto* b = w + (size_t(id)*(cols/256)+blockIdx.x)*110;
    // hmask[32], qs[64], scales[12] (16 signed six-bit scales), d.
    const int k = i/16, g = i/32, lane = i%32;
    const int lo = (b[96+k%8] >> (4*(k/8))) & 15;
    const int hi = (b[104+k%4] >> (2*(k/4))) & 3;
    const int scale = lo + 16*hi - 32;
    const int q = ((b[32+32*(i/128)+lane] >> (2*(g%4))) & 3)
                  - ((b[lane] & (1u<<g)) ? 0 : 4);
    _Float16 d;
    __builtin_memcpy(&d, b+108, sizeof(d));
    out[size_t(blockIdx.y)*cols+c] = float(d)*float(scale*q);
}
