// gfx1100 IQ3_XXS weight rows. GGML packs 8 groups of 32 per 98-byte block.
#ifndef QWEN4_FORWARD
#define GGML_COMMON_IMPL_HIP
#include "ggml-common.h"
#include "qwen35.hip"
#endif

__device__ static __forceinline__ uint32_t signed_grid4(unsigned idx, unsigned signs) {
    uint32_t grid = iq3xxs_grid[idx], out = 0;
    #pragma unroll
    for (int i=0; i<4; ++i) {
        int v = (grid >> (8*i)) & 255;
        out |= uint32_t(uint8_t((signs >> i) & 1 ? -v : v)) << (8*i);
    }
    return out;
}

// Separate decode path for verification. No expanded matrix in the GEMV path.
extern "C" __global__ void iq3_unpack(const uint8_t* w, float* y, int cols, int rows,
        const int* ids, int experts) {
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    const int e=ids[blockIdx.y];
    if (unsigned(e)>=unsigned(experts) || i>=cols*rows) return;
    const uint8_t* b=w+((size_t(e)*rows*cols+i)/256)*98;
    const int group=(i%256)/32, j=i%32;
    const uint32_t aux=load_u32_align2(b+66+4*group);
    const unsigned mask=ksigns_iq2xs[(aux>>(7*(j/8)))&127];
    const uint32_t grid=iq3xxs_grid[b[2+(i%256)/4]];
    const float scale=load_f16_align2(b)*(0.5f+float(aux>>28))*0.5f;
    const float v=scale*float((grid>>(8*(j%4)))&255);
    y[size_t(blockIdx.y)*rows*cols+i]=(mask>>(j%8))&1 ? -v : v;
}

// One wave per (token, selected expert, output row). Match MMVQ integer
// scaling (signed truncation), then combine partials and XOR-reduce.
extern "C" __global__ void iq3_mmvq(const uint8_t* w, const Q8ActBlock* x, float* out,
        int cols, int rows, const int* ids, int experts) {
    const int lane=threadIdx.x&31;
    const int row=blockIdx.x*(blockDim.x/32)+threadIdx.x/32;
    const int slot=blockIdx.z*gridDim.y+blockIdx.y;
    const int e=ids[slot];
    if (row>=rows || unsigned(e)>=unsigned(experts)) return;
    w+=(size_t(e)*rows+row)*(cols/256)*98;
    x+=size_t(blockIdx.z)*(cols/32);
    float acc=0;
    for (int g=lane;g<cols/32;g+=32) {
        const auto* b=w+(g/8)*98;
        const auto* q=b+2+(g%8)*8;
        const uint32_t aux=load_u32_align2(b+66+(g%8)*4);
        int dot=0;
        #pragma unroll
        for(int j=0;j<4;j++){
            const unsigned signs=ksigns_iq2xs[(aux>>(7*j))&127];
            const auto lo=signed_grid4(q[2*j],signs);
            const auto hi=signed_grid4(q[2*j+1],signs>>4);
            dot=__builtin_amdgcn_sudot4(true,lo,true,x[g].qs[2*j],dot,false);
            dot=__builtin_amdgcn_sudot4(true,hi,true,x[g].qs[2*j+1],dot,false);
        }
        const int scaled=(int(aux>>28)*dot+dot/2)/2;
        acc=fmaf(load_f16_align2(b)*x[g].d,float(scaled),acc);
    }
    const float v=wave_reduce_sum(acc);
    if (!lane) out[size_t(slot)*rows+row]=v;
}
