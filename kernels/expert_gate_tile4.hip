#include "fp16_dot.cuh"
#include "nvfp4_hip.h"
#include <hip/hip_fp16.h>
using namespace rdna_nvfp4;

#ifndef INKLING_MAX_EXPERT_SLOTS
#define INKLING_MAX_EXPERT_SLOTS 256
#endif

// A single workgroup compacts the routed slots. No host count or reorder of outputs.
extern "C" __global__ void inkling_group_gate4(const nvfp4_matrix *bank,
        const unsigned char *base, int slots, int *groups) {
    __shared__ int ids[INKLING_MAX_EXPERT_SLOTS], total;
    const int expert=threadIdx.x;
    if (!expert) total=0;
    for (int i=expert; i<slots; i+=128)
        ids[i]=int((bank[i].data-base)/(2304*2304/64*36));
    __syncthreads();
    int chunk[4], count=0;
    for (int i=0; i<slots; ++i) {
        if (ids[i]!=expert) continue;
        chunk[count++]=i;
        if (count==4) {
            int dst=1+4*atomicAdd(&total,1);
            for (int k=0;k<4;++k) groups[dst+k]=chunk[k];
            count=0;
        }
    }
    if (count) {
        int dst=1+4*atomicAdd(&total,1);
        for (int k=0;k<4;++k) groups[dst+k]=k<count ? chunk[k] : -1;
    }
    __syncthreads();
    if (!expert) groups[0]=total;
}

template<int candidates=4, bool compact=false>
__device__ __forceinline__ void project_group(const nvfp4_matrix *bank,
        const int *groups,const uint16_t *input,float *output,int group,
        int rows,int cols,bool apply_scale,int routes=1) {
    int slots[candidates], input_rows[candidates];
    for (int k=0;k<candidates;++k) {
        slots[k]=groups[1+4*group+k];
        input_rows[k]=compact ? slots[k]/routes : slots[k];
    }
    const int row=blockIdx.x*8+threadIdx.x/16, lane=threadIdx.x%16;
    if (row>=rows) return;
    const nvfp4_matrix w=bank[slots[0]];
    float acc[candidates]={};
    for (int g=lane;g<cols/16;g+=16) {
        const int index=row*(cols/16)+g;
        const auto *block=w.data+(index/4)*36;
        const auto *p=block+4+(index%4)*8;
        Word a=load_word(p),b=load_word(p+4);
        DecodedFour weights[4]={decode_four(a),decode_four(b),decode_four(a>>4),decode_four(b>>4)};
        unsigned scale=block[index%4];
        float d=scale==127 ? 0.f : __half2float(__ushort_as_half(uint16_t(scale<<7)))*256.f;
        #pragma unroll
        for (int k=0;k<candidates;++k) {
            if (!compact && slots[k]<0) continue;
            const auto *v=input+size_t(input_rows[k])*cols+g*16;
            float dot=0.f;
            #pragma unroll
            for (int j=0;j<4;++j) dot=dot_four(weights[j],load_word(v+4*j),load_word(v+4*j+2),dot);
            acc[k]=fmaf(dot,d,acc[k]);
        }
    }
    #pragma unroll
    for (int k=0;k<candidates;++k) {
        if (!compact && slots[k]<0) continue;
        for (int delta=1;delta<16;delta*=2) acc[k]+=__shfl_xor(acc[k],delta,16);
        if (!lane) output[size_t(slots[k])*rows+row]=apply_scale ? acc[k]*w.scale : acc[k];
    }
}

extern "C" __global__ void inkling_expert_gate4(const nvfp4_matrix *bank,
        const int *groups,const uint16_t *input,float *output) {
    if (blockIdx.y < groups[0]) project_group(bank,groups,input,output,blockIdx.y,2304,2304,true);
}

extern "C" __global__ void inkling_expert_gate4_strided(const nvfp4_matrix *bank,
        const int *groups,const uint16_t *input,float *output) {
    const int count=groups[0];
    for (int group=blockIdx.y; group<count; group+=gridDim.y)
        project_group(bank,groups,input,output,group,2304,2304,true);
}

extern "C" __global__ void inkling_expert_down4(const nvfp4_matrix *bank,
        const int *groups,const uint16_t *input,float *output,int rows,int cols) {
    if (blockIdx.y < groups[0]) project_group(bank,groups,input,output,blockIdx.y,rows,cols,false);
}
