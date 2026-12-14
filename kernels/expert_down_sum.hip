#include <hip/hip_runtime.h>
#include "nvfp4_hip.h"

// One lane per output coordinate, accumulating slots in routing order.
extern "C" __global__ void inkling_down_sum(const float *slot_values,
        const nvfp4_matrix *descriptors,const float *probabilities,float *output,
        int rows,int top_k) {
    int row=blockIdx.x*blockDim.x+threadIdx.x;
    if (row>=rows) return;
    const int first=blockIdx.y*top_k;
    float sum=0.f;
    for (int k=0;k<top_k;++k) {
        int slot=first+k;
        float scaled=__fmul_rn(slot_values[size_t(slot)*rows+row],descriptors[slot].scale);
        sum=__fadd_rn(sum,__fmul_rn(scaled,probabilities[slot]));
    }
    output[size_t(blockIdx.y)*rows+row]=sum;
}

__device__ static float add_weighted(float sum,float value,float scale,float probability) {
    return __fadd_rn(sum,__fmul_rn(__fmul_rn(value,scale),probability));
}

// Device allocations are aligned. Use vector loads only when every slot row is aligned.
extern "C" __global__ void inkling_down_sum_vec4(const float *slot_values,
        const nvfp4_matrix *descriptors,const float *probabilities,float *output,
        int rows,int top_k) {
    const int col = 4*(blockIdx.x*blockDim.x+threadIdx.x);
    if (col >= rows) return;
    const size_t first = size_t(blockIdx.y)*top_k;
    float4 sum = make_float4(0.f,0.f,0.f,0.f);
    if (rows%4 == 0) {
        for (int k=0;k<top_k;++k) {
            const size_t slot=first+k;
            const float scale=descriptors[slot].scale, p=probabilities[slot];
            const float4 v=*reinterpret_cast<const float4 *>(slot_values+slot*rows+col);
            sum.x=add_weighted(sum.x,v.x,scale,p);
            sum.y=add_weighted(sum.y,v.y,scale,p);
            sum.z=add_weighted(sum.z,v.z,scale,p);
            sum.w=add_weighted(sum.w,v.w,scale,p);
        }
        *reinterpret_cast<float4 *>(output+size_t(blockIdx.y)*rows+col)=sum;
    } else {
        for (int c=col;c<rows && c<col+4;++c) {
            float total=0.f;
            for (int k=0;k<top_k;++k) {
                const size_t slot=first+k;
                total=add_weighted(total,slot_values[slot*rows+c],descriptors[slot].scale,probabilities[slot]);
            }
            output[size_t(blockIdx.y)*rows+c]=total;
        }
    }
}
