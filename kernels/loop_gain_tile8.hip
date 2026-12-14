#include <hip/hip_runtime.h>
#include "reference_tanh.h"

// Reuse each gain/forget coefficient across eight tokens in the same wave.
extern "C" __global__ void loop_gain_tile8(const float* gain, const float* forget,
        const float* input, const float* states, const float* messages, float* out,
        int rows, int rank, int count) {
    const int lane=threadIdx.x%32, row=blockIdx.x*(blockDim.x/32)+threadIdx.x/32;
    if(row>=rows) return;
    const int first=8*blockIdx.y;
    float a[8]={}, b[8]={};
    for(int col=lane;col<rank;col+=32) {
        const float g=gain[row*rank+col], f=forget[row*rank+col];
        #pragma unroll
        for(int t=0;t<8;++t) {
            if(first+t>=count) continue;
            float x=input[(first+t)*rank+col];
            a[t]=fmaf(g,x,a[t]); b[t]=fmaf(f,x,b[t]);
        }
    }
    float g=0.f,f=0.f;
    #pragma unroll
    for(int t=0;t<8;++t) {
        for(int d=16;d>=4;d/=2) {
            a[t]+=__shfl_xor(a[t],d,32); b[t]+=__shfl_xor(b[t],d,32);
        }
        a[t]+=__shfl_xor(a[t],1,32); b[t]+=__shfl_xor(b[t],1,32);
        a[t]+=__shfl_xor(a[t],2,32); b[t]+=__shfl_xor(b[t],2,32);
        float x=__shfl(a[t],0,32), y=__shfl(b[t],0,32);
        if(lane==t){g=x;f=y;}
    }
    if(lane<8 && first+lane<count) {
        int index=(first+lane)*rows+row;
        out[index]=(states[index]-reference_tanh(f)*states[index])+reference_tanh(g)*messages[index];
    }
}
