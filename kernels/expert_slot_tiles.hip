#include "q8_dot.h"

// One wave per expert; the list retains the original router slot indices.
extern "C" __global__ void group_expert_slots(const int* ids, int* lists, int slots) {
    const int e=blockIdx.x,lane=threadIdx.x;
    int* list=lists+size_t(e)*(slots+1);
    int written=0;
    for(int base=0;base<slots;base+=32) {
        int i=base+lane;
        bool match=i<slots && ids[i]==e;
        unsigned mask=unsigned(__ballot(match));
        if(match) list[1+written+__popc(mask & ((1u<<lane)-1))]=i;
        written+=__popc(mask);
    }
    if(!lane) list[0]=written;
}

extern "C" __global__ void expert_q8_down_tile(const Q8Block* bank,const char* inputs,
        const int* lists,float* output,int rows,int blocks,int pitch,int slots,int routes) {
    const int row=(blockIdx.x*blockDim.x+threadIdx.x)/8, e=blockIdx.y, lane=threadIdx.x%8;
    if(row>=rows) return;
    const int* list=lists+size_t(e)*(slots+1);
    const Q8Block* w=bank+(size_t(e)*rows+row)*blocks;
    for(int base=0;base<list[0];base+=16) {
        float sums[16]={};
        for(int b=0;b<blocks;++b) {
            unsigned weight;
            __builtin_memcpy(&weight,w[b].codes+4*lane,4);
            float scale=__half2float(w[b].scale);
            #pragma unroll
            for(int t=0;t<16;++t) {
                if(base+t>=list[0]) break;
                const auto* x=reinterpret_cast<const Q8Block*>(inputs+size_t(list[1+base+t])*pitch)+b;
                unsigned values;
                __builtin_memcpy(&values,x->codes+lane*4,4);
                int dot=__builtin_amdgcn_sudot4(true,weight,true,values,0,false);
                sums[t]=fmaf(scale*__half2float(x->scale),float(dot),sums[t]);
            }
        }
        for(int t=0;t<16 && base+t<list[0];++t) {
            float y=reduce(sums[t]);
            if(!lane) output[size_t(list[1+base+t])*rows+row]=y;
        }
    }
}

extern "C" __global__ void expert_q5_gate_tile(const unsigned char* bank,const char* inputs,
        const int* lists,float* output,int rows,int blocks,int pitch,int slots,int routes) {
    const int row=(blockIdx.x*blockDim.x+threadIdx.x)/8,e=blockIdx.y,lane=threadIdx.x%8;
    if(row>=rows) return;
    const int* list=lists+size_t(e)*(slots+1);
    const unsigned char* w0=bank+(size_t(e)*rows+row)*blocks*176;
    for(int base=0;base<list[0];base+=16) {
        float sums[16]={},corrections[16]={};
        for(int b=0;b<blocks;++b) {
            const auto* w=w0+b*176;
            const auto* scales=w+4;
            unsigned weights[8]; int factors[8];
            for(int g=0;g<8;++g) {
                factors[g]=g<4 ? scales[g]&63 : (scales[g+4]&15)|((scales[g-4]>>6)<<4);
                unsigned packed=0;
                for(int k=0;k<4;++k) {
                    int col=lane*4+k;
                    int code=((w[48+g/2*32+col]>>(4*(g%2)))&15) | (((w[16+col]>>g)&1)<<4);
                    packed |= unsigned(code)<<(8*k);
                }
                weights[g]=packed;
            }
            int m=lane<4 ? scales[4+lane]&63 : (scales[4+lane]>>4)|((scales[lane]>>6)<<4);
            const auto* hf=reinterpret_cast<const __half*>(w);
            for(int t=0;t<16 && base+t<list[0];++t) {
                int token=list[1+base+t]/routes;
                const char* x=inputs+size_t(token)*pitch+b*292;
                float scale=*reinterpret_cast<const float*>(x);
                int dot=0;
                for(int g=0;g<8;++g) {
                    unsigned codes;
                    __builtin_memcpy(&codes,x+4+g*32+lane*4,4);
                    dot+=factors[g]*__builtin_amdgcn_sudot4(true,weights[g],true,codes,0,false);
                }
                const short* bs=reinterpret_cast<const short*>(x+260);
                int corr=m*(bs[2*lane]+bs[2*lane+1]);
                for(int step=4;step;step/=2) corr+=__shfl_xor(corr,step,8);
                sums[t]=fmaf(scale*__half2float(hf[0]),float(dot),sums[t]);
                corrections[t]=fmaf(-scale*__half2float(hf[1]),float(corr),corrections[t]);
            }
        }
        for(int t=0;t<16 && base+t<list[0];++t) {
            float y=reduce(sums[t]);
            if(!lane) output[size_t(list[1+base+t])*rows+row]=y+corrections[t];
        }
    }
}
