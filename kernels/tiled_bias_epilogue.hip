#include <hip/hip_runtime.h>

// One wave per head. Each active lane accumulates a token's BF16 sink
// in column order while borrowing the weight tile from the wave.
extern "C" __global__ void tiled_bias_epilogue(const float* raw,const unsigned short* sink,
        const float* clip,const float* inputs,float* out,int heads,int cols,int dims,int count) {
    int lane=threadIdx.x%32, head=blockIdx.x, token=blockIdx.y*16+lane;
    float sum=0.f;
    for(int base=0;base<cols;base+=32) {
        float w=base+lane<cols ? __uint_as_float(unsigned(sink[head*cols+base+lane])<<16) : 0.f;
        for(int j=0;j<32 && base+j<cols;++j) {
            float k=__shfl(w,j,32);
            if(lane<16 && token<count) sum=fmaf(k,inputs[token*cols+base+j],sum);
        }
    }
    if(lane>=16 || token>=count) return;
    float* target=out+token*heads*(dims+1);
    target[heads*dims+head]=sum;
    const float* rel=raw+(token*heads+head)*dims;
    float squares=0.f;
    for(int j=0;j<dims;++j) {
        float r=rel[j]*clip[head*dims+j];
        squares+=r*r;
    }
    float alpha=fminf(1.f,8.f/(sqrtf(squares)+1.e-6f));
    for(int j=0;j<dims;++j) target[head*dims+j]=(rel[j]*clip[head*dims+j])*alpha;
}
