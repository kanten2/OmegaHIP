#include "q8_dot.h"
#include "reference_situ.h"

// One wave packs a Q8_0 block in ggml input order. Fused Q+gate stores gates first.
extern "C" __global__ void inkling_gate_q8(const float *values, const float *gate_query,
        Q8Block *packed, int width) {
    const int col=blockIdx.x*blockDim.x+threadIdx.x;
    const int token=blockIdx.y;
    const float gate=gate_query[token*2*width+col];
    const float x=values[token*width+col]*(1.f/(1.f+reference_exp(-gate)));
    float peak=fabsf(x);
    for (int d=16; d; d/=2) peak=fmaxf(peak,__shfl_xor(peak,d,32));
    const float inv=peak==0 ? 0.f : float(127.0/double(peak));
    auto &block=packed[(token*width+col)/32];
    if ((col%32)==0) block.scale=__float2half_rn(float(double(peak)/127.0));
    block.codes[col%32]=(signed char)__float2int_rn(x*inv);
}
