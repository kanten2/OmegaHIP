#include "reference_situ.h"
#include "q8_dot.h"

extern "C" __global__ void expert_situ_q8(const float *raw, const float *scales,
        Q8Block *packed, float *verify_hidden) {
    const int slot=blockIdx.y, col=blockIdx.x*blockDim.x+threadIdx.x;
    if (col>=1152) return;
    const float *pair=raw+slot*2304+col;
    const float h=reference_situ(pair[0]*scales[slot],pair[1152]*scales[slot]);
    if (verify_hidden) verify_hidden[slot*1152+col]=h;
    float peak=fabsf(h);
    for (int d=16; d>0; d/=2) peak=fmaxf(peak,__shfl_xor(peak,d,32));
    const float inv=peak==0 ? 0.f : (float)(127.0/(double)peak);
    auto &block=packed[slot*36+col/32];
    if ((col%32)==0) block.scale=__float2half_rn((float)((double)peak/127.0));
    block.codes[col%32]=(signed char)__float2int_rn(h*inv);
}
