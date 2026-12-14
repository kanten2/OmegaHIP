#include "q8_dot.h"

// A workgroup produces the sixteen relative coordinates and one sink for one head.
extern "C" __global__ void inkling_relative_sink(const Q8Block *weights,
        const unsigned short *sink_weights, const float *clip_weights,
        const float *inputs, float *params, float *raw_projection, int heads) {
    const int head = blockIdx.x, token = blockIdx.y, tid = threadIdx.x;
    const int lane = tid % 8, row = tid / 8;
    const float *x = inputs + token * 2304;
    __shared__ Q8Block packed[72];
    __shared__ float rel[16];
    for (int col = tid; col < 2304; col += 128) {
        const float v = x[col];
        float peak = fabsf(v);
        for (int d=16; d; d/=2) peak=fmaxf(peak,__shfl_xor(peak,d,32));
        const float inv = peak == 0 ? 0.f : float(127.0/double(peak));
        if (col%32 == 0) packed[col/32].scale=__float2half_rn(float(double(peak)/127.0));
        packed[col/32].codes[col%32]=(signed char)__float2int_rn(v*inv);
    }
    __syncthreads();
    float sum=0;
    for (int b=0;b<72;++b) {
        int a[4];
        for (int k=0;k<4;++k) a[k]=packed[b].codes[lane*4+k];
        sum=accumulate(weights[(head*16+row)*72+b],lane,a,__half2float(packed[b].scale),sum);
    }
    sum=reduce(sum);
    if (!lane) {
        if (raw_projection) raw_projection[(token*heads+head)*16+row]=sum;
        rel[row]=sum*clip_weights[head*16+row];
    }
    __syncthreads();
    float *out=params+token*heads*17;
    if (tid<16) {
        float squares=0;
        for (int k=0;k<16;++k) squares+=rel[k]*rel[k];
        out[head*16+tid]=rel[tid]*fminf(1.f,8.f/(sqrtf(squares)+1e-6f));
    }
#ifndef INKLING_RELATIVE_ONLY
    if (tid==16) {
        float sink=0;
        for (int k=0;k<2304;++k)
            sink=fmaf(__uint_as_float(unsigned(sink_weights[head*2304+k])<<16),x[k],sink);
        out[heads*16+head]=sink;
    }
#endif
}
