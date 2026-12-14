#include "q8_dot.h"

// Isolate the historical projections in diagnostic runs, keeping the original
// quantization and memory access order for the relative projection.
#define INKLING_RELATIVE_ONLY
#define inkling_relative_sink decode_relative_reference
#include "relative_sink.hip"
#undef inkling_relative_sink

extern "C" __global__ void decode_sink_reference(const unsigned short *w,
        const float *x, float *out, int width) {
    if (threadIdx.x != 16) return;
    float acc=0.f;
    for(int j=0;j<width;++j)
        acc=fmaf(__uint_as_float(unsigned(w[blockIdx.x*width+j])<<16),x[j],acc);
    out[blockIdx.x]=acc;
}

// Each group owns one Q8_0 or BF16 output row. The relative projection
// consumes the Q8_0 input already produced for K/V on this stream.
extern "C" __global__ void decode_relative_rows(const Q8Block *w,const Q8Block *input,
        const unsigned short *sw,const float *x,const float *clip,float *out,
        int width,int rel_rows,int first,int parallel_sink) {
    const int row=first+blockIdx.x, t=threadIdx.x;
#ifdef INKLING_BATCH_RELATIVE
    const int token=blockIdx.y;
    input += size_t(token)*(width/32);
    x += size_t(token)*width;
    out += size_t(token)*gridDim.x;
#endif
    extern __shared__ float tmp[];
    if(row<rel_rows) {
        const int blocks=width/32;
        int *dot=reinterpret_cast<int*>(tmp);
        float *scale=tmp+blocks*8;
        for(int n=t;n<blocks*8;n+=blockDim.x) {
            int b=n/8,lane=n%8,s=0;
            const Q8Block &a=input[b], &v=w[row*blocks+b];
            #pragma unroll
            for(int k=0;k<4;++k) s+=a.codes[lane*4+k]*v.codes[lane*4+k];
            dot[n]=s;
            if(!lane) scale[b]=__half2float(a.scale)*__half2float(v.scale);
        }
        __syncthreads();
        if(t<8) {
            float acc=0.f;
            for(int b=0;b<blocks;++b) acc=fmaf(scale[b],float(dot[b*8+t]),acc);
            acc=reduce(acc);
            if(!t) out[row]=acc*clip[row];
        }
    } else {
        const unsigned short *weight=sw+(row-rel_rows)*width;
        if(parallel_sink) {
            float sum=0.f;
            for(int j=t;j<width;j+=blockDim.x)
                sum=fmaf(__uint_as_float(unsigned(weight[j])<<16),x[j],sum);
            for(int n=16;n;n/=2) sum+=__shfl_down(sum,n,32);
            if(t%32==0) tmp[t/32]=sum;
            __syncthreads();
            if(t==0){sum=0.f;for(int i=0;i<blockDim.x/32;++i)sum+=tmp[i];out[row]=sum;}
        } else {
            // Stage tiles with coalesced loads. Ordered FMA is required to
            // reproduce the CPU's FP32 sink; unroll the LDS reads per tile.
            float sum=0.f;
            for(int base=0;base<width;base+=blockDim.x) {
                if(base+t<width) {
                    tmp[t]=__uint_as_float(unsigned(weight[base+t])<<16);
                    tmp[blockDim.x+t]=x[base+t];
                }
                __syncthreads();
                if(t==0) {
                    int n=min(int(blockDim.x),width-base);
                    #pragma unroll 8
                    for(int j=0;j<n;++j) sum=fmaf(tmp[j],tmp[blockDim.x+j],sum);
                }
                __syncthreads();
            }
            if(!t) out[row]=sum;
        }
    }
}

extern "C" __global__ void decode_relative_clip(float *out,int span) {
#ifdef INKLING_BATCH_RELATIVE
    out += size_t(blockIdx.y)*gridDim.x*(span+1);
#endif
    extern __shared__ float rel[];
    int t=threadIdx.x;
    if(t<span) rel[t]=out[blockIdx.x*span+t];
    __syncthreads();
    if(t<span){
        float squares=0;
        for(int j=0;j<span;++j) squares+=rel[j]*rel[j];
        out[blockIdx.x*span+t]=rel[t]*fminf(1.f,8.f/(sqrtf(squares)+1e-6f));
    }
}
