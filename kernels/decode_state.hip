#include <hip/hip_runtime.h>

// Copy or normalize one row without modifying its source snapshot.
extern "C" __global__ void decode_state_row(const float *src,float *dst,int width,int normalize){
    extern __shared__ float sq[];
    __shared__ float inv;
    if(normalize){
        for(int j=threadIdx.x;j<width;j+=blockDim.x)sq[j]=__fmul_rn(src[j],src[j]);
        __syncthreads();
        if(!threadIdx.x){
            double sum=0.;for(int j=0;j<width;++j)sum+=sq[j];
            inv=float(1./double(float(sqrt(double(float(sum/width)+1.e-6f)))));
        }
        __syncthreads();
    }
    for(int j=threadIdx.x;j<width;j+=blockDim.x)dst[j]=normalize?__fmul_rn(src[j],inv):src[j];
}

extern "C" __global__ void decode_conv_params(const unsigned short *kw,const unsigned short *vw,
        const float *k,const float *v,float *out,int width,int rows){
    const int r=blockIdx.x,c=blockIdx.y;
    const unsigned short *w=(c?vw:kw)+r*width;
    const float *x=c?v:k;
    extern __shared__ float vals[];
    float acc=0;
    for(int base=0;base<width;base+=blockDim.x){
        int j=base+threadIdx.x;
        if(j<width){vals[threadIdx.x]=__uint_as_float(unsigned(w[j])<<16);vals[blockDim.x+threadIdx.x]=x[j];}
        __syncthreads();
        if(!threadIdx.x)for(int i=0;i<min(int(blockDim.x),width-base);++i)acc=fmaf(vals[i],vals[blockDim.x+i],acc);
        __syncthreads();
    }
    if(!threadIdx.x)out[c*rows+r]=acc;
}
