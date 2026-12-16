// Multi-row versions of the Qwen4 kernels. The decode module remains unchanged.
#define Q4_MULTI
#include "qwen4-forward.hip"

extern "C" __global__ void batch_embed(const uint8_t* w,float* state,const int* ids,int dim){
    int j=blockIdx.x*blockDim.x+threadIdx.x;
    if(j>=dim)return;
    const auto* b=w+18*(size_t(ids[blockIdx.z])*(dim/32)+j/32);
    int q=(b[2+j%16]>>(4*((j%32)/16)))&15;
    state[(blockIdx.z*gridDim.y+blockIdx.y)*dim+j]=load_f16_align2(b)*kvalues_iq4nl[q];
}

extern "C" __global__ void batch_ple_conv(float* state,const float* x,const float* gated,
        const __half* w,float* history,int width,int kernel,int dil,int pos,int m){
    #pragma clang fp contract(off)
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=width)return;
    int hist=dil*(kernel-1);
    for(int row=0;row<m;row++,pos++){
        int at=row*width+i;
        float sum=0;
        for(int j=0;j<kernel;j++){
            int t=pos-dil*(kernel-1-j);
            float a=t<0?0:t==pos?x[at]:history[(t%hist)*width+i];
            sum+=a*__half2float(w[i*kernel+j]);
        }
        history[(pos%hist)*width+i]=x[at];
        state[at]+=gated[at]+silu_f32(sum);
    }
}

// Split interleaved QKV/Z and beta/alpha for the existing causal scan.
extern "C" __global__ void batch_split(const float* qz,const float* ba,const float* a,
        const float* bias,float* qkv,float* z,float* controls,int conv,int width,int heads){
    int j=blockIdx.x*blockDim.x+threadIdx.x,r=blockIdx.y;
    qz+=r*(conv+width);
    if(j<conv)qkv[r*conv+j]=qz[j];
    if(j<width)z[r*width+j]=qz[conv+j];
    if(j<heads){
        ba+=r*heads*2;
        controls[r*heads+j]=sigmoid_f32(ba[j]);
        controls[(gridDim.y+r)*heads+j]=a[j]*softplus_f32(ba[heads+j]+bias[j]);
    }
}

// One thread per expert. Store stable pairs of slots and the inverse map.
// Pair tails are padded only in scratch, never in the final top-k reduction.
extern "C" __global__ void batch_group(const int* ids,int* pairs,int* inverse,int slots,int experts){
    __shared__ int count;
    int e=threadIdx.x;
    if(!e)count=0;
    __syncthreads();
    if(e<experts){
        int last=-1;
        for(int i=0;i<=slots;i++){
            if(i!=slots && ids[i]!=e)continue;
            if(last<0){last=i;continue;}
            int p=atomicAdd(&count,1);
            pairs[3*p]=e;
            pairs[3*p+1]=last;
            pairs[3*p+2]=i==slots?last:i;
            inverse[last]=2*p;
            if(i<slots)inverse[i]=2*p+1;
            last=-1;
        }
    }
    __syncthreads();
    if(!e)pairs[3*slots]=count;
}

extern "C" __global__ void batch_gather(const Q8ActBlock* in,Q8ActBlock* grouped,
        const int* pairs,int top,int blocks,int down,int slots){
    int r=blockIdx.x,j=threadIdx.x;
    if(r>=2*slots){
        int src=(r-2*slots)*(top+1)+top;
        for(;j<blocks;j+=blockDim.x)grouped[r*blocks+j]=in[src*blocks+j];
        return;
    }
    if(r>=2*pairs[3*slots])return;
    int i=pairs[3*(r/2)+1+(r%2)];
    int source=i/top;
    if(down)source=source*(top+1)+i%top;
    for(;j<blocks;j+=blockDim.x)grouped[r*blocks+j]=in[source*blocks+j];
}

extern "C" __global__ void batch_pair(const uint8_t* w,int fmt,const Q8ActBlock* in,
        float* out,int cols,int rows,const int* pairs,int stride,int slots){
    const int p=blockIdx.z;
    if(p>=pairs[3*slots])return;
    w+=size_t(pairs[3*p])*stride;
    int nb=cols/32;
    in+=size_t(p)*2*nb;
    out+=size_t(p)*2*rows;
    if(fmt==12){dense_batch<2,12>(w,in,out,cols,rows,nullptr,0,2);return;}
    if(fmt!=18){dense_ordered<2>(w,fmt,in,out,cols,rows,nullptr,0);return;}
    int row=blockIdx.x*(blockDim.x/32)+threadIdx.x/32,lane=threadIdx.x&31;
    if(row>=rows)return;
    w+=size_t(row)*(cols/256)*98;
    float acc[2]={};
    for(int g=lane;g<nb;g+=32){
        const auto* b=w+(g/8)*98;
        const auto* q=b+2+(g%8)*8;
        uint32_t aux=load_u32_align2(b+66+(g%8)*4);
        int dot[2]={};
        #pragma unroll
        for(int j=0;j<4;j++){
            unsigned signs=ksigns_iq2xs[(aux>>(7*j))&127];
            auto lo=signed_grid4(q[2*j],signs),hi=signed_grid4(q[2*j+1],signs>>4);
            #pragma unroll
            for(int i=0;i<2;i++){
                const auto& x=in[i*nb+g];
                dot[i]=__builtin_amdgcn_sudot4(true,lo,true,x.qs[2*j],dot[i],false);
                dot[i]=__builtin_amdgcn_sudot4(true,hi,true,x.qs[2*j+1],dot[i],false);
            }
        }
        #pragma unroll
        for(int i=0;i<2;i++){
            int scaled=(int(aux>>28)*dot[i]+dot[i]/2)/2;
            acc[i]=fmaf(load_f16_align2(b)*in[i*nb+g].d,float(scaled),acc[i]);
        }
    }
    for(int i=0;i<2;i++){
        float u=wave_reduce_sum(acc[i]);
        if(!lane)out[i*rows+row]=u;
    }
}

extern "C" __global__ void batch_scatter(const float* paired,float* out,const int* inverse,int rows,int top,int slots){
    int i=blockIdx.y;
    if(i>=slots){
        for(int j=threadIdx.x+blockIdx.x*blockDim.x;j<rows;j+=gridDim.x*blockDim.x)
            out[((i-slots)*(top+1)+top)*rows+j]=paired[(slots+i)*rows+j];
        return;
    }
    for(int j=threadIdx.x+blockIdx.x*blockDim.x;j<rows;j+=gridDim.x*blockDim.x)
        out[(i+i/top)*rows+j]=paired[inverse[i]*rows+j];
}

extern "C" __global__ void batch_shared(const uint8_t* w,int fmt,const Q8ActBlock* in,
        float* out,int cols,int rows,int top,int down){
    int row=blockIdx.x*16+threadIdx.x/8,lane=threadIdx.x&7;
    if(row>=rows)return;
    int r=blockIdx.y,slot=r*(top+1)+top;
    float v=dot_row_any(fmt,w,row,in+(down?slot:r)*(cols/32),cols,lane);
    if(!lane)out[slot*rows+row]=v;
}

// Convert V to contiguous time pairs only for wide prompt batches.
// The original KV layout remains authoritative for decode and restoration.
extern "C" __global__ void batch_v_pairs(const __half* v,__half2* pairs,
                                       int stride,int n,int capacity){
    const int j=blockIdx.x*blockDim.x+threadIdx.x,t=2*blockIdx.y;
    if(j<stride) pairs[j*(capacity/2)+t/2]=__halves2half2(
        v[t*stride+j],t+1<n?v[(t+1)*stride+j]:__float2half(0.f));
}
