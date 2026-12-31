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
extern "C" __global__ void batch_embed_q5k(const uint8_t* w,float* state,const int* ids,int dim){
    int j=blockIdx.x*blockDim.x+threadIdx.x;
    if(j>=dim)return;
    const auto* b=w+176*(size_t(ids[blockIdx.z])*(dim/256)+j/256);
    const int g=(j&255)>>5, l=j&31;
    const auto* sc=b+4;
    const int s=g<4 ? sc[g]&63 : (sc[g+4]&15)|((sc[g-4]>>6)<<4);
    const int m=g<4 ? sc[g+4]&63 : (sc[g+4]>>4)|((sc[g]>>6)<<4);
    const int q=((b[48+32*(g>>1)+l]>>(4*(g&1)))&15)|(((b[16+l]>>g)&1)<<4);
    state[(blockIdx.z*gridDim.y+blockIdx.y)*dim+j]=(load_f16_align2(b)*float(s))*float(q)-load_f16_align2(b+2)*float(m);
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

#ifdef Q4_JOURNAL
// Phase 7-B2: 4-node 2-Branch Tree PLE conv1d ([pos, pos+1, pos+1, pos+2]).
// Writes rows 0, 1, 3 to history and saves row 2 (top2) to top2_hist for O(1) commit if top2 wins.
extern "C" __global__ void batch_ple_conv_tree(float* state,const float* x,const float* gated,
        const __half* w,float* history,float* top2_hist,int width,int kernel,int dil,int pos){
    #pragma clang fp contract(off)
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=width)return;
    int hist=dil*(kernel-1);
    const int rpos[4]={pos,pos+1,pos+1,pos+2};
    for(int row=0;row<4;row++){
        int p=rpos[row];
        int at=row*width+i;
        float sum=0;
        for(int j=0;j<kernel;j++){
            int t=p-dil*(kernel-1-j);
            float a=t<0?0:t==p?x[at]:history[(t%hist)*width+i];
            sum+=a*__half2float(w[i*kernel+j]);
        }
        if(row==2) top2_hist[i]=x[at];
        else history[(p%hist)*width+i]=x[at];
        state[at]+=gated[at]+silu_f32(sum);
    }
}

// Phase 7-B2: Mask non-ancestor KV slots for 4-node 2-Branch Tree [0:root, 1:top1, 2:top2, 3:top1_child].
// Node 2 (top2) masks slot pos+1 (top1); Node 3 (top1_child) masks slot pos+2 (top2).
extern "C" __global__ void qwen_tree_mask(float* scores,int heads,int stride,int pos){
    int h=threadIdx.x;
    if(h<heads){
        scores[(size_t(2)*heads+h)*stride+(pos+1)]=-INFINITY;
        scores[(size_t(3)*heads+h)*stride+(pos+2)]=-INFINITY;
    }
}
#endif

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

template<int B>
__device__ __forceinline__ void iq3_tile(const uint8_t* w,const Q8ActBlock* in,float* out,int cols,int rows){
    int nb=cols/32;
    int row=blockIdx.x*(blockDim.x/32)+threadIdx.x/32,lane=threadIdx.x&31;
    if(row>=rows)return;
    w+=size_t(row)*(cols/256)*98;
    float acc[B]={};
    for(int g=lane;g<nb;g+=32){
        const auto* b=w+(g/8)*98;
        const auto* q=b+2+(g%8)*8;
        uint32_t aux=load_u32_align2(b+66+(g%8)*4);
        int dot[B]={};
        #pragma unroll
        for(int j=0;j<4;j++){
            unsigned signs=ksigns_iq2xs[(aux>>(7*j))&127];
            auto lo=q4_bw_negate_bytes4(iq3xxs_grid[q[2*j]],signs&15u),hi=q4_bw_negate_bytes4(iq3xxs_grid[q[2*j+1]],(signs>>4)&15u);
            #pragma unroll
            for(int i=0;i<B;i++){
                const auto& x=in[i*nb+g];
                dot[i]=__builtin_amdgcn_sudot4(true,lo,true,x.qs[2*j],dot[i],false);
                dot[i]=__builtin_amdgcn_sudot4(true,hi,true,x.qs[2*j+1],dot[i],false);
            }
        }
        #pragma unroll
        for(int i=0;i<B;i++){
            int scaled=(int(aux>>28)*dot[i]+dot[i]/2)/2;
            acc[i]=fmaf(load_f16_align2(b)*in[i*nb+g].d,float(scaled),acc[i]);
        }
    }
    for(int i=0;i<B;i++){
        float u=wave_reduce_sum(acc[i]);
        if(!lane)out[i*rows+row]=u;
    }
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
    if(fmt==13){dense_batch<2,13>(w,in,out,cols,rows,nullptr,0,2);return;}
    if(fmt==14){dense_batch<2,14>(w,in,out,cols,rows,nullptr,0,2);return;}
    if(fmt!=18){dense_ordered<2>(w,fmt,in,out,cols,rows,nullptr,0);return;}
    iq3_tile<2>(w,in,out,cols,rows);
}

// One CTA owns a whole prompt chunk. Only integer slot allocation uses
// atomics. The inverse permutation restores rank order before q4_merge_add.
#ifndef Q4_JOURNAL
extern "C" __global__ void moe_tiles(const int* ids,int* map,int slots,int width){
    __shared__ int cursor[256], tiles, padded;
    __shared__ uint16_t order[8192];
    int e=threadIdx.x;
    cursor[e]=0;
    if(!e)tiles=padded=0;
    __syncthreads();
    for(int i=e;i<slots;i+=256)atomicAdd(cursor+ids[i],1);
    __syncthreads();
    int n=cursor[e], first=n;
    for(int shift=1;shift<256;shift*=2){
        int add=e>=shift?cursor[e-shift]:0;
        __syncthreads();
        first+=add;
        cursor[e]=first;
        __syncthreads();
    }
    first-=n;
    cursor[e]=first;
    __syncthreads();
    for(int i=e;i<slots;i+=256)order[atomicAdd(cursor+ids[i],1)]=i;
    __syncthreads();
    // Reserve consecutive tiles per expert. Round just the last tile
    // up to 2/4/8. Padded rows <= 2*slots, descriptors <= slots.
    if(n){
        int full=(n-1)/width, tail=n-full*width;
        int last=tail<=2?2:tail<=4?4:8;
        int base=atomicAdd(&padded,full*width+last);
        int desc=atomicAdd(&tiles,full+1);
        for(int j=0;j<=full;j++)
            map[desc+j]=e|((base+j*width)<<8)|((j==full?last:width)<<24);
        for(int i=0;i<full*width+last;i++){
            int slot=order[first+min(i,n-1)];
            map[slots+base+i]=slot;
            if(i<n)map[3*slots+1+slot]=base+i;
        }
    }
    __syncthreads();
    if(!e)map[3*slots]=tiles|(padded<<16);
}

extern "C" __global__ void moe_gather(const Q8ActBlock* in,Q8ActBlock* grouped,
        const int* map,int top,int blocks,int down,int slots){
    int r=blockIdx.x, src;
    if(r>=2*slots)src=(r-2*slots)*(top+1)+top;
    else{
        if(r>=map[3*slots]>>16)return;
        int i=map[slots+r];
        src=down?i+i/top:i/top;
    }
    for(int j=threadIdx.x;j<blocks;j+=blockDim.x)
        grouped[r*blocks+j]=in[src*blocks+j];
}

template<int B>
__device__ __forceinline__ void moe_dot(const uint8_t* w,int fmt,const Q8ActBlock* in,
        float* out,int cols,int rows){
    if(fmt==12){dense_batch<B,12>(w,in,out,cols,rows,nullptr,0,B);return;}
    if(fmt==13){dense_batch<B,13>(w,in,out,cols,rows,nullptr,0,B);return;}
    if(fmt==14){dense_batch<B,14>(w,in,out,cols,rows,nullptr,0,B);return;}
    if(fmt!=18){dense_ordered<B>(w,fmt,in,out,cols,rows,nullptr,0);return;}
    iq3_tile<B>(w,in,out,cols,rows);
}

extern "C" __global__ void moe_project(const uint8_t* w,int fmt,const Q8ActBlock* in,
        float* out,int cols,int rows,const int* map,int stride,int slots){
    int p=blockIdx.z;
    if(p>=(map[3*slots]&65535))return;
    int desc=map[p], start=(desc>>8)&65535;
    w+=size_t(desc&255)*stride;
    in+=size_t(start)*(cols/32);
    out+=size_t(start)*rows;
    switch(desc>>24){
        case 2:moe_dot<2>(w,fmt,in,out,cols,rows);break;
        case 4:moe_dot<4>(w,fmt,in,out,cols,rows);break;
        case 8:moe_dot<8>(w,fmt,in,out,cols,rows);break;
    }
}


#if defined(__gfx1100__)
using D4=int __attribute__((ext_vector_type(4)));
using D8=int __attribute__((ext_vector_type(8)));
using DF8=float __attribute__((ext_vector_type(8)));
__device__ inline void down16(const uint8_t* w,const Q8ActBlock* in,float* out){
    int l=threadIdx.x%32,r=(blockIdx.x*4+threadIdx.x/32)*16+l%16;
    if(r>=2048)return;
    DF8 tree[4],value;
    // Two 16-byte integer products per 32-value group. Traverse
    // groups in bit-reversed order to match the XOR lane tree.
    #pragma unroll 1
    for(int i=0;i<16;i++){
        int u=__builtin_bitreverse32(unsigned(i))>>28,g=u&7;
        auto b=w+(r*2+u/8)*110;
        const auto& a=in[l%16*16+u];
        D8 dot={};
        #pragma unroll
        for(int h=0;h<2;h++){
            D4 av,bv;
            #pragma unroll
            for(int j=0;j<4;j++){
                int k=h*4+j;
                uint32_t q=iq3s_grid[b[2+8*g+k]+256*((b[66+g]>>k)&1)];
                int s=b[74+4*g+k/2]>>(4*(k&1));
                uint32_t v=0;
                #pragma unroll
                for(int z=0;z<4;z++){
                    int c=(q>>(8*z))&255;
                    v|=uint32_t(uint8_t(s&(1<<z)?-c:c))<<(8*z);
                }
                av[j]=a.qs[k];bv[j]=v;
            }
            dot=__builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true,av,true,bv,dot,false);
        }
        int sc=1+2*((b[106+g/2]>>(4*(g&1)))&15);
        float d=load_f16_align2(b);
        #pragma unroll
        for(int j=0;j<8;j++)value[j]=(d*__shfl(a.d,2*j+l/16))*float(dot[j]*sc);
        if(!(i&1))tree[0]=value;
        else if(!(i&2))tree[1]=tree[0]+value;
        else if(!(i&4))tree[2]=tree[1]+(tree[0]+value);
        else if(!(i&8))tree[3]=tree[2]+(tree[1]+(tree[0]+value));
        else value=tree[3]+(tree[2]+(tree[1]+(tree[0]+value)));
    }
    for(int j=0;j<8;j++)out[(2*j+l/16)*2048+r]=value[j];
}

template<bool Matrix>
__device__ inline void paired_down(const uint8_t* w,const Q8ActBlock* in,float* out,const int* map,int stride,int slots){
    int p=blockIdx.z,count=map[3*slots]&65535;
    if(p>=count)return;
    int d=map[p],e=d&255,start=(d>>8)&65535;
    w+=size_t(e)*stride;
    in+=start*16;
    out+=start*2048;
    // Consecutive descriptors belong to one expert. Do not pair a
    // padded last tile: its final packed slot is a duplicate.
    if(d>>24==8){
        int first=p;
        while(first && (map[first-1]&255)==e)--first;
        int odd=(p-first)&1, next=p+1-odd, end=slots+start+15-8*odd;
        if(next<count && (map[next]&255)==e && map[next]>>24==8 && map[end]!=map[end-1]){
            if(odd)return;
            if(Matrix)down16(w,in,out);
            else dense_ordered<16>(w,21,in,out,512,2048,nullptr,0);
            return;
        }
        dense_ordered<8>(w,21,in,out,512,2048,nullptr,0);
    }else if(d>>24==4)dense_ordered<4>(w,21,in,out,512,2048,nullptr,0);
    else dense_ordered<2>(w,21,in,out,512,2048,nullptr,0);
}
#define PAIRED(name,M) extern "C" __global__ void name(const uint8_t* w,int fmt,const Q8ActBlock* in,float* out,int k,int n,const int* map,int stride,int slots){paired_down<M>(w,in,out,map,stride,slots);}
PAIRED(moe_down_dot,false)
PAIRED(moe_down_matrix,true)
#undef PAIRED
#ifndef Q4_JOURNAL
// One wave computes 16 expert rows x 16 output channels. A logical
// reduction lane owns u and (for Gate/Up) u+32, in that order.
template<int F, int K>
__device__ __forceinline__ void expert16(const uint8_t* w,const Q8ActBlock* x,float* out){
    constexpr int N=1048576/K, NB=K/32, S=F==18?98:F==21?110:F==23?136:144;
    int l=threadIdx.x&31,r=(K==2048?blockIdx.x:blockIdx.x*4+threadIdx.x/32)*16+l%16;
    if(r>=N)return;
    DF8 tree[5],value;
    #pragma unroll 1
    for(int i=0;i<(K==2048?8:F==12?32:16);++i){
        int u=__builtin_bitreverse32(unsigned(i+(K==2048?(threadIdx.x/32)*8:0)))>>(F==12 || K==2048?27:28);
        value=DF8{};
        if constexpr(F==12){
            // dense_batch<8,12> scales two 8-element partial products
            // before min correction. Combining 32 terms would change rounding.
            int pair=(u/4)&3,col=u&3;
            auto b=w+(r*2+u/16)*144;
            auto sc=b+4;
            DF8 corr={};
            #pragma unroll
            for(int p=0;p<2;p++){
                int g=pair*2+p;
                int scale=g<4?sc[g]&63:(sc[4+g]&15)|((sc[g-4]>>6)<<4);
                int mn=g<4?sc[g+4]&63:(sc[4+g]>>4)|((sc[g]>>6)<<4);
                const auto& a=x[l%16*16+8*(u/16)+g];
                D4 av={},bv={};
                int sx=0;
                #pragma unroll
                for(int j=0;j<2;j++){
                    av[j]=a.qs[col+j*4];
                    bv[j]=(load_u32_unaligned(b+16+pair*32+4*col+j*16)>>(p*4))&0x0f0f0f0fu;
                    sx=__builtin_amdgcn_sudot4(true,0x01010101,true,av[j],sx,false);
                }
                D8 dot=__builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true,av,false,bv,D8{},false);
                #pragma unroll
                for(int j=0;j<8;j++){
                    int t=2*j+l/16;
                    float d=__shfl(a.d,t);
                    value[j]+=d*float(dot[j]*scale);
                    corr[j]+=d*float(__shfl(sx,t)*mn);
                }
            }
            #pragma unroll
            for(int j=0;j<8;j++)value[j]=fmaf(load_f16_align2(b),value[j],-load_f16_align2(b+2)*corr[j]);
        }else{
            #pragma unroll 1
            for(int t=u;t<NB;t+=32){
                int g=t&7;
                auto b=w+(r*(NB/8)+t/8)*S;
                const auto& a=x[l%16*NB+t];
                unsigned aux=F==18?load_u32_align2(b+66+4*g):0;
                D8 dot={};
                #pragma unroll
                for(int h=0;h<2;h++){
                    D4 av,bv;
                    #pragma unroll
                    for(int j=0;j<4;j++){
                        int k=4*h+j;
                        av[j]=a.qs[k];
                        if constexpr(F==18){
                            unsigned signs=ksigns_iq2xs[(aux>>(7*(k/2)))&127];
                            bv[j]=q4_bw_negate_bytes4(iq3xxs_grid[b[2+8*g+k]],(signs>>(4*(k&1)))&15u);
                        }else if constexpr(F==23){
                            bv[j]=iq4_lookup(load_u32_unaligned(b+8+16*g+4*j)>>(4*h));
                        }else{
                            unsigned q=iq3s_grid[b[2+8*g+k]+256*((b[66+g]>>k)&1)];
                            unsigned s=(b[74+4*g+k/2]>>(4*(k&1)))&15u;
                            bv[j]=q4_bw_negate_bytes4(q,s);
                        }
                    }
                    dot=__builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true,av,true,bv,dot,false);
                }
                int scale=F==23 ? ((b[4+g/2]>>(4*(g&1)))&15)+16*((b[2+g/4]>>(2*(g&3)))&3)-32 :
                          F==21 ? 1+2*((b[106+g/2]>>(4*(g&1)))&15) : int(aux>>28);
                #pragma unroll
                for(int j=0;j<8;j++){
                    int v=F==18?(scale*dot[j]+dot[j]/2)/2:scale*dot[j];
                    value[j]=fmaf(load_f16_align2(b)*__shfl(a.d,2*j+l/16),float(v),value[j]);
                }
            }
        }
        if(!(i&1))tree[0]=value;
        else if(!(i&2))tree[1]=tree[0]+value;
        else if(!(i&4))tree[2]=tree[1]+(tree[0]+value);
        else if(!(i&8))tree[3]=tree[2]+(tree[1]+(tree[0]+value));
        else{
            value=tree[3]+(tree[2]+(tree[1]+(tree[0]+value)));
            if constexpr(F==12 || K==2048){
                if(i==15)tree[4]=value;
                else value=tree[4]+value;
            }
        }
    }

    // Gate/Up has only 512 channels. Split the bit-reversed traversal
    // across four waves at subtree boundaries, then join adjacent pairs.
    if constexpr(K==2048){
        __shared__ float parts[4][8][32];
        int wave=threadIdx.x/32;
        #pragma unroll
        for(int j=0;j<8;j++)parts[wave][j][l]=tree[3][j];
        __syncthreads();
        if(wave)return;
        #pragma unroll
        for(int j=0;j<8;j++)
            value[j]=(parts[0][j][l]+parts[1][j][l])+(parts[2][j][l]+parts[3][j][l]);
    }
    for(int j=0;j<8;j++)out[(2*j+l/16)*N+r]=value[j];
}

template<int F,int K>
__device__ __forceinline__ void expert_pair(const uint8_t* w,const Q8ActBlock* x,float* out,
        int cols,int rows,const int* map,int stride,int slots){
    int p=blockIdx.z,count=map[3*slots]&65535;
    if(p>=count)return;
    int d=map[p],e=d&255,start=(d>>8)&65535;
    w+=size_t(e)*stride;
    x+=start*(K/32);
    out+=start*rows;
    if(d>>24==8){
        int first=p;
        while(first && (map[first-1]&255)==e)--first;
        int odd=(p-first)&1,next=p+1-odd,end=slots+start+15-8*odd;
        if(next<count && (map[next]&255)==e && map[next]>>24==8 && map[end]!=map[end-1]){
            if(!odd)expert16<F,K>(w,x,out);
            return;
        }
        moe_dot<8>(w,F,x,out,cols,rows);
    }else if(d>>24==4)moe_dot<4>(w,F,x,out,cols,rows);
    else moe_dot<2>(w,F,x,out,cols,rows);
}
#define EXPS(name,F,K) extern "C" __global__ void name(const uint8_t* w,int fmt,const Q8ActBlock* in,float* out,int k,int n,const int* map,int stride,int slots){expert_pair<F,K>(w,in,out,k,n,map,stride,slots);}
EXPS(gu_iq3xxs,18,2048)
EXPS(gu_iq3s,21,2048)
EXPS(gu_iq4xs,23,2048)
EXPS(down_iq4xs,23,512)
EXPS(down_q4k,12,512)
EXPS(down_iq3s,21,512)
#undef EXPS

// Phase 3-B: Fast non-ordered INT8 WMMA expert kernel for QWEN4_PREFILL_FAST_WMMA=1.
// Eliminates bit-reversed tree[5] and Gate/Up 4-wave Split-K LDS overhead; all 4 waves compute 64 rows/block.
template<int F, int K>
__device__ __forceinline__ void expert16_fast(const uint8_t* w,const Q8ActBlock* x,float* out){
    constexpr int N=1048576/K, NB=K/32, S=F==18?98:F==21?110:F==23?136:144;
    const int l=threadIdx.x&31, r=(blockIdx.x*4+threadIdx.x/32)*16+l%16;
    if(r>=N)return;
    DF8 total={};
    if constexpr(F==12){
        #pragma unroll 1
        for(int blk=0;blk<NB/8;++blk){
            auto b=w+(r*(NB/8)+blk)*144;
            auto sc=b+4;
            DF8 vsum={}, csum={};
            #pragma unroll 1
            for(int pair=0;pair<4;++pair){
                #pragma unroll 1
                for(int p=0;p<2;++p){
                    int g=pair*2+p;
                    int scale=g<4?sc[g]&63:(sc[4+g]&15)|((sc[g-4]>>6)<<4);
                    int mn=g<4?sc[g+4]&63:(sc[4+g]>>4)|((sc[g]>>6)<<4);
                    const auto& a=x[l%16*NB+blk*8+g];
                    D8 dot={};
                    int sx=0;
                    #pragma unroll
                    for(int h=0;h<2;++h){
                        D4 av,bv;
                        #pragma unroll
                        for(int j=0;j<4;++j){
                            av[j]=a.qs[4*h+j];
                            bv[j]=(load_u32_unaligned(b+16+pair*32+4*j+h*16)>>(p*4))&0x0f0f0f0fu;
                            sx=__builtin_amdgcn_sudot4(true,0x01010101,true,av[j],sx,false);
                        }
                        dot=__builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true,av,false,bv,dot,false);
                    }
                    #pragma unroll
                    for(int j=0;j<8;++j){
                        int t=2*j+l/16;
                        float d=__shfl(a.d,t);
                        vsum[j]+=d*float(dot[j]*scale);
                        csum[j]+=d*float(__shfl(sx,t)*mn);
                    }
                }
            }
            const float bd=load_f16_align2(b), bm=load_f16_align2(b+2);
            #pragma unroll
            for(int j=0;j<8;++j) total[j]=fmaf(bd,vsum[j],fmaf(-bm,csum[j],total[j]));
        }
    }else{
        #pragma unroll 1
        for(int t=0;t<NB;++t){
            int g=t&7;
            auto b=w+(r*(NB/8)+t/8)*S;
            const auto& a=x[l%16*NB+t];
            unsigned aux=F==18?load_u32_align2(b+66+4*g):0;
            D8 dot={};
            #pragma unroll
            for(int h=0;h<2;++h){
                D4 av,bv;
                #pragma unroll
                for(int j=0;j<4;++j){
                    int k=4*h+j;
                    av[j]=a.qs[k];
                    if constexpr(F==18){
                        unsigned signs=ksigns_iq2xs[(aux>>(7*(k/2)))&127];
                        bv[j]=q4_bw_negate_bytes4(iq3xxs_grid[b[2+8*g+k]],(signs>>(4*(k&1)))&15u);
                    }else if constexpr(F==23){
                        bv[j]=iq4_lookup(load_u32_unaligned(b+8+16*g+4*j)>>(4*h));
                    }else{
                        unsigned q=iq3s_grid[b[2+8*g+k]+256*((b[66+g]>>k)&1)];
                        unsigned s=(b[74+4*g+k/2]>>(4*(k&1)))&15u;
                        bv[j]=q4_bw_negate_bytes4(q,s);
                    }
                }
                dot=__builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true,av,true,bv,dot,false);
            }
            int scale=F==23 ? ((b[4+g/2]>>(4*(g&1)))&15)+16*((b[2+g/4]>>(2*(g&3)))&3)-32 :
                      F==21 ? 1+2*((b[106+g/2]>>(4*(g&1)))&15) : int(aux>>28);
            const float bd=load_f16_align2(b);
            #pragma unroll
            for(int j=0;j<8;++j){
                int v=F==18?(scale*dot[j]+dot[j]/2)/2:scale*dot[j];
                total[j]=fmaf(bd*__shfl(a.d,2*j+l/16),float(v),total[j]);
            }
        }
    }
    #pragma unroll
    for(int j=0;j<8;++j) out[(2*j+l/16)*N+r]=total[j];
}

template<int F,int K>
__device__ __forceinline__ void expert_pair_fast(const uint8_t* w,const Q8ActBlock* x,float* out,
        int cols,int rows,const int* map,int stride,int slots){
    int p=blockIdx.z,count=map[3*slots]&65535;
    if(p>=count)return;
    int d=map[p],e=d&255,start=(d>>8)&65535;
    w+=size_t(e)*stride;
    x+=start*(K/32);
    out+=start*rows;
    if(d>>24==8){
        int first=p;
        while(first && (map[first-1]&255)==e)--first;
        int odd=(p-first)&1,next=p+1-odd,end=slots+start+15-8*odd;
        if(next<count && (map[next]&255)==e && map[next]>>24==8 && map[end]!=map[end-1]){
            if(!odd)expert16_fast<F,K>(w,x,out);
            return;
        }
        moe_dot<8>(w,F,x,out,cols,rows);
    }else if(d>>24==4)moe_dot<4>(w,F,x,out,cols,rows);
    else moe_dot<2>(w,F,x,out,cols,rows);
}
#define EXPS_FAST(name,F,K) extern "C" __global__ void name##_fast(const uint8_t* w,int fmt,const Q8ActBlock* in,float* out,int k,int n,const int* map,int stride,int slots){expert_pair_fast<F,K>(w,in,out,k,n,map,stride,slots);}
EXPS_FAST(gu_iq3xxs,18,2048)
EXPS_FAST(gu_iq3s,21,2048)
EXPS_FAST(gu_iq4xs,23,2048)
EXPS_FAST(down_iq4xs,23,512)
EXPS_FAST(down_q4k,12,512)
EXPS_FAST(down_iq3s,21,512)
#undef EXPS_FAST

// Phase 5-1: High-throughput non-ordered INT8 WMMA MoE v2 for QWEN4_PREFILL_FAST_WMMA=1.
// Uses moe_tiles_wmma (valid=5..32, 0% empty CTAs, ~95%+ WMMA coverage), 64 rows/CTA (4 waves),
// Tiles=1|2 (2x weight reuse), precomputed Q8ActBlock::sum_qs, and LDS meta broadcast (0 __shfl).
template<int F, int K, int Tiles>
__device__ __forceinline__ void expert_fast_v2_impl(const uint8_t* w,const Q8ActBlock* x,float* out,int valid){
    constexpr int N=1048576/K, NB=K/32;
    constexpr int S=F==12?144:F==13?176:F==14?210:F==18?98:F==21?110:136;
    const int wave=threadIdx.x>>5, l=threadIdx.x&31, hi=l>>4;
    const int r=(blockIdx.x*4+wave)*16+(l&15);
    if(r>=N)return;
    DF8 total[Tiles];
    #pragma unroll
    for(int a=0;a<Tiles;a++)total[a]=DF8{};
    if constexpr(F==12 || F==13){
        constexpr bool Five=(F==13);
        __shared__ Q8ActBlock s_x[2][Tiles*16];
        const int id=threadIdx.x;
        const int n_u32=valid*10;
        uint32_t ld_pack=0; int ld_n=0;
        for(int idx=id;idx<n_u32;idx+=128){ ld_pack|=uint32_t((idx/10)|((idx%10)<<5))<<(ld_n*9); ++ld_n; }
        auto stage_x=[&](int buf,int t){
            for(int i=0;i<ld_n;++i){
                const int p=(ld_pack>>(i*9))&511;
                const int tok=p&31, wi=p>>5;
                reinterpret_cast<uint32_t*>(&s_x[buf][tok])[wi]=
                    reinterpret_cast<const uint32_t*>(&x[tok*NB+t])[wi];
            }
        };
        stage_x(0,0);
        __syncthreads();
        #pragma unroll 1
        for(int blk=0;blk<NB/8;++blk){
            const uint8_t* b=w+(size_t(r)*(NB/8)+blk)*S;
            const uint8_t* sc=b+4;
            const float bd=load_f16_align2(b), bm=load_f16_align2(b+2);
            DF8 vsum[Tiles], csum[Tiles];
            #pragma unroll
            for(int a=0;a<Tiles;a++){vsum[a]=DF8{};csum[a]=DF8{};}
            #pragma unroll 1
            for(int g=0;g<8;++g){
                const int t=blk*8+g;
                const int cur=t&1, nxt=cur^1;
                if(t+1<NB) stage_x(nxt,t+1);
                const int pair=g>>1, p=g&1;
                const int scale=g<4?sc[g]&63:(sc[4+g]&15)|((sc[g-4]>>6)<<4);
                const int mn=g<4?sc[g+4]&63:(sc[4+g]>>4)|((sc[g]>>6)<<4);
                D4 bv[2];
                #pragma unroll
                for(int h=0;h<2;++h){
                    #pragma unroll
                    for(int j=0;j<4;++j){
                        const uint8_t* q=b+(Five?48:16)+pair*32+h*16+4*j;
                        uint32_t v=(load_u32_unaligned(q)>>(p*4))&0x0f0f0f0fu;
                        if constexpr(Five){
                            v|=((load_u32_unaligned(b+16+h*16+4*j)>>g)&0x01010101u)<<4;
                        }
                        bv[h][j]=int(v);
                    }
                }
                #pragma unroll
                for(int a=0;a<Tiles;++a){
                    const int tok=min(16*a+(l&15),valid-1);
                    const auto& act=s_x[cur][tok];
                    D4 av0={act.qs[0],act.qs[1],act.qs[2],act.qs[3]};
                    D4 av1={act.qs[4],act.qs[5],act.qs[6],act.qs[7]};
                    D8 dot=__builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true,av0,false,bv[0],D8{},false);
                    dot=__builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true,av1,false,bv[1],dot,false);
                    #pragma unroll
                    for(int j=0;j<8;++j){
                        const auto& ra=s_x[cur][min(16*a+2*j+hi,valid-1)];
                        vsum[a][j]+=ra.d*float(dot[j]*scale);
                        csum[a][j]+=ra.d*float(ra.sum_qs*mn);
                    }
                }
                if(t+1<NB) __syncthreads();
            }
            #pragma unroll
            for(int a=0;a<Tiles;++a){
                #pragma unroll
                for(int j=0;j<8;++j)
                    total[a][j]=fmaf(bd,vsum[a][j],fmaf(-bm,csum[a][j],total[a][j]));
            }
        }
    }else if constexpr(F==14){
        __shared__ float s_d[4][2][8];
        #pragma unroll 1
        for(int blk=0;blk<NB/8;++blk){
            const uint8_t* b=w+(size_t(r)*(NB/8)+blk)*210;
            const float bd=load_f16_align2(b+208);
            #pragma unroll 1
            for(int g=0;g<8;++g){
                const int half_idx=g>>2, grp=g&1, pair=(g>>1)&1;
                const int sc0=int(int8_t(b[192+2*g])), sc1=int(int8_t(b[193+2*g]));
                D4 bv[2];
                #pragma unroll
                for(int h=0;h<2;++h){
                    #pragma unroll
                    for(int j=0;j<4;++j){
                        const int k=4*h+j;
                        const uint32_t lo=load_u32_align2(b+64*half_idx+32*grp+4*k);
                        const uint32_t hi4=load_u32_align2(b+128+32*half_idx+4*k);
                        const uint32_t q=((lo>>(4*pair))&0x0f0f0f0fu)|(((hi4>>(2*grp+4*pair))&0x03030303u)<<4);
                        bv[h][j]=int(u6x4_to_s8x4(q));
                    }
                }
                #pragma unroll
                for(int a=0;a<Tiles;++a){
                    const int tok=min(16*a+(l&15),valid-1);
                    const auto& act=x[tok*NB+blk*8+g];
                    if(l<16)s_d[wave][l&1][l>>1]=act.d;
                    D4 av0={act.qs[0],act.qs[1],act.qs[2],act.qs[3]};
                    D4 av1={act.qs[4],act.qs[5],act.qs[6],act.qs[7]};
                    D8 dot0=__builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true,av0,true,bv[0],D8{},false);
                    D8 dot1=__builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true,av1,true,bv[1],D8{},false);
                    __builtin_amdgcn_wave_barrier();
                    #pragma unroll
                    for(int j=0;j<8;j+=4){
                        const float4 dd=*reinterpret_cast<const float4*>(&s_d[wave][hi][j]);
                        total[a][j+0]=fmaf(bd*dd.x,float(dot0[j+0]*sc0+dot1[j+0]*sc1),total[a][j+0]);
                        total[a][j+1]=fmaf(bd*dd.y,float(dot0[j+1]*sc0+dot1[j+1]*sc1),total[a][j+1]);
                        total[a][j+2]=fmaf(bd*dd.z,float(dot0[j+2]*sc0+dot1[j+2]*sc1),total[a][j+2]);
                        total[a][j+3]=fmaf(bd*dd.w,float(dot0[j+3]*sc0+dot1[j+3]*sc1),total[a][j+3]);
                    }
                    __builtin_amdgcn_wave_barrier();
                }
            }
        }
    }else{
        __shared__ Q8ActBlock s_x[2][Tiles*16];
        const int id=threadIdx.x;
        const int n_u32=valid*10;
        uint32_t ld_pack=0; int ld_n=0;
        for(int idx=id;idx<n_u32;idx+=128){ ld_pack|=uint32_t((idx/10)|((idx%10)<<5))<<(ld_n*9); ++ld_n; }
        auto stage_x=[&](int buf,int t){
            for(int i=0;i<ld_n;++i){
                const int p=(ld_pack>>(i*9))&511;
                const int tok=p&31, wi=p>>5;
                reinterpret_cast<uint32_t*>(&s_x[buf][tok])[wi]=
                    reinterpret_cast<const uint32_t*>(&x[tok*NB+t])[wi];
            }
        };
        stage_x(0,0);
        __syncthreads();
        #pragma unroll 1
        for(int sb=0;sb<NB/8;++sb){
            const uint8_t* b=w+(size_t(r)*(NB/8)+sb)*S;
            const float bd=load_f16_align2(b);
            const uint16_t sh23=F==23?(uint16_t(b[2])|(uint16_t(b[3])<<8)):0;
            const uint32_t sl23=F==23?load_u32_align2(b+4):0;
            #pragma unroll 1
            for(int g=0;g<8;++g){
                const int t=sb*8+g;
                const int cur=t&1, nxt=cur^1;
                if(t+1<NB) stage_x(nxt,t+1);
                const unsigned aux=F==18?load_u32_align2(b+66+4*g):0;
                D4 bv[2];
                if constexpr(F==23){
                    #pragma unroll
                    for(int j=0;j<4;++j){
                        const uint32_t q=load_u32_unaligned(b+8+16*g+4*j);
                        bv[0][j]=iq4_lookup(q);
                        bv[1][j]=iq4_lookup(q>>4);
                    }
                }else{
                    #pragma unroll
                    for(int h=0;h<2;++h){
                        #pragma unroll
                        for(int j=0;j<4;++j){
                            const int k=4*h+j;
                            if constexpr(F==18){
                                const unsigned signs=ksigns_iq2xs[(aux>>(7*(k/2)))&127];
                                bv[h][j]=q4_bw_negate_bytes4(iq3xxs_grid[b[2+8*g+k]],(signs>>(4*(k&1)))&15u);
                            }else{
                                const unsigned q=iq3s_grid[b[2+8*g+k]+256*((b[66+g]>>k)&1)];
                                const unsigned s=(b[74+4*g+k/2]>>(4*(k&1)))&15u;
                                bv[h][j]=q4_bw_negate_bytes4(q,s);
                            }
                        }
                    }
                }
                const int scale=F==23 ? int((sl23>>(4*g))&15u)+16*int((sh23>>(2*g))&3u)-32 :
                                F==21 ? 1+2*((b[106+g/2]>>(4*(g&1)))&15) : int(aux>>28);
                #pragma unroll
                for(int a=0;a<Tiles;++a){
                    const int tok=min(16*a+(l&15),valid-1);
                    const auto& act=s_x[cur][tok];
                    D4 av0={act.qs[0],act.qs[1],act.qs[2],act.qs[3]};
                    D4 av1={act.qs[4],act.qs[5],act.qs[6],act.qs[7]};
                    D8 dot=__builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true,av0,true,bv[0],D8{},false);
                    dot=__builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true,av1,true,bv[1],dot,false);
                    #pragma unroll
                    for(int j=0;j<8;++j){
                        const int row_t=min(16*a+2*j+hi,valid-1);
                        const float dd=s_x[cur][row_t].d;
                        const int v0=F==18?(scale*dot[j]+dot[j]/2)/2:scale*dot[j];
                        total[a][j]=fmaf(bd*dd,float(v0),total[a][j]);
                    }
                }
                if(t+1<NB) __syncthreads();
            }
        }
    }
    #pragma unroll
    for(int a=0;a<Tiles;++a){
        #pragma unroll
        for(int j=0;j<8;++j){
            const int row_tok=16*a+2*j+hi;
            if(row_tok<valid)out[row_tok*N+r]=total[a][j];
        }
    }
}
template<int F, int K>
__device__ __forceinline__ void expert_fast_v2_dispatch(const uint8_t* w,const Q8ActBlock* in,
        float* out,int rows,const int* map,int stride,int slots){
    const int p=blockIdx.z;
    if(p>=(map[3*slots]&65535))return;
    const int d=map[p], e=d&255, start=(d>>8)&65535, valid=d>>24;
    w+=size_t(e)*stride;
    in+=size_t(start)*(K/32);
    out+=size_t(start)*rows;
    if(valid>16)expert_fast_v2_impl<F,K,2>(w,in,out,valid);
    else expert_fast_v2_impl<F,K,1>(w,in,out,valid);
}
#define EXPS_FAST_V2(name,F,K) extern "C" __global__ __launch_bounds__(128) void name##_fast_v2(const uint8_t* w,int fmt,const Q8ActBlock* in,float* out,int k,int n,const int* map,int stride,int slots){expert_fast_v2_dispatch<F,K>(w,in,out,n,map,stride,slots);}
EXPS_FAST_V2(gu_q4k,12,2048)
EXPS_FAST_V2(gu_q5k,13,2048)
EXPS_FAST_V2(gu_iq3xxs,18,2048)
EXPS_FAST_V2(gu_iq3s,21,2048)
EXPS_FAST_V2(gu_iq4xs,23,2048)
EXPS_FAST_V2(down_q4k,12,512)
EXPS_FAST_V2(down_q5k,13,512)
EXPS_FAST_V2(down_q6k,14,512)
EXPS_FAST_V2(down_iq3s,21,512)
EXPS_FAST_V2(down_iq4xs,23,512)

// Phase 6-A4 / 9-C: Double-buffered Fused Gate+Up+SiLU fast_v2 (s_x[2][32] = 2.56 KB LDS,
// hoisted load indices eliminating inner /10 %10, 1 __syncthreads() per g).
template<int F, int Tiles>
__device__ __forceinline__ void gu_fused_fast_v2_impl(
        const uint8_t* wg,const uint8_t* wu,const Q8ActBlock* x,float* out,int valid){
    constexpr int K=2048, N=512, NB=64;
    constexpr int S=F==12?144:F==13?176:F==18?98:F==21?110:136;
    const int id=threadIdx.x, l=id&31, wave=id>>5, hi=l>>4;
    const int r=blockIdx.x*64+wave*16+(l&15);
    __shared__ Q8ActBlock s_x[2][Tiles*16];
    const int n_u32=valid*10;
    uint32_t ld_pack=0; int ld_n=0;
    for(int idx=id;idx<n_u32;idx+=128){ ld_pack|=uint32_t((idx/10)|((idx%10)<<5))<<(ld_n*9); ++ld_n; }
    auto stage_x=[&](int buf,int t){
        for(int i=0;i<ld_n;++i){
            const int p=(ld_pack>>(i*9))&511;
            const int tok=p&31, wi=p>>5;
            reinterpret_cast<uint32_t*>(&s_x[buf][tok])[wi]=
                reinterpret_cast<const uint32_t*>(&x[tok*NB+t])[wi];
        }
    };
    stage_x(0,0);
    __syncthreads();
    DF8 tot_g[Tiles], tot_u[Tiles];
    #pragma unroll
    for(int a=0;a<Tiles;++a){ tot_g[a]=DF8{}; tot_u[a]=DF8{}; }

    #pragma unroll 1
    for(int sb=0;sb<8;++sb){
        const uint8_t* bg=wg+(size_t(r)*8+sb)*S;
        const uint8_t* bu=wu+(size_t(r)*8+sb)*S;
        if constexpr(F==12 || F==13){
            const float bdg=load_f16_align2(bg), bmg=load_f16_align2(bg+2);
            const float bdu=load_f16_align2(bu), bmu=load_f16_align2(bu+2);
            const uint8_t* scg=bg+4; const uint8_t* scu=bu+4;
            DF8 vg[Tiles], cg[Tiles], vu[Tiles], cu[Tiles];
            #pragma unroll
            for(int a=0;a<Tiles;++a){ vg[a]=DF8{}; cg[a]=DF8{}; vu[a]=DF8{}; cu[a]=DF8{}; }
            #pragma unroll 1
            for(int g=0;g<8;++g){
                const int t=sb*8+g;
                const int cur=t&1, nxt=cur^1;
                if(t+1<NB) stage_x(nxt,t+1);
                const int sg_i=g<4?scg[g]&63:(scg[4+g]&15)|((scg[g-4]>>6)<<4);
                const int mg_i=g<4?scg[g+4]&63:(scg[4+g]>>4)|((scg[g]>>6)<<4);
                const int su_i=g<4?scu[g]&63:(scu[4+g]&15)|((scu[g-4]>>6)<<4);
                const int mu_i=g<4?scu[g+4]&63:(scu[4+g]>>4)|((scu[g]>>6)<<4);
                const int shift=(g&1)*4;
                D4 bvg[2], bvu[2];
                #pragma unroll
                for(int h=0;h<2;++h){
                    #pragma unroll
                    for(int j=0;j<4;++j){
                        const int off=(F==13?48:16)+(g>>1)*32+16*h+4*j;
                        uint32_t qg=(load_u32_unaligned(bg+off)>>shift)&0x0f0f0f0fu;
                        uint32_t qu=(load_u32_unaligned(bu+off)>>shift)&0x0f0f0f0fu;
                        if constexpr(F==13){
                            qg|=((load_u32_unaligned(bg+16+16*h+4*j)>>g)&0x01010101u)<<4;
                            qu|=((load_u32_unaligned(bu+16+16*h+4*j)>>g)&0x01010101u)<<4;
                        }
                        bvg[h][j]=int(qg); bvu[h][j]=int(qu);
                    }
                }
                #pragma unroll
                for(int a=0;a<Tiles;++a){
                    const auto& act=s_x[cur][min(16*a+(l&15),valid-1)];
                    D4 av0={act.qs[0],act.qs[1],act.qs[2],act.qs[3]};
                    D4 av1={act.qs[4],act.qs[5],act.qs[6],act.qs[7]};
                    D8 dg=__builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true,av0,false,bvg[0],D8{},false);
                    dg=__builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true,av1,false,bvg[1],dg,false);
                    D8 du=__builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true,av0,false,bvu[0],D8{},false);
                    du=__builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true,av1,false,bvu[1],du,false);
                    #pragma unroll
                    for(int j=0;j<8;++j){
                        const auto& ra=s_x[cur][min(16*a+2*j+hi,valid-1)];
                        vg[a][j]+=ra.d*float(dg[j]*sg_i); cg[a][j]+=ra.d*float(ra.sum_qs*mg_i);
                        vu[a][j]+=ra.d*float(du[j]*su_i); cu[a][j]+=ra.d*float(ra.sum_qs*mu_i);
                    }
                }
                if(t+1<NB) __syncthreads();
            }
            #pragma unroll
            for(int a=0;a<Tiles;++a){
                #pragma unroll
                for(int j=0;j<8;++j){
                    tot_g[a][j]=fmaf(bdg,vg[a][j],fmaf(-bmg,cg[a][j],tot_g[a][j]));
                    tot_u[a][j]=fmaf(bdu,vu[a][j],fmaf(-bmu,cu[a][j],tot_u[a][j]));
                }
            }
        }else{
            const float bdg=load_f16_align2(bg), bdu=load_f16_align2(bu);
            const uint16_t shg=F==23?(uint16_t(bg[2])|(uint16_t(bg[3])<<8)):0;
            const uint16_t shu=F==23?(uint16_t(bu[2])|(uint16_t(bu[3])<<8)):0;
            const uint32_t slg=F==23?load_u32_align2(bg+4):0, slu=F==23?load_u32_align2(bu+4):0;
            #pragma unroll 1
            for(int g=0;g<8;++g){
                const int t=sb*8+g;
                const int cur=t&1, nxt=cur^1;
                if(t+1<NB) stage_x(nxt,t+1);
                const unsigned auxg=F==18?load_u32_align2(bg+66+4*g):0;
                const unsigned auxu=F==18?load_u32_align2(bu+66+4*g):0;
                D4 bvg[2], bvu[2];
                if constexpr(F==23){
                    #pragma unroll
                    for(int j=0;j<4;++j){
                        const uint32_t qg=load_u32_unaligned(bg+8+16*g+4*j);
                        const uint32_t qu=load_u32_unaligned(bu+8+16*g+4*j);
                        bvg[0][j]=iq4_lookup(qg); bvg[1][j]=iq4_lookup(qg>>4);
                        bvu[0][j]=iq4_lookup(qu); bvu[1][j]=iq4_lookup(qu>>4);
                    }
                }else{
                    #pragma unroll
                    for(int h=0;h<2;++h){
                        #pragma unroll
                        for(int j=0;j<4;++j){
                            const int k=4*h+j;
                            if constexpr(F==18){
                                const unsigned sg_s=ksigns_iq2xs[(auxg>>(7*(k/2)))&127];
                                const unsigned su_s=ksigns_iq2xs[(auxu>>(7*(k/2)))&127];
                                bvg[h][j]=q4_bw_negate_bytes4(iq3xxs_grid[bg[2+8*g+k]],(sg_s>>(4*(k&1)))&15u);
                                bvu[h][j]=q4_bw_negate_bytes4(iq3xxs_grid[bu[2+8*g+k]],(su_s>>(4*(k&1)))&15u);
                            }else{
                                const unsigned qg=iq3s_grid[bg[2+8*g+k]+256*((bg[66+g]>>k)&1)];
                                const unsigned sg_s=(bg[74+4*g+k/2]>>(4*(k&1)))&15u;
                                const unsigned qu=iq3s_grid[bu[2+8*g+k]+256*((bu[66+g]>>k)&1)];
                                const unsigned su_s=(bu[74+4*g+k/2]>>(4*(k&1)))&15u;
                                bvg[h][j]=q4_bw_negate_bytes4(qg,sg_s);
                                bvu[h][j]=q4_bw_negate_bytes4(qu,su_s);
                            }
                        }
                    }
                }
                const int scg=F==23 ? int((slg>>(4*g))&15u)+16*int((shg>>(2*g))&3u)-32 :
                              F==21 ? 1+2*((bg[106+g/2]>>(4*(g&1)))&15) : int(auxg>>28);
                const int scu=F==23 ? int((slu>>(4*g))&15u)+16*int((shu>>(2*g))&3u)-32 :
                              F==21 ? 1+2*((bu[106+g/2]>>(4*(g&1)))&15) : int(auxu>>28);
                #pragma unroll
                for(int a=0;a<Tiles;++a){
                    const auto& act=s_x[cur][min(16*a+(l&15),valid-1)];
                    D4 av0={act.qs[0],act.qs[1],act.qs[2],act.qs[3]};
                    D4 av1={act.qs[4],act.qs[5],act.qs[6],act.qs[7]};
                    D8 dg=__builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true,av0,true,bvg[0],D8{},false);
                    dg=__builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true,av1,true,bvg[1],dg,false);
                    D8 du=__builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true,av0,true,bvu[0],D8{},false);
                    du=__builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true,av1,true,bvu[1],du,false);
                    #pragma unroll
                    for(int j=0;j<8;++j){
                        const float dd=s_x[cur][min(16*a+2*j+hi,valid-1)].d;
                        const int vg_i=F==18?(scg*dg[j]+dg[j]/2)/2:scg*dg[j];
                        const int vu_i=F==18?(scu*du[j]+du[j]/2)/2:scu*du[j];
                        tot_g[a][j]=fmaf(bdg*dd,float(vg_i),tot_g[a][j]);
                        tot_u[a][j]=fmaf(bdu*dd,float(vu_i),tot_u[a][j]);
                    }
                }
                if(t+1<NB) __syncthreads();
            }
        }
    }
    #pragma unroll
    for(int a=0;a<Tiles;++a){
        #pragma unroll
        for(int j=0;j<8;++j){
            const int row_tok=16*a+2*j+hi;
            if(row_tok<valid){
                const float gv=tot_g[a][j];
                out[size_t(row_tok)*N+r]=(gv/(1.f+expf(-gv)))*tot_u[a][j];
            }
        }
    }
}
template<int F>
__device__ __forceinline__ void gu_fused_fast_v2_dispatch(
        const uint8_t* wg,const uint8_t* wu,const Q8ActBlock* in,float* out,
        const int* map,int stride,int slots){
    const int p=blockIdx.z;
    if(p>=(map[3*slots]&65535))return;
    const int d=map[p], e=d&255, start=(d>>8)&65535, valid=d>>24;
    wg+=size_t(e)*stride; wu+=size_t(e)*stride;
    in+=size_t(start)*64;
    out+=size_t(start)*512;
    if(valid>16)gu_fused_fast_v2_impl<F,2>(wg,wu,in,out,valid);
    else gu_fused_fast_v2_impl<F,1>(wg,wu,in,out,valid);
}
#define EXPS_GU_FUSED(name,F) extern "C" __global__ __launch_bounds__(128) void name##_fused_fast_v2(const uint8_t* wg,const uint8_t* wu,const Q8ActBlock* in,float* out,const int* map,int stride,int slots){gu_fused_fast_v2_dispatch<F>(wg,wu,in,out,map,stride,slots);}
EXPS_GU_FUSED(gu_q4k,12)
EXPS_GU_FUSED(gu_q5k,13)
EXPS_GU_FUSED(gu_iq3xxs,18)
EXPS_GU_FUSED(gu_iq3s,21)
EXPS_GU_FUSED(gu_iq4xs,23)

extern "C" __global__ __launch_bounds__(256) void moe_small_silu_mul(
        float* pg,const float* pu,int rows,const int* map,int slots){
    const int p=blockIdx.z;
    if(p>=map[4*slots+1])return;
    const int desc=map[slots-1-p], start=(desc>>8)&65535, pad=desc>>24;
    const int j=blockIdx.x*256+threadIdx.x;
    if(j>=pad*rows)return;
    const size_t idx=size_t(start)*rows+j;
    const float gv=pg[idx];
    pg[idx]=(gv/(1.f+expf(-gv)))*pu[idx];
}

extern "C" __global__ __launch_bounds__(256) void q4_pack_paired_q8(
        const float* paired,Q8ActBlock* gathered,const int* map,int cols,int slots){
    const int padded=(map[3*slots]>>16)&65535;
    const int blk256=blockIdx.x;
    if(blk256*256>=padded*cols)return;
    __shared__ float row[256];
    const int t=threadIdx.x;
    row[t]=paired[size_t(blk256)*256+t];
    __syncthreads();
    pack_gqa_head(row,gathered,blk256,t,256);
}
#undef EXPS_FAST_V2

// Phase 4-B2: Split expert slots into unpadded WMMA tiles (valid=5..32) at map[0..wmma-1]
// and tiny scalar tail tiles (pad=2|4) at map[slots-1-s]. Eliminates ~47% scalar fallback
// and 75-93.75% empty CTA shells while preserving max_abs = 0.0 bit-exactness.
extern "C" __global__ void moe_tiles_wmma(const int* ids,int* map,int slots){
    __shared__ int cursor[256], wmma_cnt, small_cnt, padded;
    __shared__ uint16_t order[8192];
    int e=threadIdx.x;
    cursor[e]=0;
    if(!e)wmma_cnt=small_cnt=padded=0;
    __syncthreads();
    for(int i=e;i<slots;i+=256)atomicAdd(cursor+ids[i],1);
    __syncthreads();
    int n=cursor[e], first=n;
    for(int shift=1;shift<256;shift*=2){
        int add=e>=shift?cursor[e-shift]:0;
        __syncthreads();
        first+=add;
        cursor[e]=first;
        __syncthreads();
    }
    first-=n;
    cursor[e]=first;
    __syncthreads();
    for(int i=e;i<slots;i+=256)order[atomicAdd(cursor+ids[i],1)]=i;
    __syncthreads();
    if(n){
        int full32=n/32, rem=n%32;
        int extra_w=(rem>=5)?1:0;
        int w_tiles=full32+extra_w;
        int s_pad=(rem>=1 && rem<5)?(rem<=2?2:4):0;
        int alloc=full32*32+(extra_w?rem:0)+s_pad;
        int base=atomicAdd(&padded,alloc);
        if(w_tiles){
            int d0=atomicAdd(&wmma_cnt,w_tiles);
            for(int j=0;j<full32;j++)
                map[d0+j]=e|((base+j*32)<<8)|(32<<24);
            if(extra_w)
                map[d0+full32]=e|((base+full32*32)<<8)|(rem<<24);
        }
        if(s_pad){
            int s0=atomicAdd(&small_cnt,1);
            map[slots-1-s0]=e|((base+full32*32)<<8)|(s_pad<<24);
        }
        for(int i=0;i<alloc;i++){
            int slot=order[first+min(i,n-1)];
            map[slots+base+i]=slot;
            if(i<n)map[3*slots+1+slot]=base+i;
        }
    }
    __syncthreads();
    if(!e){
        map[3*slots]=wmma_cnt|(padded<<16);
        map[4*slots+1]=small_cnt;
    }
}

extern "C" __global__ void moe_project_small(const uint8_t* w,int fmt,const Q8ActBlock* in,
        float* out,int cols,int rows,const int* map,int stride,int slots){
    int p=blockIdx.z;
    if(p>=map[4*slots+1])return;
    int desc=map[slots-1-p], start=(desc>>8)&65535;
    w+=size_t(desc&255)*stride;
    in+=size_t(start)*(cols/32);
    out+=size_t(start)*rows;
    if((desc>>24)==4)moe_dot<4>(w,fmt,in,out,cols,rows);
    else moe_dot<2>(w,fmt,in,out,cols,rows);
}

// Phase 4-B2/4-C: 4-wave col=f ordered Q4_K / Q5_K MoE WMMA (K=512 Down or K=2048 Gate/Up).
// 8 bit-reversed steps, 16 rows/CTA (100% active grid), Tiles=1|2, ds_read_b128 meta broadcast.
template<bool Five, int K, int Tiles>
__device__ __forceinline__ void moe_k_v2_impl(const uint8_t* w,const Q8ActBlock* x,float* out,int valid){
    constexpr int N=1048576/K, NB=K/32, BLOCKS=K/256, SB=Five?176:144;
    const int l=threadIdx.x&31, f=threadIdx.x>>5;
    const int hi=l>>4;
    const int r=blockIdx.x*16+(l&15);
    if(r>=N)return;
    w+=size_t(r)*(BLOCKS*SB);
    __shared__ uint2 s_meta[4][2][8];
    DF8 tree[3][Tiles], total[Tiles];
    #pragma unroll 1
    for(int step=0;step<8;step++){
        int u=(step>>2)|(step&2)|((step&1)<<2);
        int b0=u>>2, pair=u&3;
        #pragma unroll
        for(int a=0;a<Tiles;a++)total[a]=DF8{};
        #pragma unroll 1
        for(int b=b0;b<BLOCKS;b+=2){
            const uint8_t* p=w+b*SB;
            const uint8_t* sc=p+4;
            float dw=load_f16_align2(p), dmin=load_f16_align2(p+2);
            uint32_t qh0=0, qh1=0;
            if constexpr(Five){
                qh0=load_u32_unaligned(p+16+4*f);
                qh1=load_u32_unaligned(p+32+4*f);
            }
            const uint8_t* ql=p+(Five?48:16)+pair*32+4*f;
            uint32_t ql0=load_u32_unaligned(ql);
            uint32_t ql1=load_u32_unaligned(ql+16);
            D4 bv[2];
            int sv[2], mv[2];
            #pragma unroll
            for(int parity=0;parity<2;parity++){
                int g=2*pair+parity;
                sv[parity]=g<4 ? sc[g]&63 : (sc[4+g]&15)|((sc[g-4]>>6)<<4);
                mv[parity]=g<4 ? sc[g+4]&63 : (sc[4+g]>>4)|((sc[g]>>6)<<4);
                uint32_t v0=(ql0>>(parity*4))&0x0f0f0f0fu;
                uint32_t v1=(ql1>>(parity*4))&0x0f0f0f0fu;
                if constexpr(Five){
                    v0|=((qh0>>g)&0x01010101u)<<4;
                    v1|=((qh1>>g)&0x01010101u)<<4;
                }
                bv[parity]=D4{int(v0),int(v1),0,0};
            }
            #pragma unroll
            for(int a=0;a<Tiles;a++){
                int tok=min(16*a+(l&15),valid-1);
                DF8 weighted={}, corr={};
                #pragma unroll
                for(int parity=0;parity<2;parity++){
                    int g=2*pair+parity;
                    const auto& act=x[tok*NB+8*b+g];
                    D4 av={int(act.qs[f]),int(act.qs[f+4]),0,0};
                    int sx=__builtin_amdgcn_sudot4(true,0x01010101,true,av[0],0,false);
                    sx=__builtin_amdgcn_sudot4(true,0x01010101,true,av[1],sx,false);
                    if(l<16)s_meta[f][l&1][l>>1]=make_uint2(__float_as_uint(act.d),unsigned(sx));
                    D8 dot=__builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true,av,false,bv[parity],D8{},false);
                    __builtin_amdgcn_wave_barrier();
                    #pragma unroll
                    for(int j=0;j<8;j+=2){
                        uint4 mm=*reinterpret_cast<const uint4*>(&s_meta[f][hi][j]);
                        float dx0=__uint_as_float(mm.x), dx1=__uint_as_float(mm.z);
                        int sx0=int(mm.y), sx1=int(mm.w);
                        weighted[j]+=dx0*float(dot[j]*sv[parity]);
                        corr[j]+=dx0*float(sx0*mv[parity]);
                        weighted[j+1]+=dx1*float(dot[j+1]*sv[parity]);
                        corr[j+1]+=dx1*float(sx1*mv[parity]);
                    }
                    __builtin_amdgcn_wave_barrier();
                }
                #pragma unroll
                for(int j=0;j<8;j++)total[a][j]+=fmaf(dw,weighted[j],-dmin*corr[j]);
            }
        }
        #pragma unroll
        for(int a=0;a<Tiles;a++){
            if(!(step&1))tree[0][a]=total[a];
            else if(!(step&2))tree[1][a]=tree[0][a]+total[a];
            else if(!(step&4))tree[2][a]=tree[1][a]+(tree[0][a]+total[a]);
            else total[a]=tree[2][a]+(tree[1][a]+(tree[0][a]+total[a]));
        }
    }
    __shared__ float partial[Tiles][4][8][32];
    #pragma unroll
    for(int a=0;a<Tiles;a++)
        for(int j=0;j<8;j++)partial[a][f][j][l]=total[a][j];
    __syncthreads();
    #pragma unroll
    for(int a=0;a<Tiles;a++){
        #pragma unroll
        for(int j=0;j<2;j++){
            int u=2*f+j;
            int row_tok=16*a+2*u+(l>>4);
            if(row_tok<valid){
                out[row_tok*N+r]=(partial[a][0][u][l]+partial[a][2][u][l])+
                    (partial[a][1][u][l]+partial[a][3][u][l]);
            }
        }
    }
}

template<bool Five, int K>
__device__ __forceinline__ void moe_k_v2_dispatch(const uint8_t* w,const Q8ActBlock* in,
        float* out,int rows,const int* map,int stride,int slots){
    int p=blockIdx.z;
    if(p>=(map[3*slots]&65535))return;
    int d=map[p], e=d&255, start=(d>>8)&65535, valid=d>>24;
    w+=size_t(e)*stride;
    in+=size_t(start)*(K/32);
    out+=size_t(start)*rows;
    if(valid>16)moe_k_v2_impl<Five,K,2>(w,in,out,valid);
    else moe_k_v2_impl<Five,K,1>(w,in,out,valid);
}

extern "C" __global__ void down_q4k_v2(const uint8_t* w,int fmt,const Q8ActBlock* in,
        float* out,int k,int n,const int* map,int stride,int slots){
    moe_k_v2_dispatch<false,512>(w,in,out,n,map,stride,slots);
}
extern "C" __global__ void down_q5k_v2(const uint8_t* w,int fmt,const Q8ActBlock* in,
        float* out,int k,int n,const int* map,int stride,int slots){
    moe_k_v2_dispatch<true,512>(w,in,out,n,map,stride,slots);
}
extern "C" __global__ void gu_q4k_v2(const uint8_t* w,int fmt,const Q8ActBlock* in,
        float* out,int k,int n,const int* map,int stride,int slots){
    moe_k_v2_dispatch<false,2048>(w,in,out,n,map,stride,slots);
}
extern "C" __global__ void gu_q5k_v2(const uint8_t* w,int fmt,const Q8ActBlock* in,
        float* out,int k,int n,const int* map,int stride,int slots){
    moe_k_v2_dispatch<true,2048>(w,in,out,n,map,stride,slots);
}

// Phase 7-A1: 2-row-tile (32 rows/WG) bit-exact ordered Q4_K / Q5_K MoE Down WMMA (K=512, N=2048).
// Halves x loads, sudot4(sx), and WG launches; eliminates wave_barriers via __shfl (max_abs = 0.0).
template<bool Five, int Tiles>
__device__ __forceinline__ void moe_k_down_r2_impl(const uint8_t* w,const Q8ActBlock* x,float* out,int valid){
    constexpr int NB=16, SB=Five?176:144, N=2048;
    const int l=threadIdx.x&31, f=threadIdx.x>>5, hi=l>>4;
    const int r0=blockIdx.x*32+(l&15);
    __shared__ float s_tree[2][2][4][Tiles][8][32];
    DF8 tree0[2][Tiles], total[2][Tiles];
    #pragma unroll 1
    for(int step=0;step<8;step++){
        int u=(step>>2)|(step&2)|((step&1)<<2);
        int b=u>>2, pair=u&3;
        float dw[2], dmin[2];
        D4 bv[2][2];
        int sv[2][2], mv[2][2];
        #pragma unroll
        for(int rr=0;rr<2;rr++){
            const uint8_t* p=w+size_t(r0+16*rr)*(2*SB)+b*SB;
            const uint8_t* sc=p+4;
            dw[rr]=load_f16_align2(p);
            dmin[rr]=load_f16_align2(p+2);
            uint32_t qh0=0, qh1=0;
            if constexpr(Five){
                qh0=load_u32_unaligned(p+16+4*f);
                qh1=load_u32_unaligned(p+32+4*f);
            }
            const uint8_t* ql=p+(Five?48:16)+pair*32+4*f;
            uint32_t ql0=load_u32_unaligned(ql);
            uint32_t ql1=load_u32_unaligned(ql+16);
            #pragma unroll
            for(int parity=0;parity<2;parity++){
                int g=2*pair+parity;
                sv[rr][parity]=g<4 ? sc[g]&63 : (sc[4+g]&15)|((sc[g-4]>>6)<<4);
                mv[rr][parity]=g<4 ? sc[g+4]&63 : (sc[4+g]>>4)|((sc[g]>>6)<<4);
                uint32_t v0=(ql0>>(parity*4))&0x0f0f0f0fu;
                uint32_t v1=(ql1>>(parity*4))&0x0f0f0f0fu;
                if constexpr(Five){
                    v0|=((qh0>>g)&0x01010101u)<<4;
                    v1|=((qh1>>g)&0x01010101u)<<4;
                }
                bv[rr][parity]=D4{int(v0),int(v1),0,0};
            }
        }
        #pragma unroll
        for(int a=0;a<Tiles;a++){
            int tok=min(16*a+(l&15),valid-1);
            DF8 weighted[2]={}, corr[2]={};
            #pragma unroll
            for(int parity=0;parity<2;parity++){
                int g=2*pair+parity;
                const auto& act=x[tok*NB+8*b+g];
                D4 av={int(act.qs[f]),int(act.qs[f+4]),0,0};
                int sx=__builtin_amdgcn_sudot4(true,0x01010101,true,av[0],0,false);
                sx=__builtin_amdgcn_sudot4(true,0x01010101,true,av[1],sx,false);
                #pragma unroll
                for(int rr=0;rr<2;rr++){
                    D8 dot=__builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true,av,false,bv[rr][parity],D8{},false);
                    #pragma unroll
                    for(int j=0;j<8;j++){
                        float dx=__shfl(act.d,2*j+hi);
                        int sx_j=__shfl(sx,2*j+hi);
                        weighted[rr][j]+=dx*float(dot[j]*sv[rr][parity]);
                        corr[rr][j]+=dx*float(sx_j*mv[rr][parity]);
                    }
                }
            }
            #pragma unroll
            for(int rr=0;rr<2;rr++){
                #pragma unroll
                for(int j=0;j<8;j++) total[rr][a][j]=fmaf(dw[rr],weighted[rr][j],-dmin[rr]*corr[rr][j]);
            }
        }
        #pragma unroll
        for(int rr=0;rr<2;rr++){
            #pragma unroll
            for(int a=0;a<Tiles;a++){
                if(!(step&1)) tree0[rr][a]=total[rr][a];
                else if(!(step&2)){
                    #pragma unroll
                    for(int j=0;j<8;j++) s_tree[0][rr][f][a][j][l]=tree0[rr][a][j]+total[rr][a][j];
                }else if(!(step&4)){
                    #pragma unroll
                    for(int j=0;j<8;j++) s_tree[1][rr][f][a][j][l]=s_tree[0][rr][f][a][j][l]+(tree0[rr][a][j]+total[rr][a][j]);
                }else{
                    #pragma unroll
                    for(int j=0;j<8;j++) total[rr][a][j]=s_tree[1][rr][f][a][j][l]+(s_tree[0][rr][f][a][j][l]+(tree0[rr][a][j]+total[rr][a][j]));
                }
            }
        }
    }
    __syncthreads();
    #pragma unroll
    for(int rr=0;rr<2;rr++)
        for(int a=0;a<Tiles;a++)
            for(int j=0;j<8;j++) s_tree[0][rr][f][a][j][l]=total[rr][a][j];
    __syncthreads();
    #pragma unroll
    for(int rr=0;rr<2;rr++){
        #pragma unroll
        for(int a=0;a<Tiles;a++){
            #pragma unroll
            for(int j=0;j<2;j++){
                int u=2*f+j;
                int row_tok=16*a+2*u+hi;
                if(row_tok<valid){
                    out[row_tok*N+(r0+16*rr)]=(s_tree[0][rr][0][a][u][l]+s_tree[0][rr][2][a][u][l])+
                        (s_tree[0][rr][1][a][u][l]+s_tree[0][rr][3][a][u][l]);
                }
            }
        }
    }
}
template<bool Five>
__device__ __forceinline__ void moe_k_down_r2_dispatch(const uint8_t* w,const Q8ActBlock* in,
        float* out,int rows,const int* map,int stride,int slots){
    int p=blockIdx.z;
    if(p>=(map[3*slots]&65535))return;
    int d=map[p], e=d&255, start=(d>>8)&65535, valid=d>>24;
    w+=size_t(e)*stride;
    in+=size_t(start)*16;
    out+=size_t(start)*rows;
    if(valid>16)moe_k_down_r2_impl<Five,2>(w,in,out,valid);
    else moe_k_down_r2_impl<Five,1>(w,in,out,valid);
}
extern "C" __global__ __launch_bounds__(128) void down_q4k_v2_r2(const uint8_t* w,int fmt,const Q8ActBlock* in,
        float* out,int k,int n,const int* map,int stride,int slots){
    moe_k_down_r2_dispatch<false>(w,in,out,n,map,stride,slots);
}
extern "C" __global__ __launch_bounds__(128) void down_q5k_v2_r2(const uint8_t* w,int fmt,const Q8ActBlock* in,
        float* out,int k,int n,const int* map,int stride,int slots){
    moe_k_down_r2_dispatch<true>(w,in,out,n,map,stride,slots);
}

// Phase 9-B1: 16 KB LDS 2-row-tile (32 rows/CTA) bit-exact ordered Q4_K / Q5_K MoE Down WMMA.
// Keeps tree0/tree1 in registers and only tree2 in 16 KB LDS (2 WGs/CU, 0 spills, 0 wave_barriers).
template<bool Five, int Tiles>
__device__ __forceinline__ void moe_k_down_r2_16k_impl(const uint8_t* w,const Q8ActBlock* x,float* out,int valid){
    constexpr int NB=16, SB=Five?176:144, N=2048;
    const int l=threadIdx.x&31, f=threadIdx.x>>5, hi=l>>4;
    const int r0=blockIdx.x*32+(l&15);
    __shared__ float s_tree2[2][Tiles][4][8][32];
    DF8 tree0[2][Tiles], tree1[2][Tiles];
    #pragma unroll 1
    for(int step=0;step<8;step++){
        const int u=(step>>2)|(step&2)|((step&1)<<2);
        const int b=u>>2, pair=u&3;
        float dw[2], dmin[2];
        D4 bv[2][2];
        int sv[2][2], mv[2][2];
        #pragma unroll
        for(int rr=0;rr<2;rr++){
            const uint8_t* p=w+size_t(r0+16*rr)*(2*SB)+b*SB;
            const uint8_t* sc=p+4;
            dw[rr]=load_f16_align2(p); dmin[rr]=load_f16_align2(p+2);
            uint32_t qh0=0, qh1=0;
            if constexpr(Five){
                qh0=load_u32_unaligned(p+16+4*f);
                qh1=load_u32_unaligned(p+32+4*f);
            }
            const uint8_t* ql=p+(Five?48:16)+pair*32+4*f;
            const uint32_t ql0=load_u32_unaligned(ql);
            const uint32_t ql1=load_u32_unaligned(ql+16);
            #pragma unroll
            for(int parity=0;parity<2;parity++){
                const int g=2*pair+parity;
                sv[rr][parity]=g<4 ? sc[g]&63 : (sc[4+g]&15)|((sc[g-4]>>6)<<4);
                mv[rr][parity]=g<4 ? sc[g+4]&63 : (sc[4+g]>>4)|((sc[g]>>6)<<4);
                uint32_t v0=(ql0>>(parity*4))&0x0f0f0f0fu;
                uint32_t v1=(ql1>>(parity*4))&0x0f0f0f0fu;
                if constexpr(Five){
                    v0|=((qh0>>g)&0x01010101u)<<4;
                    v1|=((qh1>>g)&0x01010101u)<<4;
                }
                bv[rr][parity]=D4{int(v0),int(v1),0,0};
            }
        }
        #pragma unroll
        for(int a=0;a<Tiles;a++){
            const int tok=min(16*a+(l&15),valid-1);
            #pragma unroll
            for(int rr=0;rr<2;rr++){
                DF8 w0={}, c0={};
                #pragma unroll
                for(int parity=0;parity<2;parity++){
                    const int g=2*pair+parity;
                    const auto& act=x[tok*NB+8*b+g];
                    const D4 av={int(act.qs[f]),int(act.qs[f+4]),0,0};
                    int sx=__builtin_amdgcn_sudot4(true,0x01010101,true,av[0],0,false);
                    sx=__builtin_amdgcn_sudot4(true,0x01010101,true,av[1],sx,false);
                    const D8 dot=__builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true,av,false,bv[rr][parity],D8{},false);
                    #pragma unroll
                    for(int j=0;j<8;j++){
                        const float dx=__shfl(act.d,2*j+hi);
                        const int sx_j=__shfl(sx,2*j+hi);
                        w0[j]+=dx*float(dot[j]*sv[rr][parity]);
                        c0[j]+=dx*float(sx_j*mv[rr][parity]);
                    }
                }
                DF8 t0;
                #pragma unroll
                for(int j=0;j<8;j++) t0[j]=fmaf(dw[rr],w0[j],-dmin[rr]*c0[j]);
                if(!(step&1)) tree0[rr][a]=t0;
                else if(!(step&2)) tree1[rr][a]=tree0[rr][a]+t0;
                else if(!(step&4)){
                    #pragma unroll
                    for(int j=0;j<8;j++) s_tree2[rr][a][f][j][l]=tree1[rr][a][j]+(tree0[rr][a][j]+t0[j]);
                }else{
                    #pragma unroll
                    for(int j=0;j<8;j++) tree0[rr][a][j]=s_tree2[rr][a][f][j][l]+(tree1[rr][a][j]+(tree0[rr][a][j]+t0[j]));
                }
            }
        }
    }
    __syncthreads();
    #pragma unroll
    for(int rr=0;rr<2;rr++)
        for(int a=0;a<Tiles;a++)
            for(int j=0;j<8;j++) s_tree2[rr][a][f][j][l]=tree0[rr][a][j];
    __syncthreads();
    #pragma unroll
    for(int rr=0;rr<2;rr++){
        #pragma unroll
        for(int a=0;a<Tiles;a++){
            #pragma unroll
            for(int j=0;j<2;j++){
                const int u=2*f+j;
                const int row_tok=16*a+2*u+hi;
                if(row_tok<valid){
                    out[row_tok*N+(r0+16*rr)]=(s_tree2[rr][a][0][u][l]+s_tree2[rr][a][2][u][l])+
                        (s_tree2[rr][a][1][u][l]+s_tree2[rr][a][3][u][l]);
                }
            }
        }
    }
}
template<bool Five>
__device__ __forceinline__ void moe_k_down_r2_16k_dispatch(const uint8_t* w,const Q8ActBlock* in,
        float* out,int rows,const int* map,int stride,int slots){
    const int p=blockIdx.z;
    if(p>=(map[3*slots]&65535))return;
    const int d=map[p], e=d&255, start=(d>>8)&65535, valid=d>>24;
    w+=size_t(e)*stride;
    in+=size_t(start)*16;
    out+=size_t(start)*rows;
    if(valid>16) moe_k_down_r2_16k_impl<Five,2>(w,in,out,valid);
    else moe_k_down_r2_16k_impl<Five,1>(w,in,out,valid);
}
extern "C" __global__ __launch_bounds__(128) void down_q4k_v2_r2_16k(const uint8_t* w,int fmt,const Q8ActBlock* in,
        float* out,int k,int n,const int* map,int stride,int slots){
    moe_k_down_r2_16k_dispatch<false>(w,in,out,n,map,stride,slots);
}
extern "C" __global__ __launch_bounds__(128) void down_q5k_v2_r2_16k(const uint8_t* w,int fmt,const Q8ActBlock* in,
        float* out,int k,int n,const int* map,int stride,int slots){
    moe_k_down_r2_16k_dispatch<true>(w,in,out,n,map,stride,slots);
}

// Phase 9-B2: 100% bit-exact ordered Fused Gate+Up+SiLU for IQ4_XS / IQ3_XXS / IQ3_S (K=2048, N=512).
// Preserves expert_v2_impl exact FP32 accumulation order (max_abs = 0.0) while halving x loads and
// eliminating gate_scatter, up_scatter, routed q4_product_pack, and down moe_gather.
template<int F, int Tiles>
__device__ __forceinline__ void gu_fused_exact_v2_impl(
        const uint8_t* wg,const uint8_t* wu,const Q8ActBlock* x,float* out,int valid){
    constexpr int N=512, NB=64, S=F==18?98:F==21?110:136;
    const int l=threadIdx.x&31, wave=threadIdx.x>>5, hi=l>>4;
    const int r=blockIdx.x*16+(l&15);
    __shared__ float s_t2[2][Tiles][4][8][32];
    DF8 tg0[Tiles], tg1[Tiles], tu0[Tiles], tu1[Tiles];
    #pragma unroll 1
    for(int i=0;i<8;++i){
        const int u=__builtin_bitreverse32(unsigned(i+wave*8))>>27;
        #pragma unroll
        for(int m_idx=0;m_idx<2;++m_idx){
            DF8 val[Tiles];
            #pragma unroll
            for(int a=0;a<Tiles;++a) val[a]=DF8{};
            #pragma unroll 1
            for(int t=u;t<NB;t+=32){
                const int g=t&7;
                const uint8_t* b=(m_idx==0?wg:wu)+(size_t(r)*8+(t>>3))*S;
                const unsigned aux=F==18?load_u32_align2(b+66+4*g):0;
                D4 bv[2];
                #pragma unroll
                for(int h=0;h<2;++h){
                    #pragma unroll
                    for(int j=0;j<4;++j){
                        const int k=4*h+j;
                        if constexpr(F==18){
                            const unsigned s=ksigns_iq2xs[(aux>>(7*(k/2)))&127];
                            bv[h][j]=q4_bw_negate_bytes4(iq3xxs_grid[b[2+8*g+k]],(s>>(4*(k&1)))&15u);
                        }else if constexpr(F==23){
                            bv[h][j]=iq4_lookup(load_u32_unaligned(b+8+16*g+4*j)>>(4*h));
                        }else{
                            const unsigned q=iq3s_grid[b[2+8*g+k]+256*((b[66+g]>>k)&1)];
                            const unsigned s=(b[74+4*g+k/2]>>(4*(k&1)))&15u;
                            bv[h][j]=q4_bw_negate_bytes4(q,s);
                        }
                    }
                }
                const int sc=F==23 ? ((b[4+g/2]>>(4*(g&1)))&15)+16*((b[2+g/4]>>(2*(g&3)))&3)-32 :
                             F==21 ? 1+2*((b[106+g/2]>>(4*(g&1)))&15) : int(aux>>28);
                const float bd=load_f16_align2(b);
                #pragma unroll
                for(int a=0;a<Tiles;++a){
                    const int tok=min(16*a+(l&15),valid-1);
                    const auto& act=x[tok*NB+t];
                    const D4 av0={act.qs[0],act.qs[1],act.qs[2],act.qs[3]};
                    const D4 av1={act.qs[4],act.qs[5],act.qs[6],act.qs[7]};
                    D8 d=__builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true,av0,true,bv[0],D8{},false);
                    d=__builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true,av1,true,bv[1],d,false);
                    #pragma unroll
                    for(int j=0;j<8;++j){
                        const float dd=__shfl(act.d,2*j+hi);
                        const int vi=F==18?(sc*d[j]+d[j]/2)/2:sc*d[j];
                        val[a][j]=fmaf(bd*dd,float(vi),val[a][j]);
                    }
                }
            }
            #pragma unroll
            for(int a=0;a<Tiles;++a){
                DF8& t0=(m_idx==0)?tg0[a]:tu0[a];
                DF8& t1=(m_idx==0)?tg1[a]:tu1[a];
                if(!(i&1)) t0=val[a];
                else if(!(i&2)) t1=t0+val[a];
                else if(!(i&4)){
                    #pragma unroll
                    for(int j=0;j<8;++j) s_t2[m_idx][a][wave][j][l]=t1[j]+(t0[j]+val[a][j]);
                }else{
                    #pragma unroll
                    for(int j=0;j<8;++j) t0[j]=s_t2[m_idx][a][wave][j][l]+(t1[j]+(t0[j]+val[a][j]));
                }
            }
        }
    }
    __syncthreads();
    #pragma unroll
    for(int a=0;a<Tiles;++a)
        for(int j=0;j<8;++j){
            s_t2[0][a][wave][j][l]=tg0[a][j];
            s_t2[1][a][wave][j][l]=tu0[a][j];
        }
    __syncthreads();
    if(wave)return;
    #pragma unroll
    for(int a=0;a<Tiles;++a){
        #pragma unroll
        for(int j=0;j<8;++j){
            const int row_tok=16*a+2*j+hi;
            if(row_tok<valid){
                const float gv=(s_t2[0][a][0][j][l]+s_t2[0][a][1][j][l])+(s_t2[0][a][2][j][l]+s_t2[0][a][3][j][l]);
                const float uv=(s_t2[1][a][0][j][l]+s_t2[1][a][1][j][l])+(s_t2[1][a][2][j][l]+s_t2[1][a][3][j][l]);
                out[row_tok*N+r]=silu_f32(gv)*uv;
            }
        }
    }
}
template<int F>
__device__ __forceinline__ void gu_fused_exact_v2_dispatch(
        const uint8_t* wg,const uint8_t* wu,const Q8ActBlock* in,float* out,
        const int* map,int stride,int slots){
    const int p=blockIdx.z;
    if(p>=(map[3*slots]&65535))return;
    const int d=map[p], e=d&255, start=(d>>8)&65535, valid=d>>24;
    wg+=size_t(e)*stride; wu+=size_t(e)*stride;
    in+=size_t(start)*64;
    out+=size_t(start)*512;
    if(valid>16) gu_fused_exact_v2_impl<F,2>(wg,wu,in,out,valid);
    else gu_fused_exact_v2_impl<F,1>(wg,wu,in,out,valid);
}
extern "C" __global__ __launch_bounds__(128) void gu_iq3xxs_fused_exact_v2(const uint8_t* wg,const uint8_t* wu,const Q8ActBlock* in,float* out,const int* map,int stride,int slots){gu_fused_exact_v2_dispatch<18>(wg,wu,in,out,map,stride,slots);}
extern "C" __global__ __launch_bounds__(128) void gu_iq3s_fused_exact_v2(const uint8_t* wg,const uint8_t* wu,const Q8ActBlock* in,float* out,const int* map,int stride,int slots){gu_fused_exact_v2_dispatch<21>(wg,wu,in,out,map,stride,slots);}
extern "C" __global__ __launch_bounds__(128) void gu_iq4xs_fused_exact_v2(const uint8_t* wg,const uint8_t* wu,const Q8ActBlock* in,float* out,const int* map,int stride,int slots){gu_fused_exact_v2_dispatch<23>(wg,wu,in,out,map,stride,slots);}

// Phase 4-C: 4-wave col=f ordered Q6_K Down WMMA (K=512, N=2048, bit-exact with dense_batch<B,14>).
template<int Tiles>
__device__ __forceinline__ void down_q6k_v2_impl(const uint8_t* w,const Q8ActBlock* x,float* out,int valid){
    const int l=threadIdx.x&31, f=threadIdx.x>>5;
    const int hi=l>>4;
    const int r=blockIdx.x*16+(l&15);
    if(r>=2048)return;
    w+=size_t(r)*420;
    __shared__ float s_d[4][2][8];
    DF8 tree[3][Tiles], total[Tiles];
    #pragma unroll 1
    for(int step=0;step<8;step++){
        int u=(step>>2)|(step&2)|((step&1)<<2);
        int b=u>>2, half_idx=(u>>1)&1, group=u&1;
        const uint8_t* p=w+b*210;
        float dw=load_f16_align2(p+208);
        uint32_t lo0=load_u32_align2(p+64*half_idx+32*group+8*f);
        uint32_t lo1=load_u32_align2(p+64*half_idx+32*group+8*f+4);
        uint32_t hi0=load_u32_align2(p+128+32*half_idx+8*f);
        uint32_t hi1=load_u32_align2(p+128+32*half_idx+8*f+4);
        D4 bv[2];
        int sv[2];
        #pragma unroll
        for(int i=0;i<2;i++){
            int g=4*half_idx+group+2*i;
            sv[i]=int(int8_t(p[192+2*g+(f>>1)]));
            uint32_t q0=u6x4_to_s8x4(((lo0>>(4*i))&0x0f0f0f0fu)|(((hi0>>(2*group+4*i))&0x03030303u)<<4));
            uint32_t q1=u6x4_to_s8x4(((lo1>>(4*i))&0x0f0f0f0fu)|(((hi1>>(2*group+4*i))&0x03030303u)<<4));
            bv[i]=D4{int(q0),int(q1),0,0};
        }
        #pragma unroll
        for(int a=0;a<Tiles;a++){
            int tok=min(16*a+(l&15),valid-1);
            DF8 pair={};
            #pragma unroll
            for(int i=0;i<2;i++){
                int g=4*half_idx+group+2*i;
                const auto& act=x[tok*16+8*b+g];
                D4 av={int(act.qs[2*f]),int(act.qs[2*f+1]),0,0};
                if(l<16)s_d[f][l&1][l>>1]=act.d;
                D8 dot=__builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true,av,true,bv[i],D8{},false);
                __builtin_amdgcn_wave_barrier();
                #pragma unroll
                for(int j=0;j<8;j+=4){
                    float4 dd=*reinterpret_cast<const float4*>(&s_d[f][hi][j]);
                    pair[j+0]+=dd.x*float(dot[j+0]*sv[i]);
                    pair[j+1]+=dd.y*float(dot[j+1]*sv[i]);
                    pair[j+2]+=dd.z*float(dot[j+2]*sv[i]);
                    pair[j+3]+=dd.w*float(dot[j+3]*sv[i]);
                }
                __builtin_amdgcn_wave_barrier();
            }
            DF8 val;
            #pragma unroll
            for(int j=0;j<8;j++)val[j]=dw*pair[j];
            if(!(step&1))tree[0][a]=val;
            else if(!(step&2))tree[1][a]=tree[0][a]+val;
            else if(!(step&4))tree[2][a]=tree[1][a]+(tree[0][a]+val);
            else total[a]=tree[2][a]+(tree[1][a]+(tree[0][a]+val));
        }
    }
    __shared__ float partial[Tiles][4][8][32];
    #pragma unroll
    for(int a=0;a<Tiles;a++)
        for(int j=0;j<8;j++)partial[a][f][j][l]=total[a][j];
    __syncthreads();
    #pragma unroll
    for(int a=0;a<Tiles;a++){
        #pragma unroll
        for(int j=0;j<2;j++){
            int u=2*f+j;
            int row_tok=16*a+2*u+(l>>4);
            if(row_tok<valid){
                out[row_tok*2048+r]=(partial[a][0][u][l]+partial[a][2][u][l])+
                    (partial[a][1][u][l]+partial[a][3][u][l]);
            }
        }
    }
}

extern "C" __global__ void down_q6k_v2(const uint8_t* w,int fmt,const Q8ActBlock* in,
        float* out,int k,int n,const int* map,int stride,int slots){
    int p=blockIdx.z;
    if(p>=(map[3*slots]&65535))return;
    int d=map[p], e=d&255, start=(d>>8)&65535, valid=d>>24;
    w+=size_t(e)*stride;
    in+=size_t(start)*16;
    out+=size_t(start)*2048;
    if(valid>16)down_q6k_v2_impl<2>(w,in,out,valid);
    else down_q6k_v2_impl<1>(w,in,out,valid);
}

// Phase 4-B2: valid_rows-clamped ordered IQ4_XS / IQ3_XXS / IQ3_S WMMA (Tiles=1 or 2).
template<int F, int K, int Tiles>
__device__ __forceinline__ void expert_v2_impl(const uint8_t* w,const Q8ActBlock* x,float* out,int valid){
    constexpr int N=1048576/K, NB=K/32, S=F==18?98:F==21?110:136;
    const int l=threadIdx.x&31, wave=threadIdx.x>>5;
    const int r=(K==2048?blockIdx.x:blockIdx.x*4+wave)*16+(l&15);
    if(r>=N)return;
    DF8 tree[4][Tiles];
    #pragma unroll 1
    for(int i=0;i<(K==2048?8:16);++i){
        int u=__builtin_bitreverse32(unsigned(i+(K==2048?wave*8:0)))>>(K==2048?27:28);
        DF8 value[Tiles];
        #pragma unroll
        for(int a=0;a<Tiles;a++)value[a]=DF8{};
        #pragma unroll 1
        for(int t=u;t<NB;t+=32){
            int g=t&7;
            auto b=w+(size_t(r)*(NB/8)+t/8)*S;
            unsigned aux=F==18?load_u32_align2(b+66+4*g):0;
            D4 bv[2];
            #pragma unroll
            for(int h=0;h<2;h++){
                #pragma unroll
                for(int j=0;j<4;j++){
                    int k=4*h+j;
                    if constexpr(F==18){
                        unsigned signs=ksigns_iq2xs[(aux>>(7*(k/2)))&127];
                        bv[h][j]=q4_bw_negate_bytes4(iq3xxs_grid[b[2+8*g+k]],(signs>>(4*(k&1)))&15u);
                    }else if constexpr(F==23){
                        bv[h][j]=iq4_lookup(load_u32_unaligned(b+8+16*g+4*j)>>(4*h));
                    }else{
                        unsigned q=iq3s_grid[b[2+8*g+k]+256*((b[66+g]>>k)&1)];
                        unsigned s=(b[74+4*g+k/2]>>(4*(k&1)))&15u;
                        bv[h][j]=q4_bw_negate_bytes4(q,s);
                    }
                }
            }
            int scale=F==23 ? ((b[4+g/2]>>(4*(g&1)))&15)+16*((b[2+g/4]>>(2*(g&3)))&3)-32 :
                      F==21 ? 1+2*((b[106+g/2]>>(4*(g&1)))&15) : int(aux>>28);
            float bd=load_f16_align2(b);
            #pragma unroll
            for(int a=0;a<Tiles;a++){
                int tok=min(16*a+(l&15),valid-1);
                const auto& act=x[tok*NB+t];
                D8 dot={};
                #pragma unroll
                for(int h=0;h<2;h++){
                    D4 av;
                    #pragma unroll
                    for(int j=0;j<4;j++)av[j]=act.qs[4*h+j];
                    dot=__builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true,av,true,bv[h],dot,false);
                }
                #pragma unroll
                for(int j=0;j<8;j++){
                    int v=F==18?(scale*dot[j]+dot[j]/2)/2:scale*dot[j];
                    value[a][j]=fmaf(bd*__shfl(act.d,2*j+(l>>4)),float(v),value[a][j]);
                }
            }
        }
        #pragma unroll
        for(int a=0;a<Tiles;a++){
            if(!(i&1))tree[0][a]=value[a];
            else if(!(i&2))tree[1][a]=tree[0][a]+value[a];
            else if(!(i&4))tree[2][a]=tree[1][a]+(tree[0][a]+value[a]);
            else if(!(i&8))tree[3][a]=tree[2][a]+(tree[1][a]+(tree[0][a]+value[a]));
            else tree[3][a]=tree[3][a]+(tree[2][a]+(tree[1][a]+(tree[0][a]+value[a])));
        }
    }
    if constexpr(K==2048){
        __shared__ float parts[Tiles][4][8][32];
        #pragma unroll
        for(int a=0;a<Tiles;a++)
            for(int j=0;j<8;j++)parts[a][wave][j][l]=tree[3][a][j];
        __syncthreads();
        if(wave)return;
        #pragma unroll
        for(int a=0;a<Tiles;a++){
            #pragma unroll
            for(int j=0;j<8;j++){
                int row_tok=16*a+2*j+(l>>4);
                if(row_tok<valid)
                    out[row_tok*N+r]=(parts[a][0][j][l]+parts[a][1][j][l])+
                        (parts[a][2][j][l]+parts[a][3][j][l]);
            }
        }
    }else{
        #pragma unroll
        for(int a=0;a<Tiles;a++){
            #pragma unroll
            for(int j=0;j<8;j++){
                int row_tok=16*a+2*j+(l>>4);
                if(row_tok<valid)out[row_tok*N+r]=tree[3][a][j];
            }
        }
    }
}

template<int F, int K>
__device__ __forceinline__ void expert_wmma_v2_dispatch(const uint8_t* w,const Q8ActBlock* in,
        float* out,int rows,const int* map,int stride,int slots){
    int p=blockIdx.z;
    if(p>=(map[3*slots]&65535))return;
    int d=map[p], e=d&255, start=(d>>8)&65535, valid=d>>24;
    w+=size_t(e)*stride;
    in+=size_t(start)*(K/32);
    out+=size_t(start)*rows;
    if(valid>16)expert_v2_impl<F,K,2>(w,in,out,valid);
    else expert_v2_impl<F,K,1>(w,in,out,valid);
}
#define EXPS_V2(name,F,K) extern "C" __global__ void name##_v2(const uint8_t* w,int fmt,const Q8ActBlock* in,float* out,int k,int n,const int* map,int stride,int slots){expert_wmma_v2_dispatch<F,K>(w,in,out,n,map,stride,slots);}
EXPS_V2(gu_iq3xxs,18,2048)
EXPS_V2(gu_iq3s,21,2048)
EXPS_V2(gu_iq4xs,23,2048)
EXPS_V2(down_iq4xs,23,512)
EXPS_V2(down_iq3s,21,512)
#undef EXPS_V2

#endif
#endif
// B-3c: the KV group has 8 queries. Keep the B-3b four XOR trees per query.
// A wave owns 4 heads and one time position. Masking still follows this pass.
#ifdef __gfx1100__
extern "C" __global__ void batch_score_shared(const float* q,const __half* k,
        const int* pos,float* scores,int cap,float scale){
    const int lane=threadIdx.x%32, h=blockIdx.z*16+4*blockIdx.y;
    const int n=*pos+blockIdx.z+1;
    float2 query[4][4];
    #pragma unroll
    for(int a=0;a<4;a++)
        #pragma unroll
        for(int i=0;i<4;i++)
            query[a][i]=reinterpret_cast<const float2*>(q)[(h+a)*128+i*32+lane];
    for(int t=blockIdx.x*4+threadIdx.x/32;t<n;t+=gridDim.x*4){
        float2 key[4];
        #pragma unroll
        for(int i=0;i<4;i++)
            key[i]=__half22float2(reinterpret_cast<const __half2*>(k)[(t*2+blockIdx.y/2)*128+i*32+lane]);
        #pragma unroll
        for(int a=0;a<4;a++){
            float v[4];
            #pragma unroll
            for(int i=0;i<4;i++)
                v[i]=fmaf(query[a][i].y,key[i].y,query[a][i].x*key[i].x);
            #pragma unroll
            for(int delta=16;delta;delta>>=1)
                #pragma unroll
                for(int i=0;i<4;i++)v[i]+=__shfl_xor(v[i],delta,32);
            if(!lane)scores[(h+a)*cap+t]=((v[0]+v[2])+(v[1]+v[3]))*scale;
        }
    }
}

// Keep both half accumulators and both FP32 trees. Each V pair serves
// two heads. The sparse mask has already zeroed unselected probabilities.
template<int Heads,bool Skip>
__device__ __forceinline__ void b4_values(const float* probs,const float* gate,
        const __half2* v,const int* pos,Q8ActBlock* output,int kv,int dim,int cap){
    __shared__ float row[2][32];
    const int h=blockIdx.z*16+Heads*blockIdx.y;
    const int d=threadIdx.x,lane=d&31,j=4*(d/32),first=blockIdx.x*32+j;
    const int n=pos[blockIdx.z]+1,padded=((n+255)/256)*256,passes=(padded+511)/512;
    const int waves=(padded+64*passes-1)/(64*passes);
    float partial[2][4]={};
    for(int w=0;w<waves;w++){
        __half2 acc[2][4];
        #pragma unroll
        for(int a=0;a<Heads;a++)
            #pragma unroll
            for(int r=0;r<4;r++) acc[a][r]=__float2half2_rn(0.f);
        for(int t=2*(32*w+lane);t<n;t+=waves*64){
            __half2 prob[2];
            bool zero=true;
            #pragma unroll
            for(int a=0;a<Heads;a++){
                const float2 p=reinterpret_cast<const float2*>(probs)[((h+a)*cap+t)/2];
                zero=zero && p.x==0.f && (t+1>=n || p.y==0.f);
                prob[a]=__floats2half2_rn(p.x,t+1<n?p.y:0.f);
            }
            if(Skip && zero)continue;
            #pragma unroll
            for(int r=0;r<4;r++){
                const __half2 pair=v[(blockIdx.y*Heads/8*dim+first+r)*(cap/2)+t/2];
                #pragma unroll
                for(int a=0;a<Heads;a++)acc[a][r]=__hfma2(pair,prob[a],acc[a][r]);
            }
        }
        #pragma unroll
        for(int a=0;a<Heads;a++)
            #pragma unroll
            for(int r=0;r<4;r++){
                float s=wave_reduce_sum(__low2float(acc[a][r])+__high2float(acc[a][r]));
                if(lane==w)partial[a][r]=s;
            }
    }
    #pragma unroll
    for(int a=0;a<Heads;a++)
        #pragma unroll
        for(int r=0;r<4;r++){
            float s=wave_reduce_sum(partial[a][r]);
            if(!lane)row[a][j+r]=s*sigmoid_f32(gate[(h+a)*dim+first+r]);
        }
    __syncthreads();
    #pragma unroll
    for(int a=0;a<Heads;a++)pack_gqa_head(row[a],output,(h+a)*gridDim.x+blockIdx.x,d,32);
}
extern "C" __global__ void batch_value_shared(const float* probs,const float* gate,
        const __half2* v,const int* pos,Q8ActBlock* output,int kv,int dim,int cap){
    b4_values<2,false>(probs,gate,v,pos,output,kv,dim,cap);
}
extern "C" __global__ void batch_v_skip(const float* probs,const float* gate,
        const __half2* v,const int* pos,Q8ActBlock* output,int kv,int dim,int cap){
    b4_values<1,true>(probs,gate,v,pos,output,kv,dim,cap);
}
extern "C" __global__ void batch_v_both(const float* probs,const float* gate,
        const __half2* v,const int* pos,Q8ActBlock* output,int kv,int dim,int cap){
    b4_values<2,true>(probs,gate,v,pos,output,kv,dim,cap);
}
extern "C" __global__ void batch_score_skip(
    const float* q, const __half* k, const int* pos, float* scores,
    int capacity, float scale, const int* keep) {
    const int lane = threadIdx.x & 31;
    const int h = blockIdx.z*16 + blockIdx.y;
    const int n = *pos + blockIdx.z + 1;
    float2 query[4];
    #pragma unroll
    for (int i=0;i<4;++i)
        query[i]=reinterpret_cast<const float2*>(q)[h*128+i*32+lane];
    for (int t=blockIdx.x*4+threadIdx.x/32;t<n;t+=gridDim.x*4) {
        // Only complete pools participate. The unfinished causal tail stays live.
        if(n/4>512 && t/4<n/4 && !keep[blockIdx.z*1024+t/4]){
            if(!lane)scores[h*capacity+t]=-INFINITY;
            continue;
        }
        float v[4];
        #pragma unroll
        for (int i=0;i<4;++i) {
            const int j = (t*2+blockIdx.y/8)*256+i*64+lane*2;
            v[i]=fmaf(query[i].y,__half2float(k[j+1]),query[i].x*__half2float(k[j]));
        }
        #pragma unroll
        for (int delta=16;delta;delta>>=1) {
            #pragma unroll
            for (int i=0;i<4;++i) v[i]+=__shfl_xor(v[i],delta,32);
        }
        if (!lane) scores[h*capacity+t]=((v[0]+v[2])+(v[1]+v[3]))*scale;
    }
}
// Preserve every logical lane and both reductions, including positive zeros.
extern "C" __global__ void batch_prob_skip(float* buf,const int* pos,int capacity){
    __shared__ float shared[32];
    const int dim=blockDim.x,d=threadIdx.x,lane=d&31,n=*pos+blockIdx.z+1;
    float* scores=buf+(blockIdx.z*gridDim.x+blockIdx.x)*capacity;
    const int nw = dim/32;
    float peak = -INFINITY;
    for (int t=d; t<n; t+=dim) peak = fmaxf(peak, scores[t]);
    for (int mask=16; mask; mask>>=1) peak=fmaxf(peak,__shfl_xor(peak,mask,32));
    if (!lane) shared[d/32]=peak;
    __syncthreads();
    peak = lane<nw ? shared[lane] : -INFINITY;
    for (int mask=16; mask; mask>>=1) peak=fmaxf(peak,__shfl_xor(peak,mask,32));
    __syncthreads();

    // Reproduce the reduction tree for the padded GGML KV length.
    const int logical = n <= 256 ? 256 : n <= 512 ? 512 : 1024;
    for (int i=d;i<logical;i+=dim) {
        float sum=0;
        for(int t=i;t<n;t+=logical){
            scores[t]=scores[t]==-INFINITY ? 0.f : expf(scores[t]-peak);
            sum+=scores[t];
        }
        sum=wave_reduce_sum(sum);
        if(!lane) shared[i/32]=sum;
    }
    __syncthreads();
    float inv=1.f/wave_reduce_sum(lane<logical/32?shared[lane]:0.f);
    for(int t=d;t<n;t+=dim) scores[t]=scores[t]*inv;
    __syncthreads();
    // Store FP32 before rounding the probability to half, including ties.
    for(int t=d;t<n;t+=dim) scores[t]=__half2float(__float2half(scores[t]));
}

// Two adjacent output rows share each Q8_1 input. Both K sizes have
// exactly one contribution per active logical wave in dense_batch_16_8.
template<int NB,int Tile>
__device__ __forceinline__ void shared_pair(const uint8_t* w,const Q8ActBlock* x,float* out,int m){
    // Round the single-block dot contribution before folding logical waves.
    #pragma clang fp contract(off)
    constexpr int N=NB==64?512:2048;
    int row=blockIdx.x*8+2*(threadIdx.x/32),lane=threadIdx.x&31,j=2*(lane&3);
    int start=blockIdx.y*Tile,first=min(start,m-Tile);
    float sums[2][Tile]={};
    #pragma unroll 2
    for(int b=lane/4;b<NB;b+=8){
        uint32_t lo[2],hi[2];float dw[2];
        #pragma unroll
        for(int r=0;r<2;r++){
            const auto* p=w+((row+r)*NB+b)*34;
            dw[r]=load_f16_align2(p);
            lo[r]=load_u32_align2(p+2+j*4);
            hi[r]=load_u32_align2(p+6+j*4);
        }
        #pragma unroll
        for(int t=0;t<Tile;t++){
            const auto& a=x[(first+t)*NB+b];
            #pragma unroll
            for(int r=0;r<2;r++){
                int dot=__builtin_amdgcn_sudot4(true,lo[r],true,a.qs[j],0,false);
                dot=__builtin_amdgcn_sudot4(true,hi[r],true,a.qs[j+1],dot,false);
                float term=(dw[r]*a.d)*float(dot);
                sums[r][t]+=term;
            }
        }
    }
    #pragma unroll
    for(int r=0;r<2;r++){
        #pragma unroll
        for(int t=0;t<Tile;t++){
            float f=wave_reduce_sum(sums[r][t]);
            if(!lane && first+t>=start) out[(first+t)*N+row+r]=f;
        }
    }
}
extern "C" __global__ void batch_pair_16_8(const uint8_t* w,const Q8ActBlock* x,float* out,int m){shared_pair<16,8>(w,x,out,m);}
extern "C" __global__ void batch_pair_16_16(const uint8_t* w,const Q8ActBlock* x,float* out,int m){shared_pair<16,16>(w,x,out,m);}
extern "C" __global__ void batch_pair_64_8(const uint8_t* w,const Q8ActBlock* x,float* out,int m){shared_pair<64,8>(w,x,out,m);}
extern "C" __global__ void batch_pair_64_16(const uint8_t* w,const Q8ActBlock* x,float* out,int m){shared_pair<64,16>(w,x,out,m);}
#endif

#ifdef __gfx1100__
extern "C" __global__ void moe_tiles16(const int* ids,int* map,int slots,int width){
    __shared__ int cursor[256], tiles, padded;
    __shared__ uint16_t order[8192];
    int e=threadIdx.x;
    cursor[e]=0;
    if(!e)tiles=padded=0;
    __syncthreads();
    for(int i=e;i<slots;i+=256)atomicAdd(cursor+ids[i],1);
    __syncthreads();
    int n=cursor[e], first=n;
    for(int shift=1;shift<256;shift*=2){
        int add=e>=shift?cursor[e-shift]:0;
        __syncthreads();
        first+=add;
        cursor[e]=first;
        __syncthreads();
    }
    first-=n;
    cursor[e]=first;
    __syncthreads();
    for(int i=e;i<slots;i+=256)order[atomicAdd(cursor+ids[i],1)]=i;
    __syncthreads();
    // Reserve consecutive tiles per expert. Round just the last tile
    // up to 2/4/8. Padded rows <= 2*slots, descriptors <= slots.
    if(n){
        // Full 16s, at most one 8, then the conventional padded tail.
        int full=n/16, rem=n%16, extra=rem>8, tail=rem-8*extra;
        int count=full+extra+(tail!=0);
        int last=!tail?0:tail<=2?2:tail<=4?4:8;
        int base=atomicAdd(&padded,full*16+8*extra+last);
        int desc=atomicAdd(&tiles,count);
        for(int j=0;j<full;j++)
            map[desc+j]=e|((base+j*16)<<8)|(16<<24);
        if(extra)map[desc+full]=e|((base+full*16)<<8)|(8<<24);
        if(tail)map[desc+count-1]=e|((base+full*16+8*extra)<<8)|(last<<24);
        for(int i=0;i<full*16+8*extra+last;i++){
            int slot=order[first+min(i,n-1)];
            map[slots+base+i]=slot;
            if(i<n)map[3*slots+1+slot]=base+i;
        }
    }
    __syncthreads();
    if(!e)map[3*slots]=tiles|(padded<<16);
}

extern "C" __global__ __launch_bounds__(128) void moe_project16(const uint8_t* w,int fmt,const Q8ActBlock* in,
        float* out,int cols,int rows,const int* map,int stride,int slots){
    int p=blockIdx.z;
    if(p>=(map[3*slots]&65535))return;
    int desc=map[p], start=(desc>>8)&65535;
    w+=size_t(desc&255)*stride;
    in+=size_t(start)*(cols/32);
    out+=size_t(start)*rows;
    switch(desc>>24){
        case 2:moe_dot<2>(w,fmt,in,out,cols,rows);break;
        case 4:moe_dot<4>(w,fmt,in,out,cols,rows);break;
        case 16:moe_dot<16>(w,fmt,in,out,cols,rows);break;
        case 8:moe_dot<8>(w,fmt,in,out,cols,rows);break;
    }
}

#endif
// Step B-3a: Bit-exact multi-row tiles for HC down/up, PLE/Indexer BF16, and MoE router.
// Each kernel preserves the exact FP32 accumulation and wave reduction order of its width-1 baseline.
template<int Tile>
__device__ __forceinline__ void hc_down_tile_impl(const uint8_t* weights,const Q8ActBlock* x,
        float* low,int cols,int rank,int hc,int m){
    const int row=blockIdx.x*(blockDim.x/32)+threadIdx.x/32;
    const int rows=rank+hc;
    if(row>=rows)return;
    const int lane=threadIdx.x&31;
    const int start=blockIdx.y*Tile, first=min(start,m-Tile);
    const int nb=cols/32, j=2*(lane&3);
    x+=size_t(first)*nb;
    float sum[Tile]={};
    for(int wave=0;wave<8;wave++){
        float local[Tile]={};
        for(int b=wave*8+lane/4;b<nb;b+=64){
            const auto* w=weights+(size_t(row)*nb+b)*34;
            const uint32_t lo=load_u32_align2(w+2+4*j);
            const uint32_t hi=load_u32_align2(w+6+4*j);
            const float dw=load_f16_align2(w);
            #pragma unroll
            for(int t=0;t<Tile;t++){
                const auto& a=x[t*nb+b];
                int dot=__builtin_amdgcn_sudot4(true,lo,true,a.qs[j],0,false);
                dot=__builtin_amdgcn_sudot4(true,hi,true,a.qs[j+1],dot,false);
                local[t]+=(dw*a.d)*float(dot);
            }
        }
        #pragma unroll
        for(int t=0;t<Tile;t++) sum[t]+=local[t];
    }
    #pragma unroll
    for(int t=0;t<Tile;t++){
        const float v=wave_reduce_sum(sum[t])/hc;
        const int tok=first+t;
        if(!lane && tok>=start){
            if(row<rank) low[tok*rank+row]=silu_f32(v);
            else low[m*rank+tok*hc+(row-rank)]=2.f*sigmoid_f32(v);
        }
    }
}

template<int Tile>
__device__ __forceinline__ void hc_up_tile_impl(const uint8_t* weights,const Q8ActBlock* x,
        float* gates,int cols,int rows,int m){
    const int row=blockIdx.x*(blockDim.x/32)+threadIdx.x/32;
    if(row>=rows)return;
    const int lane=threadIdx.x&31;
    const int start=blockIdx.y*Tile, first=min(start,m-Tile);
    const int nb=cols/32, j=2*(lane&3);
    x+=size_t(first)*nb;
    float sum[Tile]={};
    for(int b=lane/4;b<nb;b+=64){
        const auto* w=weights+(size_t(row)*nb+b)*34;
        const uint32_t lo=load_u32_align2(w+2+4*j);
        const uint32_t hi=load_u32_align2(w+6+4*j);
        const float dw=load_f16_align2(w);
        #pragma unroll
        for(int t=0;t<Tile;t++){
            const auto& a=x[t*nb+b];
            int dot=__builtin_amdgcn_sudot4(true,lo,true,a.qs[j],0,false);
            dot=__builtin_amdgcn_sudot4(true,hi,true,a.qs[j+1],dot,false);
            sum[t]+=(dw*a.d)*float(dot);
        }
    }
    #pragma unroll
    for(int t=0;t<Tile;t++){
        const float v=wave_reduce_sum(sum[t]);
        const int tok=first+t;
        if(!lane && tok>=start) gates[size_t(tok)*rows+row]=v;
    }
}

template<int Tile>
__device__ __forceinline__ void ple_bf16_tile_impl(const uint16_t* w,const float* x,
        float* out,int cols,int rows,int m){
    const int r=blockIdx.x*(blockDim.x/32)+threadIdx.x/32, l=threadIdx.x&31;
    if(r>=rows)return;
    const int start=blockIdx.y*Tile, first=min(start,m-Tile);
    x+=size_t(first)*cols;
    const uint16_t* wr=w+size_t(r)*cols;
    float v[Tile]={};
    for(int wave=0;wave<8;wave++){
        float part[Tile]={};
        for(int i=2*(wave*32+l);i<cols;i+=512){
            const float w0=__uint_as_float(unsigned(wr[i])<<16);
            const float w1=__uint_as_float(unsigned(wr[i+1])<<16);
            #pragma unroll
            for(int t=0;t<Tile;t++){
                part[t]=fmaf(w0,x[size_t(t)*cols+i],part[t]);
                part[t]=fmaf(w1,x[size_t(t)*cols+i+1],part[t]);
            }
        }
        #pragma unroll
        for(int t=0;t<Tile;t++){
            const float u=wave_reduce_sum(part[t]);
            if(l==wave) v[t]=u;
        }
    }
    #pragma unroll
    for(int t=0;t<Tile;t++){
        const float u=wave_reduce_sum(v[t]);
        const int tok=first+t;
        if(!l && tok>=start) out[size_t(tok)*rows+r]=u;
    }
}

template<int Tile>
__device__ __forceinline__ void q4_router_tile_impl(const float* router,const float* shared_w,
        const float* x,float* scores,int dim,int experts,int m){
    __shared__ float sums[Tile][8];
    const int t=threadIdx.x, row=blockIdx.x;
    const int start=blockIdx.y*Tile, first=min(start,m-Tile);
    const float* w=row==experts?shared_w:router+size_t(row)*dim;
    x+=size_t(first)*dim;
    float v[Tile]={};
    #pragma unroll 4
    for(int j=t*2;j<dim;j+=512){
        const float w0=w[j], w1=w[j+1];
        #pragma unroll
        for(int k=0;k<Tile;k++){
            v[k]=fmaf(x[size_t(k)*dim+j],w0,v[k]);
            v[k]=fmaf(x[size_t(k)*dim+j+1],w1,v[k]);
        }
    }
    #pragma unroll
    for(int k=0;k<Tile;k++){
        const float u=wave_reduce_sum(v[k]);
        if(!(t&31)) sums[k][t>>5]=u;
    }
    __syncthreads();
    if(t<Tile){
        const int tok=first+t;
        if(tok>=start){
            scores[size_t(tok)*(experts+1)+row]=
                ((sums[t][0]+sums[t][4])+(sums[t][2]+sums[t][6]))
               +((sums[t][1]+sums[t][5])+(sums[t][3]+sums[t][7]));
        }
    }
}

#define B3_TILES(T) \
extern "C" __global__ DENSE_BLOCK_LIMIT void hc_down_tile_##T(const uint8_t* w,const Q8ActBlock* x, \
        float* low,int cols,int rank,int hc,int m){ hc_down_tile_impl<T>(w,x,low,cols,rank,hc,m); } \
extern "C" __global__ DENSE_BLOCK_LIMIT void hc_up_tile_##T(const uint8_t* w,const Q8ActBlock* x, \
        float* gates,int cols,int rows,int m){ hc_up_tile_impl<T>(w,x,gates,cols,rows,m); } \
extern "C" __global__ DENSE_BLOCK_LIMIT void ple_bf16_tile_##T(const uint16_t* w,const float* x, \
        float* out,int cols,int rows,int m){ ple_bf16_tile_impl<T>(w,x,out,cols,rows,m); } \
extern "C" __global__ DENSE_BLOCK_LIMIT void q4_router_tile_##T(const float* router,const float* shared_w, \
        const float* x,float* scores,int dim,int experts,int m){ q4_router_tile_impl<T>(router,shared_w,x,scores,dim,experts,m); }
B3_TILES(8)
B3_TILES(16)
#undef B3_TILES

#if defined(__gfx1100__)
// Phase 6-A2: 64x32 BF16 WMMA for ple_bf16 / indexer projections and router_top8 (FAST_WMMA=1).
using Bf16Frag = short __attribute__((ext_vector_type(16)));
using F32Acc8  = float __attribute__((ext_vector_type(8)));

__device__ static __forceinline__ uint16_t f32_to_bf16_rne(float f) {
    uint32_t u = __float_as_uint(f);
    return uint16_t((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

template<bool RouterF32>
__device__ __forceinline__ void bf16_wmma_64x32(
        const void* w0_ptr, const float* shared_w, const float* x,
        float* out, int cols, int rows, int m) {
    __shared__ uint16_t w_s[32][34];
    __shared__ uint16_t x_s[64][34];
    const int id = threadIdx.x, l = id & 31, f = id >> 5;
    const int hi = l >> 4, lo = l & 15;
    const int wy = f >> 1, wx = f & 1;
    const int r0 = blockIdx.x * 32, t0 = blockIdx.y * 64;
    const int wi = id >> 2, wk = (id & 3) * 8;
    const int r_ld = r0 + wi;
    const int experts = rows - 1;
    F32Acc8 acc0 = {}, acc1 = {};
    for (int k0 = 0; k0 < cols; k0 += 32) {
        if constexpr (RouterF32) {
            if (r_ld < rows) {
                const float* wr = (r_ld == experts) ? shared_w : (reinterpret_cast<const float*>(w0_ptr) + size_t(r_ld) * cols);
                const float4 v0 = *reinterpret_cast<const float4*>(wr + k0 + wk);
                const float4 v1 = *reinterpret_cast<const float4*>(wr + k0 + wk + 4);
                w_s[wi][wk + 0] = f32_to_bf16_rne(v0.x);
                w_s[wi][wk + 1] = f32_to_bf16_rne(v0.y);
                w_s[wi][wk + 2] = f32_to_bf16_rne(v0.z);
                w_s[wi][wk + 3] = f32_to_bf16_rne(v0.w);
                w_s[wi][wk + 4] = f32_to_bf16_rne(v1.x);
                w_s[wi][wk + 5] = f32_to_bf16_rne(v1.y);
                w_s[wi][wk + 6] = f32_to_bf16_rne(v1.z);
                w_s[wi][wk + 7] = f32_to_bf16_rne(v1.w);
            } else {
                #pragma unroll
                for (int j = 0; j < 8; ++j) w_s[wi][wk + j] = 0;
            }
        } else {
            if (r_ld < rows) {
                const uint4 raw = *reinterpret_cast<const uint4*>(reinterpret_cast<const uint16_t*>(w0_ptr) + size_t(r_ld) * cols + k0 + wk);
                *reinterpret_cast<uint4*>(&w_s[wi][wk]) = raw;
            } else {
                #pragma unroll
                for (int j = 0; j < 8; ++j) w_s[wi][wk + j] = 0;
            }
        }
        #pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            const int xi = pass * 32 + wi;
            const int tok = t0 + xi;
            if (tok < m) {
                const float4 v0 = *reinterpret_cast<const float4*>(x + size_t(tok) * cols + k0 + wk);
                const float4 v1 = *reinterpret_cast<const float4*>(x + size_t(tok) * cols + k0 + wk + 4);
                x_s[xi][wk + 0] = f32_to_bf16_rne(v0.x);
                x_s[xi][wk + 1] = f32_to_bf16_rne(v0.y);
                x_s[xi][wk + 2] = f32_to_bf16_rne(v0.z);
                x_s[xi][wk + 3] = f32_to_bf16_rne(v0.w);
                x_s[xi][wk + 4] = f32_to_bf16_rne(v1.x);
                x_s[xi][wk + 5] = f32_to_bf16_rne(v1.y);
                x_s[xi][wk + 6] = f32_to_bf16_rne(v1.z);
                x_s[xi][wk + 7] = f32_to_bf16_rne(v1.w);
            } else {
                #pragma unroll
                for (int j = 0; j < 8; ++j) x_s[xi][wk + j] = 0;
            }
        }
        __syncthreads();
        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const int kb = ks * 16;
            Bf16Frag bf, af0, af1;
            #pragma unroll
            for (int j = 0; j < 16; ++j) {
                bf[j]  = short(w_s[wx * 16 + lo][kb + j]);
                af0[j] = short(x_s[wy * 32 + lo][kb + j]);
                af1[j] = short(x_s[wy * 32 + 16 + lo][kb + j]);
            }
            acc0 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(af0, bf, acc0);
            acc1 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(af1, bf, acc1);
        }
        __syncthreads();
    }
    const int row = r0 + wx * 16 + lo;
    if (row < rows) {
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int tok0 = t0 + wy * 32 + 2 * j + hi;
            const int tok1 = tok0 + 16;
            if (tok0 < m) out[size_t(tok0) * rows + row] = acc0[j];
            if (tok1 < m) out[size_t(tok1) * rows + row] = acc1[j];
        }
    }
}

extern "C" __global__ __launch_bounds__(128) void ple_bf16_wmma(
        const uint16_t* w, const float* x, float* out, int cols, int rows, int m) {
    bf16_wmma_64x32<false>(w, nullptr, x, out, cols, rows, m);
}

extern "C" __global__ __launch_bounds__(128) void q4_router_wmma_bf16(
        const float* router, const float* shared_w, const float* x,
        float* scores, int dim, int experts, int m) {
    bf16_wmma_64x32<true>(router, shared_w, x, scores, dim, experts + 1, m);
}
#endif
#endif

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

// Phase 9-1: Direct merge from paired[inverse[slot]] + paired[2*slots+tok] without batch_scatter.
// Preserves q4_merge_add exact FP32 FMA order (max_abs = 0.0) while eliminating down_scatter VRAM traffic.
extern "C" __global__ void q4_merge_add_direct(
        float* __restrict__ out, const float* __restrict__ paired,
        const int* __restrict__ inverse, const float* __restrict__ weights,
        float* __restrict__ state, const float* __restrict__ inject,
        int dim, int top, int streams, int slots) {
    #pragma clang fp contract(off)
    const int tok = blockIdx.z;
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= dim) return;
    out += size_t(tok) * dim;
    weights += size_t(tok) * (top + 1);
    state += size_t(tok) * dim * streams;
    inject += size_t(tok) * streams;
    const int* inv = inverse + size_t(tok) * top;
    float v = 0.f;
    for (int i = 0; i < top; ++i) {
        v = fmaf(weights[i], paired[size_t(inv[i]) * dim + j], v);
    }
    v += weights[top] * paired[size_t(2 * slots + tok) * dim + j];
    out[j] = v;
    for (int i = 0; i < streams; ++i) {
        const int at = i * dim + j;
        state[at] = fmaf(v, inject[i], state[at]);
    }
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

#ifndef Q4_JOURNAL
#if defined(__gfx1100__)
template<int Ctrl>
__device__ __forceinline__ float qsa_dpp_add(float v) {
    return v + __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), Ctrl, 0xf, 0xf, true));
}
__device__ __forceinline__ float qsa_reduce_sum_lane12(float v) {
    int vi = __float_as_int(v);
    float p16 = __int_as_float(__builtin_amdgcn_permlanex16(vi, vi, 0x76543210u, 0xfedcba98u, false, false));
    v = v + p16;
    v = qsa_dpp_add<0x118>(v);
    v = qsa_dpp_add<0x114>(v);
    v = qsa_dpp_add<0x4e>(v);
    v = qsa_dpp_add<0xb1>(v);
    return v;
}
#endif

// Phase 4-B3: 8-head KV-sharing compact QSA scores with LDS Q, token-major grid,
// and zero-ds_bpermute VALU permlanex16 + DPP reduction (max_abs = 0.0).
// Grid: (m, kv_heads=2, parts), Block: 128 (4 waves).
extern "C" __global__ __launch_bounds__(128) void qsa_gqa_scores_compact_v2(
        const float* __restrict__ q, const __half* __restrict__ k,
        const int* __restrict__ pos, float* __restrict__ scores,
        const int* __restrict__ compact_idx, int kv_heads, int dim, float scale) {
    __shared__ float2 s_q[8][128];
    const int tok = blockIdx.x;
    const int kv = blockIdx.y;
    const int part = blockIdx.z;
    const int parts = gridDim.z;
    const int n = pos[tok] + 1;
    const int active = n <= 2051 ? n : (2048 + (n & 3));
    if (part * 4 >= active) return;
    const int h0 = kv * 8;
    const int heads = kv_heads * 8;
    const int gh0 = tok * heads + h0;
    const float2* q2 = reinterpret_cast<const float2*>(q);
    #pragma unroll
    for (int hh = 0; hh < 8; ++hh) {
        s_q[hh][threadIdx.x] = q2[size_t(gh0 + hh) * 128 + threadIdx.x];
    }
    __syncthreads();
    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int* crow = compact_idx + size_t(tok) * 512;
    for (int idx = part * 4 + wave; idx < active; idx += parts * 4) {
        const int kp = qsa_compact_key(idx, n, crow);
        const __half2* kp_ptr = reinterpret_cast<const __half2*>(k) + (size_t(kp) * kv_heads + kv) * 128;
        float2 kv2[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) kv2[i] = __half22float2(kp_ptr[i * 32 + lane]);
        #pragma unroll
        for (int hh = 0; hh < 8; ++hh) {
            float v[4];
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float2 qv = s_q[hh][i * 32 + lane];
                v[i] = fmaf(qv.y, kv2[i].y, qv.x * kv2[i].x);
            }
#if defined(__gfx1100__)
            #pragma unroll
            for (int i = 0; i < 4; ++i) v[i] = qsa_reduce_sum_lane12(v[i]);
            if (lane == 12) scores[size_t(gh0 + hh) * 2056 + idx] = ((v[0] + v[2]) + (v[1] + v[3])) * scale;
#else
            #pragma unroll
            for (int delta = 16; delta; delta >>= 1) {
                #pragma unroll
                for (int i = 0; i < 4; ++i) v[i] += __shfl_xor(v[i], delta, 32);
            }
            if (!lane) scores[size_t(gh0 + hh) * 2056 + idx] = ((v[0] + v[2]) + (v[1] + v[3])) * scale;
#endif
        }
    }
}

// Phase 4-B3: 8-head KV-sharing compact QSA values with coalesced 64B LDS V transpose.
// Cuts V cache-line fetches 16x and probs/compact_idx reads 8x while preserving exact
// per-lane (idx = lane, lane+32, ...) FP32 FMA order and wave_reduce_sum (max_abs = 0.0).
// Grid: (m, kv_heads=2, dim/32=8), Block: 256 (8 waves).
extern "C" __global__ __launch_bounds__(256) void qsa_gqa_values_compact_v2(
        const float* __restrict__ probs, const float* __restrict__ gate,
        const __half* __restrict__ v, const int* __restrict__ pos,
        const int* __restrict__ compact_idx, Q8ActBlock* __restrict__ output,
        int kv_heads, int dim) {
    __shared__ int s_kp[32];
    __shared__ float s_prob[8][33];
    __shared__ __half s_v[32][36];
    __shared__ float row[32];
    const int tok = blockIdx.x;
    const int kv = blockIdx.y;
    const int d_blk = blockIdx.z;
    const int h0 = kv * 8;
    const int heads = kv_heads * 8;
    const int d = threadIdx.x;
    const int wave = d >> 5;
    const int lane = d & 31;
    const int j = 4 * wave;
    const int first = d_blk * 32;
    const int gh0 = tok * heads + h0;
    const int n = pos[tok] + 1;
    const int active = n <= 2051 ? n : (2048 + (n & 3));
    const float* p0 = probs + size_t(gh0) * 2056;
    const int* crow = compact_idx + size_t(tok) * 512;
    const int k_idx = d >> 3;
    const int v_sub = (d & 7) * 4;
    float acc[8][4];
    #pragma unroll
    for (int hh = 0; hh < 8; ++hh)
        #pragma unroll
        for (int r = 0; r < 4; ++r) acc[hh][r] = 0.f;
    for (int base = 0; base < active; base += 32) {
        if (d < 32) {
            s_kp[d] = (base + d < active) ? qsa_compact_key(base + d, n, crow) : -1;
        }
        s_prob[wave][lane] = (base + lane < active) ? p0[size_t(wave) * 2056 + base + lane] : 0.f;
        __syncthreads();
        const int kp = s_kp[k_idx];
        if (kp >= 0) {
            *reinterpret_cast<uint2*>(&s_v[k_idx][v_sub]) =
                *reinterpret_cast<const uint2*>(v + (size_t(kp) * kv_heads + kv) * dim + first + v_sub);
        }
        __syncthreads();
        if (base + lane < active) {
            const __half2* vp2 = reinterpret_cast<const __half2*>(&s_v[lane][j]);
            const float2 v01 = __half22float2(vp2[0]);
            const float2 v23 = __half22float2(vp2[1]);
            #pragma unroll
            for (int hh = 0; hh < 8; ++hh) {
                const float prob = s_prob[hh][lane];
                acc[hh][0] = fmaf(prob, v01.x, acc[hh][0]);
                acc[hh][1] = fmaf(prob, v01.y, acc[hh][1]);
                acc[hh][2] = fmaf(prob, v23.x, acc[hh][2]);
                acc[hh][3] = fmaf(prob, v23.y, acc[hh][3]);
            }
        }
        __syncthreads();
    }
    const int n_blks = dim >> 5;
    #pragma unroll
    for (int hh = 0; hh < 8; ++hh) {
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            const float s = wave_reduce_sum(acc[hh][r]);
            if (!lane) row[j + r] = s * sigmoid_f32(gate[size_t(gh0 + hh) * dim + first + j + r]);
        }
        __syncthreads();
        pack_gqa_head(row, output, size_t(gh0 + hh) * n_blks + d_blk, d, 32);
        __syncthreads();
    }
}

// Phase 4-B3: Token-parallel causal Conv1D (k=4) + SiLU + per-128-dim L2 norm.
// Preserves qwen_gdn_conv_silu_l2 (QWEN_GDN_ORDER) exact FP32 rounding (max_abs = 0.0).
// Grid: (conv_dim / 128, M, 1), Block: 128.
extern "C" __global__ __launch_bounds__(128) void q4_gdn_conv_parallel(
        const float* __restrict__ qkv_in,
        const float* __restrict__ conv_w,
        const float* __restrict__ conv_state,
        float* __restrict__ qkv_conv_out,
        int conv_dim, int two_key_dim, int M, float eps) {
    __shared__ float values[128];
    __shared__ float s_inv;
    const int ch = blockIdx.x * 128 + threadIdx.x;
    const int t = blockIdx.y;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const float4 w4 = *reinterpret_cast<const float4*>(conv_w + ch * 4);
    const float s0 = (t >= 3) ? qkv_in[size_t(t - 3) * conv_dim + ch] : conv_state[ch * 3 + t];
    const float s1 = (t >= 2) ? qkv_in[size_t(t - 2) * conv_dim + ch] : conv_state[ch * 3 + t + 1];
    const float s2 = (t >= 1) ? qkv_in[size_t(t - 1) * conv_dim + ch] : conv_state[ch * 3 + t + 2];
    const float x_new = qkv_in[size_t(t) * conv_dim + ch];
    float y = silu_f32(fmaf(w4.w, x_new, fmaf(w4.z, s2, fmaf(w4.y, s1, w4.x * s0))));
    if (ch < two_key_dim) {
        values[threadIdx.x] = y;
        __syncthreads();
        if (!warp) {
            const float* p = values + lane * 4;
            float sq = fmaf(p[0], p[0], p[1] * p[1]);
            sq = fmaf(p[2], p[2], sq);
            sq = fmaf(p[3], p[3], sq);
            sq = wave_reduce_sum(sq);
            if (!lane) s_inv = rsqrtf((sq + eps) / 128.0f);
        }
        __syncthreads();
        y *= s_inv;
        y *= rsqrtf(128.0f);
    }
    qkv_conv_out[size_t(t) * conv_dim + ch] = y;
}

extern "C" __global__ __launch_bounds__(128) void q4_gdn_conv_state_tail(
        const float* __restrict__ qkv_in,
        float* __restrict__ conv_state,
        int conv_dim, int M) {
    const int ch = blockIdx.x * 128 + threadIdx.x;
    conv_state[ch * 3 + 0] = qkv_in[size_t(M - 3) * conv_dim + ch];
    conv_state[ch * 3 + 1] = qkv_in[size_t(M - 2) * conv_dim + ch];
    conv_state[ch * 3 + 2] = qkv_in[size_t(M - 1) * conv_dim + ch];
}

#if defined(__gfx1100__)
// Phase 9-3: Chunk-wise WY Gated DeltaNet (C=32, FP16 WMMA + FP32 state S, 0 B extra VRAM).
// Scratch layout (reuses self.attention):
//   W     : [h_v, M, 128] _Float16   (offset 0)
//   U     : [h_v, M, 128] _Float16   (offset h_v * M * 128 * 2)
//   K_dec : [h_v, M, 128] _Float16   (offset 2 * h_v * M * 128 * 2)
//   Q_dec : [h_v, M, 128] _Float16   (offset 3 * h_v * M * 128 * 2)
//   A_qk  : [h_v, M/32, 32, 32] _Float16 (offset 4 * h_v * M * 128 * 2)
//   g_end : [h_v, M/32] float        (offset 4 * h_v * M * 128 * 2 + h_v * M * 32 * 2)
//
// Kernel 1: Parallel chunk prep (Grid: (M/32, h_v, 1), Block: 128).
extern "C" __global__ __launch_bounds__(128) void q4_gdn_wy_prep(
        const float* __restrict__ qkv_conv,
        const float* __restrict__ g_in,
        const float* __restrict__ beta_in,
        uint8_t* __restrict__ scratch,
        int conv_dim, int h_k, int h_v, int M) {
    __shared__ float s_g[32];
    __shared__ float s_beta[32];
    __shared__ _Float16 s_k[32][136];
    __shared__ _Float16 s_qv[32][136];
    __shared__ float s_T[32][33];
    __shared__ _Float16 s_Th[32][36];

    const int chunk = blockIdx.x;
    const int h_idx = blockIdx.y;
    const int num_chunks = gridDim.x;
    const int t0 = chunk * 32;
    const int iq1 = h_idx % h_k;
    const int key_dim = h_k * 128;

    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int r = lane & 15;
    const int hi = lane >> 4;

    const size_t plane_half = size_t(h_v) * M * 128;
    _Float16* W_all     = reinterpret_cast<_Float16*>(scratch);
    _Float16* U_all     = W_all + plane_half;
    _Float16* K_dec_all = U_all + plane_half;
    _Float16* Q_dec_all = K_dec_all + plane_half;
    _Float16* A_qk_all  = Q_dec_all + plane_half;
    float* g_end_all    = reinterpret_cast<float*>(A_qk_all + size_t(h_v) * num_chunks * 1024);

    // 1. Prefix sum of log-decay g_in and load beta in wave 0.
    if (wave == 0) {
        const size_t idx_gb = size_t(t0 + lane) * h_v + h_idx;
        float gv = g_in[idx_gb];
        s_beta[lane] = beta_in[idx_gb];
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            float prev = __shfl_up(gv, off, 32);
            if (lane >= off) gv += prev;
        }
        s_g[lane] = gv;
        if (lane == 31) g_end_all[size_t(h_idx) * num_chunks + chunk] = expf(gv);
    }
    __syncthreads();

    const float g_last = s_g[31];
    _Float16* K_dec_c = K_dec_all + (size_t(h_idx) * M + t0) * 128;
    _Float16* Q_dec_c = Q_dec_all + (size_t(h_idx) * M + t0) * 128;

    // 2. Load Q, K (float4 coalesced) into LDS and emit Q_dec, K_dec.
    const int ld_t0 = tid >> 5;
    const int ld_d4 = (tid & 31) * 4;
    #pragma unroll
    for (int pass = 0; pass < 8; ++pass) {
        const int dt = pass * 4 + ld_t0;
        const float* row_qkv = qkv_conv + size_t(t0 + dt) * conv_dim;
        const float4 q4 = *reinterpret_cast<const float4*>(row_qkv + iq1 * 128 + ld_d4);
        const float4 k4 = *reinterpret_cast<const float4*>(row_qkv + key_dim + iq1 * 128 + ld_d4);
        const float eg = expf(s_g[dt]);
        const float ek = expf(g_last - s_g[dt]);
        s_qv[dt][ld_d4 + 0] = _Float16(q4.x); s_qv[dt][ld_d4 + 1] = _Float16(q4.y);
        s_qv[dt][ld_d4 + 2] = _Float16(q4.z); s_qv[dt][ld_d4 + 3] = _Float16(q4.w);
        s_k[dt][ld_d4 + 0]  = _Float16(k4.x); s_k[dt][ld_d4 + 1]  = _Float16(k4.y);
        s_k[dt][ld_d4 + 2]  = _Float16(k4.z); s_k[dt][ld_d4 + 3]  = _Float16(k4.w);
        Q_dec_c[dt * 128 + ld_d4 + 0] = _Float16(q4.x * eg);
        Q_dec_c[dt * 128 + ld_d4 + 1] = _Float16(q4.y * eg);
        Q_dec_c[dt * 128 + ld_d4 + 2] = _Float16(q4.z * eg);
        Q_dec_c[dt * 128 + ld_d4 + 3] = _Float16(q4.w * eg);
        K_dec_c[dt * 128 + ld_d4 + 0] = _Float16(k4.x * ek);
        K_dec_c[dt * 128 + ld_d4 + 1] = _Float16(k4.y * ek);
        K_dec_c[dt * 128 + ld_d4 + 2] = _Float16(k4.z * ek);
        K_dec_c[dt * 128 + ld_d4 + 3] = _Float16(k4.w * ek);
    }
    __syncthreads();

    // 3. Compute strictly-lower A = beta * Gamma * (K K^T) and lower-tri A_qk = Gamma * (Q K^T).
    const int wy = wave >> 1;
    const int wx = wave & 1;
    const int row0 = wy * 16;
    const int col0 = wx * 16;
    QsaAcc acc_kk = {}, acc_qk = {};
    #pragma unroll
    for (int ks = 0; ks < 128; ks += 16) {
        QsaFrag qf, kf_r, kf_c;
        const uint4* qp  = reinterpret_cast<const uint4*>(&s_qv[row0 + r][ks]);
        const uint4* kpr = reinterpret_cast<const uint4*>(&s_k[row0 + r][ks]);
        const uint4* kpc = reinterpret_cast<const uint4*>(&s_k[col0 + r][ks]);
        uint4* qa = reinterpret_cast<uint4*>(&qf);
        uint4* kr = reinterpret_cast<uint4*>(&kf_r);
        uint4* kc = reinterpret_cast<uint4*>(&kf_c);
        qa[0] = qp[0];  qa[1] = qp[1];
        kr[0] = kpr[0]; kr[1] = kpr[1];
        kc[0] = kpc[0]; kc[1] = kpc[1];
        acc_kk = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(kf_r, kf_c, acc_kk);
        acc_qk = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(qf, kf_c, acc_qk);
    }
    _Float16* A_qk_c = A_qk_all + (size_t(h_idx) * num_chunks + chunk) * 1024;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int rr = row0 + 2 * i + hi;
        const int cc = col0 + r;
        const float gamma = (rr >= cc) ? expf(s_g[rr] - s_g[cc]) : 0.f;
        s_T[rr][cc] = (rr > cc) ? (s_beta[rr] * gamma * acc_kk[i]) : ((rr == cc) ? 1.f : 0.f);
        A_qk_c[rr * 32 + cc] = (rr >= cc) ? _Float16(gamma * acc_qk[i]) : _Float16(0.f);
    }
    __syncthreads();

    // 4. Exact unit-lower-triangular inversion T = (I + A)^{-1} in wave 0 (32 lanes = 32 cols).
    if (wave == 0) {
        for (int i = 1; i < 32; ++i) {
            if (lane < i) {
                float sum = 0.f;
                for (int kk = lane; kk < i; ++kk) {
                    sum = fmaf(s_T[i][kk], s_T[kk][lane], sum);
                }
                s_T[i][lane] = -sum;
            }
            __builtin_amdgcn_wave_barrier();
        }
    }
    // Overlapped with T inversion (waves 1..3 wait at syncthreads, then all 4 scale K and load V).
    __syncthreads();

    // 5. Convert T to FP16, scale K by beta*exp(gamma), load V*beta into s_qv.
    #pragma unroll
    for (int pass = 0; pass < 8; ++pass) {
        const int dt = pass * 4 + ld_t0;
        const float b = s_beta[dt];
        const float bg = b * expf(s_g[dt]);
        const float* v_row = qkv_conv + size_t(t0 + dt) * conv_dim + 2 * key_dim + h_idx * 128 + ld_d4;
        const float4 v4 = *reinterpret_cast<const float4*>(v_row);
        s_qv[dt][ld_d4 + 0] = _Float16(v4.x * b);
        s_qv[dt][ld_d4 + 1] = _Float16(v4.y * b);
        s_qv[dt][ld_d4 + 2] = _Float16(v4.z * b);
        s_qv[dt][ld_d4 + 3] = _Float16(v4.w * b);
        s_k[dt][ld_d4 + 0]  = _Float16(float(s_k[dt][ld_d4 + 0]) * bg);
        s_k[dt][ld_d4 + 1]  = _Float16(float(s_k[dt][ld_d4 + 1]) * bg);
        s_k[dt][ld_d4 + 2]  = _Float16(float(s_k[dt][ld_d4 + 2]) * bg);
        s_k[dt][ld_d4 + 3]  = _Float16(float(s_k[dt][ld_d4 + 3]) * bg);
    }
    for (int idx = tid; idx < 32 * 32; idx += 128) {
        const int rr = idx >> 5;
        const int cc = idx & 31;
        s_Th[rr][cc] = _Float16(s_T[rr][cc]);
    }
    __syncthreads();

    // 6. Compute W = T * K_scaled and U = T * V_scaled (32x32 x 32x128 -> 32x128).
    // Each wave owns 32 cols of d=128 (d_base = wave * 32) and computes both row halves (0..15, 16..31).
    const int d_base = wave * 32;
    _Float16* W_c = W_all + (size_t(h_idx) * M + t0) * 128;
    _Float16* U_c = U_all + (size_t(h_idx) * M + t0) * 128;
    #pragma unroll
    for (int rb = 0; rb < 2; ++rb) {
        QsaAcc w0 = {}, w1 = {}, u0 = {}, u1 = {};
        #pragma unroll
        for (int kb = 0; kb < 2; ++kb) {
            QsaFrag tf;
            const uint4* tp = reinterpret_cast<const uint4*>(&s_Th[rb * 16 + r][kb * 16]);
            uint4* ta = reinterpret_cast<uint4*>(&tf);
            ta[0] = tp[0]; ta[1] = tp[1];
            QsaFrag kf0, kf1, vf0, vf1;
            #pragma unroll
            for (int kk = 0; kk < 16; ++kk) {
                kf0[kk] = s_k[kb * 16 + kk][d_base + r];
                kf1[kk] = s_k[kb * 16 + kk][d_base + 16 + r];
                vf0[kk] = s_qv[kb * 16 + kk][d_base + r];
                vf1[kk] = s_qv[kb * 16 + kk][d_base + 16 + r];
            }
            w0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(tf, kf0, w0);
            w1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(tf, kf1, w1);
            u0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(tf, vf0, u0);
            u1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(tf, vf1, u1);
        }
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int dt = rb * 16 + 2 * i + hi;
            W_c[dt * 128 + d_base + r]      = _Float16(w0[i]);
            W_c[dt * 128 + d_base + 16 + r] = _Float16(w1[i]);
            U_c[dt * 128 + d_base + r]      = _Float16(u0[i]);
            U_c[dt * 128 + d_base + 16 + r] = _Float16(u1[i]);
        }
    }
}

// Kernel 2: Sequential chunk sweep over num_chunks (16 steps for M=512).
// Grid: (h_v=32, 8, 1), Block: 128 (4 waves x 32 key-rows x 16 value-cols).
extern "C" __global__ __launch_bounds__(128) void q4_gdn_wy_sweep(
        const uint8_t* __restrict__ scratch,
        float* __restrict__ ssm_state,
        float* __restrict__ raw_out,
        int h_v, int M) {
    __shared__ _Float16 s_S[4][32][20];
    __shared__ _Float16 s_ut[32][20];
    __shared__ float s_ws[4][32][16];
    __shared__ float s_qs[4][32][16];

    const int h_idx = blockIdx.x;
    const int col_grp = blockIdx.y;
    const int col0 = col_grp * 16;
    const int num_chunks = M >> 5;
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int r = lane & 15;
    const int hi = lane >> 4;
    const float scale = 0.08838834764831845f;

    const size_t plane_half = size_t(h_v) * M * 128;
    const _Float16* W_all     = reinterpret_cast<const _Float16*>(scratch);
    const _Float16* U_all     = W_all + plane_half;
    const _Float16* K_dec_all = U_all + plane_half;
    const _Float16* Q_dec_all = K_dec_all + plane_half;
    const _Float16* A_qk_all  = Q_dec_all + plane_half;
    const float* g_end_all    = reinterpret_cast<const float*>(A_qk_all + size_t(h_v) * num_chunks * 1024);

    // Load FP32 state tile S[wave*32..wave*32+31, col0..col0+15] into WMMA accumulators.
    // ssm_state layout: [h_v, 128(col), 128(key_i)].
    float* state_col = ssm_state + (size_t(h_idx) * 128 + col0 + r) * 128 + wave * 32;
    QsaAcc s0, s1;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        s0[i] = state_col[2 * i + hi];
        s1[i] = state_col[16 + 2 * i + hi];
    }

    for (int c = 0; c < num_chunks; ++c) {
        const int t0 = c * 32;
        const _Float16* W_c     = W_all     + (size_t(h_idx) * M + t0) * 128 + wave * 32;
        const _Float16* U_c     = U_all     + (size_t(h_idx) * M + t0) * 128 + col0;
        const _Float16* K_dec_c = K_dec_all + (size_t(h_idx) * M + t0) * 128 + wave * 32;
        const _Float16* Q_dec_c = Q_dec_all + (size_t(h_idx) * M + t0) * 128 + wave * 32;
        const _Float16* A_qk_c  = A_qk_all  + (size_t(h_idx) * num_chunks + c) * 1024;
        const float g_end       = g_end_all[size_t(h_idx) * num_chunks + c];

        // 1. Stage this wave's 32x16 slice of S into s_S[wave] (no cross-wave sync needed).
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            s_S[wave][2 * i + hi][r]      = _Float16(s0[i]);
            s_S[wave][16 + 2 * i + hi][r] = _Float16(s1[i]);
        }
        __builtin_amdgcn_wave_barrier();

        // Preload B fragments of S[wave] (2 K-blocks of 16).
        QsaFrag sb0, sb1;
        #pragma unroll
        for (int kk = 0; kk < 16; ++kk) {
            sb0[kk] = s_S[wave][kk][r];
            sb1[kk] = s_S[wave][16 + kk][r];
        }

        // 2. Compute partial W*S and Q_dec*S (4 WMMAs each per wave).
        #pragma unroll
        for (int rb = 0; rb < 2; ++rb) {
            QsaFrag wf0, wf1, qf0, qf1;
            const uint4* wp0 = reinterpret_cast<const uint4*>(W_c + (rb * 16 + r) * 128);
            const uint4* wp1 = reinterpret_cast<const uint4*>(W_c + (rb * 16 + r) * 128 + 16);
            const uint4* qp0 = reinterpret_cast<const uint4*>(Q_dec_c + (rb * 16 + r) * 128);
            const uint4* qp1 = reinterpret_cast<const uint4*>(Q_dec_c + (rb * 16 + r) * 128 + 16);
            uint4* wa0 = reinterpret_cast<uint4*>(&wf0); uint4* wa1 = reinterpret_cast<uint4*>(&wf1);
            uint4* qa0 = reinterpret_cast<uint4*>(&qf0); uint4* qa1 = reinterpret_cast<uint4*>(&qf1);
            wa0[0] = wp0[0]; wa0[1] = wp0[1]; wa1[0] = wp1[0]; wa1[1] = wp1[1];
            qa0[0] = qp0[0]; qa0[1] = qp0[1]; qa1[0] = qp1[0]; qa1[1] = qp1[1];

            QsaAcc ws = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(wf0, sb0, QsaAcc{});
            ws = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(wf1, sb1, ws);
            QsaAcc qs = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(qf0, sb0, QsaAcc{});
            qs = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(qf1, sb1, qs);
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int dt = rb * 16 + 2 * i + hi;
                s_ws[wave][dt][r] = ws[i];
                s_qs[wave][dt][r] = qs[i];
            }
        }
        __syncthreads();

        // 3. Reduce 4 waves -> U_tilde = U - W*S (store to s_ut) and O_inter = Q_dec*S (in s_qs[0]).
        #pragma unroll
        for (int pass = 0; pass < 4; ++pass) {
            const int idx = pass * 128 + tid;
            const int dt = idx >> 4;
            const int cc = idx & 15;
            const float ws_tot = (s_ws[0][dt][cc] + s_ws[1][dt][cc]) + (s_ws[2][dt][cc] + s_ws[3][dt][cc]);
            const float qs_tot = (s_qs[0][dt][cc] + s_qs[1][dt][cc]) + (s_qs[2][dt][cc] + s_qs[3][dt][cc]);
            s_ut[dt][cc] = _Float16(float(U_c[dt * 128 + cc]) - ws_tot);
            s_qs[0][dt][cc] = qs_tot;
        }
        __syncthreads();

        // 4. Compute O_intra = A_qk * U_tilde (waves 0,1 own row halves 0,1) + emit raw_out,
        //    AND simultaneously update FP32 state S = g_end * S + K_dec^T * U_tilde in all 4 waves!
        QsaFrag ut0, ut1;
        #pragma unroll
        for (int kk = 0; kk < 16; ++kk) {
            ut0[kk] = s_ut[kk][r];
            ut1[kk] = s_ut[16 + kk][r];
        }
        if (wave < 2) {
            const int rb = wave;
            QsaFrag af0, af1;
            const uint4* ap0 = reinterpret_cast<const uint4*>(A_qk_c + (rb * 16 + r) * 32);
            const uint4* ap1 = reinterpret_cast<const uint4*>(A_qk_c + (rb * 16 + r) * 32 + 16);
            uint4* a0 = reinterpret_cast<uint4*>(&af0); uint4* a1 = reinterpret_cast<uint4*>(&af1);
            a0[0] = ap0[0]; a0[1] = ap0[1]; a1[0] = ap1[0]; a1[1] = ap1[1];
            QsaAcc oi = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af0, ut0, QsaAcc{});
            oi = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af1, ut1, oi);
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int dt = rb * 16 + 2 * i + hi;
                raw_out[(size_t(t0 + dt) * h_v + h_idx) * 128 + col0 + r] = (s_qs[0][dt][r] + oi[i]) * scale;
            }
        }

        // Update S0, S1 in registers directly.
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            s0[i] *= g_end;
            s1[i] *= g_end;
        }
        QsaFrag kt00, kt01, kt10, kt11;
        #pragma unroll
        for (int kk = 0; kk < 16; ++kk) {
            kt00[kk] = K_dec_c[kk * 128 + r];
            kt01[kk] = K_dec_c[(16 + kk) * 128 + r];
            kt10[kk] = K_dec_c[kk * 128 + 16 + r];
            kt11[kk] = K_dec_c[(16 + kk) * 128 + 16 + r];
        }
        s0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(kt00, ut0, s0);
        s0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(kt01, ut1, s0);
        s1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(kt10, ut0, s1);
        s1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(kt11, ut1, s1);
        __syncthreads();
    }

    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        state_col[2 * i + hi]      = s0[i];
        state_col[16 + 2 * i + hi] = s1[i];
    }
}
#endif
#endif
