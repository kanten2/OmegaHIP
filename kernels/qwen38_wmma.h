// gfx1100: each wave owns 16 rows and two tiles of 16 tokens.
// Integer codes fit exactly in fp16. Apply scales after the 32-code dot
// to avoid rounding dequantized weights and activations a second time.
namespace q38 {
using Half = _Float16 __attribute__((ext_vector_type(16)));
using Bytes = signed char __attribute__((ext_vector_type(16)));
using Vec = float __attribute__((ext_vector_type(8)));
struct Group { Half a,b; float d,offset; };

template<int F>
__device__ __forceinline__ Group expand(const uint8_t* p,int g) {
    Bytes a,b;
    float d,offset=0;
    if(F==23) {
        const int lo=(p[4+g/2]>>(4*(g&1)))&15;
        const int hi=(p[2+g/4]>>(2*(g&3)))&3;
        d=load_f16_align2(p)*(lo+16*hi-32);
        uint32_t lo4[4],hi4[4];
        #pragma unroll
        for(int i=0;i<4;i++) {
            uint32_t packed=load_u32_unaligned(p+8+16*g+4*i);
            lo4[i]=iq4_lookup(packed);
            hi4[i]=iq4_lookup(packed>>4);
        }
        __builtin_memcpy(&a,lo4,16);
        __builtin_memcpy(&b,hi4,16);
    } else {
        const auto* s=p+4;
        d=load_f16_align2(p)*(g<4?s[g]&63:(s[g+4]&15)|((s[g-4]>>6)<<4));
        offset=load_f16_align2(p+2)*(g<4?s[g+4]&63:(s[g+4]>>4)|((s[g]>>6)<<4));
        const auto* q=p+16+(F==13?32:0)+32*(g/2);
        __builtin_memcpy(&a,q,16);
        __builtin_memcpy(&b,q+16,16);
        a=(a>>(4*(g&1)))&15;
        b=(b>>(4*(g&1)))&15;
        if(F==13) {
            Bytes h,l;
            __builtin_memcpy(&h,p+16,16);
            __builtin_memcpy(&l,p+32,16);
            a|=((h>>g)&1)<<4;
            b|=((l>>g)&1)<<4;
        }
    }
    return {__builtin_convertvector(a,Half),__builtin_convertvector(b,Half),d,offset};
}

// One expansion per activation block, shared across all output rows.
// Group the same K block across adjacent tokens for contiguous wave loads.
struct Expanded {
    Half a,b;
};
extern "C" __global__ void dense_pack_half(const Q8ActBlock* src, Expanded* dst, int blocks, int m) {
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=m*blocks) return;
    Bytes a,b;
    __builtin_memcpy(&a,src[i].qs,16);
    __builtin_memcpy(&b,src[i].qs+4,16);
    dst[(i%blocks)*m+i/blocks]={__builtin_convertvector(a,Half),__builtin_convertvector(b,Half)};
}

template<int F,bool packed=false,int tiles=2>
__device__ __forceinline__ void project(const uint8_t* w,const Q8ActBlock* x,float* out,
    int cols,int rows,const float* residual,int op,int m,const Expanded* half_x=nullptr) {
    constexpr int stride=F==23?136:F==12?144:176;
    const int lane=threadIdx.x%32, wave=threadIdx.x/32;
    const int row=blockIdx.x*16+lane%16, start=blockIdx.y*(16*tiles);
    Vec sum[tiles]={};
    for(int block=wave;block<cols/256;block+=4) {
        const auto* p=w+(row*(cols/256)+block)*stride;
        #pragma unroll 2
        for(int g=0;g<8;g++) {
            const Group v=expand<F>(p,g);
            #pragma unroll
            for(int t=0;t<tiles;t++) {
                const auto& src=x[min(start+t*16+lane%16,m-1)*(cols/32)+block*8+g];
                Expanded h;
                if constexpr(packed) {
                    h=half_x[(block*8+g)*m+min(start+t*16+lane%16,m-1)];
                } else {
                    Bytes a,b;
                    __builtin_memcpy(&a,src.qs,16);
                    __builtin_memcpy(&b,src.qs+4,16);
                    h={__builtin_convertvector(a,Half),__builtin_convertvector(b,Half)};
                }
                Vec dot=__builtin_amdgcn_wmma_f32_16x16x16_f16_w32(h.a,v.a,Vec{});
                dot=__builtin_amdgcn_wmma_f32_16x16x16_f16_w32(h.b,v.b,dot);
                #pragma unroll
                for(int i=0;i<8;i++) {
                    int j=2*i+lane/16;
                    float z=dot[i]*v.d;
                    if(F!=23) z-=v.offset*__shfl(src.sum_qs,j,32);
                    sum[t][i]=fmaf(z,__shfl(src.d,j,32),sum[t][i]);
                }
            }
        }
    }
    __shared__ Vec partial[4][tiles][32];
    #pragma unroll
    for(int t=0;t<tiles;t++) partial[wave][t][lane]=sum[t];
    __syncthreads();
    if(wave<tiles) {
        Vec v=partial[0][wave][lane]+partial[1][wave][lane]+partial[2][wave][lane]+partial[3][wave][lane];
        for(int i=0;i<8;i++) {
            int token=start+16*wave+2*i+lane/16;
            if(token<m) dense_store(out,token*rows+row,v[i],residual,op);
        }
    }
}
}
#define Q38_WMMA(F) \
extern "C" __global__ DENSE_BLOCK_LIMIT void dense_wmma_##F(const uint8_t* w,const Q8ActBlock* x,float* out, \
        int cols,int rows,const float* residual,int op,int m) { \
    q38::project<F>(w,x,out,cols,rows,residual,op,m); \
}
Q38_WMMA(12)
Q38_WMMA(13)
Q38_WMMA(23)
#undef Q38_WMMA

#define Q38_WMMA(F) \
extern "C" __global__ DENSE_BLOCK_LIMIT void dense_half_##F(const uint8_t* w,const Q8ActBlock* x,float* out, \
        int cols,int rows,const float* residual,int op,int m,const q38::Expanded* expanded) { \
    q38::project<F,true>(w,x,out,cols,rows,residual,op,m,expanded); \
}
Q38_WMMA(12)
Q38_WMMA(13)
Q38_WMMA(23)
#undef Q38_WMMA


#if defined(__gfx1100__)
// Full 64-token chunks only. Reuse each expanded group across four
// tiles without changing the four-way K partition or reduction order.
#define DENSE_WIDE(F) \
extern "C" __global__ __launch_bounds__(128) void dense_wide_##F(const uint8_t* w,const Q8ActBlock* x,float* out, \
        int cols,int rows,const float* residual,int op,int m,const q38::Expanded* expanded) { \
    q38::project<F,true,4>(w,x,out,cols,rows,residual,op,m,expanded); \
}
DENSE_WIDE(12)
DENSE_WIDE(13)
DENSE_WIDE(23)
#undef DENSE_WIDE
#endif
