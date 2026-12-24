// Qwen4 Prefill only. Wave32 A and B fragments duplicate lanes 0..15.
#include <hip/hip_runtime.h>
#if defined(__gfx1100__)
using I4 = int __attribute__((ext_vector_type(4)));
using I8 = int __attribute__((ext_vector_type(8)));
__device__ __forceinline__ I8 dot16(I4 a, I4 b, I8 c={}) {
    return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true,a,true,b,c,false);
}
extern "C" __global__ void q4_abi(const I4* a,const I4* b,int* c){
    int l=threadIdx.x;
    I8 r=dot16(a[l%16],b[l%16]);
    for(int i=0;i<8;i++)c[(2*i+l/16)*16+l%16]=r[i];
}

// A row is a token, B a weight row. activations are Q8_1 with FP32 d and i32 sum.
struct Act { float d; int sum; int q[8]; };
using F8 = float __attribute__((ext_vector_type(8)));
using U = unsigned;
using B = unsigned char;
__device__ inline float scale(const B* p){
    _Float16 h;
    __builtin_memcpy(&h,p,2);
    return float(h);
}
__device__ inline U word(const B* p){
    U v;
    __builtin_memcpy(&v,p,4);
    return v;
}
__device__ inline U unpack(const B* p,int g,int j){
    int half=g/4, hi=g%4/2;
    U lo=word(p+64*half+32*(g&1)+4*j);
    U bits=word(p+128+32*half+4*j);
    U q=((lo>>(4*hi))&0x0f0f0f0fu)|(((bits>>(2*(g%4)))&0x03030303u)<<4);
    return (q&0x1f1f1f1fu)|((~(q>>5)&0x01010101u)*0xe0u);
}
__device__ inline void store(float* y,int m,int n,int t,int r,float v){
    if(t>=m || r>=n)return;
    if(n==260){
        v/=4;
        if(r<256)y[t*256+r]=v/(1.f+expf(-v));
        else y[m*256+4*t+r-256]=2.f*(1.f/(1.f+expf(-v)));
    }else y[t*n+r]=v;
}
// Reproduce B3a's logical 32 lanes: physical waves select lane % 4.
// Mask high 8 products before WMMA. This preserves the FP32 rounding
// point after each 8-byte dot, including Q6_K's two-term scaled pair.
template<bool Q6,int K=0>
__device__ __forceinline__ void exact(const B* w,const Act* x,float* y,int k,int n,int m){
    __shared__ float partial[4][8][32];
    int l=threadIdx.x%32, f=threadIdx.x/32;
    int r=blockIdx.x*16+l%16, t=blockIdx.y*16;
    int nb=K?K/32:k/32;
    w+=min(r,n-1)*nb*(Q6?210:272)/8;
    x+=min(t+l%16,m-1)*nb;
    F8 tree0={}, tree1={}, tree2={}, sum={};
    #pragma unroll 1
    for(int step=0;step<8;step++){
        int u=(step>>2)|(step&2)|((step&1)<<2);
        F8 total={};
        #pragma unroll 2
        for(int wave=0;wave<(Q6?2:(K==256?1:8));wave++){
            F8 local={};
            #pragma unroll 2
            for(int b=Q6?2*wave+u/4:8*wave+u;b<(Q6?nb/8:nb);b+=Q6?4:64){
                const B* p=w+b*(Q6?210:34);
                float dw=scale(p+(Q6?208:0));
                F8 pair={};
                #pragma unroll
                for(int i=0;i<(Q6?2:1);i++){
                    int g=4*((u/2)&1)+(u&1)+2*i;
                    const Act& a=x[Q6?8*b+g:b];
                    I4 av={a.q[2*f],a.q[2*f+1],0,0}, bv={};
                    #pragma unroll
                    for(int j=0;j<2;j++)bv[j]=Q6?unpack(p,g,2*f+j):word(p+2+8*f+4*j);
                    I8 v=dot16(av,bv);
                    int sc=Q6?int((signed char)p[192+2*g+f/2]):1;
                    #pragma unroll
                    for(int j=0;j<8;j++){
                        float dx=__shfl(a.d,2*j+l/16);
                        if(Q6)pair[j]+=dx*float(v[j]*sc);
                        else local[j]+=(dw*dx)*float(v[j]);
                    }
                }
                if(Q6)local+=pair*dw;
            }
            total+=local;
        }
        if(!(step&1))tree0=total;
        else if(!(step&2))tree1=tree0+total;
        else if(!(step&4))tree2=tree1+(tree0+total);
        else sum=tree2+(tree1+(tree0+total));
    }
    #pragma unroll
    for(int j=0;j<8;j++){
        partial[f][j][l]=sum[j];
    }
    __syncthreads();
    #pragma unroll
    for(int j=0;j<2;j++){
        int u=2*f+j;
        store(y,m,n,t+2*u+l/16,r,(partial[0][u][l]+partial[2][u][l])+
            (partial[1][u][l]+partial[3][u][l]));
    }
}

// Throughput probe: four waves share 32 tokens x 32 rows, K stripe 128.
// One 32-term dot for Q8_0, two separately scaled 16-term dots for Q6_K.
struct Block { I4 q[2]; float d; int sc[2]; };
template<bool Q6>
__device__ __forceinline__ void full(const B* w,const Act* x,float* y,int k,int n,int m){
    __shared__ Block weights[4][33];
    __shared__ Act inputs[4][33];
    int id=threadIdx.x,l=id%32,f=id/32,nb=k/32;
    int r0=blockIdx.x*32,t0=blockIdx.y*32;
    int r=min(r0+l,n-1),t=min(t0+l,m-1);
    F8 total={};
    for(int base=0;base<nb;base+=4){
        int b=base+f, g=b%8;
        const B* p=w+(Q6?(r*(nb/8)+b/8)*210:(r*nb+b)*34);
        Block v;
        #pragma unroll
        for(int j=0;j<8;j++)v.q[j/4][j%4]=Q6?unpack(p,g,j):word(p+2+4*j);
        v.d=scale(p+(Q6?208:0));
        v.sc[0]=Q6?int((signed char)p[192+2*g]):1;
        v.sc[1]=Q6?int((signed char)p[193+2*g]):1;
        __syncthreads();
        weights[f][l]=v;
        inputs[f][l]=x[t*nb+b];
        __syncthreads();
        #pragma unroll
        for(int z=0;z<4;z++){
            const auto& a=inputs[z][(f/2)*16+l%16];
            const auto& h=weights[z][(f%2)*16+l%16];
            I8 acc={};
            #pragma unroll
            for(int s=0;s<2;s++){
                I4 av;
                #pragma unroll
                for(int j=0;j<4;j++)av[j]=a.q[4*s+j];
                I8 part=dot16(av,h.q[s],Q6?I8{}:acc);
                if(Q6)acc+=part*h.sc[s];else acc=part;
            }
            #pragma unroll
            for(int j=0;j<8;j++) total[j]+=(h.d*__shfl(a.d,2*j+l/16))*float(acc[j]);
        }
    }
    #pragma unroll
    for(int j=0;j<8;j++)store(y,m,n,t0+(f/2)*16+2*j+l/16,r0+(f%2)*16+l%16,total[j]);
}
#define PROJECT(name,impl,fmt) extern "C" __global__ void name(const B* w,const Act* x,float* y,int k,int n,int m){impl<fmt>(w,x,y,k,n,m);}
#define FIXED(name,fmt,K) extern "C" __global__ void name(const B* w,const Act* x,float* y,int k,int n,int m){exact<fmt,K>(w,x,y,k,n,m);}
FIXED(i8_fixed_q6,true,2048)
FIXED(i8_fixed_hc,false,256)
FIXED(i8_fixed_q8,false,2048)
FIXED(i8_fixed_out,false,4096)
PROJECT(i8_exact_q6,exact,true)
PROJECT(i8_exact_q8,exact,false)
PROJECT(i8_full_q6,full,true)
PROJECT(i8_full_q8,full,false)

struct Block5 { I4 q[2]; float d; float m; };
extern "C" __global__ void i8_full_q5k(const B* w,const Act* x,float* y,int k,int n,int m){
    __shared__ Block5 weights[4][33];
    __shared__ Act inputs[4][33];
    int id=threadIdx.x,l=id%32,f=id/32,nb=k/32;
    int r0=blockIdx.x*32,t0=blockIdx.y*32;
    int r=min(r0+l,n-1),t=min(t0+l,m-1);
    F8 total={};
    for(int base=0;base<nb;base+=4){
        int b=base+f, g=b%8, pair=g/2, parity=g&1;
        const B* p=w+(size_t(r)*(nb/8)+b/8)*176;
        const B* sc=p+4;
        int sv=g<4 ? sc[g]&63 : (sc[4+g]&15)|((sc[g-4]>>6)<<4);
        int mv=g<4 ? sc[g+4]&63 : (sc[4+g]>>4)|((sc[g]>>6)<<4);
        Block5 v;
        #pragma unroll
        for(int j=0;j<8;j++){
            U ql=(word(p+48+pair*32+4*j)>>(parity*4))&0x0f0f0f0fu;
            U qh=((word(p+16+4*j)>>g)&0x01010101u)<<4;
            v.q[j/4][j%4]=int(ql|qh);
        }
        v.d=scale(p)*float(sv);
        v.m=scale(p+2)*float(mv);
        __syncthreads();
        weights[f][l]=v;
        inputs[f][l]=x[t*nb+b];
        __syncthreads();
        #pragma unroll
        for(int z=0;z<4;z++){
            const auto& a=inputs[z][(f/2)*16+l%16];
            const auto& h=weights[z][(f%2)*16+l%16];
            I8 acc={};
            #pragma unroll
            for(int s=0;s<2;s++){
                I4 av;
                #pragma unroll
                for(int j=0;j<4;j++)av[j]=a.q[4*s+j];
                acc=__builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true,av,false,h.q[s],acc,false);
            }
            #pragma unroll
            for(int j=0;j<8;j++){
                int tl=2*j+l/16;
                float ad=__shfl(a.d,tl);
                int asum=__shfl(a.sum,tl);
                total[j]+=ad*(h.d*float(acc[j])-h.m*float(asum));
            }
        }
    }
    #pragma unroll
    for(int j=0;j<8;j++)store(y,m,n,t0+(f/2)*16+2*j+l/16,r0+(f%2)*16+l%16,total[j]);
}

// Phase 5-2: 64x64 INT8 WMMA (2x2 WMMA/wave = 4x compute density, 2x less HBM traffic,
// 2D L2 swizzle, zero __shfl via direct LDS scale read) for QWEN4_PREFILL_FAST_WMMA=1.
__device__ __forceinline__ void swizzle_2d(int& bx,int& by){
    const int gx=gridDim.x, gy=gridDim.y;
    const int lin=blockIdx.y*gx+blockIdx.x;
    const int grp_rows=4;
    const int grp_size=grp_rows*gx;
    const int grp=lin/grp_size, rem=lin%grp_size;
    const int rows_in_grp=min(grp_rows,gy-grp*grp_rows);
    by=grp*grp_rows+(rem%rows_in_grp);
    bx=rem/rows_in_grp;
}

template<bool Q6>
__device__ __forceinline__ void full64(const B* w,const Act* x,float* y,int k,int n,int m){
    __shared__ Block weights[2][65];
    __shared__ Act inputs[2][65];
    int bx,by;
    swizzle_2d(bx,by);
    const int id=threadIdx.x, l=id&31, f=id>>5, hi=l>>4;
    const int wy=f>>1, wx=f&1, nb=k/32;
    const int r0=bx*64, t0=by*64;
    const int load_z=id>>6, load_i=id&63;
    const int r_ld=min(r0+load_i,n-1), t_ld=min(t0+load_i,m-1);
    F8 total[2][2]={};
    for(int base=0;base<nb;base+=2){
        const int b=base+load_z, g=b&7;
        const B* p=w+(Q6?(size_t(r_ld)*(nb/8)+(b>>3))*210:(size_t(r_ld)*nb+b)*34);
        Block v;
        #pragma unroll
        for(int j=0;j<8;j++)v.q[j>>2][j&3]=Q6?unpack(p,g,j):word(p+2+4*j);
        v.d=scale(p+(Q6?208:0));
        v.sc[0]=Q6?int((signed char)p[192+2*g]):1;
        v.sc[1]=Q6?int((signed char)p[193+2*g]):1;
        __syncthreads();
        weights[load_z][load_i]=v;
        inputs[load_z][load_i]=x[size_t(t_ld)*nb+b];
        __syncthreads();
        #pragma unroll
        for(int z=0;z<2;z++){
            #pragma unroll
            for(int tm=0;tm<2;tm++){
                const int a_base=wy*32+tm*16;
                const auto& a=inputs[z][a_base+(l&15)];
                I4 av0=I4{a.q[0],a.q[1],a.q[2],a.q[3]};
                I4 av1=I4{a.q[4],a.q[5],a.q[6],a.q[7]};
                float ad[8];
                #pragma unroll
                for(int j=0;j<8;j++)ad[j]=inputs[z][a_base+2*j+hi].d;
                #pragma unroll
                for(int rn=0;rn<2;rn++){
                    const auto& h=weights[z][wx*32+rn*16+(l&15)];
                    I8 acc=dot16(av0,h.q[0]);
                    if constexpr(Q6){
                        I8 acc1=dot16(av1,h.q[1]);
                        acc=acc*h.sc[0]+acc1*h.sc[1];
                    }else{
                        acc=dot16(av1,h.q[1],acc);
                    }
                    #pragma unroll
                    for(int j=0;j<8;j++)total[tm][rn][j]=fmaf(h.d*ad[j],float(acc[j]),total[tm][rn][j]);
                }
            }
        }
    }
    #pragma unroll
    for(int tm=0;tm<2;tm++){
        #pragma unroll
        for(int rn=0;rn<2;rn++){
            #pragma unroll
            for(int j=0;j<8;j++)
                store(y,m,n,t0+wy*32+tm*16+2*j+hi,r0+wx*32+rn*16+(l&15),total[tm][rn][j]);
        }
    }
}
extern "C" __global__ __launch_bounds__(128) void i8_full64_q8(const B* w,const Act* x,float* y,int k,int n,int m){full64<false>(w,x,y,k,n,m);}
extern "C" __global__ __launch_bounds__(128) void i8_full64_q6(const B* w,const Act* x,float* y,int k,int n,int m){full64<true>(w,x,y,k,n,m);}

// Phase 6-A2: Split-K 64x64 INT8 WMMA for small-N wide-K matrices (e.g. hc_down K=8192, N=260).
extern "C" __global__ __launch_bounds__(128) void i8_full64_q8_splitk(
        const B* w,const Act* x,float* partials,int k,int n,int m,int split_k){
    __shared__ Block weights[2][65];
    __shared__ Act inputs[2][65];
    int bx,by;
    swizzle_2d(bx,by);
    const int sp=blockIdx.z;
    const int id=threadIdx.x, l=id&31, f=id>>5, hi=l>>4;
    const int wy=f>>1, wx=f&1, nb=k/32;
    const int nb_sp=nb/split_k;
    const int b0=sp*nb_sp, b1=b0+nb_sp;
    const int r0=bx*64, t0=by*64;
    const int load_z=id>>6, load_i=id&63;
    const int r_ld=min(r0+load_i,n-1), t_ld=min(t0+load_i,m-1);
    F8 total[2][2]={};
    for(int base=b0;base<b1;base+=2){
        const int b=base+load_z;
        const B* p=w+(size_t(r_ld)*nb+b)*34;
        Block v;
        #pragma unroll
        for(int j=0;j<8;j++)v.q[j>>2][j&3]=word(p+2+4*j);
        v.d=scale(p);
        v.sc[0]=1;
        v.sc[1]=1;
        __syncthreads();
        weights[load_z][load_i]=v;
        inputs[load_z][load_i]=x[size_t(t_ld)*nb+b];
        __syncthreads();
        #pragma unroll
        for(int z=0;z<2;z++){
            #pragma unroll
            for(int tm=0;tm<2;tm++){
                const int a_base=wy*32+tm*16;
                const auto& a=inputs[z][a_base+(l&15)];
                I4 av0=I4{a.q[0],a.q[1],a.q[2],a.q[3]};
                I4 av1=I4{a.q[4],a.q[5],a.q[6],a.q[7]};
                float ad[8];
                #pragma unroll
                for(int j=0;j<8;j++)ad[j]=inputs[z][a_base+2*j+hi].d;
                #pragma unroll
                for(int rn=0;rn<2;rn++){
                    const auto& h=weights[z][wx*32+rn*16+(l&15)];
                    I8 acc=dot16(av0,h.q[0]);
                    acc=dot16(av1,h.q[1],acc);
                    #pragma unroll
                    for(int j=0;j<8;j++)total[tm][rn][j]=fmaf(h.d*ad[j],float(acc[j]),total[tm][rn][j]);
                }
            }
        }
    }
    const size_t plane=size_t(m)*n;
    float* out_sp=partials+size_t(sp)*plane;
    #pragma unroll
    for(int tm=0;tm<2;tm++){
        #pragma unroll
        for(int rn=0;rn<2;rn++){
            #pragma unroll
            for(int j=0;j<8;j++){
                const int tok=t0+wy*32+tm*16+2*j+hi;
                const int col=r0+wx*32+rn*16+(l&15);
                if(tok<m && col<n) out_sp[size_t(tok)*n+col]=total[tm][rn][j];
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(256) void hc_down_splitk_reduce(
        const float* partials,float* low,int n,int m,int split_k){
    const size_t total=size_t(m)*n;
    const size_t idx=size_t(blockIdx.x)*blockDim.x+threadIdx.x;
    if(idx>=total) return;
    float sum=0.f;
    for(int sp=0;sp<split_k;++sp) sum+=partials[size_t(sp)*total+idx];
    const int t=int(idx/n), r=int(idx%n);
    store(low,m,n,t,r,sum);
}

extern "C" __global__ __launch_bounds__(128) void i8_full64_q5k(const B* w,const Act* x,float* y,int k,int n,int m){
    __shared__ Block5 weights[2][65];
    __shared__ Act inputs[2][65];
    int bx,by;
    swizzle_2d(bx,by);
    const int id=threadIdx.x, l=id&31, f=id>>5, hi=l>>4;
    const int wy=f>>1, wx=f&1, nb=k/32;
    const int r0=bx*64, t0=by*64;
    const int load_z=id>>6, load_i=id&63;
    const int r_ld=min(r0+load_i,n-1), t_ld=min(t0+load_i,m-1);
    F8 total[2][2]={};
    for(int base=0;base<nb;base+=2){
        const int b=base+load_z, g=b&7, pair=g>>1, parity=g&1;
        const B* p=w+(size_t(r_ld)*(nb/8)+(b>>3))*176;
        const B* sc=p+4;
        const int sv=g<4?sc[g]&63:(sc[4+g]&15)|((sc[g-4]>>6)<<4);
        const int mv=g<4?sc[g+4]&63:(sc[4+g]>>4)|((sc[g]>>6)<<4);
        Block5 v;
        #pragma unroll
        for(int j=0;j<8;j++){
            const U ql=(word(p+48+pair*32+4*j)>>(parity*4))&0x0f0f0f0fu;
            const U qh=((word(p+16+4*j)>>g)&0x01010101u)<<4;
            v.q[j>>2][j&3]=int(ql|qh);
        }
        v.d=scale(p)*float(sv);
        v.m=scale(p+2)*float(mv);
        __syncthreads();
        weights[load_z][load_i]=v;
        inputs[load_z][load_i]=x[size_t(t_ld)*nb+b];
        __syncthreads();
        #pragma unroll
        for(int z=0;z<2;z++){
            #pragma unroll
            for(int tm=0;tm<2;tm++){
                const int a_base=wy*32+tm*16;
                const auto& a=inputs[z][a_base+(l&15)];
                I4 av0=I4{a.q[0],a.q[1],a.q[2],a.q[3]};
                I4 av1=I4{a.q[4],a.q[5],a.q[6],a.q[7]};
                float ad[8];
                int asum[8];
                #pragma unroll
                for(int j=0;j<8;j++){
                    const auto& am=inputs[z][a_base+2*j+hi];
                    ad[j]=am.d;
                    asum[j]=am.sum;
                }
                #pragma unroll
                for(int rn=0;rn<2;rn++){
                    const auto& h=weights[z][wx*32+rn*16+(l&15)];
                    I8 acc=__builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true,av0,false,h.q[0],I8{},false);
                    acc=__builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true,av1,false,h.q[1],acc,false);
                    #pragma unroll
                    for(int j=0;j<8;j++)
                        total[tm][rn][j]=fmaf(ad[j],fmaf(h.d,float(acc[j]),-h.m*float(asum[j])),total[tm][rn][j]);
                }
            }
        }
    }
    #pragma unroll
    for(int tm=0;tm<2;tm++){
        #pragma unroll
        for(int rn=0;rn<2;rn++){
            #pragma unroll
            for(int j=0;j<8;j++)
                store(y,m,n,t0+wy*32+tm*16+2*j+hi,r0+wx*32+rn*16+(l&15),total[tm][rn][j]);
        }
    }
}

// Phase 9-4: Double-buffered 64x128 (256 threads = 8 waves, 16.5 KB LDS -> 2 WGs/CU)
// INT8 WMMA for wide-N matrices (delta_proj_qz N=12288, hc_up N=8192, attn_q N=8192, out N=2048).
// Halves activation reads and cuts __syncthreads() to 1 per K-block while hiding global load latency.
template<bool Q6>
__device__ __forceinline__ void full128(const B* w,const Act* x,float* y,int k,int n,int m){
    __shared__ Block weights[2][129];
    __shared__ Act inputs[2][65];
    int bx,by;
    swizzle_2d(bx,by);
    const int id=threadIdx.x, l=id&31, f=id>>5, hi=l>>4;
    const int wy=f>>2, wx=f&3, nb=k/32;
    const int r0=bx*128, t0=by*64;
    const bool ld_w=(id<128), ld_x=(id>=128 && id<192);
    const int r_ld=min(r0+(id&127),n-1), t_ld=min(t0+(id&63),m-1);

    auto load_w=[&](int b)->Block{
        const int g=b&7;
        const B* p=w+(Q6?(size_t(r_ld)*(nb/8)+(b>>3))*210:(size_t(r_ld)*nb+b)*34);
        Block v;
        #pragma unroll
        for(int j=0;j<8;j++)v.q[j>>2][j&3]=Q6?unpack(p,g,j):word(p+2+4*j);
        v.d=scale(p+(Q6?208:0));
        v.sc[0]=Q6?int((signed char)p[192+2*g]):1;
        v.sc[1]=Q6?int((signed char)p[193+2*g]):1;
        return v;
    };

    if(ld_w) weights[0][id]=load_w(0);
    if(ld_x) inputs[0][id-128]=x[size_t(t_ld)*nb];
    __syncthreads();

    F8 total[2][2]={};
    for(int b=0;b<nb;++b){
        const int cur=b&1, nxt=cur^1;
        if(b+1<nb){
            if(ld_w) weights[nxt][id]=load_w(b+1);
            if(ld_x) inputs[nxt][id-128]=x[size_t(t_ld)*nb+(b+1)];
        }
        #pragma unroll
        for(int tm=0;tm<2;tm++){
            const int a_base=wy*32+tm*16;
            const auto& a=inputs[cur][a_base+(l&15)];
            I4 av0=I4{a.q[0],a.q[1],a.q[2],a.q[3]};
            I4 av1=I4{a.q[4],a.q[5],a.q[6],a.q[7]};
            float ad[8];
            #pragma unroll
            for(int j=0;j<8;j++)ad[j]=inputs[cur][a_base+2*j+hi].d;
            #pragma unroll
            for(int rn=0;rn<2;rn++){
                const auto& h=weights[cur][wx*32+rn*16+(l&15)];
                I8 acc=dot16(av0,h.q[0]);
                if constexpr(Q6){
                    I8 acc1=dot16(av1,h.q[1]);
                    acc=acc*h.sc[0]+acc1*h.sc[1];
                }else{
                    acc=dot16(av1,h.q[1],acc);
                }
                #pragma unroll
                for(int j=0;j<8;j++)total[tm][rn][j]=fmaf(h.d*ad[j],float(acc[j]),total[tm][rn][j]);
            }
        }
        if(b+1<nb) __syncthreads();
    }
    #pragma unroll
    for(int tm=0;tm<2;tm++){
        #pragma unroll
        for(int rn=0;rn<2;rn++){
            #pragma unroll
            for(int j=0;j<8;j++)
                store(y,m,n,t0+wy*32+tm*16+2*j+hi,r0+wx*32+rn*16+(l&15),total[tm][rn][j]);
        }
    }
}
extern "C" __global__ __launch_bounds__(256) void i8_full128_q8(const B* w,const Act* x,float* y,int k,int n,int m){full128<false>(w,x,y,k,n,m);}
extern "C" __global__ __launch_bounds__(256) void i8_full128_q6(const B* w,const Act* x,float* y,int k,int n,int m){full128<true>(w,x,y,k,n,m);}

extern "C" __global__ __launch_bounds__(256) void i8_full128_q5k(const B* w,const Act* x,float* y,int k,int n,int m){
    __shared__ Block5 weights[2][129];
    __shared__ Act inputs[2][65];
    int bx,by;
    swizzle_2d(bx,by);
    const int id=threadIdx.x, l=id&31, f=id>>5, hi=l>>4;
    const int wy=f>>2, wx=f&3, nb=k/32;
    const int r0=bx*128, t0=by*64;
    const bool ld_w=(id<128), ld_x=(id>=128 && id<192);
    const int r_ld=min(r0+(id&127),n-1), t_ld=min(t0+(id&63),m-1);

    auto load_w=[&](int b)->Block5{
        const int g=b&7, pair=g>>1, parity=g&1;
        const B* p=w+(size_t(r_ld)*(nb/8)+(b>>3))*176;
        const B* sc=p+4;
        const int sv=g<4?sc[g]&63:(sc[4+g]&15)|((sc[g-4]>>6)<<4);
        const int mv=g<4?sc[g+4]&63:(sc[4+g]>>4)|((sc[g]>>6)<<4);
        Block5 v;
        #pragma unroll
        for(int j=0;j<8;j++){
            const U ql=(word(p+48+pair*32+4*j)>>(parity*4))&0x0f0f0f0fu;
            const U qh=((word(p+16+4*j)>>g)&0x01010101u)<<4;
            v.q[j>>2][j&3]=int(ql|qh);
        }
        v.d=scale(p)*float(sv);
        v.m=scale(p+2)*float(mv);
        return v;
    };

    if(ld_w) weights[0][id]=load_w(0);
    if(ld_x) inputs[0][id-128]=x[size_t(t_ld)*nb];
    __syncthreads();

    F8 total[2][2]={};
    for(int b=0;b<nb;++b){
        const int cur=b&1, nxt=cur^1;
        if(b+1<nb){
            if(ld_w) weights[nxt][id]=load_w(b+1);
            if(ld_x) inputs[nxt][id-128]=x[size_t(t_ld)*nb+(b+1)];
        }
        #pragma unroll
        for(int tm=0;tm<2;tm++){
            const int a_base=wy*32+tm*16;
            const auto& a=inputs[cur][a_base+(l&15)];
            I4 av0=I4{a.q[0],a.q[1],a.q[2],a.q[3]};
            I4 av1=I4{a.q[4],a.q[5],a.q[6],a.q[7]};
            float ad[8];
            int asum[8];
            #pragma unroll
            for(int j=0;j<8;j++){
                const auto& am=inputs[cur][a_base+2*j+hi];
                ad[j]=am.d;
                asum[j]=am.sum;
            }
            #pragma unroll
            for(int rn=0;rn<2;rn++){
                const auto& h=weights[cur][wx*32+rn*16+(l&15)];
                I8 acc=__builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true,av0,false,h.q[0],I8{},false);
                acc=__builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true,av1,false,h.q[1],acc,false);
                #pragma unroll
                for(int j=0;j<8;j++)
                    total[tm][rn][j]=fmaf(ad[j],fmaf(h.d,float(acc[j]),-h.m*float(asum[j])),total[tm][rn][j]);
            }
        }
        if(b+1<nb) __syncthreads();
    }
    #pragma unroll
    for(int tm=0;tm<2;tm++){
        #pragma unroll
        for(int rn=0;rn<2;rn++){
            #pragma unroll
            for(int j=0;j<8;j++)
                store(y,m,n,t0+wy*32+tm*16+2*j+hi,r0+wx*32+rn*16+(l&15),total[tm][rn][j]);
        }
    }
}

// Phase 9-4: Fused Shared Expert Q8_0 Gate+Up+SiLU+Q8_1 pack (64 tokens x 32 cols per CTA).
// Shares activation loads across Gate & Up and packs directly into Q8ActBlock (zero intermediate VRAM).
// Grid: (n/32, ceil(m/64), 1), Block: 128 (4 waves x 16 tokens x 32 cols).
extern "C" __global__ __launch_bounds__(128) void i8_shared_gu_pack(
        const B* __restrict__ wg, const B* __restrict__ wu,
        const Act* __restrict__ x, Act* __restrict__ out_q8,
        int k, int n, int m) {
    __shared__ Block s_wg[2][33];
    __shared__ Block s_wu[2][33];
    __shared__ Act s_x[2][65];
    __shared__ float s_out[4][16][32];

    const int id = threadIdx.x, l = id & 31, f = id >> 5, hi = l >> 4, lo = l & 15;
    const int nb = k / 32;
    const int r0 = blockIdx.x * 32, t0 = blockIdx.y * 64;
    const int r_ld = min(r0 + (id & 31), n - 1);
    const int t_ld = min(t0 + (id & 63), m - 1);
    const bool ld_g = (id < 32), ld_u = (id >= 32 && id < 64), ld_x = (id >= 64);

    auto load_q8 = [&](const B* w, int b) -> Block {
        const B* p = w + (size_t(r_ld) * nb + b) * 34;
        Block v;
        #pragma unroll
        for (int j = 0; j < 8; ++j) v.q[j >> 2][j & 3] = word(p + 2 + 4 * j);
        v.d = scale(p);
        return v;
    };

    if (ld_g) s_wg[0][id] = load_q8(wg, 0);
    if (ld_u) s_wu[0][id - 32] = load_q8(wu, 0);
    if (ld_x) s_x[0][id - 64] = x[size_t(t_ld) * nb];
    __syncthreads();

    F8 g0 = {}, g1 = {}, u0 = {}, u1 = {};
    for (int b = 0; b < nb; ++b) {
        const int cur = b & 1, nxt = cur ^ 1;
        if (b + 1 < nb) {
            if (ld_g) s_wg[nxt][id] = load_q8(wg, b + 1);
            if (ld_u) s_wu[nxt][id - 32] = load_q8(wu, b + 1);
            if (ld_x) s_x[nxt][id - 64] = x[size_t(t_ld) * nb + (b + 1)];
        }
        const int a_base = f * 16;
        const auto& a = s_x[cur][a_base + lo];
        const I4 av0 = I4{a.q[0], a.q[1], a.q[2], a.q[3]};
        const I4 av1 = I4{a.q[4], a.q[5], a.q[6], a.q[7]};
        float ad[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) ad[j] = s_x[cur][a_base + 2 * j + hi].d;

        const auto& hg0 = s_wg[cur][lo];
        const auto& hg1 = s_wg[cur][16 + lo];
        const auto& hu0 = s_wu[cur][lo];
        const auto& hu1 = s_wu[cur][16 + lo];

        I8 ag0 = dot16(av1, hg0.q[1], dot16(av0, hg0.q[0]));
        I8 ag1 = dot16(av1, hg1.q[1], dot16(av0, hg1.q[0]));
        I8 au0 = dot16(av1, hu0.q[1], dot16(av0, hu0.q[0]));
        I8 au1 = dot16(av1, hu1.q[1], dot16(av0, hu1.q[0]));
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            g0[j] = fmaf(hg0.d * ad[j], float(ag0[j]), g0[j]);
            g1[j] = fmaf(hg1.d * ad[j], float(ag1[j]), g1[j]);
            u0[j] = fmaf(hu0.d * ad[j], float(au0[j]), u0[j]);
            u1[j] = fmaf(hu1.d * ad[j], float(au1[j]), u1[j]);
        }
        if (b + 1 < nb) __syncthreads();
    }

    // Apply SiLU(g)*u and stage 16 tokens x 32 cols per wave in s_out[f].
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int dt = 2 * j + hi;
        s_out[f][dt][lo]      = (g0[j] / (1.f + expf(-g0[j]))) * u0[j];
        s_out[f][dt][16 + lo] = (g1[j] / (1.f + expf(-g1[j]))) * u1[j];
    }
    __builtin_amdgcn_wave_barrier();

    // Quantize each of the 16 tokens in this wave to 1 Q8_1 block (32 lanes = 32 cols).
    const int n_blks = n >> 5;
    for (int dt = 0; dt < 16; ++dt) {
        const int tok = t0 + f * 16 + dt;
        if (tok >= m) break;
        const float val = s_out[f][dt][l];
        float amax = fabsf(val);
        #pragma unroll
        for (int off = 16; off >= 1; off >>= 1) amax = fmaxf(amax, __shfl_xor(amax, off, 32));
        const float d = amax / 127.f;
        const int q = amax > 0.f ? int(rintf(val / d)) : 0;
        int s = q;
        #pragma unroll
        for (int off = 16; off >= 1; off >>= 1) s += __shfl_xor(s, off, 32);
        const int q0 = __shfl(q, (l & ~3) + 0, 32) & 0xff;
        const int q1 = __shfl(q, (l & ~3) + 1, 32) & 0xff;
        const int q2 = __shfl(q, (l & ~3) + 2, 32) & 0xff;
        const int q3 = __shfl(q, (l & ~3) + 3, 32) & 0xff;
        Act& dst = out_q8[size_t(tok) * n_blks + blockIdx.x];
        if ((l & 3) == 0) dst.q[l >> 2] = q0 | (q1 << 8) | (q2 << 16) | (q3 << 24);
        if (l == 0) { dst.d = d; dst.sum = s; }
    }
}

// B-4b: preserve four independent 8-byte dots. The scale is applied
// BEFORE reducing these four lanes. A full 32-byte dot changes rounding.
// Each wave owns one residue throughout K. Only the final tree uses LDS.
template<int K,bool Q6,int Tiles>
__device__ __forceinline__ void ordered(const B* w,const Act* x,float* y,int n,int m){
    constexpr int nb=K/32;
    constexpr int waves=Q6?2:(nb<64?nb/8:8);
    const int l=threadIdx.x%32,f=threadIdx.x/32;
    const int r=blockIdx.x*16+l%16,t=blockIdx.y*16*Tiles;
    w+=min(r,n-1)*(Q6?210*nb/8:34*nb);
    F8 tree[3][Tiles], total[Tiles];
    #pragma unroll 1
    for(int step=0;step<8;step++){
        int u=(step>>2)|(step&2)|((step&1)<<2);
        #pragma unroll
        for(int a=0;a<Tiles;a++)total[a]={};
        #pragma unroll 1
        for(int wave=0;wave<waves;wave++){
            F8 local[Tiles]={};
            #pragma unroll
            for(int b=Q6?2*wave+u/4:8*wave+u;b<(Q6?nb/8:nb);b+=Q6?4:64){
                const B* p=w+b*(Q6?210:34);
                float dw=scale(p+(Q6?208:0));
                F8 pair[Tiles]={};
                #pragma unroll
                for(int i=0;i<(Q6?2:1);i++){
                    int g=4*((u/2)&1)+(u&1)+2*i;
                    I4 bv={};
                    #pragma unroll
                    for(int j=0;j<2;j++)bv[j]=Q6?unpack(p,g,2*f+j):word(p+2+8*f+4*j);
                    int sc=Q6?int((signed char)p[192+2*g+f/2]):1;
                    #pragma unroll
                    for(int a=0;a<Tiles;a++){
                        const Act& act=x[min(t+16*a+l%16,m-1)*nb+(Q6?8*b+g:b)];
                        I4 av={act.q[2*f],act.q[2*f+1],0,0};
                        I8 v=dot16(av,bv);
                        #pragma unroll
                        for(int j=0;j<8;j++){
                            float dx=__shfl(act.d,2*j+l/16);
                            if(Q6)pair[a][j]+=dx*float(v[j]*sc);
                            else local[a][j]+=(dw*dx)*float(v[j]);
                        }
                    }
                }
                if(Q6){
                    #pragma unroll
                    for(int a=0;a<Tiles;a++)local[a]+=pair[a]*dw;
                }
            }
            #pragma unroll
            for(int a=0;a<Tiles;a++)total[a]+=local[a];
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
            store(y,m,n,t+16*a+2*u+l/16,r,(partial[a][0][u][l]+partial[a][2][u][l])+
                (partial[a][1][u][l]+partial[a][3][u][l]));
        }
    }
}
#define ORDERED(name,K,Q,T) extern "C" __global__ void name(const B* w,const Act* x,float* y,int k,int n,int m){ordered<K,Q,T>(w,x,y,n,m);}
ORDERED(i8_v2_qz,2048,true,2)
ORDERED(i8_v2_qz16,2048,true,1)
ORDERED(i8_v2_256,256,false,2)
ORDERED(i8_v2_512,512,false,1)
ORDERED(i8_v2_2048,2048,false,2)
ORDERED(i8_v2_4096,4096,false,2)
ORDERED(i8_v2_8192,8192,false,1)

// B-4c. Leave K serial inside each logical lane. Limit live fragments
// across the eight steps and reuse the low/high words for both nibbles.
__device__ inline U signed6(U lo,U hi,int g){
    U q=((lo>>(4*((g>>1)&1)))&0x0f0f0f0fu)|(((hi>>(2*(g&3)))&0x03030303u)<<4);
    return (q+0x60606060u)^0x80808080u;
}
template<bool Decode>
__device__ inline void probe6(const B* w,U* out){
    // One thread per residue and duplicated WMMA lane. Same traffic
    // as the 32-token kernel. A checksum keeps every word live.
    int id=blockIdx.x*128+threadIdx.x, f=threadIdx.x/32;
    w+=(blockIdx.x%768*16+threadIdx.x%16)*1680;
    U acc=0;
    #pragma unroll 1
    for(int b=0;b<8;b++){
        const B* p=w+210*b;
        #pragma unroll
        for(int g=0;g<8;g++){
            acc+=p[192+2*g+f/2];
            for(int j=0;j<2;j++){
                U a=word(p+64*(g/4)+32*(g&1)+8*f+4*j),h=word(p+128+32*(g/4)+8*f+4*j);
                acc+=Decode?signed6(a,h,g):a^h;
            }
        }
        acc+=p[208]+p[209];
    }
    out[id]=acc;
}
extern "C" __global__ void i8_read6(const B* w,U* out){probe6<false>(w,out);}
extern "C" __global__ void i8_unpack6(const B* w,U* out){probe6<true>(w,out);}
template<int K,bool Q6,int Tiles>
__device__ __forceinline__ void streamed(const B* w,const Act* x,float* y,int n,int m){
    constexpr int nb=K/32;
    constexpr int waves=Q6?2:(nb<64?nb/8:8);
    const int l=threadIdx.x%32,f=threadIdx.x/32;
    const int r=blockIdx.x*16+l%16,t=blockIdx.y*16*Tiles;
    w+=min(r,n-1)*(Q6?210*nb/8:34*nb);
    F8 tree[3][Tiles], total[Tiles];
    #pragma unroll 1
    for(int step=0;step<8;step++){
        int u=(step>>2)|(step&2)|((step&1)<<2);
        #pragma unroll
        for(int a=0;a<Tiles;a++)total[a]={};
        #pragma unroll 1
        for(int wave=0;wave<waves;wave++){
            F8 local[Tiles]={};
            #pragma unroll 1
            for(int b=Q6?2*wave+u/4:8*wave+u;b<(Q6?nb/8:nb);b+=Q6?4:64){
                const B* p=w+b*(Q6?210:34);
                float dw=scale(p+(Q6?208:0));
                F8 pair[Tiles]={};
                #pragma unroll
                for(int i=0;i<(Q6?2:1);i++){
                    int g=4*((u/2)&1)+(u&1)+2*i;
                    I4 bv={};
                    #pragma unroll
                    for(int j=0;j<2;j++)bv[j]=Q6?signed6(word(p+64*(g/4)+32*(g&1)+8*f+4*j),word(p+128+32*(g/4)+8*f+4*j),g):word(p+2+8*f+4*j);
                    int sc=Q6?int((signed char)p[192+2*g+f/2]):1;
                    #pragma unroll
                    for(int a=0;a<Tiles;a++){
                        const Act& act=x[min(t+16*a+l%16,m-1)*nb+(Q6?8*b+g:b)];
                        I4 av={act.q[2*f],act.q[2*f+1],0,0};
                        I8 v=dot16(av,bv);
                        #pragma unroll
                        for(int j=0;j<8;j++){
                            float dx=__shfl(act.d,2*j+l/16);
                            if(Q6)pair[a][j]+=dx*float(v[j]*sc);
                            else local[a][j]+=(dw*dx)*float(v[j]);
                        }
                    }
                }
                if(Q6){
                    #pragma unroll
                    for(int a=0;a<Tiles;a++)local[a]+=pair[a]*dw;
                }
            }
            #pragma unroll
            for(int a=0;a<Tiles;a++)total[a]+=local[a];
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
            store(y,m,n,t+16*a+2*u+l/16,r,(partial[a][0][u][l]+partial[a][2][u][l])+
                (partial[a][1][u][l]+partial[a][3][u][l]));
        }
    }
}
#define STREAMED(name,K,Q,T) extern "C" __global__ void name(const B* w,const Act* x,float* y,int k,int n,int m){streamed<K,Q,T>(w,x,y,n,m);}
STREAMED(i8_qz2,2048,true,2)

STREAMED(i8_out1,4096,false,1)
STREAMED(i8_out2,4096,false,2)
STREAMED(i8_hc1,8192,false,1)

// Two output rows consume each activation load. Keep the eight logical
// partial sums in order; wave shuffles reduce exactly as in dense_batch.
template<int NB,int T,int R>
__device__ inline void long_dot(const B* w,const Act* x,float* y,int n,int m){
    int l=threadIdx.x%32,r=blockIdx.x*4*R+threadIdx.x/32*R,j=(l%4)*2;
    if(r>=n)return;
    int start=blockIdx.y*T,t=min(start,m-T);
    float sum[T][R]={};
    #pragma unroll 1
    for(int wave=0;wave<8;wave++){
        float local[T][R]={};
        #pragma unroll 1
        for(int b=wave*8+l/4;b<NB;b+=64){
            U lo[R],hi[R];float d[R];
            #pragma unroll
            for(int h=0;h<R;h++){
                const B* p=w+((r+h)*NB+b)*34;
                lo[h]=word(p+2+4*j);hi[h]=word(p+6+4*j);d[h]=scale(p);
            }
            #pragma unroll
            for(int a=0;a<T;a++){
                const Act& v=x[(t+a)*NB+b];
                #pragma unroll
                for(int h=0;h<R;h++){
                    int q=__builtin_amdgcn_sudot4(true,lo[h],true,v.q[j],0,false);
                    q=__builtin_amdgcn_sudot4(true,hi[h],true,v.q[j+1],q,false);
                    local[a][h]+=(d[h]*v.d)*float(q);
                }
            }
        }
        #pragma unroll
        for(int a=0;a<T;a++)for(int h=0;h<R;h++)sum[a][h]+=local[a][h];
    }
    #pragma unroll
    for(int a=0;a<T;a++)for(int h=0;h<R;h++){
        float v=sum[a][h];
        for(int s=16;s;s>>=1)v+=__shfl_xor(v,s);
        if(!l && t+a>=start)store(y,m,n,t+a,r+h,v);
    }
}
#define LONG_DOT(name,K,T,R) extern "C" __global__ void name(const B* w,const Act* x,float* y,int k,int n,int m){long_dot<K/32,T,R>(w,x,y,n,m);}
LONG_DOT(i8_out8x2,4096,8,2)
LONG_DOT(i8_out16x2,4096,16,2)
LONG_DOT(i8_hc8x2,8192,8,2)
LONG_DOT(i8_hc16x2,8192,16,2)
LONG_DOT(i8_out32,4096,32,1)
LONG_DOT(i8_hc32,8192,32,1)

// Phase 4-B1: Bit-exact ordered INT8 WMMA for Q5_K (K=2048, delta_proj_qz)
// and Q6_K (K=256, hc_up). Preserves dense_batch_16_13 / dense_batch_16_14
// exact 32-lane FP32 accumulation and XOR reduction order (max_abs = 0.0).
template<int K,int Tiles>
__device__ __forceinline__ void ordered_q5k(const B* w,const Act* x,float* y,int n,int m){
    constexpr int nb=K/32;
    constexpr int blocks=K/256;
    const int l=threadIdx.x%32,f=threadIdx.x/32;
    const int hi=l>>4;
    const int r=blockIdx.x*16+l%16,t=blockIdx.y*16*Tiles;
    w+=size_t(min(r,n-1))*(blocks*176);
    __shared__ uint2 s_meta[4][2][8];
    F8 tree[3][Tiles], total[Tiles];
    #pragma unroll 1
    for(int step=0;step<8;step++){
        int u=(step>>2)|(step&2)|((step&1)<<2);
        int b0=u>>2, pair=u&3;
        #pragma unroll
        for(int a=0;a<Tiles;a++)total[a]={};
        #pragma unroll 1
        for(int b=b0;b<blocks;b+=2){
            const B* p=w+b*176;
            const B* sc=p+4;
            float dw=scale(p), dmin=scale(p+2);
            U qh0=word(p+16+4*f), qh1=word(p+32+4*f);
            U ql0=word(p+48+pair*32+4*f), ql1=word(p+64+pair*32+4*f);
            I4 bv[2];
            int sv[2], mv[2];
            #pragma unroll
            for(int parity=0;parity<2;parity++){
                int g=2*pair+parity;
                sv[parity]=g<4 ? sc[g]&63 : (sc[4+g]&15)|((sc[g-4]>>6)<<4);
                mv[parity]=g<4 ? sc[g+4]&63 : (sc[4+g]>>4)|((sc[g]>>6)<<4);
                U v0=((ql0>>(parity*4))&0x0f0f0f0fu)|(((qh0>>g)&0x01010101u)<<4);
                U v1=((ql1>>(parity*4))&0x0f0f0f0fu)|(((qh1>>g)&0x01010101u)<<4);
                bv[parity]=I4{int(v0),int(v1),0,0};
            }
            #pragma unroll
            for(int a=0;a<Tiles;a++){
                F8 weighted={}, corr={};
                #pragma unroll
                for(int parity=0;parity<2;parity++){
                    int g=2*pair+parity;
                    const Act& act=x[size_t(min(t+16*a+l%16,m-1))*nb+8*b+g];
                    I4 av={act.q[f],act.q[f+4],0,0};
                    int sx=__builtin_amdgcn_sudot4(true,0x01010101,true,av[0],0,false);
                    sx=__builtin_amdgcn_sudot4(true,0x01010101,true,av[1],sx,false);
                    if(l<16)s_meta[f][l&1][l>>1]=make_uint2(__float_as_uint(act.d),unsigned(sx));
                    I8 v=__builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true,av,false,bv[parity],I8{},false);
                    __builtin_amdgcn_wave_barrier();
                    #pragma unroll
                    for(int j=0;j<8;j+=2){
                        uint4 mm=*reinterpret_cast<const uint4*>(&s_meta[f][hi][j]);
                        float dx0=__uint_as_float(mm.x), dx1=__uint_as_float(mm.z);
                        int sx0=int(mm.y), sx1=int(mm.w);
                        weighted[j]+=dx0*float(v[j]*sv[parity]);
                        corr[j]+=dx0*float(sx0*mv[parity]);
                        weighted[j+1]+=dx1*float(v[j+1]*sv[parity]);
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
            store(y,m,n,t+16*a+2*u+l/16,r,(partial[a][0][u][l]+partial[a][2][u][l])+
                (partial[a][1][u][l]+partial[a][3][u][l]));
        }
    }
}
extern "C" __global__ void i8_v2_qz_q5k(const B* w,const Act* x,float* y,int k,int n,int m){
    ordered_q5k<2048,2>(w,x,y,n,m);
}

// Phase 7-A1: Tiles=4 (64 tokens/WG) bit-exact ordered INT8 WMMA for Q5_K (K=2048, delta_proj_qz).
// 2x fewer Q5_K weight reads/unpacks, LDS tree storage (0 spills), zero wave_barriers via __shfl.
template<int K,int Tiles>
__device__ __forceinline__ void ordered_q5k_v2(const B* w,const Act* x,float* y,int n,int m){
    constexpr int nb=K/32;
    constexpr int blocks=K/256;
    const int l=threadIdx.x%32,f=threadIdx.x/32;
    const int hi=l>>4;
    const int r=blockIdx.x*16+l%16,t=blockIdx.y*16*Tiles;
    w+=size_t(min(r,n-1))*(blocks*176);
    __shared__ float s_tree[2][4][Tiles][8][32];
    F8 tree0[Tiles], total[Tiles];
    #pragma unroll 1
    for(int step=0;step<8;step++){
        int u=(step>>2)|(step&2)|((step&1)<<2);
        int b0=u>>2, pair=u&3;
        #pragma unroll
        for(int a=0;a<Tiles;a++)total[a]={};
        #pragma unroll 1
        for(int b=b0;b<blocks;b+=2){
            const B* p=w+b*176;
            const B* sc=p+4;
            float dw=scale(p), dmin=scale(p+2);
            U qh0=word(p+16+4*f), qh1=word(p+32+4*f);
            U ql0=word(p+48+pair*32+4*f), ql1=word(p+64+pair*32+4*f);
            I4 bv[2];
            int sv[2], mv[2];
            #pragma unroll
            for(int parity=0;parity<2;parity++){
                int g=2*pair+parity;
                sv[parity]=g<4 ? sc[g]&63 : (sc[4+g]&15)|((sc[g-4]>>6)<<4);
                mv[parity]=g<4 ? sc[g+4]&63 : (sc[4+g]>>4)|((sc[g]>>6)<<4);
                U v0=((ql0>>(parity*4))&0x0f0f0f0fu)|(((qh0>>g)&0x01010101u)<<4);
                U v1=((ql1>>(parity*4))&0x0f0f0f0fu)|(((qh1>>g)&0x01010101u)<<4);
                bv[parity]=I4{int(v0),int(v1),0,0};
            }
            #pragma unroll
            for(int a=0;a<Tiles;a++){
                F8 weighted={}, corr={};
                #pragma unroll
                for(int parity=0;parity<2;parity++){
                    int g=2*pair+parity;
                    const Act& act=x[size_t(min(t+16*a+l%16,m-1))*nb+8*b+g];
                    I4 av={act.q[f],act.q[f+4],0,0};
                    int sx=__builtin_amdgcn_sudot4(true,0x01010101,true,av[0],0,false);
                    sx=__builtin_amdgcn_sudot4(true,0x01010101,true,av[1],sx,false);
                    I8 v=__builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true,av,false,bv[parity],I8{},false);
                    #pragma unroll
                    for(int j=0;j<8;j++){
                        float dx=__shfl(act.d,2*j+hi);
                        int sx_j=__shfl(sx,2*j+hi);
                        weighted[j]+=dx*float(v[j]*sv[parity]);
                        corr[j]+=dx*float(sx_j*mv[parity]);
                    }
                }
                #pragma unroll
                for(int j=0;j<8;j++)total[a][j]+=fmaf(dw,weighted[j],-dmin*corr[j]);
            }
        }
        #pragma unroll
        for(int a=0;a<Tiles;a++){
            if(!(step&1)) tree0[a]=total[a];
            else if(!(step&2)){
                #pragma unroll
                for(int j=0;j<8;j++) s_tree[0][f][a][j][l]=tree0[a][j]+total[a][j];
            }else if(!(step&4)){
                #pragma unroll
                for(int j=0;j<8;j++) s_tree[1][f][a][j][l]=s_tree[0][f][a][j][l]+(tree0[a][j]+total[a][j]);
            }else{
                #pragma unroll
                for(int j=0;j<8;j++) total[a][j]=s_tree[1][f][a][j][l]+(s_tree[0][f][a][j][l]+(tree0[a][j]+total[a][j]));
            }
        }
    }
    __syncthreads();
    #pragma unroll
    for(int a=0;a<Tiles;a++)
        for(int j=0;j<8;j++) s_tree[0][f][a][j][l]=total[a][j];
    __syncthreads();
    #pragma unroll
    for(int a=0;a<Tiles;a++){
        #pragma unroll
        for(int j=0;j<2;j++){
            int u=2*f+j;
            store(y,m,n,t+16*a+2*u+l/16,r,(s_tree[0][0][a][u][l]+s_tree[0][2][a][u][l])+
                (s_tree[0][1][a][u][l]+s_tree[0][3][a][u][l]));
        }
    }
}
extern "C" __global__ __launch_bounds__(128) void i8_v2_qz_q5k_v2(const B* w,const Act* x,float* y,int k,int n,int m){
    ordered_q5k_v2<2048,4>(w,x,y,n,m);
}

// Phase 9-B1: 2-row-tile (32 rows x 32 tokens/CTA) bit-exact ordered Q5_K WMMA (K=2048).
// Keeps tree0/tree1 in registers and only tree2 in 16 KB LDS (2 WGs/CU, 0 spills, 0 wave_barriers).
// Halves global activation reads, sudot4(sx), and CTA launches while preserving max_abs = 0.0.
extern "C" __global__ __launch_bounds__(128) void i8_v2_qz_q5k_r2(const B* w,const Act* x,float* y,int k,int n,int m){
    constexpr int K=2048, nb=K/32, blocks=K/256, Tiles=2;
    const int l=threadIdx.x&31, f=threadIdx.x>>5, hi=l>>4;
    const int r0=blockIdx.x*32+(l&15), t=blockIdx.y*32;
    __shared__ float s_tree2[2][Tiles][4][8][32];
    F8 tree0[2][Tiles], tree1[2][Tiles], total[2][Tiles];
    #pragma unroll 1
    for(int step=0;step<8;step++){
        const int u=(step>>2)|(step&2)|((step&1)<<2);
        const int b0=u>>2, pair=u&3;
        #pragma unroll
        for(int rr=0;rr<2;rr++)
            #pragma unroll
            for(int a=0;a<Tiles;a++) total[rr][a]=F8{};
        #pragma unroll 1
        for(int b=b0;b<blocks;b+=2){
            float dw[2], dmin[2];
            I4 bv[2][2];
            int sv[2][2], mv[2][2];
            #pragma unroll
            for(int rr=0;rr<2;rr++){
                const B* p=w+(size_t(min(r0+16*rr,n-1))*blocks+b)*176;
                const B* sc=p+4;
                dw[rr]=scale(p); dmin[rr]=scale(p+2);
                const U qh0=word(p+16+4*f), qh1=word(p+32+4*f);
                const U ql0=word(p+48+pair*32+4*f), ql1=word(p+64+pair*32+4*f);
                #pragma unroll
                for(int parity=0;parity<2;parity++){
                    const int g=2*pair+parity;
                    sv[rr][parity]=g<4 ? sc[g]&63 : (sc[4+g]&15)|((sc[g-4]>>6)<<4);
                    mv[rr][parity]=g<4 ? sc[g+4]&63 : (sc[4+g]>>4)|((sc[g]>>6)<<4);
                    const U v0=((ql0>>(parity*4))&0x0f0f0f0fu)|(((qh0>>g)&0x01010101u)<<4);
                    const U v1=((ql1>>(parity*4))&0x0f0f0f0fu)|(((qh1>>g)&0x01010101u)<<4);
                    bv[rr][parity]=I4{int(v0),int(v1),0,0};
                }
            }
            #pragma unroll
            for(int a=0;a<Tiles;a++){
                F8 weighted[2]={}, corr[2]={};
                #pragma unroll
                for(int parity=0;parity<2;parity++){
                    const int g=2*pair+parity;
                    const Act& act=x[size_t(min(t+16*a+(l&15),m-1))*nb+8*b+g];
                    const I4 av={act.q[f],act.q[f+4],0,0};
                    int sx=__builtin_amdgcn_sudot4(true,0x01010101,true,av[0],0,false);
                    sx=__builtin_amdgcn_sudot4(true,0x01010101,true,av[1],sx,false);
                    #pragma unroll
                    for(int rr=0;rr<2;rr++){
                        const I8 v=__builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true,av,false,bv[rr][parity],I8{},false);
                        #pragma unroll
                        for(int j=0;j<8;j++){
                            const float dx=__shfl(act.d,2*j+hi);
                            const int sx_j=__shfl(sx,2*j+hi);
                            weighted[rr][j]+=dx*float(v[j]*sv[rr][parity]);
                            corr[rr][j]+=dx*float(sx_j*mv[rr][parity]);
                        }
                    }
                }
                #pragma unroll
                for(int rr=0;rr<2;rr++)
                    #pragma unroll
                    for(int j=0;j<8;j++) total[rr][a][j]+=fmaf(dw[rr],weighted[rr][j],-dmin[rr]*corr[rr][j]);
            }
        }
        #pragma unroll
        for(int rr=0;rr<2;rr++){
            #pragma unroll
            for(int a=0;a<Tiles;a++){
                if(!(step&1)) tree0[rr][a]=total[rr][a];
                else if(!(step&2)) tree1[rr][a]=tree0[rr][a]+total[rr][a];
                else if(!(step&4)){
                    #pragma unroll
                    for(int j=0;j<8;j++) s_tree2[rr][a][f][j][l]=tree1[rr][a][j]+(tree0[rr][a][j]+total[rr][a][j]);
                }else{
                    #pragma unroll
                    for(int j=0;j<8;j++) total[rr][a][j]=s_tree2[rr][a][f][j][l]+(tree1[rr][a][j]+(tree0[rr][a][j]+total[rr][a][j]));
                }
            }
        }
    }
    __syncthreads();
    #pragma unroll
    for(int rr=0;rr<2;rr++)
        for(int a=0;a<Tiles;a++)
            for(int j=0;j<8;j++) s_tree2[rr][a][f][j][l]=total[rr][a][j];
    __syncthreads();
    #pragma unroll
    for(int rr=0;rr<2;rr++){
        #pragma unroll
        for(int a=0;a<Tiles;a++){
            #pragma unroll
            for(int j=0;j<2;j++){
                const int u=2*f+j;
                store(y,m,n,t+16*a+2*u+hi,r0+16*rr,(s_tree2[rr][a][0][u][l]+s_tree2[rr][a][2][u][l])+
                    (s_tree2[rr][a][1][u][l]+s_tree2[rr][a][3][u][l]));
            }
        }
    }
}

template<int Tiles>
__device__ __forceinline__ void ordered_hc_q6k(const B* w,const Act* x,float* y,int n,int m){
    const int l=threadIdx.x%32,f=threadIdx.x/32;
    const int r=blockIdx.x*16+l%16,t=blockIdx.y*16*Tiles;
    w+=size_t(min(r,n-1))*210;
    float dw=scale(w+208);
    F8 tree0[Tiles], tree1[Tiles];
    #pragma unroll 1
    for(int step=0;step<4;step++){
        int half_idx=step&1, group=step>>1;
        U lo0=word(w+64*half_idx+32*group+8*f);
        U lo1=word(w+64*half_idx+32*group+8*f+4);
        U hi0=word(w+128+32*half_idx+8*f);
        U hi1=word(w+128+32*half_idx+8*f+4);
        I4 bv[2];
        int sc[2];
        #pragma unroll
        for(int i=0;i<2;i++){
            int g=4*half_idx+group+2*i;
            bv[i]=I4{int(signed6(lo0,hi0,g)),int(signed6(lo1,hi1,g)),0,0};
            sc[i]=int((signed char)w[192+2*g+f/2]);
        }
        #pragma unroll
        for(int a=0;a<Tiles;a++){
            F8 pair={};
            #pragma unroll
            for(int i=0;i<2;i++){
                int g=4*half_idx+group+2*i;
                const Act& act=x[size_t(min(t+16*a+l%16,m-1))*8+g];
                I4 av={act.q[2*f],act.q[2*f+1],0,0};
                I8 v=dot16(av,bv[i]);
                #pragma unroll
                for(int j=0;j<8;j++){
                    float dx=__shfl(act.d,2*j+l/16);
                    pair[j]+=dx*float(v[j]*sc[i]);
                }
            }
            F8 val={};
            val+=pair*dw;
            // Match dense_batch_16_14's wave_reduce_sum XOR-16 with zero upper lanes (+0.0f).
            val+=0.0f;
            if(step==0)tree0[a]=val;
            else if(step==1)tree1[a]=tree0[a]+val;
            else if(step==2)tree0[a]=val;
            else tree1[a]=tree1[a]+(tree0[a]+val);
        }
    }
    __shared__ float partial[Tiles][4][8][32];
    #pragma unroll
    for(int a=0;a<Tiles;a++)
        for(int j=0;j<8;j++)partial[a][f][j][l]=tree1[a][j];
    __syncthreads();
    #pragma unroll
    for(int a=0;a<Tiles;a++){
        #pragma unroll
        for(int j=0;j<2;j++){
            int u=2*f+j;
            store(y,m,n,t+16*a+2*u+l/16,r,(partial[a][0][u][l]+partial[a][2][u][l])+
                (partial[a][1][u][l]+partial[a][3][u][l]));
        }
    }
}
extern "C" __global__ void i8_v2_hc_q6k(const B* w,const Act* x,float* y,int k,int n,int m){
    ordered_hc_q6k<4>(w,x,y,n,m);
}
#else
extern "C" __global__ void q4_int8_unavailable(){}
#endif
