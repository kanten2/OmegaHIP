#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>

// FP32 activations, GGUF Q8_0 weights. One wave per output, shared across token rows.
template<int Rows> __device__ __forceinline__ void project_draft_q8(const unsigned char* weights,const float* input,float* out,
                                    int k,int n,int rows) {
    int lane=threadIdx.x%warpSize;
    int col=blockIdx.x*(blockDim.x/warpSize)+threadIdx.x/warpSize;
    if(col>=n)return;
    int first=blockIdx.y*Rows;
    float accum[Rows]={};
    const unsigned char* row=weights+size_t(col)*(k/32)*34;
    for(int j=lane;j<k;j+=warpSize){
        const unsigned char* block=row+(j/32)*34;
        float w=__half2float(*reinterpret_cast<const __half*>(block))*float(reinterpret_cast<const signed char*>(block+2)[j%32]);
        for(int m=0;m<Rows && first+m<rows;m++)accum[m]=fmaf(w,input[size_t(first+m)*k+j],accum[m]);
    }
    for(int m=0;m<Rows && first+m<rows;m++){
        float sum=accum[m];
        for(int d=warpSize/2;d>0;d>>=1)sum+=__shfl_down(sum,d);
        if(lane==0)out[size_t(first+m)*n+col]=sum;
    }
}

extern "C" __global__ void draft_q8(const unsigned char* weights,const float* input,float* out,
                                    int k,int n,int rows) { project_draft_q8<4>(weights,input,out,k,n,rows); }
extern "C" __global__ void draft_vocab_q8_rows8(const unsigned char* weights,const float* input,float* out,
                                    int k,int n,int rows) { project_draft_q8<8>(weights,input,out,k,n,rows); }

// One block owns a full hidden row or an individual head.
extern "C" __global__ void draft_rms(float* x,const float* scale,int width,float epsilon){
    extern __shared__ float sums[];
    x+=size_t(blockIdx.x)*width;
    int tid=threadIdx.x;
    float sum=0.f;
    for(int i=tid;i<width;i+=blockDim.x)sum=fmaf(x[i],x[i],sum);
    sums[tid]=sum;
    __syncthreads();
    for(int d=blockDim.x/2;d;d>>=1){
        if(tid<d)sums[tid]+=sums[tid+d];
        __syncthreads();
    }
    float inv=rsqrtf(sums[0]/width+epsilon);
    for(int i=tid;i<width;i+=blockDim.x)x[i]=(x[i]*inv)*scale[i];
}

extern "C" __global__ void draft_rope(float* x,int heads,int width,int first,float base){
    int row=blockIdx.x;
    int half_width=width/2;
    x+=size_t(row)*width;
    for(int i=threadIdx.x;i<half_width;i+=blockDim.x){
        float angle=(first+row/heads)*powf(base,-2.f*i/width);
        float c=cosf(angle),s=sinf(angle),a=x[i],b=x[i+half_width];
        x[i]=a*c-b*s;
        x[i+half_width]=a*s+b*c;
    }
}

extern "C" __global__ void draft_store_kv(const float* k,const float* v,__half* ring_k,__half* ring_v,
                                         int width,int first,int window){
    size_t source=size_t(blockIdx.x)*width;
    size_t dest=size_t((first+blockIdx.x)%window)*width;
    for(int i=threadIdx.x;i<width;i+=blockDim.x){
        ring_k[dest+i]=__float2half(k[source+i]);
        ring_v[dest+i]=__float2half(v[source+i]);
    }
}

static __device__ float q8_value(const unsigned char* w,int cols,int row,int i){
    const unsigned char* b=w+(size_t(row)*(cols/32)+i/32)*34;
    return __half2float(*reinterpret_cast<const __half*>(b))*reinterpret_cast<const signed char*>(b+2)[i%32];
}
extern "C" __global__ void draft_embedding(const unsigned char* w,float* out,int width,int anchor,int mask){
    for(int i=threadIdx.x;i<width;i+=blockDim.x)
        out[size_t(blockIdx.x)*width+i]=q8_value(w,width,blockIdx.x?mask:anchor,i);
}
extern "C" __global__ void draft_conv(const float* x,const float* coeff,const float* base,float* out,
                                     int width,int group,int taps,int side){
    int t=blockIdx.y, groups=width/group;
    int c=blockIdx.x*blockDim.x+threadIdx.x;
    if(c>=width)return;
    float sum=0.f;
    for(int j=0;j<taps && j<=t;j++){
        float w=base[(side*taps+j)*width+c]+coeff[((t*2+side)*taps+j)*groups+c/group];
        sum+=w*x[(t-j)*width+c];
    }
    out[t*width+c]=sum;
}
extern "C" __global__ void draft_elementwise(const float* x,float* y,int size,int gate){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<size)y[i]=gate?(x[i]/(1.f+expf(-x[i])))*y[i]:x[i]+y[i];
}

// One workgroup per query head/position. Cache rows are FP16, including
// temporary block rows, as in the reference KV cache. No scratch write aliases history.
extern "C" __global__ void draft_attention(const float* q,const __half* hk,const __half* hv,
                        const float* bk,const float* bv,float* out,int heads,int kv,int head,
                        int first,int rows,int window){
    extern __shared__ float scores[];
    int h=blockIdx.x,t=blockIdx.y,g=h/(heads/kv),tid=threadIdx.x;
    int lo=max(0,first+t-window+1),length=first+rows-lo;
    const float* query=q+(t*heads+h)*head;
    for(int j=tid;j<length;j+=blockDim.x){
        int p=lo+j;
        size_t start=(size_t(p<first?p%window:p-first)*kv+g)*head;
        float sum=0.f;
        for(int i=0;i<head;i++){
            float val=p<first?__half2float(hk[start+i]):__half2float(__float2half(bk[start+i]));
            sum=fmaf(query[i],val,sum);
        }
        scores[j]=sum*rsqrtf(float(head));
    }
    __syncthreads();
    if(tid==0){
        float peak=-INFINITY,total=0.f;
        for(int j=0;j<length;j++)peak=fmaxf(peak,scores[j]);
        for(int j=0;j<length;j++){scores[j]=expf(scores[j]-peak);total+=scores[j];}
        for(int j=0;j<length;j++)scores[j]/=total;
    }
    __syncthreads();
    for(int i=tid;i<head;i+=blockDim.x){
        float value=0.f;
        for(int j=0;j<length;j++){
            int p=lo+j;
            size_t index=(size_t(p<first?p%window:p-first)*kv+g)*head+i;
            float v=p<first?__half2float(hv[index]):__half2float(__float2half(bv[index]));
            value=fmaf(scores[j],v,value);
        }
        out[(t*heads+h)*head+i]=value;
    }
}

extern "C" __global__ void draft_top(const float* scores,int* ids,int vocab,int k,int tiles){
    extern __shared__ int best[];
    int t=blockIdx.y,start=blockIdx.x*blockDim.x,tid=threadIdx.x;
    const float* row=scores+t*vocab;
    int id=start+tid;
    for(int j=0;j<k;j++){
        best[tid]=id<vocab?id:-1;
        __syncthreads();
        for(int d=blockDim.x/2;d;d>>=1){
            if(tid<d){
                int a=best[tid],b=best[tid+d];
                if(b>=0 && (a<0 || row[b]>row[a] || (row[b]==row[a] && b<a)))best[tid]=b;
            }
            __syncthreads();
        }
        int choice=best[0];
        if(tid==0)ids[(t*tiles+blockIdx.x)*k+j]=choice;
        if(id==choice)id=vocab;
        __syncthreads();
    }
}
extern "C" __global__ void draft_merge_top(const float* scores,const int* tiles,int* ids,int vocab,int k,int groups){
    // Each sorted tile supplies its largest remaining score.
    extern __shared__ int cursor[];
    int t=blockIdx.x;
    for(int g=threadIdx.x;g<groups;g+=blockDim.x)cursor[g]=0;
    __syncthreads();
    if(threadIdx.x)return;
    for(int j=0;j<k;j++){
        int winner=-1,which=-1;
        for(int g=0;g<groups;g++){
            int id=tiles[(t*groups+g)*k+cursor[g]];
            if(id>=0 && (winner<0 || scores[t*vocab+id]>scores[t*vocab+winner] ||
                (scores[t*vocab+id]==scores[t*vocab+winner] && id<winner))){winner=id;which=g;}
        }
        ids[t*k+j]=winner;
        cursor[which]++;
    }
}
extern "C" __global__ void draft_lattice(const float* logits,const int* ids,const float* gate,
                        const unsigned char* prev,const unsigned char* next,float* lattice,
                        int vocab,int rank,int k,int anchor,float cap){
    int t=blockIdx.y+1, pair=blockIdx.x*blockDim.x+threadIdx.x;
    if(pair>=k*k)return;
    int i=pair/k, j=pair%k;
    int prior=t==1?anchor:ids[(t-1)*k+i];
    int id=ids[t*k+j];
    float sum=0.f;
    for(int r=0;r<rank;r++)sum=fmaf(q8_value(next,rank,id,r),gate[t*rank+r]*q8_value(prev,rank,prior,r),sum);
    float score=sum+logits[t*vocab+id];
    lattice[(t-1)*k*k+pair]=cap>0.f?cap*tanhf(score/cap):score;
}

extern "C" __global__ void draft_walk(const int* ids,const float* lattice,int* proposals,int k,int rows){
    int prior=0;
    for(int t=1;t<rows;t++){
        const float* scores=lattice+((t-1)*k+prior)*k;
        int best=0;
        for(int j=1;j<k;j++)if(scores[j]>scores[best])best=j;
        proposals[t-1]=ids[t*k+best];
        prior=best;
    }
}

// Phase 26-B: Extracts Branch A[0..active], Branch B[0..min(active,3)] (forking from anchor's
// runner-up candidate), and calibrated softmax probabilities packed as u16 in out[10..15] (60 B total).
__device__ static __forceinline__ unsigned short df_prob_u16(float p) {
    int v = int(p * 65535.0f + 0.5f);
    if (v < 0) v = 0;
    if (v > 65535) v = 65535;
    return static_cast<unsigned short>(v);
}

extern "C" __global__ __launch_bounds__(1) void draft_walk_tree(
        const int* __restrict__ ids,
        const float* __restrict__ lattice,
        int* __restrict__ out,
        int k,
        int rows) {
    const int active = rows - 1;
    for (int i = 0; i < 15; ++i) out[i] = 0;
    unsigned short* probs = reinterpret_cast<unsigned short*>(out + 10);

    int prior_a = 0;
    int prior_b = 0;
    for (int t = 1; t <= active && t <= 7; ++t) {
        const float* sc = lattice + ((t - 1) * k + prior_a) * k;
        int b1 = 0;
        int b2 = (k > 1) ? 1 : 0;
        if (k > 1 && sc[1] > sc[0]) {
            b1 = 1;
            b2 = 0;
        }
        for (int j = 2; j < k; ++j) {
            const float s = sc[j];
            if (s > sc[b1]) {
                b2 = b1;
                b1 = j;
            } else if (s > sc[b2]) {
                b2 = j;
            }
        }
        const float mx = sc[b1];
        float sum = 0.0f;
        for (int j = 0; j < k; ++j) sum += expf(sc[j] - mx);
        const float inv = (sum > 0.0f) ? (1.0f / sum) : 0.0f;
        out[t - 1] = ids[t * k + b1];
        probs[t - 1] = df_prob_u16(inv);
        if (t == 1) {
            out[7] = ids[t * k + b2];
            probs[7] = df_prob_u16((k > 1) ? (expf(sc[b2] - mx) * inv) : 0.0f);
            prior_b = b2;
        }
        prior_a = b1;
    }

    const int b_max = (active < 3) ? active : 3;
    for (int t = 2; t <= b_max; ++t) {
        const float* sc = lattice + ((t - 1) * k + prior_b) * k;
        int b1 = 0;
        for (int j = 1; j < k; ++j) {
            if (sc[j] > sc[b1]) b1 = j;
        }
        const float mx = sc[b1];
        float sum = 0.0f;
        for (int j = 0; j < k; ++j) sum += expf(sc[j] - mx);
        const float inv = (sum > 0.0f) ? (1.0f / sum) : 0.0f;
        out[7 + (t - 1)] = ids[t * k + b1];
        probs[7 + (t - 1)] = df_prob_u16(inv);
        prior_b = b1;
    }
}

// Phase 26-D: Graph-capturable zero-H2D warp-parallel initialization of inject/propose params &
// draft tokens directly from zero-copy mapped host control block (ctrl[0..15]).
// Grid: (1, 1, 1), Block: (32, 1, 1).
extern "C" __global__ __launch_bounds__(32) void draft_init_p26d(
        const unsigned int* __restrict__ ctrl,
        unsigned int* __restrict__ tokens_dev,
        int* __restrict__ propose_params,
        int* __restrict__ inject_params,
        int block_m) {
    __shared__ unsigned int s_ctrl[16];
    const int tid = threadIdx.x;
    if (tid < 13) {
        s_ctrl[tid] = __hip_atomic_load(ctrl + tid, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
    }
    __syncthreads();
    if (tid == 0) {
        const int anchor = int(s_ctrl[1]);
        propose_params[0] = anchor;
        propose_params[1] = int(s_ctrl[3]);
        inject_params[0] = anchor;
        inject_params[1] = int(s_ctrl[2]);
    }
    if (tid < block_m) {
        tokens_dev[tid] = (tid == 0) ? s_ctrl[1] : s_ctrl[12];
    }
}

// Phase 26-D: Warp-parallel GPU-autonomous tree walk + 2-branch split selector + verify stage
// writer + zero-copy host publish. When verify_m == 0 (split mode), skips tree split & stage write
// and publishes only raw_out[0..15] + seq in a single coalesced burst (100% bit-identical to draft_walk_tree).
// ctrl[0..15]: [0]=seq, [1]=anchor, [2]=len_before, [3]=len_after, [4]=pos, [5]=prev_keep,
//   [6]=prev_pos, [7]=cur_parity, [8]=prev_split, [9]=tree_flags, [10]=cal_f32, [11]=margin_f32, [12]=mask
// verify_stage (i32[20]): [0..8]=positions, [8..16]=tokens, [16..20]=lazy[4]
// mailbox_prop (u32[26]): [0]=prop_done_seq, [1]=cur_split, [2..10]=inputs[0..8], [10..25]=raw_out[0..15]
// Grid: (1, 1, 1), Block: (32, 1, 1).
extern "C" __global__ __launch_bounds__(32) void draft_walk_tree_p26d(
        const int* __restrict__ ids,
        const float* __restrict__ lattice,
        const unsigned int* __restrict__ ctrl,
        int* __restrict__ verify_stage,
        unsigned int* __restrict__ mailbox_prop,
        int k,
        int rows,
        int verify_m) {
    const int tid = threadIdx.x;
    const int active = rows - 1;
    __shared__ unsigned int s_ctrl[16];
    __shared__ unsigned int s_p31[10];
    __shared__ int out[15];
    __shared__ float s_sc[64];
    __shared__ float s_exp[64];
    __shared__ double qa[7];
    __shared__ double qb[3];
    __shared__ unsigned int inputs[8];
    __shared__ int s_b1, s_b2, s_prior, s_prior_b, s_split;
    __shared__ float s_mx;

    if (tid < 12) {
        s_ctrl[tid] = __hip_atomic_load(ctrl + tid, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
    }
    if (tid < 10) {
        s_p31[tid] = __hip_atomic_load(ctrl + 52 + tid, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
    }
    if (tid < 15) out[tid] = 0;
    if (tid == 0) {
        s_prior = 0;
        s_prior_b = 0;
        s_split = 0;
    }
    __syncthreads();

    unsigned short* probs = reinterpret_cast<unsigned short*>(out + 10);
    const unsigned int p31_flags = s_p31[8];
    const unsigned int tts_corr = s_p31[4];
    const float tts_bonus = __uint_as_float(s_p31[5]);
    const unsigned int tts_rej = s_p31[6];
    const float tts_pen = __uint_as_float(s_p31[7]);

    for (int t = 1; t <= active && t <= 7; ++t) {
        const float* sc = lattice + ((t - 1) * k + s_prior) * k;
        for (int j = tid; j < k; j += 32) {
            float v = sc[j];
            if (t == 1 && (p31_flags & 1u)) {
                const unsigned int cid = unsigned(ids[t * k + j]);
                if (tts_corr != 0xffffffffu && cid == tts_corr) v += tts_bonus;
                if (tts_rej != 0xffffffffu && cid == tts_rej) v -= tts_pen;
            }
            s_sc[j] = v;
        }
        __syncthreads();
        if (tid == 0) {
            int b1 = 0;
            int b2 = (k > 1) ? 1 : 0;
            if (k > 1 && s_sc[1] > s_sc[0]) {
                b1 = 1;
                b2 = 0;
            }
            for (int j = 2; j < k; ++j) {
                const float s = s_sc[j];
                if (s > s_sc[b1]) {
                    b2 = b1;
                    b1 = j;
                } else if (s > s_sc[b2]) {
                    b2 = j;
                }
            }
            s_b1 = b1;
            s_b2 = b2;
            s_mx = s_sc[b1];
        }
        __syncthreads();
        const float mx = s_mx;
        for (int j = tid; j < k; j += 32) {
            s_exp[j] = expf(s_sc[j] - mx);
        }
        __syncthreads();
        if (tid == 0) {
            float sum = 0.0f;
            for (int j = 0; j < k; ++j) sum += s_exp[j];
            const float inv = (sum > 0.0f) ? (1.0f / sum) : 0.0f;
            out[t - 1] = ids[t * k + s_b1];
            probs[t - 1] = df_prob_u16(inv);
            if (t == 1) {
                out[7] = ids[t * k + s_b2];
                probs[7] = df_prob_u16((k > 1) ? (s_exp[s_b2] * inv) : 0.0f);
                s_prior_b = s_b2;
            }
            s_prior = s_b1;
        }
        __syncthreads();
    }

    const int b_max = (active < 3) ? active : 3;
    for (int t = 2; t <= b_max; ++t) {
        const float* sc = lattice + ((t - 1) * k + s_prior_b) * k;
        if (tid == 0) {
            int b1 = 0;
            for (int j = 1; j < k; ++j) {
                if (sc[j] > sc[b1]) b1 = j;
            }
            s_b1 = b1;
            s_mx = sc[b1];
        }
        __syncthreads();
        const float mx = s_mx;
        for (int j = tid; j < k; j += 32) {
            s_exp[j] = expf(sc[j] - mx);
        }
        __syncthreads();
        if (tid == 0) {
            float sum = 0.0f;
            for (int j = 0; j < k; ++j) sum += s_exp[j];
            const float inv = (sum > 0.0f) ? (1.0f / sum) : 0.0f;
            out[7 + (t - 1)] = ids[t * k + s_b1];
            probs[7 + (t - 1)] = df_prob_u16(inv);
            s_prior_b = s_b1;
        }
        __syncthreads();
    }

    if (verify_m > 0) {
        if (tid == 0) {
            const unsigned int anchor = s_ctrl[1];
            const int pos = int(s_ctrl[4]);
            const int prev_keep = int(s_ctrl[5]);
            const int prev_pos = int(s_ctrl[6]);
            const int cur_parity = int(s_ctrl[7]);
            const int prev_split = int(s_ctrl[8]);
            const unsigned int tree_flags = s_ctrl[9];
            const double cal = double(__uint_as_float(s_ctrl[10]));
            const double margin = double(__uint_as_float(s_ctrl[11]));

            for (int i = 0; i < 7; ++i) {
                double p = (i < active) ? (double(probs[i]) / 65535.0) * cal : 0.0;
                if (p < 0.02) p = 0.02;
                if (p > 0.995) p = 0.995;
                qa[i] = p;
            }
            for (int i = 0; i < 3; ++i) {
                double p = (i < b_max) ? (double(probs[7 + i]) / 65535.0) * cal : 0.0;
                if (p < 0.0) p = 0.0;
                if (p > 0.95) p = 0.95;
                qb[i] = p;
            }

            // Phase 31 Saguaro-Hybrid Short N-gram Branch-B Injection (zero risk to Branch A).
            const int sag_len = (p31_flags & 2u) ? int(s_p31[0]) : 0;
            const int sag_mlen = (p31_flags & 2u) ? int(s_p31[9]) : 0;
            const bool sag_disagrees = (sag_len >= 1) && (s_p31[1] != unsigned(out[0]));
            const double sag_p0 = (sag_mlen >= 6) ? 0.72 : ((sag_mlen >= 4) ? 0.56 : 0.38);

            int cur_split = 0;
            const bool branch_b_valid = (b_max >= 1 && out[7] != out[0]);
            if (verify_m == 4 && (tree_flags & 1u) && active >= 2) {
                const double e_lin = 1.0 + qa[0] + qa[0] * qa[1] + qa[0] * qa[1] * qa[2];
                const double e_t4 = branch_b_valid ? (1.0 + qa[0] + qa[0] * qa[1] + qb[0]) : 0.0;
                const double e_t4_sag = (sag_disagrees && sag_mlen >= 4)
                    ? (1.0 + qa[0] + qa[0] * qa[1] + sag_p0) : 0.0;
                if (e_t4_sag > e_t4 && (e_t4_sag - margin) > e_lin) {
                    out[7] = int(s_p31[1]);
                    cur_split = 3;
                } else if (branch_b_valid && (e_t4 - margin) > e_lin) {
                    cur_split = 3;
                }
            } else if (verify_m == 8 && (tree_flags & 2u) && active >= 4 && b_max >= 3) {
                double e_lin = 1.0, prod = 1.0;
                for (int i = 0; i < 7; ++i) {
                    prod *= qa[i];
                    e_lin += prod;
                }
                double e_a = 1.0;
                prod = 1.0;
                for (int i = 0; i < 4; ++i) {
                    prod *= qa[i];
                    e_a += prod;
                }
                const double e_t8 = branch_b_valid ? (e_a + qb[0] * (1.0 + qb[1] * (1.0 + qb[2]))) : 0.0;
                double e_t8_sag = 0.0;
                if (sag_disagrees && sag_len >= 2 && sag_mlen >= 4) {
                    const double b_gain = sag_p0 * (1.0 + 0.85 * (1.0 + ((sag_len >= 3) ? 0.85 : 0.0)));
                    e_t8_sag = e_a + b_gain;
                }
                if (e_t8_sag > e_t8 && (e_t8_sag - margin) > e_lin) {
                    out[7] = int(s_p31[1]);
                    out[8] = int(s_p31[2]);
                    if (sag_len >= 3) out[9] = int(s_p31[3]);
                    cur_split = 5;
                } else if (branch_b_valid && (e_t8 - margin) > e_lin) {
                    cur_split = 5;
                }
            }
            s_split = cur_split;

            for (int i = 0; i < 8; ++i) inputs[i] = 0u;
            inputs[0] = anchor;
            if (cur_split > 0) {
                const int a_len = cur_split - 1;
                const int b_len = verify_m - cur_split;
                for (int i = 0; i < a_len; ++i) inputs[1 + i] = unsigned(out[i]);
                for (int i = 0; i < b_len; ++i) inputs[cur_split + i] = unsigned(out[7 + i]);
            } else {
                for (int i = 1; i < verify_m; ++i) inputs[i] = unsigned(out[i - 1]);
            }

            verify_stage[16] = prev_keep;
            verify_stage[17] = prev_pos;
            verify_stage[18] = cur_parity;
            verify_stage[19] = (prev_split & 0xFF) | ((cur_split & 0xFF) << 8);
        }
        __syncthreads();
        if (tid < verify_m) {
            verify_stage[tid] = int(s_ctrl[4]) + tid;
            verify_stage[8 + tid] = int(inputs[tid]);
        }
        if (tid == 0) mailbox_prop[1] = unsigned(s_split);
        if (tid < 8) mailbox_prop[2 + tid] = inputs[tid];
    }

    if (tid < 15) {
        mailbox_prop[10 + tid] = unsigned(out[tid]);
    }
    __threadfence_system();
    __syncthreads();
    if (tid == 0) {
        __hip_atomic_store(mailbox_prop + 0, s_ctrl[0], __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
    }
}

// Ordered by score, then by the lower vocabulary ID. Zero denotes a padded lane.
__device__ unsigned long long draft_rank_key(float score, int id) {
    unsigned bits = score == 0.f ? 0u : __float_as_uint(score);
    unsigned ordered = bits ^ ((bits >> 31) ? 0xffffffffu : 0x80000000u);
    return (static_cast<unsigned long long>(ordered) << 32) | ~static_cast<unsigned>(id);
}

extern "C" __global__ void draft_tile_sort(const float* scores,int* tiles,int vocab,int k,int groups) {
    extern __shared__ unsigned long long scratch[];
    int lane=threadIdx.x, id=blockIdx.x*blockDim.x+lane, row=blockIdx.y;
    unsigned long long key=id<vocab ? draft_rank_key(scores[size_t(row)*vocab+id],id) : 0;
    for(int span=2; span<=blockDim.x; span*=2){
        for(int step=span/2;step;step/=2){
            unsigned long long other;
            if(step<warpSize){
                other=__shfl_xor(key,step);
            }else{
                scratch[lane]=key;
                __syncthreads();
                other=scratch[lane^step];
                __syncthreads();
            }
            bool take_max=((lane&span)==0)==((lane&step)==0);
            if(take_max ? other>key : other<key)key=other;
        }
    }
    if(lane<k) tiles[(row*groups+blockIdx.x)*k+lane]=key ? int(~unsigned(key)) : -1;
}

// Each lane tracks the sorted tile heads assigned to it. Only the winning tile advances.
extern "C" __global__ void draft_merge_parallel(const float* scores,const int* tiles,int* best,int vocab,int k,int groups) {
    extern __shared__ int cursor[];
    __shared__ unsigned long long winners[32];
    __shared__ int winner_groups[32];
    int lane=threadIdx.x, row=blockIdx.x, wave=lane/warpSize, sub=lane%warpSize;
    for(int g=lane;g<groups;g+=blockDim.x)cursor[g]=0;
    __syncthreads();
    for(int rank=0;rank<k;rank++){
        unsigned long long key=0;
        int group=-1;
        for(int g=lane;g<groups;g+=blockDim.x){
            int id=tiles[(row*groups+g)*k+cursor[g]];
            unsigned long long v=id<0 ? 0 : draft_rank_key(scores[size_t(row)*vocab+id],id);
            if(v>key){key=v;group=g;}
        }
        for(int step=warpSize/2;step;step/=2){
            auto other=__shfl_down(key,step);
            int source=__shfl_down(group,step);
            if(other>key){key=other;group=source;}
        }
        if(sub==0){winners[wave]=key;winner_groups[wave]=group;}
        __syncthreads();
        if(lane==0){
            int w=0;
            for(int i=1;i<blockDim.x/warpSize;i++)if(winners[i]>winners[w])w=i;
            best[row*k+rank]=int(~unsigned(winners[w]));
            cursor[winner_groups[w]]++;
        }
        __syncthreads();
    }
}


// Fast single-pass 8-row Q8_0 projection with FP32 activations.
// Mirrors decode_batch_q8's 8-lane x 4-group wave32 layout: 128 threads = 4 rows/block,
// 2 accumulators/thread, float4 coalesced activation loads, uint32 weight loads.
extern "C" __global__ void draft_q8_fast(const unsigned char* weights, const float* input, float* out,
                                         int k, int n, int rows) {
    const int lane = threadIdx.x & 7;
    const int group = (threadIdx.x & 31) >> 3;
    const int row = blockIdx.x * 4 + (threadIdx.x >> 5);
    if (row >= n) return;
    const int first = blockIdx.y * 8;
    const int blocks = k >> 5;
    const unsigned char* wrow = weights + size_t(row) * blocks * 34;
    float sums[2] = {};
    for (int b = 0; b < blocks; ++b) {
        const unsigned char* blk = wrow + size_t(b) * 34;
        const float wscale = __half2float(*reinterpret_cast<const __half*>(blk));
        unsigned word;
        __builtin_memcpy(&word, blk + 2 + lane * 4, sizeof(word));
        const float w0 = float(static_cast<signed char>(word));
        const float w1 = float(static_cast<signed char>(word >> 8));
        const float w2 = float(static_cast<signed char>(word >> 16));
        const float w3 = float(static_cast<signed char>(word >> 24));
        #pragma unroll
        for (int tile = 0; tile < 2; ++tile) {
            const int token = first + tile * 4 + group;
            if (token < rows) {
                const float4 x = reinterpret_cast<const float4*>(input + size_t(token) * k)[b * 8 + lane];
                float dot = fmaf(w0, x.x, 0.f);
                dot = fmaf(w1, x.y, dot);
                dot = fmaf(w2, x.z, dot);
                dot = fmaf(w3, x.w, dot);
                sums[tile] = fmaf(wscale, dot, sums[tile]);
            }
        }
    }
    #pragma unroll
    for (int tile = 0; tile < 2; ++tile) {
        const int token = first + tile * 4 + group;
        float s = sums[tile];
        s += __shfl_xor(s, 4, 8);
        s += __shfl_xor(s, 2, 8);
        s += __shfl_xor(s, 1, 8);
        if (lane == 0 && token < rows) out[size_t(token) * n + row] = s;
    }
}

// Fused FFN Gate + Up + SiLU * Up sharing the input loads across both matrices.
extern "C" __global__ void draft_q8_gate_up_silu(const unsigned char* w_gate, const unsigned char* w_up,
                                                 const float* input, float* out, int k, int n, int rows) {
    const int lane = threadIdx.x & 7;
    const int group = (threadIdx.x & 31) >> 3;
    const int row = blockIdx.x * 4 + (threadIdx.x >> 5);
    if (row >= n) return;
    const int first = blockIdx.y * 8;
    const int blocks = k >> 5;
    const unsigned char* grow = w_gate + size_t(row) * blocks * 34;
    const unsigned char* urow = w_up + size_t(row) * blocks * 34;
    float gsum[2] = {}, usum[2] = {};
    for (int b = 0; b < blocks; ++b) {
        const unsigned char* gblk = grow + size_t(b) * 34;
        const unsigned char* ublk = urow + size_t(b) * 34;
        const float gs = __half2float(*reinterpret_cast<const __half*>(gblk));
        const float us = __half2float(*reinterpret_cast<const __half*>(ublk));
        unsigned gw, uw;
        __builtin_memcpy(&gw, gblk + 2 + lane * 4, sizeof(gw));
        __builtin_memcpy(&uw, ublk + 2 + lane * 4, sizeof(uw));
        const float g0 = float(static_cast<signed char>(gw)), g1 = float(static_cast<signed char>(gw >> 8));
        const float g2 = float(static_cast<signed char>(gw >> 16)), g3 = float(static_cast<signed char>(gw >> 24));
        const float u0 = float(static_cast<signed char>(uw)), u1 = float(static_cast<signed char>(uw >> 8));
        const float u2 = float(static_cast<signed char>(uw >> 16)), u3 = float(static_cast<signed char>(uw >> 24));
        #pragma unroll
        for (int tile = 0; tile < 2; ++tile) {
            const int token = first + tile * 4 + group;
            if (token < rows) {
                const float4 x = reinterpret_cast<const float4*>(input + size_t(token) * k)[b * 8 + lane];
                float gd = fmaf(g0, x.x, 0.f);
                gd = fmaf(g1, x.y, gd); gd = fmaf(g2, x.z, gd); gd = fmaf(g3, x.w, gd);
                float ud = fmaf(u0, x.x, 0.f);
                ud = fmaf(u1, x.y, ud); ud = fmaf(u2, x.z, ud); ud = fmaf(u3, x.w, ud);
                gsum[tile] = fmaf(gs, gd, gsum[tile]);
                usum[tile] = fmaf(us, ud, usum[tile]);
            }
        }
    }
    #pragma unroll
    for (int tile = 0; tile < 2; ++tile) {
        const int token = first + tile * 4 + group;
        float g = gsum[tile], u = usum[tile];
        g += __shfl_xor(g, 4, 8); u += __shfl_xor(u, 4, 8);
        g += __shfl_xor(g, 2, 8); u += __shfl_xor(u, 2, 8);
        g += __shfl_xor(g, 1, 8); u += __shfl_xor(u, 1, 8);
        if (lane == 0 && token < rows) out[size_t(token) * n + row] = (g / (1.f + expf(-g))) * u;
    }
}

// Out-of-place or in-place vectorized RMSNorm (eliminates D2D copies before pre-norm).
extern "C" __global__ void draft_rms_copy(const float* src, float* dst, const float* scale, int width, float epsilon) {
    __shared__ float waves[8];
    const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
    const float4* s4 = reinterpret_cast<const float4*>(src + size_t(blockIdx.x) * width);
    float4* d4 = reinterpret_cast<float4*>(dst + size_t(blockIdx.x) * width);
    const float4* sc4 = reinterpret_cast<const float4*>(scale);
    const int n4 = width >> 2;
    float sum = 0.f;
    for (int i = tid; i < n4; i += blockDim.x) {
        const float4 v = s4[i];
        sum = fmaf(v.x, v.x, sum); sum = fmaf(v.y, v.y, sum);
        sum = fmaf(v.z, v.z, sum); sum = fmaf(v.w, v.w, sum);
    }
    for (int d = 16; d; d >>= 1) sum += __shfl_down(sum, d, 32);
    if (lane == 0) waves[wave] = sum;
    __syncthreads();
    if (tid == 0) {
        float total = 0.f;
        for (int w = 0; w < 8; ++w) total += waves[w];
        waves[0] = rsqrtf(total / float(width) + epsilon);
    }
    __syncthreads();
    const float inv = waves[0];
    for (int i = tid; i < n4; i += blockDim.x) {
        const float4 v = s4[i];
        const float4 sc = sc4[i];
        d4[i] = make_float4((v.x * inv) * sc.x, (v.y * inv) * sc.y, (v.z * inv) * sc.z, (v.w * inv) * sc.w);
    }
}

extern "C" __global__ void draft_conv_residual(const float* x, const float* coeff, const float* base, float* out,
                                               int width, int group, int taps, int side, int add_residual) {
    const int t = blockIdx.y, groups = width / group;
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= width) return;
    float sum = 0.f;
    for (int j = 0; j < taps && j <= t; ++j) {
        const float w = base[(side * taps + j) * width + c] + coeff[((t * 2 + side) * taps + j) * groups + c / group];
        sum = fmaf(w, x[(t - j) * width + c], sum);
    }
    const size_t idx = size_t(t) * width + c;
    out[idx] = add_residual ? sum + out[idx] : sum;
}

// Fused per-head RMSNorm + RoPE for head_dim == 128 (64 threads per head).
extern "C" __global__ void draft_rms_rope(float* x, const float* scale, int heads, const int* d_params,
                                          float base, float epsilon) {
    __shared__ float waves[2];
    const int row = blockIdx.x, i = threadIdx.x, lane = i & 31, wave = i >> 5;
    float* r = x + size_t(row) * 128;
    float a = r[i], b = r[i + 64];
    float sq = fmaf(a, a, fmaf(b, b, 0.f));
    for (int d = 16; d; d >>= 1) sq += __shfl_down(sq, d, 32);
    if (lane == 0) waves[wave] = sq;
    __syncthreads();
    const float inv = rsqrtf((waves[0] + waves[1]) / 128.f + epsilon);
    a = (a * inv) * scale[i];
    b = (b * inv) * scale[i + 64];
    const int first = d_params[1];
    const float angle = float(first + row / heads) * powf(base, -2.f * i / 128.f);
    const float c = cosf(angle), s = sinf(angle);
    r[i] = a * c - b * s;
    r[i + 64] = a * s + b * c;
}

extern "C" __global__ void draft_embedding_param(const unsigned char* w, float* out, int width,
                                                 const int* d_params, int mask) {
    const int anchor = d_params[0];
    const int row_id = blockIdx.x ? mask : anchor;
    for (int i = threadIdx.x; i < width; i += blockDim.x)
        out[size_t(blockIdx.x) * width + i] = q8_value(w, width, row_id, i);
}

// Wave-coalesced QK + 256-thread parallel softmax + 256-thread V weighted sum (head == 128).
extern "C" __global__ void draft_attention_fast(const float* q, const __half* hk, const __half* hv,
                                                const float* bk, const float* bv, float* out,
                                                int heads, int kv, const int* d_params, int rows, int window) {
    extern __shared__ float scores[];
    __shared__ float q_lds[128];
    __shared__ float wave_tmp[8];
    __shared__ float v_half[128];
    const int h = blockIdx.x, t = blockIdx.y, g = h / (heads / kv);
    const int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31;
    const int first = d_params[1];
    const int lo = max(0, first + t - window + 1);
    const int length = first + rows - lo;
    const float* query = q + (size_t(t) * heads + h) * 128;
    if (tid < 128) q_lds[tid] = query[tid];
    __syncthreads();

    const float scale = rsqrtf(128.f);
    const float q0 = q_lds[lane * 4], q1 = q_lds[lane * 4 + 1], q2 = q_lds[lane * 4 + 2], q3 = q_lds[lane * 4 + 3];
    for (int j = wave; j < length; j += 8) {
        const int p = lo + j;
        const size_t start = (size_t(p < first ? p % window : p - first) * kv + g) * 128 + lane * 4;
        float sum;
        if (p < first) {
            const __half* kp = hk + start;
            sum = fmaf(q0, __half2float(kp[0]), 0.f);
            sum = fmaf(q1, __half2float(kp[1]), sum);
            sum = fmaf(q2, __half2float(kp[2]), sum);
            sum = fmaf(q3, __half2float(kp[3]), sum);
        } else {
            const float* kp = bk + start;
            sum = fmaf(q0, __half2float(__float2half(kp[0])), 0.f);
            sum = fmaf(q1, __half2float(__float2half(kp[1])), sum);
            sum = fmaf(q2, __half2float(__float2half(kp[2])), sum);
            sum = fmaf(q3, __half2float(__float2half(kp[3])), sum);
        }
        for (int d = 16; d; d >>= 1) sum += __shfl_down(sum, d, 32);
        if (lane == 0) scores[j] = sum * scale;
    }
    __syncthreads();

    float local_max = -INFINITY;
    for (int j = tid; j < length; j += 256) local_max = fmaxf(local_max, scores[j]);
    for (int d = 16; d; d >>= 1) local_max = fmaxf(local_max, __shfl_down(local_max, d, 32));
    if (lane == 0) wave_tmp[wave] = local_max;
    __syncthreads();
    if (tid == 0) {
        float peak = wave_tmp[0];
        for (int w = 1; w < 8; ++w) peak = fmaxf(peak, wave_tmp[w]);
        wave_tmp[0] = peak;
    }
    __syncthreads();
    const float peak = wave_tmp[0];

    float local_sum = 0.f;
    for (int j = tid; j < length; j += 256) {
        const float e = expf(scores[j] - peak);
        scores[j] = e;
        local_sum += e;
    }
    for (int d = 16; d; d >>= 1) local_sum += __shfl_down(local_sum, d, 32);
    if (lane == 0) wave_tmp[wave] = local_sum;
    __syncthreads();
    if (tid == 0) {
        float total = 0.f;
        for (int w = 0; w < 8; ++w) total += wave_tmp[w];
        wave_tmp[0] = 1.f / total;
    }
    __syncthreads();
    const float inv_total = wave_tmp[0];
    for (int j = tid; j < length; j += 256) scores[j] *= inv_total;
    __syncthreads();

    const int half_id = tid >> 7;
    const int dim = tid & 127;
    float value = 0.f;
    for (int j = half_id; j < length; j += 2) {
        const int p = lo + j;
        const size_t index = (size_t(p < first ? p % window : p - first) * kv + g) * 128 + dim;
        const float v = p < first ? __half2float(hv[index]) : __half2float(__float2half(bv[index]));
        value = fmaf(scores[j], v, value);
    }
    if (half_id == 1) v_half[dim] = value;
    __syncthreads();
    if (half_id == 0) out[(size_t(t) * heads + h) * 128 + dim] = value + v_half[dim];
}

extern "C" __global__ void draft_lattice_param(const float* logits, const int* ids, const float* gate,
                                               const unsigned char* prev, const unsigned char* next, float* lattice,
                                               int vocab, int rank, int k, const int* d_params, float cap) {
    const int t = blockIdx.y + 1, pair = blockIdx.x * blockDim.x + threadIdx.x;
    if (pair >= k * k) return;
    const int anchor = d_params[0];
    const int i = pair / k, j = pair % k;
    const int prior = t == 1 ? anchor : ids[(t - 1) * k + i];
    const int id = ids[t * k + j];
    float sum = 0.f;
    for (int r = 0; r < rank; ++r) sum = fmaf(q8_value(next, rank, id, r), gate[t * rank + r] * q8_value(prev, rank, prior, r), sum);
    const float score = sum + logits[t * vocab + id];
    lattice[(t - 1) * k * k + pair] = cap > 0.f ? cap * tanhf(score / cap) : score;
}


// Double-buffered LDS-tiled Q8_0 x FP32 matmul for M in {7, 8} tokens.
// 256 threads (8 waves/block), each wave processes RowsPerWave output rows across
// 4 consecutive Q8_0 blocks (128 floats) per iteration with 100% unique coalesced
// weight loads, 8x-16x LDS activation reuse, and zero branches in the inner loop.
template<int M, int RowsPerWave>
static __device__ __forceinline__ void project_draft_q8_tiled(
    const unsigned char* __restrict__ weights,
    const float* __restrict__ input,
    float* __restrict__ out,
    int k, int n) {
    __shared__ float4 x_lds[2][M][32];
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int sub_blk = lane >> 3;
    const int sub_q = lane & 7;
    const int row_base = (blockIdx.x * 8 + wave) * RowsPerWave;
    const int blocks = k >> 5;
    const int load_t = tid >> 5;
    const int load_v = tid & 31;

    size_t woff[RowsPerWave];
    #pragma unroll
    for (int r = 0; r < RowsPerWave; ++r) {
        const int rr = min(row_base + r, n - 1);
        woff[r] = (size_t(rr) * blocks + sub_blk) * 34;
    }

    if (load_t < M) {
        x_lds[0][load_t][load_v] =
            reinterpret_cast<const float4*>(input + size_t(load_t) * k)[load_v];
    }
    __syncthreads();

    float acc[RowsPerWave][M];
    #pragma unroll
    for (int r = 0; r < RowsPerWave; ++r)
        #pragma unroll
        for (int m = 0; m < M; ++m) acc[r][m] = 0.f;

    int buf = 0;
    for (int b0 = 0; b0 < blocks; b0 += 4) {
        const int next_b = b0 + 4;
        if (next_b < blocks && load_t < M) {
            x_lds[buf ^ 1][load_t][load_v] =
                reinterpret_cast<const float4*>(input + size_t(load_t) * k)[next_b * 8 + load_v];
        }

        float w0[RowsPerWave], w1[RowsPerWave], w2[RowsPerWave], w3[RowsPerWave];
        #pragma unroll
        for (int r = 0; r < RowsPerWave; ++r) {
            const unsigned char* wp = weights + woff[r];
            const float ws = __half2float(*reinterpret_cast<const __half*>(wp));
            unsigned word;
            __builtin_memcpy(&word, wp + 2 + sub_q * 4, sizeof(word));
            woff[r] += 4 * 34;
            w0[r] = ws * float(static_cast<signed char>(word));
            w1[r] = ws * float(static_cast<signed char>(word >> 8));
            w2[r] = ws * float(static_cast<signed char>(word >> 16));
            w3[r] = ws * float(static_cast<signed char>(word >> 24));
        }

        #pragma unroll
        for (int m = 0; m < M; ++m) {
            const float4 xv = x_lds[buf][m][lane];
            #pragma unroll
            for (int r = 0; r < RowsPerWave; ++r) {
                acc[r][m] = fmaf(w0[r], xv.x, acc[r][m]);
                acc[r][m] = fmaf(w1[r], xv.y, acc[r][m]);
                acc[r][m] = fmaf(w2[r], xv.z, acc[r][m]);
                acc[r][m] = fmaf(w3[r], xv.w, acc[r][m]);
            }
        }
        __syncthreads();
        buf ^= 1;
    }

    #pragma unroll
    for (int r = 0; r < RowsPerWave; ++r) {
        const int row = row_base + r;
        if (row < n) {
            #pragma unroll
            for (int m = 0; m < M; ++m) {
                float s = acc[r][m];
                s += __shfl_xor(s, 16, 32);
                s += __shfl_xor(s, 8, 32);
                s += __shfl_xor(s, 4, 32);
                s += __shfl_xor(s, 2, 32);
                s += __shfl_xor(s, 1, 32);
                if (lane == 0) out[size_t(m) * n + row] = s;
            }
        }
    }
}

extern "C" __global__ void draft_q8_tiled_m8_r1(const unsigned char* w, const float* x, float* out, int k, int n) {
    project_draft_q8_tiled<8, 1>(w, x, out, k, n);
}
extern "C" __global__ void draft_q8_tiled_m8_r2(const unsigned char* w, const float* x, float* out, int k, int n) {
    project_draft_q8_tiled<8, 2>(w, x, out, k, n);
}
extern "C" __global__ void draft_q8_tiled_m7_r1(const unsigned char* w, const float* x, float* out, int k, int n) {
    project_draft_q8_tiled<7, 1>(w, x, out, k, n);
}
extern "C" __global__ void draft_q8_tiled_m7_r2(const unsigned char* w, const float* x, float* out, int k, int n) {
    project_draft_q8_tiled<7, 2>(w, x, out, k, n);
}

// Fused Q/K/V projection for M=8 tokens using double-buffered LDS input sharing.
extern "C" __global__ void draft_qkv_tiled_m8(const unsigned char* __restrict__ wq,
                                              const unsigned char* __restrict__ wk,
                                              const unsigned char* __restrict__ wv,
                                              const float* __restrict__ input,
                                              float* __restrict__ oq,
                                              float* __restrict__ ok,
                                              float* __restrict__ ov,
                                              int k, int q_rows, int kv_rows) {
    __shared__ float4 x_lds[2][8][32];
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int sub_blk = lane >> 3;
    const int sub_q = lane & 7;
    const int gid = (blockIdx.x * 8 + wave) * 2;
    const int blocks = k >> 5;
    const int load_t = tid >> 5;
    const int load_v = tid & 31;

    const unsigned char* base_w;
    float* dst;
    int local_row, stride;
    if (gid < q_rows) {
        local_row = gid; stride = q_rows; base_w = wq; dst = oq;
    } else if (gid < q_rows + kv_rows) {
        local_row = gid - q_rows; stride = kv_rows; base_w = wk; dst = ok;
    } else {
        local_row = gid - q_rows - kv_rows; stride = kv_rows; base_w = wv; dst = ov;
    }

    size_t woff0 = (size_t(min(local_row, stride - 1)) * blocks + sub_blk) * 34;
    size_t woff1 = (size_t(min(local_row + 1, stride - 1)) * blocks + sub_blk) * 34;

    x_lds[0][load_t][load_v] =
        reinterpret_cast<const float4*>(input + size_t(load_t) * k)[load_v];
    __syncthreads();

    float acc0[8] = {}, acc1[8] = {};
    int buf = 0;
    for (int b0 = 0; b0 < blocks; b0 += 4) {
        const int next_b = b0 + 4;
        if (next_b < blocks) {
            x_lds[buf ^ 1][load_t][load_v] =
                reinterpret_cast<const float4*>(input + size_t(load_t) * k)[next_b * 8 + load_v];
        }
        const unsigned char* wp0 = base_w + woff0;
        const unsigned char* wp1 = base_w + woff1;
        const float ws0 = __half2float(*reinterpret_cast<const __half*>(wp0));
        const float ws1 = __half2float(*reinterpret_cast<const __half*>(wp1));
        unsigned word0, word1;
        __builtin_memcpy(&word0, wp0 + 2 + sub_q * 4, sizeof(word0));
        __builtin_memcpy(&word1, wp1 + 2 + sub_q * 4, sizeof(word1));
        woff0 += 4 * 34;
        woff1 += 4 * 34;
        const float a0 = ws0 * float(static_cast<signed char>(word0));
        const float a1 = ws0 * float(static_cast<signed char>(word0 >> 8));
        const float a2 = ws0 * float(static_cast<signed char>(word0 >> 16));
        const float a3 = ws0 * float(static_cast<signed char>(word0 >> 24));
        const float b_0 = ws1 * float(static_cast<signed char>(word1));
        const float b_1 = ws1 * float(static_cast<signed char>(word1 >> 8));
        const float b_2 = ws1 * float(static_cast<signed char>(word1 >> 16));
        const float b_3 = ws1 * float(static_cast<signed char>(word1 >> 24));
        #pragma unroll
        for (int m = 0; m < 8; ++m) {
            const float4 xv = x_lds[buf][m][lane];
            acc0[m] = fmaf(a0, xv.x, acc0[m]);
            acc0[m] = fmaf(a1, xv.y, acc0[m]);
            acc0[m] = fmaf(a2, xv.z, acc0[m]);
            acc0[m] = fmaf(a3, xv.w, acc0[m]);
            acc1[m] = fmaf(b_0, xv.x, acc1[m]);
            acc1[m] = fmaf(b_1, xv.y, acc1[m]);
            acc1[m] = fmaf(b_2, xv.z, acc1[m]);
            acc1[m] = fmaf(b_3, xv.w, acc1[m]);
        }
        __syncthreads();
        buf ^= 1;
    }

    if (local_row < stride) {
        #pragma unroll
        for (int m = 0; m < 8; ++m) {
            float s0 = acc0[m], s1 = acc1[m];
            s0 += __shfl_xor(s0, 16, 32); s1 += __shfl_xor(s1, 16, 32);
            s0 += __shfl_xor(s0, 8, 32);  s1 += __shfl_xor(s1, 8, 32);
            s0 += __shfl_xor(s0, 4, 32);  s1 += __shfl_xor(s1, 4, 32);
            s0 += __shfl_xor(s0, 2, 32);  s1 += __shfl_xor(s1, 2, 32);
            s0 += __shfl_xor(s0, 1, 32);  s1 += __shfl_xor(s1, 1, 32);
            if (lane == 0) {
                dst[size_t(m) * stride + local_row] = s0;
                if (local_row + 1 < stride) dst[size_t(m) * stride + local_row + 1] = s1;
            }
        }
    }
}

// Fused FFN Gate + Up + SiLU for M=8 tokens using double-buffered LDS input sharing.
extern "C" __global__ void draft_gate_up_silu_tiled_m8(const unsigned char* __restrict__ w_gate,
                                                       const unsigned char* __restrict__ w_up,
                                                       const float* __restrict__ input,
                                                       float* __restrict__ out,
                                                       int k, int n) {
    __shared__ float4 x_lds[2][8][32];
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int sub_blk = lane >> 3;
    const int sub_q = lane & 7;
    const int row = blockIdx.x * 8 + wave;
    const int blocks = k >> 5;
    const int load_t = tid >> 5;
    const int load_v = tid & 31;

    const int rr = min(row, n - 1);
    size_t goff = (size_t(rr) * blocks + sub_blk) * 34;

    x_lds[0][load_t][load_v] =
        reinterpret_cast<const float4*>(input + size_t(load_t) * k)[load_v];
    __syncthreads();

    float gsum[8] = {}, usum[8] = {};
    int buf = 0;
    for (int b0 = 0; b0 < blocks; b0 += 4) {
        const int next_b = b0 + 4;
        if (next_b < blocks) {
            x_lds[buf ^ 1][load_t][load_v] =
                reinterpret_cast<const float4*>(input + size_t(load_t) * k)[next_b * 8 + load_v];
        }
        const unsigned char* gp = w_gate + goff;
        const unsigned char* up = w_up + goff;
        const float gs = __half2float(*reinterpret_cast<const __half*>(gp));
        const float us = __half2float(*reinterpret_cast<const __half*>(up));
        unsigned gw, uw;
        __builtin_memcpy(&gw, gp + 2 + sub_q * 4, sizeof(gw));
        __builtin_memcpy(&uw, up + 2 + sub_q * 4, sizeof(uw));
        goff += 4 * 34;
        const float g0 = gs * float(static_cast<signed char>(gw));
        const float g1 = gs * float(static_cast<signed char>(gw >> 8));
        const float g2 = gs * float(static_cast<signed char>(gw >> 16));
        const float g3 = gs * float(static_cast<signed char>(gw >> 24));
        const float u0 = us * float(static_cast<signed char>(uw));
        const float u1 = us * float(static_cast<signed char>(uw >> 8));
        const float u2 = us * float(static_cast<signed char>(uw >> 16));
        const float u3 = us * float(static_cast<signed char>(uw >> 24));
        #pragma unroll
        for (int m = 0; m < 8; ++m) {
            const float4 xv = x_lds[buf][m][lane];
            gsum[m] = fmaf(g0, xv.x, gsum[m]);
            gsum[m] = fmaf(g1, xv.y, gsum[m]);
            gsum[m] = fmaf(g2, xv.z, gsum[m]);
            gsum[m] = fmaf(g3, xv.w, gsum[m]);
            usum[m] = fmaf(u0, xv.x, usum[m]);
            usum[m] = fmaf(u1, xv.y, usum[m]);
            usum[m] = fmaf(u2, xv.z, usum[m]);
            usum[m] = fmaf(u3, xv.w, usum[m]);
        }
        __syncthreads();
        buf ^= 1;
    }

    if (row < n) {
        #pragma unroll
        for (int m = 0; m < 8; ++m) {
            float g = gsum[m], u = usum[m];
            g += __shfl_xor(g, 16, 32); u += __shfl_xor(u, 16, 32);
            g += __shfl_xor(g, 8, 32);  u += __shfl_xor(u, 8, 32);
            g += __shfl_xor(g, 4, 32);  u += __shfl_xor(u, 4, 32);
            g += __shfl_xor(g, 2, 32);  u += __shfl_xor(u, 2, 32);
            g += __shfl_xor(g, 1, 32);  u += __shfl_xor(u, 1, 32);
            if (lane == 0) out[size_t(m) * n + row] = (g / (1.f + expf(-g))) * u;
        }
    }
}

// Vectorized FP32 attention (head == 128, power-of-2 window):
// - splits history vs current block (zero branch inside hot loops)
// - bitmask ring index (zero integer modulo)
// - 64-bit half2x2 K loads in QK + 4-way split half2 V accumulation (2x fewer V iterations)
extern "C" __global__ void draft_attention_fast2(const float* __restrict__ q,
                                                 const __half* __restrict__ hk,
                                                 const __half* __restrict__ hv,
                                                 const float* __restrict__ bk,
                                                 const float* __restrict__ bv,
                                                 float* __restrict__ out,
                                                 int heads, int kv, const int* d_params, int rows, int window) {
    extern __shared__ float scores[];
    __shared__ float q_lds[128];
    __shared__ float wave_tmp[8];
    __shared__ float2 v_part[4][64];
    const int h = blockIdx.x, t = blockIdx.y, g = h / (heads / kv);
    const int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31;
    const int first = d_params[1];
    const int lo = max(0, first + t - window + 1);
    const int hist_len = first - lo;
    const int length = hist_len + rows;
    const int wmask = window - 1;
    const float* query = q + (size_t(t) * heads + h) * 128;
    if (tid < 128) q_lds[tid] = query[tid];
    __syncthreads();

    const float scale = rsqrtf(128.f);
    const float q0 = q_lds[lane * 4], q1 = q_lds[lane * 4 + 1], q2 = q_lds[lane * 4 + 2], q3 = q_lds[lane * 4 + 3];
    for (int j = wave; j < hist_len; j += 8) {
        const int slot = (lo + j) & wmask;
        const size_t start = (size_t(slot) * kv + g) * 128 + lane * 4;
        const __half2* kp2 = reinterpret_cast<const __half2*>(hk + start);
        const float2 f01 = __half22float2(kp2[0]);
        const float2 f23 = __half22float2(kp2[1]);
        float sum = fmaf(q0, f01.x, 0.f);
        sum = fmaf(q1, f01.y, sum);
        sum = fmaf(q2, f23.x, sum);
        sum = fmaf(q3, f23.y, sum);
        for (int d = 16; d; d >>= 1) sum += __shfl_down(sum, d, 32);
        if (lane == 0) scores[j] = sum * scale;
    }
    for (int bj = wave; bj < rows; bj += 8) {
        const size_t start = (size_t(bj) * kv + g) * 128 + lane * 4;
        const float4 kv4 = *reinterpret_cast<const float4*>(bk + start);
        float sum = fmaf(q0, __half2float(__float2half(kv4.x)), 0.f);
        sum = fmaf(q1, __half2float(__float2half(kv4.y)), sum);
        sum = fmaf(q2, __half2float(__float2half(kv4.z)), sum);
        sum = fmaf(q3, __half2float(__float2half(kv4.w)), sum);
        for (int d = 16; d; d >>= 1) sum += __shfl_down(sum, d, 32);
        if (lane == 0) scores[hist_len + bj] = sum * scale;
    }
    __syncthreads();

    float local_max = -INFINITY;
    for (int j = tid; j < length; j += 256) local_max = fmaxf(local_max, scores[j]);
    for (int d = 16; d; d >>= 1) local_max = fmaxf(local_max, __shfl_down(local_max, d, 32));
    if (lane == 0) wave_tmp[wave] = local_max;
    __syncthreads();
    if (tid == 0) {
        float peak = wave_tmp[0];
        for (int w = 1; w < 8; ++w) peak = fmaxf(peak, wave_tmp[w]);
        wave_tmp[0] = peak;
    }
    __syncthreads();
    const float peak = wave_tmp[0];

    float local_sum = 0.f;
    for (int j = tid; j < length; j += 256) {
        const float e = expf(scores[j] - peak);
        scores[j] = e;
        local_sum += e;
    }
    for (int d = 16; d; d >>= 1) local_sum += __shfl_down(local_sum, d, 32);
    if (lane == 0) wave_tmp[wave] = local_sum;
    __syncthreads();
    if (tid == 0) {
        float total = 0.f;
        for (int w = 0; w < 8; ++w) total += wave_tmp[w];
        wave_tmp[0] = 1.f / total;
    }
    __syncthreads();
    const float inv_total = wave_tmp[0];
    for (int j = tid; j < length; j += 256) scores[j] *= inv_total;
    __syncthreads();

    const int split = tid >> 6;
    const int dim2 = tid & 63;
    float acc_x = 0.f, acc_y = 0.f;
    for (int j = split; j < hist_len; j += 4) {
        const int slot = (lo + j) & wmask;
        const float w = scores[j];
        const __half2 vh = reinterpret_cast<const __half2*>(hv + (size_t(slot) * kv + g) * 128)[dim2];
        const float2 vf = __half22float2(vh);
        acc_x = fmaf(w, vf.x, acc_x);
        acc_y = fmaf(w, vf.y, acc_y);
    }
    for (int bj = split; bj < rows; bj += 4) {
        const float w = scores[hist_len + bj];
        const float2 vf = reinterpret_cast<const float2*>(bv + (size_t(bj) * kv + g) * 128)[dim2];
        acc_x = fmaf(w, __half2float(__float2half(vf.x)), acc_x);
        acc_y = fmaf(w, __half2float(__float2half(vf.y)), acc_y);
    }
    v_part[split][dim2] = make_float2(acc_x, acc_y);
    __syncthreads();
    if (tid < 64) {
        const float2 p0 = v_part[0][dim2], p1 = v_part[1][dim2], p2 = v_part[2][dim2], p3 = v_part[3][dim2];
        reinterpret_cast<float2*>(out + (size_t(t) * heads + h) * 128)[dim2] =
            make_float2((p0.x + p1.x) + (p2.x + p3.x), (p0.y + p1.y) + (p2.y + p3.y));
    }
}

// Phase 8-B: Q4_K (fmt=12) and Q6_K (fmt=14) draft GEMM + lattice kernels for 240 MB Q4_K_M / Q6_K DFlash 2 drafters.
__device__ static __forceinline__ float df_load_f16_u8(const unsigned char* p) {
    unsigned short h = (unsigned short)p[0] | ((unsigned short)p[1] << 8);
    return __half2float(*reinterpret_cast<const __half*>(&h));
}

__device__ static __forceinline__ void df_q4k_scale_min(const unsigned char* sc, int g, int& scale, int& mn) {
    if (g < 4) {
        scale = sc[g] & 63;
        mn = sc[g + 4] & 63;
    } else {
        scale = (sc[g + 4] & 0x0f) | ((sc[g - 4] >> 6) << 4);
        mn = (sc[g + 4] >> 4) | ((sc[g] >> 6) << 4);
    }
}

extern "C" __global__ __launch_bounds__(128) void draft_q4k_fast(
        const unsigned char* __restrict__ weights, const float* __restrict__ input,
        float* __restrict__ out, int k, int n, int m) {
    const int row = blockIdx.x * 4 + (threadIdx.x >> 5);
    if (row >= n) return;
    const int t0 = blockIdx.y * 8;
    const int cnt = min(8, m - t0);
    if (cnt <= 0) return;
    const int lane = threadIdx.x & 31;
    const int pair = lane >> 3;  // 0..3 (each pair = 64 elements: 32 low + 32 high)
    const int sub = lane & 7;    // 0..7 (4 elements per sub)
    const int blocks = k >> 8;
    const unsigned char* wr = weights + (size_t)row * blocks * 144;
    float acc[8];
    #pragma unroll
    for (int t = 0; t < 8; ++t) acc[t] = 0.f;
    for (int b = 0; b < blocks; ++b) {
        const unsigned char* blk = wr + (size_t)b * 144;
        const float d = df_load_f16_u8(blk);
        const float dmin = df_load_f16_u8(blk + 2);
        const unsigned char* sc = blk + 4;
        int sc0, m0, sc1, m1;
        df_q4k_scale_min(sc, 2 * pair, sc0, m0);
        df_q4k_scale_min(sc, 2 * pair + 1, sc1, m1);
        const float ds0 = d * (float)sc0, dm0 = dmin * (float)m0;
        const float ds1 = d * (float)sc1, dm1 = dmin * (float)m1;
        const unsigned char* qp = blk + 16 + pair * 32 + sub * 4;
        const unsigned char q0 = qp[0], q1 = qp[1], q2 = qp[2], q3 = qp[3];
        const float lo0 = (float)(q0 & 15), lo1 = (float)(q1 & 15), lo2 = (float)(q2 & 15), lo3 = (float)(q3 & 15);
        const float hi0 = (float)(q0 >> 4), hi1 = (float)(q1 >> 4), hi2 = (float)(q2 >> 4), hi3 = (float)(q3 >> 4);
        const int base0 = b * 256 + pair * 64 + sub * 4;
        const int base1 = base0 + 32;
        for (int t = 0; t < cnt; ++t) {
            const float* xt = input + (size_t)(t0 + t) * k;
            const float4 x0 = *reinterpret_cast<const float4*>(xt + base0);
            const float4 x1 = *reinterpret_cast<const float4*>(xt + base1);
            const float dot0 = lo0 * x0.x + lo1 * x0.y + lo2 * x0.z + lo3 * x0.w;
            const float sum0 = x0.x + x0.y + x0.z + x0.w;
            const float dot1 = hi0 * x1.x + hi1 * x1.y + hi2 * x1.z + hi3 * x1.w;
            const float sum1 = x1.x + x1.y + x1.z + x1.w;
            acc[t] += (ds0 * dot0 - dm0 * sum0) + (ds1 * dot1 - dm1 * sum1);
        }
    }
    for (int t = 0; t < cnt; ++t) {
        float v = acc[t];
        #pragma unroll
        for (int s = 16; s; s >>= 1) v += __shfl_down(v, s, 32);
        if (lane == 0) out[(size_t)(t0 + t) * n + row] = v;
    }
}

extern "C" __global__ __launch_bounds__(128) void draft_q6k_fast(
        const unsigned char* __restrict__ weights, const float* __restrict__ input,
        float* __restrict__ out, int k, int n, int m) {
    const int row = blockIdx.x * 4 + (threadIdx.x >> 5);
    if (row >= n) return;
    const int t0 = blockIdx.y * 8;
    const int cnt = min(8, m - t0);
    if (cnt <= 0) return;
    const int l = threadIdx.x & 31;
    const int is = l >> 4;
    const int blocks = k >> 8;
    const unsigned char* wr = weights + (size_t)row * blocks * 210;
    float acc[8];
    #pragma unroll
    for (int t = 0; t < 8; ++t) acc[t] = 0.f;
    for (int b = 0; b < blocks; ++b) {
        const unsigned char* blk = wr + (size_t)b * 210;
        const float d = df_load_f16_u8(blk + 208);
        #pragma unroll
        for (int nh = 0; nh < 2; ++nh) {
            const unsigned char* ql = blk + 64 * nh;
            const unsigned char* qh = blk + 128 + 32 * nh;
            const signed char* sc = reinterpret_cast<const signed char*>(blk + 192 + 8 * nh);
            const unsigned char ql0 = ql[l], ql1 = ql[l + 32], qhv = qh[l];
            const float w1 = d * (float)sc[is + 0] * (float)((int)((ql0 & 15) | (((qhv >> 0) & 3) << 4)) - 32);
            const float w2 = d * (float)sc[is + 2] * (float)((int)((ql1 & 15) | (((qhv >> 2) & 3) << 4)) - 32);
            const float w3 = d * (float)sc[is + 4] * (float)((int)((ql0 >> 4) | (((qhv >> 4) & 3) << 4)) - 32);
            const float w4 = d * (float)sc[is + 6] * (float)((int)((ql1 >> 4) | (((qhv >> 6) & 3) << 4)) - 32);
            const int base = b * 256 + nh * 128 + l;
            for (int t = 0; t < cnt; ++t) {
                const float* xt = input + (size_t)(t0 + t) * k + base;
                acc[t] = fmaf(w1, xt[0], fmaf(w2, xt[32], fmaf(w3, xt[64], fmaf(w4, xt[96], acc[t]))));
            }
        }
    }
    for (int t = 0; t < cnt; ++t) {
        float v = acc[t];
        #pragma unroll
        for (int s = 16; s; s >>= 1) v += __shfl_down(v, s, 32);
        if (l == 0) out[(size_t)(t0 + t) * n + row] = v;
    }
}

extern "C" __global__ __launch_bounds__(128) void draft_gate_up_silu_q4k_m8(
        const unsigned char* __restrict__ w_gate, const unsigned char* __restrict__ w_up,
        const float* __restrict__ input, float* __restrict__ out, int k, int n) {
    const int row = blockIdx.x * 4 + (threadIdx.x >> 5);
    if (row >= n) return;
    const int lane = threadIdx.x & 31;
    const int pair = lane >> 3;
    const int sub = lane & 7;
    const int blocks = k >> 8;
    const unsigned char* wg = w_gate + (size_t)row * blocks * 144;
    const unsigned char* wu = w_up + (size_t)row * blocks * 144;
    float ag[8], au[8];
    #pragma unroll
    for (int t = 0; t < 8; ++t) { ag[t] = 0.f; au[t] = 0.f; }
    for (int b = 0; b < blocks; ++b) {
        const unsigned char* bg = wg + (size_t)b * 144;
        const unsigned char* bu = wu + (size_t)b * 144;
        const float dg = df_load_f16_u8(bg), dming = df_load_f16_u8(bg + 2);
        const float du = df_load_f16_u8(bu), dminu = df_load_f16_u8(bu + 2);
        int gsc0, gm0, gsc1, gm1, usc0, um0, usc1, um1;
        df_q4k_scale_min(bg + 4, 2 * pair, gsc0, gm0);
        df_q4k_scale_min(bg + 4, 2 * pair + 1, gsc1, gm1);
        df_q4k_scale_min(bu + 4, 2 * pair, usc0, um0);
        df_q4k_scale_min(bu + 4, 2 * pair + 1, usc1, um1);
        const float gds0 = dg * (float)gsc0, gdm0 = dming * (float)gm0;
        const float gds1 = dg * (float)gsc1, gdm1 = dming * (float)gm1;
        const float uds0 = du * (float)usc0, udm0 = dminu * (float)um0;
        const float uds1 = du * (float)usc1, udm1 = dminu * (float)um1;
        const unsigned char* qgp = bg + 16 + pair * 32 + sub * 4;
        const unsigned char* qup = bu + 16 + pair * 32 + sub * 4;
        const float glo0 = (float)(qgp[0] & 15), glo1 = (float)(qgp[1] & 15), glo2 = (float)(qgp[2] & 15), glo3 = (float)(qgp[3] & 15);
        const float ghi0 = (float)(qgp[0] >> 4), ghi1 = (float)(qgp[1] >> 4), ghi2 = (float)(qgp[2] >> 4), ghi3 = (float)(qgp[3] >> 4);
        const float ulo0 = (float)(qup[0] & 15), ulo1 = (float)(qup[1] & 15), ulo2 = (float)(qup[2] & 15), ulo3 = (float)(qup[3] & 15);
        const float uhi0 = (float)(qup[0] >> 4), uhi1 = (float)(qup[1] >> 4), uhi2 = (float)(qup[2] >> 4), uhi3 = (float)(qup[3] >> 4);
        const int base0 = b * 256 + pair * 64 + sub * 4;
        const int base1 = base0 + 32;
        #pragma unroll
        for (int t = 0; t < 8; ++t) {
            const float* xt = input + (size_t)t * k;
            const float4 x0 = *reinterpret_cast<const float4*>(xt + base0);
            const float4 x1 = *reinterpret_cast<const float4*>(xt + base1);
            const float s0 = x0.x + x0.y + x0.z + x0.w;
            const float s1 = x1.x + x1.y + x1.z + x1.w;
            ag[t] += (gds0 * (glo0 * x0.x + glo1 * x0.y + glo2 * x0.z + glo3 * x0.w) - gdm0 * s0)
                   + (gds1 * (ghi0 * x1.x + ghi1 * x1.y + ghi2 * x1.z + ghi3 * x1.w) - gdm1 * s1);
            au[t] += (uds0 * (ulo0 * x0.x + ulo1 * x0.y + ulo2 * x0.z + ulo3 * x0.w) - udm0 * s0)
                   + (uds1 * (uhi0 * x1.x + uhi1 * x1.y + uhi2 * x1.z + uhi3 * x1.w) - udm1 * s1);
        }
    }
    #pragma unroll
    for (int t = 0; t < 8; ++t) {
        float vg = ag[t], vu = au[t];
        #pragma unroll
        for (int s = 16; s; s >>= 1) {
            vg += __shfl_down(vg, s, 32);
            vu += __shfl_down(vu, s, 32);
        }
        if (lane == 0) out[(size_t)t * n + row] = (vg / (1.f + expf(-vg))) * vu;
    }
}

__device__ static __forceinline__ float df_q4k_value(const unsigned char* w, int rank, int row, int r) {
    const int blk_idx = r >> 8;
    const int in_blk = r & 255;
    const unsigned char* blk = w + ((size_t)row * (rank >> 8) + blk_idx) * 144;
    const float d = df_load_f16_u8(blk);
    const float dmin = df_load_f16_u8(blk + 2);
    const int pair = in_blk >> 6;
    const int half_in = (in_blk >> 5) & 1;
    const int idx = in_blk & 31;
    int sc, mn;
    df_q4k_scale_min(blk + 4, 2 * pair + half_in, sc, mn);
    const unsigned char qb = blk[16 + pair * 32 + idx];
    const int q = half_in ? (qb >> 4) : (qb & 15);
    return d * (float)sc * (float)q - dmin * (float)mn;
}

__device__ static __forceinline__ float df_q6k_value(const unsigned char* w, int rank, int row, int r) {
    const int blk_idx = r >> 8;
    const int in_blk = r & 255;
    const unsigned char* blk = w + ((size_t)row * (rank >> 8) + blk_idx) * 210;
    const float d = df_load_f16_u8(blk + 208);
    const int nh = in_blk >> 7;
    const int rem = in_blk & 127;
    const int quad = rem >> 5;
    const int l = rem & 31;
    const int is = l >> 4;
    const unsigned char* ql = blk + 64 * nh;
    const unsigned char* qh = blk + 128 + 32 * nh;
    const signed char* sc = reinterpret_cast<const signed char*>(blk + 192 + 8 * nh);
    const unsigned char qlv = ql[l + ((quad & 1) ? 32 : 0)];
    const int lo = (quad >= 2) ? (qlv >> 4) : (qlv & 15);
    const int hi = (qh[l] >> (2 * quad)) & 3;
    return d * (float)sc[is + 2 * quad] * (float)((lo | (hi << 4)) - 32);
}

extern "C" __global__ void draft_lattice_param_fmt(
        const float* logits, const int* ids, const float* gate,
        const unsigned char* prev, const unsigned char* next, float* lattice,
        int vocab, int rank, int k, const int* d_params, float cap, int prev_fmt, int next_fmt) {
    int t = blockIdx.y + 1, pair = blockIdx.x * blockDim.x + threadIdx.x;
    if (pair >= k * k) return;
    int i = pair / k, j = pair % k;
    int anchor = d_params[0];
    int prior = t == 1 ? anchor : ids[(t - 1) * k + i];
    int id = ids[t * k + j];
    float sum = 0.f;
    for (int r = 0; r < rank; ++r) {
        float pv = (prev_fmt == 12) ? df_q4k_value(prev, rank, prior, r)
                 : (prev_fmt == 14) ? df_q6k_value(prev, rank, prior, r)
                 : q8_value(prev, rank, prior, r);
        float nv = (next_fmt == 12) ? df_q4k_value(next, rank, id, r)
                 : (next_fmt == 14) ? df_q6k_value(next, rank, id, r)
                 : q8_value(next, rank, id, r);
        sum = fmaf(nv, gate[t * rank + r] * pv, sum);
    }
    float score = sum + logits[t * vocab + id];
    lattice[(t - 1) * k * k + pair] = cap > 0.f ? cap * tanhf(score / cap) : score;
}

// ============================================================================
// Phase 19-C: INT8 sudot4 Q8_0 kernels for DFlash 2 backbone (M=8) & inject (M=1..8).
// Uses compact 36-byte DraftQ8Block (d + 8x int32_t qs) -> 4x ALU throughput,
// zero FP32 unpack overhead, 0 WMMA, 0 VGPR spills across all 5 RDNA3/4 ISAs.
// ============================================================================
struct DraftQ8Block {
    float d;
    int qs[8];
};

__device__ static __forceinline__ unsigned df_load_u32_a2(const unsigned char* p) {
    const unsigned short* p16 = reinterpret_cast<const unsigned short*>(p);
    return (unsigned)p16[0] | ((unsigned)p16[1] << 16);
}

__device__ static __forceinline__ float df_load_f16_a2(const unsigned char* p) {
    return __half2float(*reinterpret_cast<const __half*>(p));
}

__device__ static __forceinline__ int df_pack_s8x4(float v0, float v1, float v2, float v3, float inv_d) {
    int q0 = max(-127, min(127, __float2int_rn(v0 * inv_d)));
    int q1 = max(-127, min(127, __float2int_rn(v1 * inv_d)));
    int q2 = max(-127, min(127, __float2int_rn(v2 * inv_d)));
    int q3 = max(-127, min(127, __float2int_rn(v3 * inv_d)));
    return (q0 & 0xff) | ((q1 & 0xff) << 8) | ((q2 & 0xff) << 16) | ((q3 & 0xff) << 24);
}

// Quantize FP32 [M, cols] -> DraftQ8Block [M, cols/32].
// Grid: ((cols/32 + 31)/32, M, 1), Block: (256, 1, 1)
extern "C" __global__ __launch_bounds__(256) void draft_pack_q8(
        const float* __restrict__ x_in, DraftQ8Block* __restrict__ out, int cols) {
    const int nb = cols >> 5;
    const int b = int(blockIdx.x) * 32 + (threadIdx.x >> 3);
    if (b >= nb) return;
    const int sub = threadIdx.x & 7;
    const int tok = blockIdx.y;
    const float* x = x_in + size_t(tok) * cols + b * 32 + sub * 4;
    const float4 v = *reinterpret_cast<const float4*>(x);
    float amax = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
    amax = fmaxf(amax, __shfl_xor(amax, 4, 32));
    amax = fmaxf(amax, __shfl_xor(amax, 2, 32));
    amax = fmaxf(amax, __shfl_xor(amax, 1, 32));
    const float d = amax * (1.0f / 127.0f);
    const float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    DraftQ8Block& dst = out[size_t(tok) * nb + b];
    dst.qs[sub] = df_pack_s8x4(v.x, v.y, v.z, v.w, inv_d);
    if (sub == 0) dst.d = d;
}

// Fused Q+K+V Q8_0 sudot4 projection for M=8, K=2048 (nb=64).
// Loads all 8x64 DraftQ8Blocks (18.4 KB) once into LDS; 4 waves/WG = 1024 WGs.
extern "C" __global__ __launch_bounds__(128) void draft_qkv_q8_m8(
        const unsigned char* __restrict__ wq,
        const unsigned char* __restrict__ wk,
        const unsigned char* __restrict__ wv,
        const DraftQ8Block* __restrict__ x_q8,
        float* __restrict__ oq,
        float* __restrict__ ok,
        float* __restrict__ ov,
        int k, int q_rows, int kv_rows) {
    __shared__ DraftQ8Block x_lds[8][64];
    const int tid = threadIdx.x;
    const int nb = k >> 5; // 64
    const int n_u32 = 8 * nb * 9;
    const unsigned* src = reinterpret_cast<const unsigned*>(x_q8);
    unsigned* dst = reinterpret_cast<unsigned*>(x_lds);
    for (int i = tid; i < n_u32; i += 128) dst[i] = src[i];
    __syncthreads();

    const int gid = int(blockIdx.x) * 4 + (tid >> 5);
    const int lane = tid & 31;
    const unsigned char* bw;
    float* out;
    int row, stride;
    if (gid < q_rows) { row = gid; stride = q_rows; bw = wq; out = oq; }
    else if (gid < q_rows + kv_rows) { row = gid - q_rows; stride = kv_rows; bw = wk; out = ok; }
    else if (gid < q_rows + 2 * kv_rows) { row = gid - q_rows - kv_rows; stride = kv_rows; bw = wv; out = ov; }
    else return;

    const unsigned char* wr = bw + size_t(row) * nb * 34;
    float acc[8] = {};
    for (int b = lane; b < nb; b += 32) {
        const unsigned char* p = wr + b * 34;
        const float wd = df_load_f16_a2(p);
        unsigned wv4[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) wv4[j] = df_load_u32_a2(p + 2 + j * 4);
        #pragma unroll
        for (int m = 0; m < 8; ++m) {
            const DraftQ8Block& a = x_lds[m][b];
            int dot = 0;
            #pragma unroll
            for (int j = 0; j < 8; ++j) dot = __builtin_amdgcn_sudot4(true, wv4[j], true, a.qs[j], dot, false);
            acc[m] = fmaf(wd * a.d, float(dot), acc[m]);
        }
    }
    #pragma unroll
    for (int m = 0; m < 8; ++m) {
        float s = acc[m];
        s += __shfl_xor(s, 16, 32);
        s += __shfl_xor(s, 8, 32);
        s += __shfl_xor(s, 4, 32);
        s += __shfl_xor(s, 2, 32);
        s += __shfl_xor(s, 1, 32);
        if (!lane) out[size_t(m) * stride + row] = s;
    }
}

// Fused FFN Gate+Up+SiLU Q8_0 sudot4 projection for M=8, K=2048 (nb=64).
extern "C" __global__ __launch_bounds__(128) void draft_gu_silu_q8_m8(
        const unsigned char* __restrict__ wg,
        const unsigned char* __restrict__ wu,
        const DraftQ8Block* __restrict__ x_q8,
        float* __restrict__ out,
        int k, int n) {
    __shared__ DraftQ8Block x_lds[8][64];
    const int tid = threadIdx.x;
    const int nb = k >> 5;
    const int n_u32 = 8 * nb * 9;
    const unsigned* src = reinterpret_cast<const unsigned*>(x_q8);
    unsigned* dst = reinterpret_cast<unsigned*>(x_lds);
    for (int i = tid; i < n_u32; i += 128) dst[i] = src[i];
    __syncthreads();

    const int row = int(blockIdx.x) * 4 + (tid >> 5);
    if (row >= n) return;
    const int lane = tid & 31;
    const unsigned char* rg = wg + size_t(row) * nb * 34;
    const unsigned char* ru = wu + size_t(row) * nb * 34;
    float ag[8] = {}, au[8] = {};
    for (int b = lane; b < nb; b += 32) {
        const unsigned char* pg = rg + b * 34;
        const unsigned char* pu = ru + b * 34;
        const float wdg = df_load_f16_a2(pg);
        const float wdu = df_load_f16_a2(pu);
        unsigned gv[8], uv[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            gv[j] = df_load_u32_a2(pg + 2 + j * 4);
            uv[j] = df_load_u32_a2(pu + 2 + j * 4);
        }
        #pragma unroll
        for (int m = 0; m < 8; ++m) {
            const DraftQ8Block& a = x_lds[m][b];
            int dg = 0, du = 0;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int aq = a.qs[j];
                dg = __builtin_amdgcn_sudot4(true, gv[j], true, aq, dg, false);
                du = __builtin_amdgcn_sudot4(true, uv[j], true, aq, du, false);
            }
            ag[m] = fmaf(wdg * a.d, float(dg), ag[m]);
            au[m] = fmaf(wdu * a.d, float(du), au[m]);
        }
    }
    #pragma unroll
    for (int m = 0; m < 8; ++m) {
        float g = ag[m], u = au[m];
        g += __shfl_xor(g, 16, 32); u += __shfl_xor(u, 16, 32);
        g += __shfl_xor(g, 8, 32);  u += __shfl_xor(u, 8, 32);
        g += __shfl_xor(g, 4, 32);  u += __shfl_xor(u, 4, 32);
        g += __shfl_xor(g, 2, 32);  u += __shfl_xor(u, 2, 32);
        g += __shfl_xor(g, 1, 32);  u += __shfl_xor(u, 1, 32);
        if (!lane) out[size_t(m) * n + row] = (g / (1.0f + expf(-g))) * u;
    }
}

// Generic tiled Q8_0 sudot4 GEMM for any K multiple of 32 and M <= 8 (used for o_proj, down_proj, conv_proj, fc, inject k/v).
// Grid: ((n + 3)/4, 1, 1), Block: (128, 1, 1); tiles K in chunks of 64 Q8 blocks (18.4 KB LDS).
template<int MFixed>
__device__ static __forceinline__ void draft_mm_q8_impl(
        const unsigned char* __restrict__ w,
        const DraftQ8Block* __restrict__ x_q8,
        float* __restrict__ out,
        int k, int n, int m_dyn) {
    __shared__ DraftQ8Block x_lds[8][64];
    const int tid = threadIdx.x;
    const int row = int(blockIdx.x) * 4 + (tid >> 5);
    const int lane = tid & 31;
    const int nb = k >> 5;
    const int M = (MFixed > 0) ? MFixed : m_dyn;
    const unsigned char* wr = (row < n) ? (w + size_t(row) * nb * 34) : nullptr;
    float acc[8] = {};

    for (int b0 = 0; b0 < nb; b0 += 64) {
        const int chunk = min(64, nb - b0);
        const int total_u32 = M * chunk * 9;
        for (int i = tid; i < total_u32; i += 128) {
            const int blk_idx = i / 9;
            const int word = i - blk_idx * 9;
            const int tok = blk_idx / chunk;
            const int cb = blk_idx - tok * chunk;
            reinterpret_cast<unsigned*>(&x_lds[tok][cb])[word] =
                reinterpret_cast<const unsigned*>(&x_q8[size_t(tok) * nb + b0 + cb])[word];
        }
        __syncthreads();

        if (wr != nullptr) {
            for (int cb = lane; cb < chunk; cb += 32) {
                const unsigned char* p = wr + size_t(b0 + cb) * 34;
                const float wd = df_load_f16_a2(p);
                unsigned wv4[8];
                #pragma unroll
                for (int j = 0; j < 8; ++j) wv4[j] = df_load_u32_a2(p + 2 + j * 4);
                if (MFixed > 0) {
                    #pragma unroll
                    for (int m = 0; m < MFixed; ++m) {
                        const DraftQ8Block& a = x_lds[m][cb];
                        int dot = 0;
                        #pragma unroll
                        for (int j = 0; j < 8; ++j) dot = __builtin_amdgcn_sudot4(true, wv4[j], true, a.qs[j], dot, false);
                        acc[m] = fmaf(wd * a.d, float(dot), acc[m]);
                    }
                } else {
                    for (int m = 0; m < M; ++m) {
                        const DraftQ8Block& a = x_lds[m][cb];
                        int dot = 0;
                        #pragma unroll
                        for (int j = 0; j < 8; ++j) dot = __builtin_amdgcn_sudot4(true, wv4[j], true, a.qs[j], dot, false);
                        acc[m] = fmaf(wd * a.d, float(dot), acc[m]);
                    }
                }
            }
        }
        __syncthreads();
    }

    if (row < n) {
        if (MFixed > 0) {
            #pragma unroll
            for (int m = 0; m < MFixed; ++m) {
                float s = acc[m];
                s += __shfl_xor(s, 16, 32);
                s += __shfl_xor(s, 8, 32);
                s += __shfl_xor(s, 4, 32);
                s += __shfl_xor(s, 2, 32);
                s += __shfl_xor(s, 1, 32);
                if (!lane) out[size_t(m) * n + row] = s;
            }
        } else {
            for (int m = 0; m < M; ++m) {
                float s = acc[m];
                s += __shfl_xor(s, 16, 32);
                s += __shfl_xor(s, 8, 32);
                s += __shfl_xor(s, 4, 32);
                s += __shfl_xor(s, 2, 32);
                s += __shfl_xor(s, 1, 32);
                if (!lane) out[size_t(m) * n + row] = s;
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(128) void draft_mm_q8_m8(
        const unsigned char* __restrict__ w, const DraftQ8Block* __restrict__ x_q8, float* __restrict__ out, int k, int n) {
    draft_mm_q8_impl<8>(w, x_q8, out, k, n, 8);
}
extern "C" __global__ __launch_bounds__(128) void draft_mm_q8_dyn(
        const unsigned char* __restrict__ w, const DraftQ8Block* __restrict__ x_q8, float* __restrict__ out, int k, int n, int m) {
    draft_mm_q8_impl<0>(w, x_q8, out, k, n, m);
}

// ============================================================================
// Phase 19-C2: Exact FP32-input coalesced wave32 Q8_0 kernels for df.inject().
// All 32 lanes (4 groups x 8 lanes) cooperate across K blocks even for M=1..4,
// eliminating the 75%-idle-lane penalty of draft_q8_fast with ZERO AL loss.
// ============================================================================
template<int M>
__device__ static __forceinline__ void draft_q8_inject_impl(
        const unsigned char* __restrict__ w, const float* __restrict__ x, float* __restrict__ out,
        int k, int n) {
    const int row = int(blockIdx.x) * 4 + (threadIdx.x >> 5);
    if (row >= n) return;
    const int lane = threadIdx.x & 31;
    const int sub = lane & 7;
    const int grp = lane >> 3;
    const int nb = k >> 5;
    const unsigned char* wr = w + size_t(row) * nb * 34;
    float acc[M];
    #pragma unroll
    for (int m = 0; m < M; ++m) acc[m] = 0.f;
    for (int b = grp; b < nb; b += 4) {
        const unsigned char* blk = wr + size_t(b) * 34;
        const float wd = df_load_f16_a2(blk);
        const unsigned word = df_load_u32_a2(blk + 2 + sub * 4);
        const float w0 = float(static_cast<signed char>(word));
        const float w1 = float(static_cast<signed char>(word >> 8));
        const float w2 = float(static_cast<signed char>(word >> 16));
        const float w3 = float(static_cast<signed char>(word >> 24));
        #pragma unroll
        for (int m = 0; m < M; ++m) {
            const float4 xv = reinterpret_cast<const float4*>(x + size_t(m) * k)[b * 8 + sub];
            float dot = fmaf(w0, xv.x, 0.f);
            dot = fmaf(w1, xv.y, dot);
            dot = fmaf(w2, xv.z, dot);
            dot = fmaf(w3, xv.w, dot);
            acc[m] = fmaf(wd, dot, acc[m]);
        }
    }
    #pragma unroll
    for (int m = 0; m < M; ++m) {
        float s = acc[m];
        s += __shfl_xor(s, 16, 32);
        s += __shfl_xor(s, 8, 32);
        s += __shfl_xor(s, 4, 32);
        s += __shfl_xor(s, 2, 32);
        s += __shfl_xor(s, 1, 32);
        if (!lane) out[size_t(m) * n + row] = s;
    }
}

extern "C" __global__ __launch_bounds__(128) void draft_q8_inject_m1(
        const unsigned char* __restrict__ w, const float* __restrict__ x, float* __restrict__ out, int k, int n) {
    draft_q8_inject_impl<1>(w, x, out, k, n);
}
extern "C" __global__ __launch_bounds__(128) void draft_q8_inject_m2(
        const unsigned char* __restrict__ w, const float* __restrict__ x, float* __restrict__ out, int k, int n) {
    draft_q8_inject_impl<2>(w, x, out, k, n);
}
extern "C" __global__ __launch_bounds__(128) void draft_q8_inject_m3(
        const unsigned char* __restrict__ w, const float* __restrict__ x, float* __restrict__ out, int k, int n) {
    draft_q8_inject_impl<3>(w, x, out, k, n);
}
extern "C" __global__ __launch_bounds__(128) void draft_q8_inject_m4(
        const unsigned char* __restrict__ w, const float* __restrict__ x, float* __restrict__ out, int k, int n) {
    draft_q8_inject_impl<4>(w, x, out, k, n);
}
extern "C" __global__ __launch_bounds__(128) void draft_q8_inject_m8_dyn(
        const unsigned char* __restrict__ w, const float* __restrict__ x, float* __restrict__ out, int k, int n, int rows) {
    const int row = int(blockIdx.x) * 4 + (threadIdx.x >> 5);
    if (row >= n) return;
    const int lane = threadIdx.x & 31;
    const int sub = lane & 7;
    const int grp = lane >> 3;
    const int nb = k >> 5;
    const unsigned char* wr = w + size_t(row) * nb * 34;
    float acc[8] = {};
    for (int b = grp; b < nb; b += 4) {
        const unsigned char* blk = wr + size_t(b) * 34;
        const float wd = df_load_f16_a2(blk);
        const unsigned word = df_load_u32_a2(blk + 2 + sub * 4);
        const float w0 = float(static_cast<signed char>(word));
        const float w1 = float(static_cast<signed char>(word >> 8));
        const float w2 = float(static_cast<signed char>(word >> 16));
        const float w3 = float(static_cast<signed char>(word >> 24));
        for (int m = 0; m < rows; ++m) {
            const float4 xv = reinterpret_cast<const float4*>(x + size_t(m) * k)[b * 8 + sub];
            float dot = fmaf(w0, xv.x, 0.f);
            dot = fmaf(w1, xv.y, dot);
            dot = fmaf(w2, xv.z, dot);
            dot = fmaf(w3, xv.w, dot);
            acc[m] = fmaf(wd, dot, acc[m]);
        }
    }
    for (int m = 0; m < rows; ++m) {
        float s = acc[m];
        s += __shfl_xor(s, 16, 32);
        s += __shfl_xor(s, 8, 32);
        s += __shfl_xor(s, 4, 32);
        s += __shfl_xor(s, 2, 32);
        s += __shfl_xor(s, 1, 32);
        if (!lane) out[size_t(m) * n + row] = s;
    }
}

// Fused K+V Q8_0 exact FP32 wave32 projection for df.inject() (halves per-layer KV launches).
template<int M>
__device__ static __forceinline__ void draft_q8_inject_kv_impl(
        const unsigned char* __restrict__ wk, const unsigned char* __restrict__ wv,
        const float* __restrict__ x, float* __restrict__ ok, float* __restrict__ ov,
        int k, int kv_dim) {
    const int gid = int(blockIdx.x) * 4 + (threadIdx.x >> 5);
    if (gid >= 2 * kv_dim) return;
    const bool is_v = gid >= kv_dim;
    const int row = is_v ? (gid - kv_dim) : gid;
    const unsigned char* bw = is_v ? wv : wk;
    float* out = is_v ? ov : ok;
    const int lane = threadIdx.x & 31;
    const int sub = lane & 7;
    const int grp = lane >> 3;
    const int nb = k >> 5;
    const unsigned char* wr = bw + size_t(row) * nb * 34;
    float acc[M];
    #pragma unroll
    for (int m = 0; m < M; ++m) acc[m] = 0.f;
    for (int b = grp; b < nb; b += 4) {
        const unsigned char* blk = wr + size_t(b) * 34;
        const float wd = df_load_f16_a2(blk);
        const unsigned word = df_load_u32_a2(blk + 2 + sub * 4);
        const float w0 = float(static_cast<signed char>(word));
        const float w1 = float(static_cast<signed char>(word >> 8));
        const float w2 = float(static_cast<signed char>(word >> 16));
        const float w3 = float(static_cast<signed char>(word >> 24));
        #pragma unroll
        for (int m = 0; m < M; ++m) {
            const float4 xv = reinterpret_cast<const float4*>(x + size_t(m) * k)[b * 8 + sub];
            float dot = fmaf(w0, xv.x, 0.f);
            dot = fmaf(w1, xv.y, dot);
            dot = fmaf(w2, xv.z, dot);
            dot = fmaf(w3, xv.w, dot);
            acc[m] = fmaf(wd, dot, acc[m]);
        }
    }
    #pragma unroll
    for (int m = 0; m < M; ++m) {
        float s = acc[m];
        s += __shfl_xor(s, 16, 32);
        s += __shfl_xor(s, 8, 32);
        s += __shfl_xor(s, 4, 32);
        s += __shfl_xor(s, 2, 32);
        s += __shfl_xor(s, 1, 32);
        if (!lane) out[size_t(m) * kv_dim + row] = s;
    }
}

extern "C" __global__ __launch_bounds__(128) void draft_q8_inject_kv_m1(
        const unsigned char* __restrict__ wk, const unsigned char* __restrict__ wv,
        const float* __restrict__ x, float* __restrict__ ok, float* __restrict__ ov, int k, int kv_dim) {
    draft_q8_inject_kv_impl<1>(wk, wv, x, ok, ov, k, kv_dim);
}
extern "C" __global__ __launch_bounds__(128) void draft_q8_inject_kv_m2(
        const unsigned char* __restrict__ wk, const unsigned char* __restrict__ wv,
        const float* __restrict__ x, float* __restrict__ ok, float* __restrict__ ov, int k, int kv_dim) {
    draft_q8_inject_kv_impl<2>(wk, wv, x, ok, ov, k, kv_dim);
}
extern "C" __global__ __launch_bounds__(128) void draft_q8_inject_kv_m3(
        const unsigned char* __restrict__ wk, const unsigned char* __restrict__ wv,
        const float* __restrict__ x, float* __restrict__ ok, float* __restrict__ ov, int k, int kv_dim) {
    draft_q8_inject_kv_impl<3>(wk, wv, x, ok, ov, k, kv_dim);
}
extern "C" __global__ __launch_bounds__(128) void draft_q8_inject_kv_m4(
        const unsigned char* __restrict__ wk, const unsigned char* __restrict__ wv,
        const float* __restrict__ x, float* __restrict__ ok, float* __restrict__ ov, int k, int kv_dim) {
    draft_q8_inject_kv_impl<4>(wk, wv, x, ok, ov, k, kv_dim);
}
extern "C" __global__ __launch_bounds__(128) void draft_q8_inject_kv_m8_dyn(
        const unsigned char* __restrict__ wk, const unsigned char* __restrict__ wv,
        const float* __restrict__ x, float* __restrict__ ok, float* __restrict__ ov, int k, int kv_dim, int rows) {
    const int gid = int(blockIdx.x) * 4 + (threadIdx.x >> 5);
    if (gid >= 2 * kv_dim) return;
    const bool is_v = gid >= kv_dim;
    const int row = is_v ? (gid - kv_dim) : gid;
    const unsigned char* bw = is_v ? wv : wk;
    float* out = is_v ? ov : ok;
    const int lane = threadIdx.x & 31;
    const int sub = lane & 7;
    const int grp = lane >> 3;
    const int nb = k >> 5;
    const unsigned char* wr = bw + size_t(row) * nb * 34;
    float acc[8] = {};
    for (int b = grp; b < nb; b += 4) {
        const unsigned char* blk = wr + size_t(b) * 34;
        const float wd = df_load_f16_a2(blk);
        const unsigned word = df_load_u32_a2(blk + 2 + sub * 4);
        const float w0 = float(static_cast<signed char>(word));
        const float w1 = float(static_cast<signed char>(word >> 8));
        const float w2 = float(static_cast<signed char>(word >> 16));
        const float w3 = float(static_cast<signed char>(word >> 24));
        for (int m = 0; m < rows; ++m) {
            const float4 xv = reinterpret_cast<const float4*>(x + size_t(m) * k)[b * 8 + sub];
            float dot = fmaf(w0, xv.x, 0.f);
            dot = fmaf(w1, xv.y, dot);
            dot = fmaf(w2, xv.z, dot);
            dot = fmaf(w3, xv.w, dot);
            acc[m] = fmaf(wd, dot, acc[m]);
        }
    }
    for (int m = 0; m < rows; ++m) {
        float s = acc[m];
        s += __shfl_xor(s, 16, 32);
        s += __shfl_xor(s, 8, 32);
        s += __shfl_xor(s, 4, 32);
        s += __shfl_xor(s, 2, 32);
        s += __shfl_xor(s, 1, 32);
        if (!lane) out[size_t(m) * kv_dim + row] = s;
    }
}

// Fused K RMSNorm + RoPE + FP16 ring store for K & V (head_dim == 128, 64 threads/head).
extern "C" __global__ __launch_bounds__(64) void draft_kv_norm_rope_store(
        const float* __restrict__ k, const float* __restrict__ v,
        const float* __restrict__ k_scale,
        __half* __restrict__ ring_k, __half* __restrict__ ring_v,
        int kv_heads, int first, int window, float base, float epsilon) {
    __shared__ float waves[2];
    const int row = blockIdx.x;
    const int tok = row / kv_heads;
    const int h = row - tok * kv_heads;
    const int i = threadIdx.x;
    const int lane = i & 31;
    const int wave = i >> 5;
    const float* kr = k + size_t(row) * 128;
    const float* vr = v + size_t(row) * 128;
    float a = kr[i], b = kr[i + 64];
    float sq = fmaf(a, a, fmaf(b, b, 0.f));
    for (int d = 16; d; d >>= 1) sq += __shfl_down(sq, d, 32);
    if (lane == 0) waves[wave] = sq;
    __syncthreads();
    const float inv = rsqrtf((waves[0] + waves[1]) / 128.f + epsilon);
    a = (a * inv) * k_scale[i];
    b = (b * inv) * k_scale[i + 64];
    const float angle = float(first + tok) * powf(base, -2.f * i / 128.f);
    const float c = cosf(angle), s = sinf(angle);
    const size_t dst = (size_t((first + tok) % window) * kv_heads + h) * 128;
    ring_k[dst + i] = __float2half(a * c - b * s);
    ring_k[dst + i + 64] = __float2half(a * s + b * c);
    ring_v[dst + i] = __float2half(vr[i]);
    ring_v[dst + i + 64] = __float2half(vr[i + 64]);
}

// ============================================================================
// Phase 20-D: Fused 5-layer inject + zero-drain backbone fusions + coalesced low-VGPR sudot4 Q8_0.
// ============================================================================
struct DraftInjectLayerDesc {
    const unsigned char* wk;
    const unsigned char* wv;
    const float* k_scale;
    __half* ring_k;
    __half* ring_v;
};

template<int M>
__device__ static __forceinline__ void draft_inject_5L_kv_impl(
        const DraftInjectLayerDesc* __restrict__ descs,
        const float* __restrict__ x,
        float* __restrict__ ok_all,
        float* __restrict__ ov_all,
        int k, int kv_dim) {
    const int layer = int(blockIdx.y);
    const int gid = int(blockIdx.x) * 4 + (threadIdx.x >> 5);
    if (gid >= 2 * kv_dim) return;
    const DraftInjectLayerDesc desc = descs[layer];
    const bool is_v = gid >= kv_dim;
    const int row = is_v ? (gid - kv_dim) : gid;
    const unsigned char* bw = is_v ? desc.wv : desc.wk;
    float* out = (is_v ? ov_all : ok_all) + size_t(layer) * M * kv_dim;
    const int lane = threadIdx.x & 31;
    const int sub = lane & 7;
    const int grp = lane >> 3;
    const int nb = k >> 5;
    const unsigned char* wr = bw + size_t(row) * nb * 34;
    float acc[M];
    #pragma unroll
    for (int m = 0; m < M; ++m) acc[m] = 0.f;
    for (int b = grp; b < nb; b += 4) {
        const unsigned char* blk = wr + size_t(b) * 34;
        const float wd = df_load_f16_a2(blk);
        const unsigned word = df_load_u32_a2(blk + 2 + sub * 4);
        const float w0 = float(static_cast<signed char>(word));
        const float w1 = float(static_cast<signed char>(word >> 8));
        const float w2 = float(static_cast<signed char>(word >> 16));
        const float w3 = float(static_cast<signed char>(word >> 24));
        #pragma unroll
        for (int m = 0; m < M; ++m) {
            const float4 xv = reinterpret_cast<const float4*>(x + size_t(m) * k)[b * 8 + sub];
            float dot = fmaf(w0, xv.x, 0.f);
            dot = fmaf(w1, xv.y, dot);
            dot = fmaf(w2, xv.z, dot);
            dot = fmaf(w3, xv.w, dot);
            acc[m] = fmaf(wd, dot, acc[m]);
        }
    }
    #pragma unroll
    for (int m = 0; m < M; ++m) {
        float s = acc[m];
        s += __shfl_xor(s, 16, 32);
        s += __shfl_xor(s, 8, 32);
        s += __shfl_xor(s, 4, 32);
        s += __shfl_xor(s, 2, 32);
        s += __shfl_xor(s, 1, 32);
        if (!lane) out[size_t(m) * kv_dim + row] = s;
    }
}

extern "C" __global__ __launch_bounds__(128) void draft_inject_5L_kv_m1(
        const DraftInjectLayerDesc* __restrict__ descs, const float* __restrict__ x,
        float* __restrict__ ok_all, float* __restrict__ ov_all, int k, int kv_dim) {
    draft_inject_5L_kv_impl<1>(descs, x, ok_all, ov_all, k, kv_dim);
}
extern "C" __global__ __launch_bounds__(128) void draft_inject_5L_kv_m2(
        const DraftInjectLayerDesc* __restrict__ descs, const float* __restrict__ x,
        float* __restrict__ ok_all, float* __restrict__ ov_all, int k, int kv_dim) {
    draft_inject_5L_kv_impl<2>(descs, x, ok_all, ov_all, k, kv_dim);
}
extern "C" __global__ __launch_bounds__(128) void draft_inject_5L_kv_m3(
        const DraftInjectLayerDesc* __restrict__ descs, const float* __restrict__ x,
        float* __restrict__ ok_all, float* __restrict__ ov_all, int k, int kv_dim) {
    draft_inject_5L_kv_impl<3>(descs, x, ok_all, ov_all, k, kv_dim);
}
extern "C" __global__ __launch_bounds__(128) void draft_inject_5L_kv_m4(
        const DraftInjectLayerDesc* __restrict__ descs, const float* __restrict__ x,
        float* __restrict__ ok_all, float* __restrict__ ov_all, int k, int kv_dim) {
    draft_inject_5L_kv_impl<4>(descs, x, ok_all, ov_all, k, kv_dim);
}
extern "C" __global__ __launch_bounds__(128) void draft_inject_5L_kv_m8_dyn(
        const DraftInjectLayerDesc* __restrict__ descs, const float* __restrict__ x,
        float* __restrict__ ok_all, float* __restrict__ ov_all, int k, int kv_dim, int rows) {
    const int layer = int(blockIdx.y);
    const int gid = int(blockIdx.x) * 4 + (threadIdx.x >> 5);
    if (gid >= 2 * kv_dim) return;
    const DraftInjectLayerDesc desc = descs[layer];
    const bool is_v = gid >= kv_dim;
    const int row = is_v ? (gid - kv_dim) : gid;
    const unsigned char* bw = is_v ? desc.wv : desc.wk;
    float* out = (is_v ? ov_all : ok_all) + size_t(layer) * rows * kv_dim;
    const int lane = threadIdx.x & 31;
    const int sub = lane & 7;
    const int grp = lane >> 3;
    const int nb = k >> 5;
    const unsigned char* wr = bw + size_t(row) * nb * 34;
    float acc[8] = {};
    for (int b = grp; b < nb; b += 4) {
        const unsigned char* blk = wr + size_t(b) * 34;
        const float wd = df_load_f16_a2(blk);
        const unsigned word = df_load_u32_a2(blk + 2 + sub * 4);
        const float w0 = float(static_cast<signed char>(word));
        const float w1 = float(static_cast<signed char>(word >> 8));
        const float w2 = float(static_cast<signed char>(word >> 16));
        const float w3 = float(static_cast<signed char>(word >> 24));
        for (int m = 0; m < rows; ++m) {
            const float4 xv = reinterpret_cast<const float4*>(x + size_t(m) * k)[b * 8 + sub];
            float dot = fmaf(w0, xv.x, 0.f);
            dot = fmaf(w1, xv.y, dot);
            dot = fmaf(w2, xv.z, dot);
            dot = fmaf(w3, xv.w, dot);
            acc[m] = fmaf(wd, dot, acc[m]);
        }
    }
    for (int m = 0; m < rows; ++m) {
        float s = acc[m];
        s += __shfl_xor(s, 16, 32);
        s += __shfl_xor(s, 8, 32);
        s += __shfl_xor(s, 4, 32);
        s += __shfl_xor(s, 2, 32);
        s += __shfl_xor(s, 1, 32);
        if (!lane) out[size_t(m) * kv_dim + row] = s;
    }
}

extern "C" __global__ __launch_bounds__(64) void draft_kv_norm_rope_store_5L(
        const DraftInjectLayerDesc* __restrict__ descs,
        const float* __restrict__ k_all, const float* __restrict__ v_all,
        int m_rows, int kv_heads, int first, int window, float base, float epsilon) {
    __shared__ float waves[2];
    const int layer = int(blockIdx.y);
    const int row = int(blockIdx.x);
    const int tok = row / kv_heads;
    const int h = row - tok * kv_heads;
    const int i = threadIdx.x;
    const int lane = i & 31;
    const int wave = i >> 5;
    const DraftInjectLayerDesc desc = descs[layer];
    const size_t base_off = (size_t(layer) * m_rows * kv_heads + row) * 128;
    const float* kr = k_all + base_off;
    const float* vr = v_all + base_off;
    float a = kr[i], b = kr[i + 64];
    float sq = fmaf(a, a, fmaf(b, b, 0.f));
    for (int d = 16; d; d >>= 1) sq += __shfl_down(sq, d, 32);
    if (lane == 0) waves[wave] = sq;
    __syncthreads();
    const float inv = rsqrtf((waves[0] + waves[1]) / 128.f + epsilon);
    a = (a * inv) * desc.k_scale[i];
    b = (b * inv) * desc.k_scale[i + 64];
    const float angle = float(first + tok) * powf(base, -2.f * i / 128.f);
    const float c = cosf(angle), s = sinf(angle);
    const size_t dst = (size_t((first + tok) % window) * kv_heads + h) * 128;
    desc.ring_k[dst + i] = __float2half(a * c - b * s);
    desc.ring_k[dst + i + 64] = __float2half(a * s + b * c);
    desc.ring_v[dst + i] = __float2half(vr[i]);
    desc.ring_v[dst + i + 64] = __float2half(vr[i + 64]);
}

// Fused Q + K RMSNorm + RoPE (grid=(m*(heads+kv), 1, 1), block=64; eliminates 5 GPU drains/rd, 0-ULP exact).
extern "C" __global__ __launch_bounds__(64) void draft_rms_rope_qk(
        float* __restrict__ q, const float* __restrict__ q_scale, int q_heads,
        float* __restrict__ k, const float* __restrict__ k_scale, int kv_heads,
        int m_rows, const int* __restrict__ d_params, float base, float epsilon) {
    __shared__ float waves[2];
    const int bx = int(blockIdx.x);
    const int q_total = m_rows * q_heads;
    const bool is_k = bx >= q_total;
    const int row = is_k ? (bx - q_total) : bx;
    const int heads = is_k ? kv_heads : q_heads;
    const float* scale = is_k ? k_scale : q_scale;
    float* r = (is_k ? k : q) + size_t(row) * 128;
    const int i = threadIdx.x, lane = i & 31, wave = i >> 5;
    float a = r[i], b = r[i + 64];
    float sq = fmaf(a, a, fmaf(b, b, 0.f));
    for (int d = 16; d; d >>= 1) sq += __shfl_down(sq, d, 32);
    if (lane == 0) waves[wave] = sq;
    __syncthreads();
    const float inv = rsqrtf((waves[0] + waves[1]) / 128.f + epsilon);
    a = (a * inv) * scale[i];
    b = (b * inv) * scale[i + 64];
    const int first = d_params[1];
    const float angle = float(first + row / heads) * powf(base, -2.f * i / 128.f);
    const float c = cosf(angle), s = sinf(angle);
    r[i] = a * c - b * s;
    r[i + 64] = a * s + b * c;
}

// Fused draft_conv_residual(side=1, add_residual=1) + next draft_rms_copy (grid=(m, 1, 1), block=256).
// Eliminates 9 GPU drains/rd + 9 full x VRAM round-trips; 0-ULP exact with draft_conv_residual + draft_rms_copy.
extern "C" __global__ __launch_bounds__(256) void draft_conv_res_rms(
        const float* __restrict__ tmp_in, const float* __restrict__ coeff, const float* __restrict__ conv_base,
        float* __restrict__ x_io, float* __restrict__ norm_out, const float* __restrict__ norm_scale,
        int width, int group, int taps, float epsilon) {
    __shared__ float waves[8];
    const int t = int(blockIdx.x);
    const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
    const int groups = width / group;
    const int n4 = width >> 2;
    float4* x4 = reinterpret_cast<float4*>(x_io + size_t(t) * width);
    float4* n4_out = reinterpret_cast<float4*>(norm_out + size_t(t) * width);
    const float4* sc4 = reinterpret_cast<const float4*>(norm_scale);
    float sum_sq = 0.f;
    for (int i = tid; i < n4; i += 256) {
        float4 xv = x4[i];
        float vals[4] = {xv.x, xv.y, xv.z, xv.w};
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            const int c = i * 4 + u;
            float s = 0.f;
            for (int j = 0; j < taps && j <= t; ++j) {
                const float w = conv_base[(taps + j) * width + c]
                    + coeff[((t * 2 + 1) * taps + j) * groups + c / group];
                s = fmaf(w, tmp_in[size_t(t - j) * width + c], s);
            }
            vals[u] += s;
            sum_sq = fmaf(vals[u], vals[u], sum_sq);
        }
        x4[i] = make_float4(vals[0], vals[1], vals[2], vals[3]);
    }
    for (int d = 16; d; d >>= 1) sum_sq += __shfl_down(sum_sq, d, 32);
    if (lane == 0) waves[wave] = sum_sq;
    __syncthreads();
    if (tid == 0) {
        float total = 0.f;
        for (int w = 0; w < 8; ++w) total += waves[w];
        waves[0] = rsqrtf(total / float(width) + epsilon);
    }
    __syncthreads();
    const float inv = waves[0];
    for (int i = tid; i < n4; i += 256) {
        const float4 v = x4[i];
        const float4 sc = sc4[i];
        n4_out[i] = make_float4((v.x * inv) * sc.x, (v.y * inv) * sc.y, (v.z * inv) * sc.z, (v.w * inv) * sc.w);
    }
}

// Fused draft_conv_residual(side=0, add_residual=0) + Q8 pack directly into DraftQ8Block[m][width/32].
// Grid: (width/256, m, 1), Block: (256, 1, 1) -> 1 wave per 32-element Q8 block, zero LDS, zero FP32 conv write.
extern "C" __global__ __launch_bounds__(256) void draft_conv_pack_q8(
        const float* __restrict__ x, const float* __restrict__ coeff, const float* __restrict__ base,
        DraftQ8Block* __restrict__ q8_out, int width, int group, int taps) {
    const int t = int(blockIdx.y);
    const int groups = width / group;
    const int tid = threadIdx.x;
    const int c = int(blockIdx.x) * 256 + tid;
    if (c >= width) return;
    float val = 0.f;
    for (int j = 0; j < taps && j <= t; ++j) {
        const float w = base[j * width + c] + coeff[((t * 2) * taps + j) * groups + c / group];
        val = fmaf(w, x[size_t(t - j) * width + c], val);
    }
    float amax = fabsf(val);
    amax = fmaxf(amax, __shfl_xor(amax, 16, 32));
    amax = fmaxf(amax, __shfl_xor(amax, 8, 32));
    amax = fmaxf(amax, __shfl_xor(amax, 4, 32));
    amax = fmaxf(amax, __shfl_xor(amax, 2, 32));
    amax = fmaxf(amax, __shfl_xor(amax, 1, 32));
    const float d = amax * (1.0f / 127.0f);
    const float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    const int q = max(-127, min(127, __float2int_rn(val * inv_d))) & 0xff;
    const int q1 = __shfl_down(q, 1, 32);
    const int q2 = __shfl_down(q, 2, 32);
    const int q3 = __shfl_down(q, 3, 32);
    const int lane = tid & 31;
    const int nb = width >> 5;
    const int b = (int(blockIdx.x) << 3) + (tid >> 5);
    DraftQ8Block& dst = q8_out[size_t(t) * nb + b];
    if ((lane & 3) == 0) dst.qs[lane >> 2] = q | (q1 << 8) | (q2 << 16) | (q3 << 24);
    if (lane == 0) dst.d = d;
}

// Coalesced low-VGPR sudot4 Q8_0 kernels (4 lanes/block -> 100% coalesced global_load_b64, 0 LDS, ~45 VGPRs).
extern "C" __global__ __launch_bounds__(128) void draft_qkv_cs_q8_m8(
        const unsigned char* __restrict__ wq,
        const unsigned char* __restrict__ wk,
        const unsigned char* __restrict__ wv,
        const DraftQ8Block* __restrict__ x_q8,
        float* __restrict__ oq, float* __restrict__ ok, float* __restrict__ ov,
        int k, int q_rows, int kv_rows) {
    const int gid = int(blockIdx.x) * 4 + (threadIdx.x >> 5);
    const unsigned char* bw;
    float* out;
    int row, stride;
    if (gid < q_rows) { row = gid; stride = q_rows; bw = wq; out = oq; }
    else if (gid < q_rows + kv_rows) { row = gid - q_rows; stride = kv_rows; bw = wk; out = ok; }
    else if (gid < q_rows + 2 * kv_rows) { row = gid - q_rows - kv_rows; stride = kv_rows; bw = wv; out = ov; }
    else return;
    const int lane = threadIdx.x & 31;
    const int nb = k >> 5;
    const int j = 2 * (lane & 3);
    const unsigned char* wr = bw + size_t(row) * nb * 34;
    float acc[8] = {};
    for (int b = lane >> 2; b < nb; b += 8) {
        const unsigned char* p = wr + size_t(b) * 34;
        const unsigned w0 = df_load_u32_a2(p + 2 + 4 * j);
        const unsigned w1 = df_load_u32_a2(p + 6 + 4 * j);
        const float wd = df_load_f16_a2(p);
        #pragma unroll
        for (int m = 0; m < 8; ++m) {
            const DraftQ8Block& a = x_q8[size_t(m) * nb + b];
            int d = __builtin_amdgcn_sudot4(true, w0, true, a.qs[j], 0, false);
            d = __builtin_amdgcn_sudot4(true, w1, true, a.qs[j + 1], d, false);
            acc[m] = fmaf(wd * a.d, float(d), acc[m]);
        }
    }
    #pragma unroll
    for (int m = 0; m < 8; ++m) {
        float s = acc[m];
        s += __shfl_xor(s, 16, 32);
        s += __shfl_xor(s, 8, 32);
        s += __shfl_xor(s, 4, 32);
        s += __shfl_xor(s, 2, 32);
        s += __shfl_xor(s, 1, 32);
        if (!lane) out[size_t(m) * stride + row] = s;
    }
}

extern "C" __global__ __launch_bounds__(128) void draft_gu_silu_cs_q8_m8(
        const unsigned char* __restrict__ wg,
        const unsigned char* __restrict__ wu,
        const DraftQ8Block* __restrict__ x_q8,
        float* __restrict__ out, int k, int n) {
    const int row = int(blockIdx.x) * 4 + (threadIdx.x >> 5);
    if (row >= n) return;
    const int lane = threadIdx.x & 31;
    const int nb = k >> 5;
    const int j = 2 * (lane & 3);
    const unsigned char* rg = wg + size_t(row) * nb * 34;
    const unsigned char* ru = wu + size_t(row) * nb * 34;
    float ag[8] = {}, au[8] = {};
    for (int b = lane >> 2; b < nb; b += 8) {
        const unsigned char* pg = rg + size_t(b) * 34;
        const unsigned char* pu = ru + size_t(b) * 34;
        const unsigned g0 = df_load_u32_a2(pg + 2 + 4 * j);
        const unsigned g1 = df_load_u32_a2(pg + 6 + 4 * j);
        const float wdg = df_load_f16_a2(pg);
        const unsigned u0 = df_load_u32_a2(pu + 2 + 4 * j);
        const unsigned u1 = df_load_u32_a2(pu + 6 + 4 * j);
        const float wdu = df_load_f16_a2(pu);
        #pragma unroll
        for (int m = 0; m < 8; ++m) {
            const DraftQ8Block& a = x_q8[size_t(m) * nb + b];
            const int a0 = a.qs[j], a1 = a.qs[j + 1];
            int dg = __builtin_amdgcn_sudot4(true, g0, true, a0, 0, false);
            dg = __builtin_amdgcn_sudot4(true, g1, true, a1, dg, false);
            int du = __builtin_amdgcn_sudot4(true, u0, true, a0, 0, false);
            du = __builtin_amdgcn_sudot4(true, u1, true, a1, du, false);
            ag[m] = fmaf(wdg * a.d, float(dg), ag[m]);
            au[m] = fmaf(wdu * a.d, float(du), au[m]);
        }
    }
    #pragma unroll
    for (int m = 0; m < 8; ++m) {
        float g = ag[m], u = au[m];
        g += __shfl_xor(g, 16, 32); u += __shfl_xor(u, 16, 32);
        g += __shfl_xor(g, 8, 32);  u += __shfl_xor(u, 8, 32);
        g += __shfl_xor(g, 4, 32);  u += __shfl_xor(u, 4, 32);
        g += __shfl_xor(g, 2, 32);  u += __shfl_xor(u, 2, 32);
        g += __shfl_xor(g, 1, 32);  u += __shfl_xor(u, 1, 32);
        if (!lane) out[size_t(m) * n + row] = (g / (1.0f + expf(-g))) * u;
    }
}

extern "C" __global__ __launch_bounds__(128) void draft_mm_cs_q8_m8(
        const unsigned char* __restrict__ w,
        const DraftQ8Block* __restrict__ x_q8,
        float* __restrict__ out, int k, int n) {
    const int row = int(blockIdx.x) * 4 + (threadIdx.x >> 5);
    if (row >= n) return;
    const int lane = threadIdx.x & 31;
    const int nb = k >> 5;
    const int j = 2 * (lane & 3);
    const unsigned char* wr = w + size_t(row) * nb * 34;
    float acc[8] = {};
    for (int b = lane >> 2; b < nb; b += 8) {
        const unsigned char* p = wr + size_t(b) * 34;
        const unsigned w0 = df_load_u32_a2(p + 2 + 4 * j);
        const unsigned w1 = df_load_u32_a2(p + 6 + 4 * j);
        const float wd = df_load_f16_a2(p);
        #pragma unroll
        for (int m = 0; m < 8; ++m) {
            const DraftQ8Block& a = x_q8[size_t(m) * nb + b];
            int d = __builtin_amdgcn_sudot4(true, w0, true, a.qs[j], 0, false);
            d = __builtin_amdgcn_sudot4(true, w1, true, a.qs[j + 1], d, false);
            acc[m] = fmaf(wd * a.d, float(d), acc[m]);
        }
    }
    #pragma unroll
    for (int m = 0; m < 8; ++m) {
        float s = acc[m];
        s += __shfl_xor(s, 16, 32);
        s += __shfl_xor(s, 8, 32);
        s += __shfl_xor(s, 4, 32);
        s += __shfl_xor(s, 2, 32);
        s += __shfl_xor(s, 1, 32);
        if (!lane) out[size_t(m) * n + row] = s;
    }
}

// ============================================================================
// Phase 24 Pillar 3: Fused Q6_K Vocab Projection + In-Tile Top-K & Graph-Capturable 5L Inject.
// ============================================================================
__device__ static __forceinline__ unsigned df_u6x4_to_s8x4(unsigned q) {
    const unsigned neg_mask = (~(q >> 5) & 0x01010101u) * 0xE0u;
    return (q & 0x1F1F1F1Fu) | neg_mask;
}

template<int M>
__device__ static __forceinline__ void draft_q6_vocab_topk_mN(
        const unsigned char* __restrict__ w,
        const DraftQ8Block* __restrict__ x,
        float* __restrict__ scores,
        int* __restrict__ tiles,
        int cols, int vocab, int top_k, int groups) {
    __shared__ DraftQ8Block s_x[M][64];
    __shared__ float s_scores[M][256];
    __shared__ unsigned long long s_sort[256];
    const int tid = threadIdx.x;
    const int nb = cols >> 5;
    const int total_u32 = M * nb * 9;
    const unsigned* src_u32 = reinterpret_cast<const unsigned*>(x);
    unsigned* dst_u32 = reinterpret_cast<unsigned*>(s_x);
    for (int i = tid; i < total_u32; i += 256) dst_u32[i] = src_u32[i];
    __syncthreads();

    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int blocks = cols >> 8;
    const int r = lane >> 3;
    const int group = (lane >> 2) & 1;
    const int off = (lane & 3) * 2;
    const int half_idx = r & 1;
    const int tile_base = int(blockIdx.x) * 256;

    for (int r_local = wid; r_local < 256; r_local += 8) {
        const int row = tile_base + r_local;
        if (row < vocab) {
            const unsigned char* wr = w + size_t(row) * blocks * 210;
            float sum[M];
            #pragma unroll
            for (int t = 0; t < M; ++t) sum[t] = 0.f;
            for (int wave = 0; wave < 2; ++wave) {
                float local[M];
                #pragma unroll
                for (int t = 0; t < M; ++t) local[t] = 0.f;
                for (int b = 2 * wave + (r >> 1); b < blocks; b += 4) {
                    const unsigned char* blk = wr + size_t(b) * 210;
                    const unsigned lo0 = df_load_u32_a2(blk + 64 * half_idx + 32 * group + 4 * off);
                    const unsigned lo1 = df_load_u32_a2(blk + 64 * half_idx + 32 * group + 4 * (off + 1));
                    const unsigned hi0 = df_load_u32_a2(blk + 128 + 32 * half_idx + 4 * off);
                    const unsigned hi1 = df_load_u32_a2(blk + 128 + 32 * half_idx + 4 * (off + 1));
                    float pair[M];
                    #pragma unroll
                    for (int t = 0; t < M; ++t) pair[t] = 0.f;
                    #pragma unroll
                    for (int i = 0; i < 2; ++i) {
                        const int g = 4 * half_idx + group + 2 * i;
                        const unsigned q0 = df_u6x4_to_s8x4(((lo0 >> (4 * i)) & 0x0f0f0f0fu) | (((hi0 >> (2 * group + 4 * i)) & 0x03030303u) << 4));
                        const unsigned q1 = df_u6x4_to_s8x4(((lo1 >> (4 * i)) & 0x0f0f0f0fu) | (((hi1 >> (2 * group + 4 * i)) & 0x03030303u) << 4));
                        const int scale = int(static_cast<signed char>(blk[192 + 2 * g + off / 4]));
                        const int idx_b = 8 * b + g;
                        #pragma unroll
                        for (int t = 0; t < M; ++t) {
                            const DraftQ8Block& a = s_x[t][idx_b];
                            int d = __builtin_amdgcn_sudot4(true, q0, true, a.qs[off], 0, false);
                            d = __builtin_amdgcn_sudot4(true, q1, true, a.qs[off + 1], d, false);
                            pair[t] += a.d * float(d * scale);
                        }
                    }
                    const float bd = df_load_f16_a2(blk + 208);
                    #pragma unroll
                    for (int t = 0; t < M; ++t) local[t] += bd * pair[t];
                }
                #pragma unroll
                for (int t = 0; t < M; ++t) sum[t] += local[t];
            }
            #pragma unroll
            for (int t = 0; t < M; ++t) {
                float v = sum[t];
                v += __shfl_xor(v, 16, 32);
                v += __shfl_xor(v, 8, 32);
                v += __shfl_xor(v, 4, 32);
                v += __shfl_xor(v, 2, 32);
                v += __shfl_xor(v, 1, 32);
                if (!lane) s_scores[t][r_local] = v;
            }
        }
    }
    __syncthreads();

    const int id = tile_base + tid;
    #pragma unroll
    for (int t = 0; t < M; ++t) {
        unsigned long long key = (id < vocab) ? draft_rank_key(s_scores[t][tid], id) : 0ULL;
        for (int span = 2; span <= 256; span *= 2) {
            for (int step = span / 2; step; step /= 2) {
                unsigned long long other;
                if (step < warpSize) {
                    other = __shfl_xor(key, step);
                } else {
                    s_sort[tid] = key;
                    __syncthreads();
                    other = s_sort[tid ^ step];
                    __syncthreads();
                }
                const bool take_max = ((tid & span) == 0) == ((tid & step) == 0);
                if (take_max ? (other > key) : (other < key)) key = other;
            }
        }
        if (tid < top_k) {
            const int win_id = key ? int(~unsigned(key)) : -1;
            tiles[(size_t(t) * groups + blockIdx.x) * top_k + tid] = win_id;
            if (win_id >= 0) {
                scores[size_t(t) * vocab + win_id] = s_scores[t][win_id - tile_base];
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(256) void draft_q6_vocab_topk_m2(
        const unsigned char* __restrict__ w, const DraftQ8Block* __restrict__ x,
        float* __restrict__ scores, int* __restrict__ tiles,
        int cols, int vocab, int top_k, int groups) {
    draft_q6_vocab_topk_mN<2>(w, x, scores, tiles, cols, vocab, top_k, groups);
}
extern "C" __global__ __launch_bounds__(256) void draft_q6_vocab_topk_m3(
        const unsigned char* __restrict__ w, const DraftQ8Block* __restrict__ x,
        float* __restrict__ scores, int* __restrict__ tiles,
        int cols, int vocab, int top_k, int groups) {
    draft_q6_vocab_topk_mN<3>(w, x, scores, tiles, cols, vocab, top_k, groups);
}
extern "C" __global__ __launch_bounds__(256) void draft_q6_vocab_topk_m7(
        const unsigned char* __restrict__ w, const DraftQ8Block* __restrict__ x,
        float* __restrict__ scores, int* __restrict__ tiles,
        int cols, int vocab, int top_k, int groups) {
    draft_q6_vocab_topk_mN<7>(w, x, scores, tiles, cols, vocab, top_k, groups);
}

extern "C" __global__ __launch_bounds__(64) void draft_kv_norm_rope_store_5L_param(
        const DraftInjectLayerDesc* __restrict__ descs,
        const float* __restrict__ k_all, const float* __restrict__ v_all,
        int m_rows, int kv_heads, const int* __restrict__ d_params, int window, float base, float epsilon) {
    __shared__ float waves[2];
    const int layer = int(blockIdx.y);
    const int row = int(blockIdx.x);
    const int tok = row / kv_heads;
    const int h = row - tok * kv_heads;
    const int i = threadIdx.x;
    const int lane = i & 31;
    const int wave = i >> 5;
    const int first = d_params[1];
    const DraftInjectLayerDesc desc = descs[layer];
    const size_t base_off = (size_t(layer) * m_rows * kv_heads + row) * 128;
    const float* kr = k_all + base_off;
    const float* vr = v_all + base_off;
    float a = kr[i], b = kr[i + 64];
    float sq = fmaf(a, a, fmaf(b, b, 0.f));
    for (int d = 16; d; d >>= 1) sq += __shfl_down(sq, d, 32);
    if (lane == 0) waves[wave] = sq;
    __syncthreads();
    const float inv = rsqrtf((waves[0] + waves[1]) / 128.f + epsilon);
    a = (a * inv) * desc.k_scale[i];
    b = (b * inv) * desc.k_scale[i + 64];
    const float angle = float(first + tok) * powf(base, -2.f * i / 128.f);
    const float c = cosf(angle), s = sinf(angle);
    const size_t dst = (size_t((first + tok) % window) * kv_heads + h) * 128;
    desc.ring_k[dst + i] = __float2half(a * c - b * s);
    desc.ring_k[dst + i + 64] = __float2half(a * s + b * c);
    desc.ring_v[dst + i] = __float2half(vr[i]);
    desc.ring_v[dst + i + 64] = __float2half(vr[i + 64]);
}

// ============================================================================
// Phase 30-A: True Persistent 5-Layer DFlash 2 Megakernel for RX 7900 XTX (96 CUs).
// Collapses ~72 separate backbone + output_norm + final Q8 pack launches into 1 single
// HIP-Graph-capturable persistent kernel using a lock-free monotonic L2 atomic grid barrier.
// Grid: (192, 1, 1) [2 WGs/CU on 96-CU gfx1100], Block: (128, 1, 1), static LDS < 10 KiB.
// ============================================================================
struct DraftMegaLayer {
    const float* attn_norm;
    const float* attn_conv_base;
    const unsigned char* attn_conv_proj;
    const unsigned char* attn_q;
    const unsigned char* attn_k;
    const unsigned char* attn_v;
    const float* attn_q_norm;
    const float* attn_k_norm;
    const unsigned char* attn_output;
    __half* ring_k;
    __half* ring_v;
    const float* ffn_norm;
    const float* ffn_conv_base;
    const unsigned char* ffn_conv_proj;
    const unsigned char* ffn_gate;
    const unsigned char* ffn_up;
    const unsigned char* ffn_down;
};

struct DraftMegaDesc {
    DraftMegaLayer layers[5];
    const float* output_norm;
    float* x;
    float* norm;
    float* coeff;
    DraftQ8Block* q8_buf;
    float* q;
    float* k;
    float* v;
    float* ctx;
    float* tmp;
    float* ffn_act;
    const int* d_params;
    unsigned int* barrier_state;
};

__device__ static __forceinline__ void grid_barrier_p30(
        unsigned int* barrier_state,
        unsigned int grid_n,
        unsigned int& gen) {
    __syncthreads();
    gen += 1u;
    if (threadIdx.x == 0) {
        __threadfence();
        const unsigned int target = gen * grid_n;
        __hip_atomic_fetch_add(barrier_state, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
        while ((int)(__hip_atomic_load(barrier_state, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT) - target) < 0) {
            __builtin_amdgcn_s_sleep(1);
        }
        #if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__)
        asm volatile("buffer_gl0_inv" ::: "memory");
        #endif
    }
    __syncthreads();
}

__device__ static __forceinline__ void mega_conv_proj_m8(
        const unsigned char* __restrict__ w,
        float* norm,
        float* coeff,
        int wg, int tid) {
    if (wg >= 64) return;
    const int row = wg * 4 + (tid >> 5);
    const int lane = tid & 31;
    const int sub = lane & 7;
    const int grp = lane >> 3;
    const unsigned char* wr = w + size_t(row) * 64 * 34;
    float acc[8] = {};
    for (int b = grp; b < 64; b += 4) {
        const unsigned char* blk = wr + size_t(b) * 34;
        const float wd = df_load_f16_a2(blk);
        const unsigned word = df_load_u32_a2(blk + 2 + sub * 4);
        const float w0 = float(static_cast<signed char>(word));
        const float w1 = float(static_cast<signed char>(word >> 8));
        const float w2 = float(static_cast<signed char>(word >> 16));
        const float w3 = float(static_cast<signed char>(word >> 24));
        #pragma unroll
        for (int m = 0; m < 8; ++m) {
            const float4 xv = reinterpret_cast<const float4*>(norm + size_t(m) * 2048)[b * 8 + sub];
            float dot = fmaf(w0, xv.x, 0.f);
            dot = fmaf(w1, xv.y, dot);
            dot = fmaf(w2, xv.z, dot);
            dot = fmaf(w3, xv.w, dot);
            acc[m] = fmaf(wd, dot, acc[m]);
        }
    }
    #pragma unroll
    for (int m = 0; m < 8; ++m) {
        float s = acc[m];
        s += __shfl_xor(s, 16, 32);
        s += __shfl_xor(s, 8, 32);
        s += __shfl_xor(s, 4, 32);
        s += __shfl_xor(s, 2, 32);
        s += __shfl_xor(s, 1, 32);
        if (!lane) coeff[size_t(m) * 256 + row] = s;
    }
}

__device__ static __forceinline__ void mega_conv_pack_q8(
        float* norm,
        float* coeff,
        const float* __restrict__ conv_base,
        DraftQ8Block* q8_buf,
        int wg, int tid) {
    if (wg >= 128) return;
    const int t = wg >> 4;
    const int blk4 = wg & 15;
    const int c = blk4 * 128 + tid;
    const int grp_idx = c >> 5;
    float val = 0.f;
    for (int j = 0; j < 2 && j <= t; ++j) {
        const float w = conv_base[j * 2048 + c] + coeff[(t * 4 + j) * 64 + grp_idx];
        val = fmaf(w, norm[size_t(t - j) * 2048 + c], val);
    }
    float amax = fabsf(val);
    amax = fmaxf(amax, __shfl_xor(amax, 16, 32));
    amax = fmaxf(amax, __shfl_xor(amax, 8, 32));
    amax = fmaxf(amax, __shfl_xor(amax, 4, 32));
    amax = fmaxf(amax, __shfl_xor(amax, 2, 32));
    amax = fmaxf(amax, __shfl_xor(amax, 1, 32));
    const float d = amax * (1.0f / 127.0f);
    const float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    const int q = max(-127, min(127, __float2int_rn(val * inv_d))) & 0xff;
    const int q1 = __shfl_down(q, 1, 32);
    const int q2 = __shfl_down(q, 2, 32);
    const int q3 = __shfl_down(q, 3, 32);
    const int lane = tid & 31;
    const int b = blk4 * 4 + (tid >> 5);
    DraftQ8Block& dst = q8_buf[size_t(t) * 64 + b];
    if ((lane & 3) == 0) dst.qs[lane >> 2] = q | (q1 << 8) | (q2 << 16) | (q3 << 24);
    if (lane == 0) dst.d = d;
}

__device__ static __forceinline__ void mega_pack_q8_w(
        float* src,
        DraftQ8Block* q8_buf,
        int cols,
        int wg, int tid, int grid_n) {
    const int nb = cols >> 5;
    const int blk4_per_tok = cols >> 7;
    const int total_tiles = 8 * blk4_per_tok;
    const int lane = tid & 31;
    for (int tile = wg; tile < total_tiles; tile += grid_n) {
        const int tok = tile / blk4_per_tok;
        const int blk4 = tile - tok * blk4_per_tok;
        const int c = blk4 * 128 + tid;
        const float val = src[size_t(tok) * cols + c];
        float amax = fabsf(val);
        amax = fmaxf(amax, __shfl_xor(amax, 16, 32));
        amax = fmaxf(amax, __shfl_xor(amax, 8, 32));
        amax = fmaxf(amax, __shfl_xor(amax, 4, 32));
        amax = fmaxf(amax, __shfl_xor(amax, 2, 32));
        amax = fmaxf(amax, __shfl_xor(amax, 1, 32));
        const float d = amax * (1.0f / 127.0f);
        const float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        const int q = max(-127, min(127, __float2int_rn(val * inv_d))) & 0xff;
        const int q1 = __shfl_down(q, 1, 32);
        const int q2 = __shfl_down(q, 2, 32);
        const int q3 = __shfl_down(q, 3, 32);
        const int b = blk4 * 4 + (tid >> 5);
        DraftQ8Block& dst = q8_buf[size_t(tok) * nb + b];
        if ((lane & 3) == 0) dst.qs[lane >> 2] = q | (q1 << 8) | (q2 << 16) | (q3 << 24);
        if (lane == 0) dst.d = d;
    }
}

__device__ static __forceinline__ void mega_mm_cs_q8_m8(
        const unsigned char* __restrict__ w,
        DraftQ8Block* q8_buf,
        float* out,
        int nb, int n,
        int wg, int tid, int grid_n) {
    const int lane = tid & 31;
    const int wave = tid >> 5;
    const int j = 2 * (lane & 3);
    const int total_tiles = n >> 2;
    for (int tile = wg; tile < total_tiles; tile += grid_n) {
        const int row = tile * 4 + wave;
        const unsigned char* wr = w + size_t(row) * nb * 34;
        float acc[8] = {};
        for (int b = lane >> 2; b < nb; b += 8) {
            const unsigned char* p = wr + size_t(b) * 34;
            const unsigned w0 = df_load_u32_a2(p + 2 + 4 * j);
            const unsigned w1 = df_load_u32_a2(p + 6 + 4 * j);
            const float wd = df_load_f16_a2(p);
            #pragma unroll
            for (int m = 0; m < 8; ++m) {
                const DraftQ8Block& a = q8_buf[size_t(m) * nb + b];
                int d = __builtin_amdgcn_sudot4(true, w0, true, a.qs[j], 0, false);
                d = __builtin_amdgcn_sudot4(true, w1, true, a.qs[j + 1], d, false);
                acc[m] = fmaf(wd * a.d, float(d), acc[m]);
            }
        }
        #pragma unroll
        for (int m = 0; m < 8; ++m) {
            float s = acc[m];
            s += __shfl_xor(s, 16, 32);
            s += __shfl_xor(s, 8, 32);
            s += __shfl_xor(s, 4, 32);
            s += __shfl_xor(s, 2, 32);
            s += __shfl_xor(s, 1, 32);
            if (!lane) out[size_t(m) * n + row] = s;
        }
    }
}

__device__ static __forceinline__ void mega_conv_res_rms_m8(
        float* tmp_in,
        float* coeff,
        const float* __restrict__ conv_base,
        float* x_io,
        float* norm_out,
        const float* __restrict__ norm_scale,
        float* sh_waves,
        float eps,
        int wg, int tid) {
    if (wg >= 8) return;
    const int t = wg;
    const int lane = tid & 31;
    const int wave = tid >> 5;
    float4* x4 = reinterpret_cast<float4*>(x_io + size_t(t) * 2048);
    float4* n4_out = reinterpret_cast<float4*>(norm_out + size_t(t) * 2048);
    const float4* sc4 = reinterpret_cast<const float4*>(norm_scale);
    float sum_sq = 0.f;
    for (int i = tid; i < 512; i += 128) {
        float4 xv = x4[i];
        float vals[4] = {xv.x, xv.y, xv.z, xv.w};
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            const int c = i * 4 + u;
            float s = 0.f;
            for (int j = 0; j < 2 && j <= t; ++j) {
                const float w = conv_base[(2 + j) * 2048 + c] + coeff[((t * 2 + 1) * 2 + j) * 64 + (c >> 5)];
                s = fmaf(w, tmp_in[size_t(t - j) * 2048 + c], s);
            }
            vals[u] += s;
            sum_sq = fmaf(vals[u], vals[u], sum_sq);
        }
        x4[i] = make_float4(vals[0], vals[1], vals[2], vals[3]);
    }
    for (int d = 16; d; d >>= 1) sum_sq += __shfl_down(sum_sq, d, 32);
    if (lane == 0) sh_waves[wave] = sum_sq;
    __syncthreads();
    const float inv = rsqrtf((sh_waves[0] + sh_waves[1] + sh_waves[2] + sh_waves[3]) / 2048.f + eps);
    for (int i = tid; i < 512; i += 128) {
        const float4 v = x4[i];
        const float4 sc = sc4[i];
        n4_out[i] = make_float4((v.x * inv) * sc.x, (v.y * inv) * sc.y, (v.z * inv) * sc.z, (v.w * inv) * sc.w);
    }
}

extern "C" __global__ __launch_bounds__(128, 6) void draft_mega_5L_p30(
        const DraftMegaDesc* __restrict__ desc,
        int window,
        float eps,
        float rope_base,
        int active,
        int pack_final_q8) {
    union MegaLds {
        struct {
            float scores[2056];
            float q_lds[128];
            float wave_tmp[4];
            float2 v_part[2][64];
        } attn;
        struct {
            float waves[4];
            unsigned int gen;
        } rms;
    };
    __shared__ MegaLds lds;

    const int wg = int(blockIdx.x);
    const int grid_n = int(gridDim.x);
    const int tid = int(threadIdx.x);
    const int wave = tid >> 5;
    const int lane = tid & 31;

    if (tid == 0) {
        lds.rms.gen = __hip_atomic_load(desc->barrier_state + 1, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);
    }
    __syncthreads();
    unsigned int gen = lds.rms.gen;

    // Stage 0: Layer 0 attn_norm (x -> norm)
    if (wg < 8) {
        const float4* s4 = reinterpret_cast<const float4*>(desc->x + size_t(wg) * 2048);
        float4* d4 = reinterpret_cast<float4*>(desc->norm + size_t(wg) * 2048);
        const float4* sc4 = reinterpret_cast<const float4*>(desc->layers[0].attn_norm);
        float sum = 0.f;
        for (int i = tid; i < 512; i += 128) {
            const float4 vv = s4[i];
            sum = fmaf(vv.x, vv.x, sum);
            sum = fmaf(vv.y, vv.y, sum);
            sum = fmaf(vv.z, vv.z, sum);
            sum = fmaf(vv.w, vv.w, sum);
        }
        for (int d = 16; d; d >>= 1) sum += __shfl_down(sum, d, 32);
        if (lane == 0) lds.rms.waves[wave] = sum;
        __syncthreads();
        const float inv = rsqrtf((lds.rms.waves[0] + lds.rms.waves[1] + lds.rms.waves[2] + lds.rms.waves[3]) / 2048.f + eps);
        for (int i = tid; i < 512; i += 128) {
            const float4 vv = s4[i];
            const float4 sc = sc4[i];
            d4[i] = make_float4((vv.x * inv) * sc.x, (vv.y * inv) * sc.y, (vv.z * inv) * sc.z, (vv.w * inv) * sc.w);
        }
    }
    grid_barrier_p30(desc->barrier_state, unsigned(grid_n), gen);

    #pragma nounroll
    for (int l = 0; l < 5; ++l) {
        // Stage 1: attn_conv_proj (norm -> coeff)
        mega_conv_proj_m8(desc->layers[l].attn_conv_proj, desc->norm, desc->coeff, wg, tid);
        grid_barrier_p30(desc->barrier_state, unsigned(grid_n), gen);

        // Stage 2: attn conv_pack_q8 (norm + coeff -> q8_buf)
        mega_conv_pack_q8(desc->norm, desc->coeff, desc->layers[l].attn_conv_base, desc->q8_buf, wg, tid);
        grid_barrier_p30(desc->barrier_state, unsigned(grid_n), gen);

        // Stage 3: Q+K+V cs_q8_m8 (q8_buf -> q, k, v)
        {
            const unsigned char* wq = desc->layers[l].attn_q;
            const unsigned char* wk = desc->layers[l].attn_k;
            const unsigned char* wv = desc->layers[l].attn_v;
            DraftQ8Block* q8_buf = desc->q8_buf;
            float* oq = desc->q;
            float* ok = desc->k;
            float* ov = desc->v;
            const int j = 2 * (lane & 3);
            for (int tile = wg; tile < 768; tile += grid_n) {
                const int gid = tile * 4 + wave;
                const unsigned char* bw;
                float* out;
                int row, stride;
                if (gid < 2048) { row = gid; stride = 2048; bw = wq; out = oq; }
                else if (gid < 2560) { row = gid - 2048; stride = 512; bw = wk; out = ok; }
                else { row = gid - 2560; stride = 512; bw = wv; out = ov; }
                const unsigned char* wr = bw + size_t(row) * 64 * 34;
                float acc[8] = {};
                for (int b = lane >> 2; b < 64; b += 8) {
                    const unsigned char* p = wr + size_t(b) * 34;
                    const unsigned w0 = df_load_u32_a2(p + 2 + 4 * j);
                    const unsigned w1 = df_load_u32_a2(p + 6 + 4 * j);
                    const float wd = df_load_f16_a2(p);
                    #pragma unroll
                    for (int m = 0; m < 8; ++m) {
                        const DraftQ8Block& a = q8_buf[size_t(m) * 64 + b];
                        int d = __builtin_amdgcn_sudot4(true, w0, true, a.qs[j], 0, false);
                        d = __builtin_amdgcn_sudot4(true, w1, true, a.qs[j + 1], d, false);
                        acc[m] = fmaf(wd * a.d, float(d), acc[m]);
                    }
                }
                #pragma unroll
                for (int m = 0; m < 8; ++m) {
                    float s = acc[m];
                    s += __shfl_xor(s, 16, 32);
                    s += __shfl_xor(s, 8, 32);
                    s += __shfl_xor(s, 4, 32);
                    s += __shfl_xor(s, 2, 32);
                    s += __shfl_xor(s, 1, 32);
                    if (!lane) out[size_t(m) * stride + row] = s;
                }
            }
        }
        grid_barrier_p30(desc->barrier_state, unsigned(grid_n), gen);

        // Stage 4: Q + K RMSNorm + RoPE (160 heads)
        if (wg < 160) {
            const int first = desc->d_params[1];
            const bool is_k = wg >= 128;
            const int row = is_k ? (wg - 128) : wg;
            const int heads = is_k ? 4 : 16;
            const float* scale = is_k ? desc->layers[l].attn_k_norm : desc->layers[l].attn_q_norm;
            float* r = (is_k ? desc->k : desc->q) + size_t(row) * 128;
            float a = 0.f, b_v = 0.f;
            if (tid < 64) {
                a = r[tid];
                b_v = r[tid + 64];
                float sq = fmaf(a, a, fmaf(b_v, b_v, 0.f));
                for (int d = 16; d; d >>= 1) sq += __shfl_down(sq, d, 32);
                if (lane == 0) lds.rms.waves[wave] = sq;
            }
            __syncthreads();
            if (tid < 64) {
                const float inv = rsqrtf((lds.rms.waves[0] + lds.rms.waves[1]) / 128.f + eps);
                a = (a * inv) * scale[tid];
                b_v = (b_v * inv) * scale[tid + 64];
                const float angle = float(first + row / heads) * powf(rope_base, -2.f * tid / 128.f);
                const float c = cosf(angle), s = sinf(angle);
                r[tid] = a * c - b_v * s;
                r[tid + 64] = a * s + b_v * c;
            }
        }
        grid_barrier_p30(desc->barrier_state, unsigned(grid_n), gen);

        // Stage 5: Attention (16 heads x 8 tokens = 128 WGs, Block=128)
        if (wg < 128) {
            const int first = desc->d_params[1];
            const __half* ring_k = desc->layers[l].ring_k;
            const __half* ring_v = desc->layers[l].ring_v;
            const float* bk = desc->k;
            const float* bv = desc->v;
            const int h = wg & 15;
            const int t = wg >> 4;
            const int g = h >> 2;
            const int lo = max(0, first + t - window + 1);
            const int hist_len = first - lo;
            const int length = hist_len + 8;
            const int wmask = window - 1;
            const float* query = desc->q + (size_t(t) * 16 + h) * 128;
            lds.attn.q_lds[tid] = query[tid];
            __syncthreads();

            const float scale = rsqrtf(128.f);
            const float q0 = lds.attn.q_lds[lane * 4];
            const float q1 = lds.attn.q_lds[lane * 4 + 1];
            const float q2 = lds.attn.q_lds[lane * 4 + 2];
            const float q3 = lds.attn.q_lds[lane * 4 + 3];
            for (int j = wave; j < hist_len; j += 4) {
                const int slot = (lo + j) & wmask;
                const size_t start = (size_t(slot) * 4 + g) * 128 + lane * 4;
                const __half2* kp2 = reinterpret_cast<const __half2*>(ring_k + start);
                const float2 f01 = __half22float2(kp2[0]);
                const float2 f23 = __half22float2(kp2[1]);
                float sum = fmaf(q0, f01.x, 0.f);
                sum = fmaf(q1, f01.y, sum);
                sum = fmaf(q2, f23.x, sum);
                sum = fmaf(q3, f23.y, sum);
                for (int d = 16; d; d >>= 1) sum += __shfl_down(sum, d, 32);
                if (lane == 0) lds.attn.scores[j] = sum * scale;
            }
            for (int bj = wave; bj < 8; bj += 4) {
                const size_t start = (size_t(bj) * 4 + g) * 128 + lane * 4;
                const float4 kv4 = *reinterpret_cast<const float4*>(bk + start);
                float sum = fmaf(q0, __half2float(__float2half(kv4.x)), 0.f);
                sum = fmaf(q1, __half2float(__float2half(kv4.y)), sum);
                sum = fmaf(q2, __half2float(__float2half(kv4.z)), sum);
                sum = fmaf(q3, __half2float(__float2half(kv4.w)), sum);
                for (int d = 16; d; d >>= 1) sum += __shfl_down(sum, d, 32);
                if (lane == 0) lds.attn.scores[hist_len + bj] = sum * scale;
            }
            __syncthreads();

            float local_max = -INFINITY;
            for (int j = tid; j < length; j += 128) local_max = fmaxf(local_max, lds.attn.scores[j]);
            for (int d = 16; d; d >>= 1) local_max = fmaxf(local_max, __shfl_down(local_max, d, 32));
            if (lane == 0) lds.attn.wave_tmp[wave] = local_max;
            __syncthreads();
            const float peak = fmaxf(fmaxf(lds.attn.wave_tmp[0], lds.attn.wave_tmp[1]),
                                     fmaxf(lds.attn.wave_tmp[2], lds.attn.wave_tmp[3]));

            float local_sum = 0.f;
            for (int j = tid; j < length; j += 128) {
                const float e = expf(lds.attn.scores[j] - peak);
                lds.attn.scores[j] = e;
                local_sum += e;
            }
            for (int d = 16; d; d >>= 1) local_sum += __shfl_down(local_sum, d, 32);
            if (lane == 0) lds.attn.wave_tmp[wave] = local_sum;
            __syncthreads();
            const float inv_total = 1.f / ((lds.attn.wave_tmp[0] + lds.attn.wave_tmp[1]) + (lds.attn.wave_tmp[2] + lds.attn.wave_tmp[3]));
            for (int j = tid; j < length; j += 128) lds.attn.scores[j] *= inv_total;
            __syncthreads();

            const int split = tid >> 6;
            const int dim2 = tid & 63;
            float acc_x = 0.f, acc_y = 0.f;
            for (int j = split; j < hist_len; j += 2) {
                const int slot = (lo + j) & wmask;
                const float w = lds.attn.scores[j];
                const __half2 vh = reinterpret_cast<const __half2*>(ring_v + (size_t(slot) * 4 + g) * 128)[dim2];
                const float2 vf = __half22float2(vh);
                acc_x = fmaf(w, vf.x, acc_x);
                acc_y = fmaf(w, vf.y, acc_y);
            }
            for (int bj = split; bj < 8; bj += 2) {
                const float w = lds.attn.scores[hist_len + bj];
                const float2 vf = reinterpret_cast<const float2*>(bv + (size_t(bj) * 4 + g) * 128)[dim2];
                acc_x = fmaf(w, __half2float(__float2half(vf.x)), acc_x);
                acc_y = fmaf(w, __half2float(__float2half(vf.y)), acc_y);
            }
            lds.attn.v_part[split][dim2] = make_float2(acc_x, acc_y);
            __syncthreads();
            if (tid < 64) {
                const float2 p0 = lds.attn.v_part[0][dim2];
                const float2 p1 = lds.attn.v_part[1][dim2];
                lds.attn.q_lds[2 * dim2] = p0.x + p1.x;
                lds.attn.q_lds[2 * dim2 + 1] = p0.y + p1.y;
            }
            __syncthreads();
            // Fused Stage 6: pack attention output directly from LDS into q8_buf (0 global ctx traffic, -5 barriers).
            {
                const float val = lds.attn.q_lds[tid];
                float amax = fabsf(val);
                amax = fmaxf(amax, __shfl_xor(amax, 16, 32));
                amax = fmaxf(amax, __shfl_xor(amax, 8, 32));
                amax = fmaxf(amax, __shfl_xor(amax, 4, 32));
                amax = fmaxf(amax, __shfl_xor(amax, 2, 32));
                amax = fmaxf(amax, __shfl_xor(amax, 1, 32));
                const float d = amax * (1.0f / 127.0f);
                const float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
                const int qv = max(-127, min(127, __float2int_rn(val * inv_d))) & 0xff;
                const int q1 = __shfl_down(qv, 1, 32);
                const int q2 = __shfl_down(qv, 2, 32);
                const int q3 = __shfl_down(qv, 3, 32);
                DraftQ8Block& dst = desc->q8_buf[size_t(t) * 64 + h * 4 + wave];
                if ((lane & 3) == 0) dst.qs[lane >> 2] = qv | (q1 << 8) | (q2 << 16) | (q3 << 24);
                if (lane == 0) dst.d = d;
            }
        }
        grid_barrier_p30(desc->barrier_state, unsigned(grid_n), gen);

        // Stage 7: attn_output (q8_buf -> tmp)
        mega_mm_cs_q8_m8(desc->layers[l].attn_output, desc->q8_buf, desc->tmp, 64, 2048, wg, tid, grid_n);
        grid_barrier_p30(desc->barrier_state, unsigned(grid_n), gen);

        // Stage 8: attn conv_res_rms (tmp -> x, norm with ffn_norm)
        mega_conv_res_rms_m8(desc->tmp, desc->coeff, desc->layers[l].attn_conv_base, desc->x, desc->norm, desc->layers[l].ffn_norm, lds.rms.waves, eps, wg, tid);
        grid_barrier_p30(desc->barrier_state, unsigned(grid_n), gen);

        // Stage 9: ffn_conv_proj (norm -> coeff)
        mega_conv_proj_m8(desc->layers[l].ffn_conv_proj, desc->norm, desc->coeff, wg, tid);
        grid_barrier_p30(desc->barrier_state, unsigned(grid_n), gen);

        // Stage 10: ffn conv_pack_q8 (norm + coeff -> q8_buf)
        mega_conv_pack_q8(desc->norm, desc->coeff, desc->layers[l].ffn_conv_base, desc->q8_buf, wg, tid);
        grid_barrier_p30(desc->barrier_state, unsigned(grid_n), gen);

        // Stage 11: FFN gate+up+SiLU cs_q8_m8 (q8_buf -> ffn_act, 6144 rows = 1536 tiles)
        {
            const unsigned char* wg_ptr = desc->layers[l].ffn_gate;
            const unsigned char* wu_ptr = desc->layers[l].ffn_up;
            DraftQ8Block* q8_buf = desc->q8_buf;
            float* ffn_act = desc->ffn_act;
            const int j = 2 * (lane & 3);
            for (int tile = wg; tile < 1536; tile += grid_n) {
                const int row = tile * 4 + wave;
                const unsigned char* rg = wg_ptr + size_t(row) * 64 * 34;
                const unsigned char* ru = wu_ptr + size_t(row) * 64 * 34;
                float ag[8] = {}, au[8] = {};
                for (int b = lane >> 2; b < 64; b += 8) {
                    const unsigned char* pg = rg + size_t(b) * 34;
                    const unsigned char* pu = ru + size_t(b) * 34;
                    const unsigned g0 = df_load_u32_a2(pg + 2 + 4 * j);
                    const unsigned g1 = df_load_u32_a2(pg + 6 + 4 * j);
                    const float wdg = df_load_f16_a2(pg);
                    const unsigned u0 = df_load_u32_a2(pu + 2 + 4 * j);
                    const unsigned u1 = df_load_u32_a2(pu + 6 + 4 * j);
                    const float wdu = df_load_f16_a2(pu);
                    #pragma unroll
                    for (int m = 0; m < 8; ++m) {
                        const DraftQ8Block& a = q8_buf[size_t(m) * 64 + b];
                        const int a0 = a.qs[j], a1 = a.qs[j + 1];
                        int dg = __builtin_amdgcn_sudot4(true, g0, true, a0, 0, false);
                        dg = __builtin_amdgcn_sudot4(true, g1, true, a1, dg, false);
                        int du = __builtin_amdgcn_sudot4(true, u0, true, a0, 0, false);
                        du = __builtin_amdgcn_sudot4(true, u1, true, a1, du, false);
                        ag[m] = fmaf(wdg * a.d, float(dg), ag[m]);
                        au[m] = fmaf(wdu * a.d, float(du), au[m]);
                    }
                }
                #pragma unroll
                for (int m = 0; m < 8; ++m) {
                    float g_v = ag[m], u_v = au[m];
                    g_v += __shfl_xor(g_v, 16, 32); u_v += __shfl_xor(u_v, 16, 32);
                    g_v += __shfl_xor(g_v, 8, 32);  u_v += __shfl_xor(u_v, 8, 32);
                    g_v += __shfl_xor(g_v, 4, 32);  u_v += __shfl_xor(u_v, 4, 32);
                    g_v += __shfl_xor(g_v, 2, 32);  u_v += __shfl_xor(u_v, 2, 32);
                    g_v += __shfl_xor(g_v, 1, 32);  u_v += __shfl_xor(u_v, 1, 32);
                    if (!lane) ffn_act[size_t(m) * 6144 + row] = (g_v / (1.0f + expf(-g_v))) * u_v;
                }
            }
        }
        grid_barrier_p30(desc->barrier_state, unsigned(grid_n), gen);

        // Stage 12: pack_q8(ffn_act -> q8_buf, 6144 cols = 384 tiles)
        mega_pack_q8_w(desc->ffn_act, desc->q8_buf, 6144, wg, tid, grid_n);
        grid_barrier_p30(desc->barrier_state, unsigned(grid_n), gen);

        // Stage 13: ffn_down (q8_buf -> tmp, 6144 -> 2048)
        mega_mm_cs_q8_m8(desc->layers[l].ffn_down, desc->q8_buf, desc->tmp, 192, 2048, wg, tid, grid_n);
        grid_barrier_p30(desc->barrier_state, unsigned(grid_n), gen);

        // Stage 14: FFN conv_res_rms (next layer attn_norm OR final output_norm + Q8 pack)
        if (l < 4) {
            mega_conv_res_rms_m8(desc->tmp, desc->coeff, desc->layers[l].ffn_conv_base, desc->x, desc->norm, desc->layers[l + 1].attn_norm, lds.rms.waves, eps, wg, tid);
            grid_barrier_p30(desc->barrier_state, unsigned(grid_n), gen);
        } else {
            // Safe to advance persisted generation counter: all WGs have passed Stage 13 barrier.
            if (wg == 0 && tid == 0) {
                __hip_atomic_store(desc->barrier_state + 1, gen, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
            }
            if (wg < active) {
                const int t = wg + 1;
                float* xt = desc->x + size_t(t) * 2048;
                float* tmp = desc->tmp;
                float* coeff = desc->coeff;
                const float* ffn_cb = desc->layers[4].ffn_conv_base;
                const float* sc = desc->output_norm;
                float sum_sq = 0.f;
                for (int blk4 = 0; blk4 < 16; ++blk4) {
                    const int c = blk4 * 128 + tid;
                    float s = 0.f;
                    for (int j = 0; j < 2; ++j) {
                        const float w = ffn_cb[(2 + j) * 2048 + c] + coeff[((t * 2 + 1) * 2 + j) * 64 + (c >> 5)];
                        s = fmaf(w, tmp[size_t(t - j) * 2048 + c], s);
                    }
                    const float v_new = xt[c] + s;
                    xt[c] = v_new;
                    sum_sq = fmaf(v_new, v_new, sum_sq);
                }
                for (int d = 16; d; d >>= 1) sum_sq += __shfl_down(sum_sq, d, 32);
                if (lane == 0) lds.rms.waves[wave] = sum_sq;
                __syncthreads();
                const float inv = rsqrtf((lds.rms.waves[0] + lds.rms.waves[1] + lds.rms.waves[2] + lds.rms.waves[3]) / 2048.f + eps);
                DraftQ8Block* q8_buf = desc->q8_buf;
                for (int blk4 = 0; blk4 < 16; ++blk4) {
                    const int c = blk4 * 128 + tid;
                    const float val = (xt[c] * inv) * sc[c];
                    xt[c] = val;
                    if (pack_final_q8) {
                        float amax = fabsf(val);
                        amax = fmaxf(amax, __shfl_xor(amax, 16, 32));
                        amax = fmaxf(amax, __shfl_xor(amax, 8, 32));
                        amax = fmaxf(amax, __shfl_xor(amax, 4, 32));
                        amax = fmaxf(amax, __shfl_xor(amax, 2, 32));
                        amax = fmaxf(amax, __shfl_xor(amax, 1, 32));
                        const float d = amax * (1.0f / 127.0f);
                        const float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
                        const int qv = max(-127, min(127, __float2int_rn(val * inv_d))) & 0xff;
                        const int q1 = __shfl_down(qv, 1, 32);
                        const int q2 = __shfl_down(qv, 2, 32);
                        const int q3 = __shfl_down(qv, 3, 32);
                        const int b = blk4 * 4 + wave;
                        DraftQ8Block& dst = q8_buf[size_t(t - 1) * 64 + b];
                        if ((lane & 3) == 0) dst.qs[lane >> 2] = qv | (q1 << 8) | (q2 << 16) | (q3 << 24);
                        if (lane == 0) dst.d = d;
                    }
                }
            }
        }
    }
}
