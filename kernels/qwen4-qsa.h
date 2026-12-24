// Compile the same QSA logic twice. Statically bound calls keep the original ABI.
#ifdef Q4_GRAPH_QSA
#define Q4_QSA(name) graph_##name
#define Q4_START const int* position
#define Q4_POS (*position)
#else
#define Q4_QSA(name) name
#define Q4_START int start
#define Q4_POS start
#endif
// Qwen4 QSA, single sequence. Each completed group of four owns a
// separate pooled key. Keep raw F16 keys so a prefix can end mid-group.
extern "C" __global__ void Q4_QSA(qsa_store)(const float *k, __half *raw, Q4_START) {
    int i=128*blockIdx.x+threadIdx.x;
    raw[Q4_POS*128+i]=__float2half(k[i]);
}

extern "C" __global__ void Q4_QSA(qsa_norm)(float *q, const __half *raw, __half *pool,
        const float *qw, const float *kw, Q4_START, float eps, float base) {
    __shared__ float v[128];
    int p=Q4_POS+blockIdx.y, h=blockIdx.x, d=threadIdx.x;
    bool key=gridDim.x==1 || h==4;
    if(key && (p&3)!=3) return;
    float *query=q+(blockIdx.y*4+h)*128;
    float a;
    if(key){
        p-=3;
        a=0;
        for(int j=0;j<4;j++) a+=__half2float(raw[(p+j)*128+d]);
        a*=0.25f;
    }else a=query[d];
    v[d]=a;
    __syncthreads();
    __shared__ float inv;
    if(d<32){
        const float *r=v+4*d;
        float s=fmaf(r[0],r[0],r[1]*r[1]);
        s=fmaf(r[2],r[2],s);
        s=wave_reduce_sum(fmaf(r[3],r[3],s));
        if(!d) inv=rsqrtf(s/128.f+eps);
    }
    __syncthreads();
    v[d]=(a*inv)*(key?kw:qw)[d];
    __syncthreads();
    float out=v[d];
    if(d<64){
        int j=d&31;
        float angle=float(p)*powf(base,float(j));
        float c=cosf(angle),s=sinf(angle);
        out=d<32?v[j]*c-v[j+32]*s:v[j]*s+v[j+32]*c;
    }
    if(key) pool[(p/4)*128+d]=__float2half(out);
    else query[d]=out;
}

extern "C" __global__ void Q4_QSA(qsa_score)(const float *q,const __half *pool,float *score,Q4_START){
    int t=blockIdx.y,b=blockIdx.x*4+threadIdx.x/32,l=threadIdx.x&31;
    if(b>=(Q4_POS+t+1)/4) return;
    float total=0;
    for(int h=0;h<4;h++){
        float dot=0;
        for(int j=4*l;j<4*l+4;j++)
            dot=fmaf(q[(4*t+h)*128+j],__half2float(pool[b*128+j]),dot);
        total=fmaf(fmaxf(wave_reduce_sum(dot),0.f),1.f/sqrtf(128.f),total);
    }
    if(!l) score[t*1024+b]=total;
}

// HIP ggml top-k uses a bitonic network through 1024 padded columns.
// Equal scores do not swap. At 1024 real pools the extra sentinel
// forces the radix path, whose ties prefer the lower column.
extern "C" __global__ void Q4_QSA(qsa_select)(const float *scores,int *keep,Q4_START){
    __shared__ float s[1024];
    __shared__ int order[1024];
    int t=blockIdx.x,i=threadIdx.x,n=(Q4_POS+t+1)/4;
    if(n<=512) return;
    int cols=((n+64)/64)*64;
    s[i]=i<n?scores[t*1024+i]:-INFINITY;
    order[i]=i;
    keep+=t*1024;
    keep[i]=0;
    __syncthreads();
    for(int k=2;k<=1024;k*=2){
        for(int j=k/2;j;j/=2){
            int r=i^j;
            if(i<r){
                int a=order[i],b=order[r];
                bool swap=a>=cols || (b<cols && s[a]<s[b]);
                if(n==1024 && s[a]==s[b]) swap=a>b;
                if((i&k)?(b>=cols || (a<cols && s[a]>s[b]) || (n==1024 && s[a]==s[b] && a<b)):swap){
                    order[i]=b; order[r]=a;
                }
            }
            __syncthreads();
        }
    }
    if(i<512) keep[order[i]]=1;
}

extern "C" __global__ void Q4_QSA(qsa_mask)(float *buf,const int *keep,Q4_START,int capacity){
    int t=blockIdx.z,n=(Q4_POS+t+1)/4,i=blockIdx.x*blockDim.x+threadIdx.x;
    if(n>512 && i<4*n && !keep[t*1024+i/4])
        buf[(t*gridDim.y+blockIdx.y)*capacity+i]=-INFINITY;
}

#undef Q4_QSA
#undef Q4_START
#undef Q4_POS

#ifndef Q4_GRAPH_QSA
// Parameterized-stride QSA scoring and O(n) Radix Top-512 selection for 4K..32K contexts.
// Outputs compact_idx[t * 512 + 0..511] in strictly ascending pool order with lower-index tie-breaking.
__device__ static __forceinline__ uint32_t qsa_float_to_ordered(float f) {
    uint32_t u = __float_as_uint(f);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

// Phase 3-A: 4-token tiled QSA indexer score with single pool load + register reuse across 4*nt queries.
// Bit-exact (max_abs = 0.0) with single-token qsa_score_stride; cuts pool HBM bandwidth up to 4x.
extern "C" __global__ __launch_bounds__(128) void qsa_score_stride(
        const float* __restrict__ q, const __half* __restrict__ pool,
        float* __restrict__ score, int start, int max_pools, int m) {
    const int t0 = blockIdx.y * 4;
    const int nt = (m - t0) < 4 ? (m - t0) : 4;
    const int b = blockIdx.x * 4 + (threadIdx.x >> 5);
    const int l = threadIdx.x & 31;
    if (nt <= 0 || b >= (start + t0 + nt) / 4) return;
    const __half2* pp = reinterpret_cast<const __half2*>(pool + size_t(b) * 128 + 4 * l);
    const float2 p01 = __half22float2(pp[0]);
    const float2 p23 = __half22float2(pp[1]);
    const float inv_s = 1.f / sqrtf(128.f);
    for (int dt = 0; dt < nt; ++dt) {
        const int t = t0 + dt;
        if (b >= (start + t + 1) / 4) continue;
        float total = 0.f;
        #pragma unroll
        for (int h = 0; h < 4; ++h) {
            const float4 qv = *reinterpret_cast<const float4*>(q + size_t(4 * t + h) * 128 + 4 * l);
            float dot = fmaf(qv.x, p01.x, 0.f);
            dot = fmaf(qv.y, p01.y, dot);
            dot = fmaf(qv.z, p23.x, dot);
            dot = fmaf(qv.w, p23.y, dot);
            total = fmaf(fmaxf(wave_reduce_sum(dot), 0.f), inv_s, total);
        }
        if (!l) score[size_t(t) * max_pools + b] = total;
    }
}

// Phase 3-A: 11-bit top histogram + LDS candidate compaction + 8-way parallel prefix sum.
// Cuts global score scans from 5x to 2x while producing bit-identical Top-512 IEEE-754 indices.
extern "C" __global__ __launch_bounds__(256) void qsa_select_compact(
        const float* __restrict__ scores, int* __restrict__ compact_idx,
        int start, int max_pools) {
    __shared__ uint32_t hist[2048];
    __shared__ uint32_t bits[1024];
    __shared__ uint32_t tie_bits[1024];
    __shared__ uint32_t word_off[1024];
    __shared__ uint16_t cand_idx[2048];
    __shared__ uint32_t cand_key[2048];
    __shared__ uint32_t wave_sum[8];
    __shared__ uint32_t s_prefix;
    __shared__ uint32_t s_mask;
    __shared__ int s_rem;
    __shared__ uint32_t s_cand_cnt;
    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int n = (start + t + 1) / 4;
    if (n <= 512) return;
    const int words = (n + 31) >> 5;
    const float* row = scores + size_t(t) * max_pools;

    for (int i = tid; i < 2048; i += 256) hist[i] = 0u;
    for (int w = tid; w < words; w += 256) {
        bits[w] = 0u;
        tie_bits[w] = 0u;
    }
    __syncthreads();

    // Pass 1 (1st global scan): 11-bit MSB histogram (2048 bins).
    for (int b = tid; b < n; b += 256) {
        const uint32_t key = qsa_float_to_ordered(row[b]);
        atomicAdd(&hist[key >> 21], 1u);
    }
    __syncthreads();

    // Parallel 8-wave reduction over 2048 bins (each wave sums 256 bins).
    uint32_t wsum = 0u;
    const int wbase = wave * 256;
    #pragma unroll
    for (int k = 0; k < 8; ++k) wsum += hist[wbase + k * 32 + lane];
    for (int delta = 16; delta; delta >>= 1) wsum += __shfl_xor(wsum, delta, 32);
    if (!lane) wave_sum[wave] = wsum;
    __syncthreads();

    if (!tid) {
        int rem = 512;
        int w_hit = 0;
        for (int w = 7; w >= 0; --w) {
            const int c = int(wave_sum[w]);
            if (c >= rem) { w_hit = w; break; }
            rem -= c;
        }
        int bin = w_hit * 256 + 255;
        const int lo = w_hit * 256;
        for (; bin > lo; --bin) {
            const int c = int(hist[bin]);
            if (c >= rem) break;
            rem -= c;
        }
        s_rem = rem;
        s_prefix = uint32_t(bin) << 21;
        s_mask = 0xFFE00000u;
        s_cand_cnt = 0u;
    }
    __syncthreads();

    // Pass 2 (2nd and final global scan in fast path): commit > hi_thresh and compact == hi_thresh into LDS.
    const uint32_t hi_thresh = s_prefix >> 21;
    for (int b = tid; b < n; b += 256) {
        const uint32_t key = qsa_float_to_ordered(row[b]);
        const uint32_t hi = key >> 21;
        if (hi > hi_thresh) {
            atomicOr(&bits[b >> 5], 1u << (b & 31));
        } else if (hi == hi_thresh) {
            const uint32_t slot = atomicAdd(&s_cand_cnt, 1u);
            if (slot < 2048u) {
                cand_idx[slot] = uint16_t(b);
                cand_key[slot] = key;
            }
        }
    }
    __syncthreads();

    const uint32_t cand_cnt = s_cand_cnt;
    if (cand_cnt <= 2048u) {
        // Fast path: finish remaining 21 bits (3 x 7-bit passes = 128 bins) 100% inside LDS!
        #pragma unroll
        for (int shift = 14; shift >= 0; shift -= 7) {
            if (tid < 128) hist[tid] = 0u;
            __syncthreads();
            const uint32_t prefix = s_prefix;
            const uint32_t mask = s_mask;
            for (uint32_t i = uint32_t(tid); i < cand_cnt; i += 256u) {
                const uint32_t key = cand_key[i];
                if ((key & mask) == prefix) {
                    atomicAdd(&hist[(key >> shift) & 127u], 1u);
                }
            }
            __syncthreads();
            if (!tid) {
                int rem = s_rem;
                int bin = 127;
                for (; bin > 0; --bin) {
                    const int c = int(hist[bin]);
                    if (c >= rem) break;
                    rem -= c;
                }
                s_rem = rem;
                s_prefix = prefix | (uint32_t(bin) << shift);
                s_mask = mask | (127u << shift);
            }
            __syncthreads();
        }
        const uint32_t thresh = s_prefix;
        const int tie_need = s_rem;
        for (uint32_t i = uint32_t(tid); i < cand_cnt; i += 256u) {
            const uint32_t key = cand_key[i];
            const int b = int(cand_idx[i]);
            if (key > thresh) {
                atomicOr(&bits[b >> 5], 1u << (b & 31));
            } else if (tie_need > 0 && key == thresh) {
                atomicOr(&tie_bits[b >> 5], 1u << (b & 31));
            }
        }
    } else {
        // Exact global fallback for degenerate buckets with >2048 elements sharing top 11 bits.
        #pragma unroll
        for (int shift = 14; shift >= 0; shift -= 7) {
            if (tid < 128) hist[tid] = 0u;
            __syncthreads();
            const uint32_t prefix = s_prefix;
            const uint32_t mask = s_mask;
            for (int b = tid; b < n; b += 256) {
                const uint32_t key = qsa_float_to_ordered(row[b]);
                if ((key & mask) == prefix) {
                    atomicAdd(&hist[(key >> shift) & 127u], 1u);
                }
            }
            __syncthreads();
            if (!tid) {
                int rem = s_rem;
                int bin = 127;
                for (; bin > 0; --bin) {
                    const int c = int(hist[bin]);
                    if (c >= rem) break;
                    rem -= c;
                }
                s_rem = rem;
                s_prefix = prefix | (uint32_t(bin) << shift);
                s_mask = mask | (127u << shift);
            }
            __syncthreads();
        }
        const uint32_t thresh = s_prefix;
        const int tie_need = s_rem;
        for (int b = tid; b < n; b += 256) {
            const uint32_t key = qsa_float_to_ordered(row[b]);
            if ((key >> 21) == hi_thresh) {
                if (key > thresh) {
                    atomicOr(&bits[b >> 5], 1u << (b & 31));
                } else if (tie_need > 0 && key == thresh) {
                    atomicOr(&tie_bits[b >> 5], 1u << (b & 31));
                }
            }
        }
    }
    __syncthreads();

    const int tie_need = s_rem;
    if (!tid && tie_need > 0) {
        int rem = tie_need;
        for (int w = 0; w < words && rem > 0; ++w) {
            uint32_t m = tie_bits[w];
            if (!m) continue;
            const int c = __popc(m);
            if (c <= rem) {
                bits[w] |= m;
                rem -= c;
            } else {
                while (rem > 0 && m) {
                    const uint32_t lsb = m & (~m + 1u);
                    bits[w] |= lsb;
                    m ^= lsb;
                    --rem;
                }
            }
        }
    }
    __syncthreads();

    // 8-way parallel prefix sum over up to 1024 bitset words (covers up to 32768 pools = 131072 tokens).
    for (int w = tid; w < words; w += 256) word_off[w] = __popc(bits[w]);
    __syncthreads();
    const int chunk = (words + 7) >> 3;
    if (tid < 8) {
        const int s = tid * chunk;
        const int e = (s + chunk) < words ? (s + chunk) : words;
        uint32_t acc = 0u;
        for (int w = s; w < e; ++w) acc += word_off[w];
        wave_sum[tid] = acc;
    }
    __syncthreads();
    if (!tid) {
        uint32_t acc = 0u;
        for (int i = 0; i < 8; ++i) {
            const uint32_t c = wave_sum[i];
            wave_sum[i] = acc;
            acc += c;
        }
    }
    __syncthreads();
    if (tid < 8) {
        const int s = tid * chunk;
        const int e = (s + chunk) < words ? (s + chunk) : words;
        uint32_t acc = wave_sum[tid];
        for (int w = s; w < e; ++w) {
            const uint32_t c = word_off[w];
            word_off[w] = acc;
            acc += c;
        }
    }
    __syncthreads();

    int* out = compact_idx + size_t(t) * 512;
    for (int w = tid; w < words; w += 256) {
        uint32_t m = bits[w];
        uint32_t dst = word_off[w];
        while (m) {
            const int bit = __ffs(m) - 1;
            out[dst++] = (w << 5) + bit;
            m &= (m - 1u);
        }
    }
}

__device__ static __forceinline__ int qsa_compact_key(
        int idx, int n, const int* __restrict__ compact_row) {
    if (n <= 2051) return idx;
    return idx < 2048 ? (compact_row[idx >> 2] * 4 + (idx & 3)) : ((n & ~3) + (idx - 2048));
}

// Compact Sparse GQA: 4 query heads share each K/V load; score buffer stride is fixed at 2056 floats.
// Launch with gridDim.y = heads / 4 (4 for Qwen4 heads=16, kv_heads=2).
extern "C" __global__ __launch_bounds__(128) void qsa_gqa_scores_compact(
        const float* __restrict__ q, const __half* __restrict__ k,
        const int* __restrict__ pos, float* __restrict__ scores,
        const int* __restrict__ compact_idx, int kv_heads, int dim, float scale) {
    const int tok = blockIdx.z;
    const int h0 = blockIdx.y * 4;
    const int heads = gridDim.y * 4;
    const int n = pos[tok] + 1;
    const int active = n <= 2051 ? n : (2048 + (n & 3));
    const int first = blockIdx.x * 4 + (threadIdx.x >> 5);
    if (first >= active) return;
    const int lane = threadIdx.x & 31;
    const int kv = h0 / (heads / kv_heads);
    const int gh0 = tok * heads + h0;
    const int* crow = compact_idx + size_t(tok) * 512;
    const float2* q2 = reinterpret_cast<const float2*>(q);
    float2 query[4][4];
    #pragma unroll
    for (int hh = 0; hh < 4; ++hh) {
        #pragma unroll
        for (int i = 0; i < 4; ++i)
            query[hh][i] = q2[size_t(gh0 + hh) * 128 + i * 32 + lane];
    }
    for (int idx = first; idx < active; idx += gridDim.x * 4) {
        const int kp = qsa_compact_key(idx, n, crow);
        const __half2* kp_ptr = reinterpret_cast<const __half2*>(k) + (size_t(kp) * kv_heads + kv) * 128;
        float2 kv2[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) kv2[i] = __half22float2(kp_ptr[i * 32 + lane]);
        #pragma unroll
        for (int hh = 0; hh < 4; ++hh) {
            float v[4];
            #pragma unroll
            for (int i = 0; i < 4; ++i)
                v[i] = fmaf(query[hh][i].y, kv2[i].y, query[hh][i].x * kv2[i].x);
            #pragma unroll
            for (int delta = 16; delta; delta >>= 1) {
                #pragma unroll
                for (int i = 0; i < 4; ++i) v[i] += __shfl_xor(v[i], delta, 32);
            }
            if (!lane) scores[size_t(gh0 + hh) * 2056 + idx] = ((v[0] + v[2]) + (v[1] + v[3])) * scale;
        }
    }
}

extern "C" __global__ __launch_bounds__(256) void qsa_gqa_probs_compact(
        float* __restrict__ buf, const int* __restrict__ pos) {
    __shared__ float shared[32];
    const int tok = blockIdx.z;
    const int h = blockIdx.x;
    const int heads = gridDim.x;
    const int d = threadIdx.x;
    const int lane = d & 31;
    const int n = pos[tok] + 1;
    const int active = n <= 2051 ? n : (2048 + (n & 3));
    float* scores = buf + size_t(tok * heads + h) * 2056;
    float peak = -INFINITY;
    for (int i = d; i < active; i += 256) peak = fmaxf(peak, scores[i]);
    for (int mask = 16; mask; mask >>= 1) peak = fmaxf(peak, __shfl_xor(peak, mask, 32));
    if (!lane) shared[d >> 5] = peak;
    __syncthreads();
    peak = lane < 8 ? shared[lane] : -INFINITY;
    for (int mask = 16; mask; mask >>= 1) peak = fmaxf(peak, __shfl_xor(peak, mask, 32));
    __syncthreads();

    float sum = 0.f;
    for (int i = d; i < active; i += 256) {
        const float e = expf(scores[i] - peak);
        scores[i] = e;
        sum += e;
    }
    sum = wave_reduce_sum(sum);
    if (!lane) shared[d >> 5] = sum;
    __syncthreads();
    const float inv = 1.f / wave_reduce_sum(lane < 8 ? shared[lane] : 0.f);
    for (int i = d; i < active; i += 256) scores[i] *= inv;
}

extern "C" __global__ __launch_bounds__(256) void qsa_gqa_values_compact(
        const float* __restrict__ probs, const float* __restrict__ gate,
        const __half* __restrict__ v, const int* __restrict__ pos,
        const int* __restrict__ compact_idx, Q8ActBlock* __restrict__ output,
        int kv_heads, int dim) {
    __shared__ float row[32];
    const int tok = blockIdx.z;
    const int h0 = blockIdx.y * 4;
    const int heads = gridDim.y * 4;
    const int d = threadIdx.x;
    const int lane = d & 31;
    const int j = 4 * (d >> 5);
    const int first = blockIdx.x * 32 + j;
    const int kv = h0 / (heads / kv_heads);
    const int gh0 = tok * heads + h0;
    const int n = pos[tok] + 1;
    const int active = n <= 2051 ? n : (2048 + (n & 3));
    const float* p0 = probs + size_t(gh0) * 2056;
    const int* crow = compact_idx + size_t(tok) * 512;
    float acc[4][4];
    #pragma unroll
    for (int hh = 0; hh < 4; ++hh)
        #pragma unroll
        for (int r = 0; r < 4; ++r) acc[hh][r] = 0.f;
    for (int idx = lane; idx < active; idx += 32) {
        const int kp = qsa_compact_key(idx, n, crow);
        const __half2* vp2 = reinterpret_cast<const __half2*>(v + (size_t(kp) * kv_heads + kv) * dim + first);
        const float2 v01 = __half22float2(vp2[0]);
        const float2 v23 = __half22float2(vp2[1]);
        #pragma unroll
        for (int hh = 0; hh < 4; ++hh) {
            const float prob = p0[size_t(hh) * 2056 + idx];
            acc[hh][0] = fmaf(prob, v01.x, acc[hh][0]);
            acc[hh][1] = fmaf(prob, v01.y, acc[hh][1]);
            acc[hh][2] = fmaf(prob, v23.x, acc[hh][2]);
            acc[hh][3] = fmaf(prob, v23.y, acc[hh][3]);
        }
    }
    #pragma unroll
    for (int hh = 0; hh < 4; ++hh) {
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            const float s = wave_reduce_sum(acc[hh][r]);
            if (!lane) row[j + r] = s * sigmoid_f32(gate[size_t(gh0 + hh) * dim + first + r]);
        }
        __syncthreads();
        pack_gqa_head(row, output, size_t(gh0 + hh) * gridDim.x + blockIdx.x, d, 32);
        __syncthreads();
    }
}

#if defined(__gfx1100__)
using QsaFrag = _Float16 __attribute__((ext_vector_type(16)));
using QsaAcc = float __attribute__((ext_vector_type(8)));

// Phase C: RDNA3 FP16 WMMA 8-head KV-sharing compact GQA scores.
// Grid: (ceil(min(pos+m,2051)/64), kv_heads=2, z=m), Block: 128 (4 waves x 16 keys).
extern "C" __global__ __launch_bounds__(128) void qsa_gqa_scores_wmma(
        const float* __restrict__ q, const __half* __restrict__ k,
        const int* __restrict__ pos, float* __restrict__ scores,
        const int* __restrict__ compact_idx, int kv_heads, int dim, float scale) {
    const int tok = blockIdx.z;
    const int kv = blockIdx.y;
    const int h0 = kv * 8;
    const int wave = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int r = lane & 15;
    const int n = pos[tok] + 1;
    const int active = n <= 2051 ? n : (2048 + (n & 3));
    const int base = (blockIdx.x * 4 + wave) * 16;
    if (base >= active) return;
    const int* crow = compact_idx + size_t(tok) * 512;
    const int kp = (base + r < active) ? qsa_compact_key(base + r, n, crow) : -1;
    const float* qrow = (r < 8) ? (q + size_t(tok * 16 + h0 + r) * 256) : nullptr;
    const __half* krow = (kp >= 0) ? (k + (size_t(kp) * kv_heads + kv) * 256) : nullptr;
    QsaAcc acc = {};
    for (int d0 = 0; d0 < 256; d0 += 16) {
        QsaFrag af = {};
        if (qrow) {
            #pragma unroll
            for (int j = 0; j < 16; ++j) af[j] = _Float16(qrow[d0 + j]);
        }
        QsaFrag bf = {};
        if (krow) {
            const uint4* kp4 = reinterpret_cast<const uint4*>(krow + d0);
            uint4* bp4 = reinterpret_cast<uint4*>(&bf);
            bp4[0] = kp4[0];
            bp4[1] = kp4[1];
        }
        acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af, bf, acc);
    }
    if (base + r < active) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int hh = 2 * i + (lane >> 4);
            scores[size_t(tok * 16 + h0 + hh) * 2056 + base + r] = acc[i] * scale;
        }
    }
}

// Phase C: RDNA3 FP16 WMMA 8-head KV-sharing compact GQA values.
// Grid: (8, kv_heads=2, z=m), Block: 128 (4 waves split K, register-shfl kp, zero inner-loop barriers).
extern "C" __global__ __launch_bounds__(128) void qsa_gqa_values_wmma(
        const float* __restrict__ probs, const float* __restrict__ gate,
        const __half* __restrict__ v, const int* __restrict__ pos,
        const int* __restrict__ compact_idx, Q8ActBlock* __restrict__ output,
        int kv_heads, int dim) {
    __shared__ float s_out[4][8][32];
    __shared__ float row[32];
    const int tok = blockIdx.z;
    const int kv = blockIdx.y;
    const int h0 = kv * 8;
    const int first = blockIdx.x * 32;
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int r = lane & 15;
    const int n = pos[tok] + 1;
    const int active = n <= 2051 ? n : (2048 + (n & 3));
    const float* prow = (r < 8) ? (probs + size_t(tok * 16 + h0 + r) * 2056) : nullptr;
    const int* crow = compact_idx + size_t(tok) * 512;
    QsaAcc acc0 = {}, acc1 = {};
    for (int base = wave * 16; base < active; base += 64) {
        const int kp_lane = (base + r < active) ? qsa_compact_key(base + r, n, crow) : -1;
        QsaFrag af = {};
        if (prow) {
            #pragma unroll
            for (int kk = 0; kk < 16; ++kk) {
                af[kk] = (base + kk < active) ? _Float16(prow[base + kk]) : _Float16(0.f);
            }
        }
        QsaFrag bf0 = {}, bf1 = {};
        #pragma unroll
        for (int kk = 0; kk < 16; ++kk) {
            const int kp = __shfl(kp_lane, kk, 32);
            if (kp >= 0) {
                const _Float16* vp = reinterpret_cast<const _Float16*>(v + (size_t(kp) * kv_heads + kv) * dim + first);
                bf0[kk] = vp[r];
                bf1[kk] = vp[16 + r];
            }
        }
        acc0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af, bf0, acc0);
        acc1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af, bf1, acc1);
    }
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int hh = 2 * i + (lane >> 4);
        s_out[wave][hh][r] = acc0[i];
        s_out[wave][hh][16 + r] = acc1[i];
    }
    __syncthreads();
    #pragma unroll
    for (int hh = 0; hh < 8; ++hh) {
        if (tid < 32) {
            const float s = (s_out[0][hh][tid] + s_out[1][hh][tid]) + (s_out[2][hh][tid] + s_out[3][hh][tid]);
            row[tid] = s * sigmoid_f32(gate[size_t(tok * 16 + h0 + hh) * dim + first + tid]);
        }
        __syncthreads();
        pack_gqa_head(row, output, size_t(tok * 16 + h0 + hh) * gridDim.x + blockIdx.x, tid, 32);
        __syncthreads();
    }
}

// Phase 5-3: Coalesced 128-bit uint4 LDS-tiled FP16 WMMA 8-head KV-sharing compact GQA values.
// Replaces 32 scalar 2B loads/lane with 2 coalesced 16B loads/lane (8x wider memory bursts).
extern "C" __global__ __launch_bounds__(128) void qsa_gqa_values_wmma_v2(
        const float* __restrict__ probs, const float* __restrict__ gate,
        const __half* __restrict__ v, const int* __restrict__ pos,
        const int* __restrict__ compact_idx, Q8ActBlock* __restrict__ output,
        int kv_heads, int dim) {
    __shared__ _Float16 s_v[4][16][36];
    __shared__ int s_kp[4][16];
    __shared__ float s_out[4][8][32];
    __shared__ float row[32];
    const int tok = blockIdx.z;
    const int kv = blockIdx.y;
    const int h0 = kv * 8;
    const int first = blockIdx.x * 32;
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int r = lane & 15;
    const int n = pos[tok] + 1;
    const int active = n <= 2051 ? n : (2048 + (n & 3));
    const float* prow = (r < 8) ? (probs + size_t(tok * 16 + h0 + r) * 2056) : nullptr;
    const int* crow = compact_idx + size_t(tok) * 512;
    QsaAcc acc0 = {}, acc1 = {};
    const int ld_d8 = (lane & 3) * 8;
    const int ld_k0 = lane >> 2;
    for (int base = wave * 16; base < active; base += 64) {
        if (lane < 16) {
            s_kp[wave][lane] = (base + lane < active) ? qsa_compact_key(base + lane, n, crow) : -1;
        }
        __builtin_amdgcn_wave_barrier();
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int kk = p * 8 + ld_k0;
            const int kp = s_kp[wave][kk];
            uint4 v4 = uint4{0, 0, 0, 0};
            if (kp >= 0) {
                v4 = *reinterpret_cast<const uint4*>(v + (size_t(kp) * kv_heads + kv) * dim + first + ld_d8);
            }
            *reinterpret_cast<uint4*>(&s_v[wave][kk][ld_d8]) = v4;
        }
        QsaFrag af = {};
        if (prow) {
            #pragma unroll
            for (int kk = 0; kk < 16; ++kk) {
                af[kk] = (base + kk < active) ? _Float16(prow[base + kk]) : _Float16(0.f);
            }
        }
        __builtin_amdgcn_wave_barrier();
        QsaFrag bf0, bf1;
        #pragma unroll
        for (int kk = 0; kk < 16; ++kk) {
            bf0[kk] = s_v[wave][kk][r];
            bf1[kk] = s_v[wave][kk][16 + r];
        }
        acc0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af, bf0, acc0);
        acc1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af, bf1, acc1);
        __builtin_amdgcn_wave_barrier();
    }
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int hh = 2 * i + (lane >> 4);
        s_out[wave][hh][r] = acc0[i];
        s_out[wave][hh][16 + r] = acc1[i];
    }
    __syncthreads();
    #pragma unroll
    for (int hh = 0; hh < 8; ++hh) {
        if (tid < 32) {
            const float s = (s_out[0][hh][tid] + s_out[1][hh][tid]) + (s_out[2][hh][tid] + s_out[3][hh][tid]);
            row[tid] = s * sigmoid_f32(gate[size_t(tok * 16 + h0 + hh) * dim + first + tid]);
        }
        __syncthreads();
        pack_gqa_head(row, output, size_t(tok * 16 + h0 + hh) * gridDim.x + blockIdx.x, tid, 32);
        __syncthreads();
    }
}

// Phase 3-B: 1-pass Fused RDNA3 FP16 WMMA FlashAttention-2 (8 heads sharing KV, zero score VRAM traffic).
// Grid: (1, kv_heads=2, z=m), Block: 256 (8 waves x 32 dims = full 256 head_dim).
extern "C" __global__ __launch_bounds__(256) void qsa_gqa_flash_wmma(
        const float* __restrict__ q, const float* __restrict__ gate,
        const __half* __restrict__ k, const __half* __restrict__ v,
        const int* __restrict__ pos, const int* __restrict__ compact_idx,
        Q8ActBlock* __restrict__ output, int kv_heads, int dim, float scale) {
    __shared__ _Float16 s_q[8][256];
    __shared__ _Float16 s_k[16][256];
    __shared__ float s_qk[8][8][16];
    __shared__ float s_m[8];
    __shared__ float s_l[8];
    __shared__ float s_alpha[8];
    __shared__ _Float16 s_p[8][16];
    __shared__ int s_kp[16];
    __shared__ float s_row[8][32];

    const int tok = blockIdx.z;
    const int kv = blockIdx.y;
    const int h0 = kv * 8;
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int r = lane & 15;
    const int hi = lane >> 4;
    const int n = pos[tok] + 1;
    const int active = n <= 2051 ? n : (2048 + (n & 3));
    const int* crow = compact_idx + size_t(tok) * 512;

    // Load Q[8, 256] into LDS once.
    for (int idx = tid; idx < 8 * 256; idx += 256) {
        const int hh = idx >> 8;
        const int dd = idx & 255;
        s_q[hh][dd] = _Float16(q[size_t(tok * 16 + h0 + hh) * 256 + dd]);
    }
    if (tid < 8) { s_m[tid] = -INFINITY; s_l[tid] = 0.f; }
    __syncthreads();

    QsaAcc acc0 = {}, acc1 = {};
    const int first = wave * 32;
    const int k_row = tid >> 4;
    const int k_d0 = (tid & 15) * 16;

    for (int base = 0; base < active; base += 16) {
        if (tid < 16) {
            s_kp[tid] = (base + tid < active) ? qsa_compact_key(base + tid, n, crow) : -1;
        }
        __syncthreads();
        {
            const int kp = s_kp[k_row];
            uint4* dst4 = reinterpret_cast<uint4*>(&s_k[k_row][k_d0]);
            if (kp >= 0) {
                const uint4* src4 = reinterpret_cast<const uint4*>(k + (size_t(kp) * kv_heads + kv) * 256 + k_d0);
                dst4[0] = src4[0];
                dst4[1] = src4[1];
            } else {
                dst4[0] = uint4{0, 0, 0, 0};
                dst4[1] = uint4{0, 0, 0, 0};
            }
        }
        __syncthreads();

        // Each wave computes 32 dims of QK^T (2 WMMA ops).
        QsaAcc qk = {};
        #pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
            const int d0 = first + sub * 16;
            QsaFrag af = {}, bf = {};
            if (r < 8) {
                const uint4* qp4 = reinterpret_cast<const uint4*>(&s_q[r][d0]);
                uint4* ap4 = reinterpret_cast<uint4*>(&af);
                ap4[0] = qp4[0]; ap4[1] = qp4[1];
            }
            {
                const uint4* kp4 = reinterpret_cast<const uint4*>(&s_k[r][d0]);
                uint4* bp4 = reinterpret_cast<uint4*>(&bf);
                bp4[0] = kp4[0]; bp4[1] = kp4[1];
            }
            qk = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af, bf, qk);
        }
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            s_qk[wave][2 * i + hi][r] = qk[i];
        }
        __syncthreads();

        // Online softmax across 8 heads (threads 0..7).
        if (tid < 8) {
            float sc[16];
            float m_blk = -INFINITY;
            #pragma unroll
            for (int kk = 0; kk < 16; ++kk) {
                if (base + kk < active) {
                    float s = ((s_qk[0][tid][kk] + s_qk[1][tid][kk]) + (s_qk[2][tid][kk] + s_qk[3][tid][kk]))
                            + ((s_qk[4][tid][kk] + s_qk[5][tid][kk]) + (s_qk[6][tid][kk] + s_qk[7][tid][kk]));
                    s *= scale;
                    sc[kk] = s;
                    m_blk = fmaxf(m_blk, s);
                } else {
                    sc[kk] = -INFINITY;
                }
            }
            const float m_old = s_m[tid];
            const float m_new = fmaxf(m_old, m_blk);
            const float alpha = (m_old == -INFINITY) ? 0.f : expf(m_old - m_new);
            float l_new = s_l[tid] * alpha;
            #pragma unroll
            for (int kk = 0; kk < 16; ++kk) {
                const float e = (base + kk < active) ? expf(sc[kk] - m_new) : 0.f;
                s_p[tid][kk] = _Float16(e);
                l_new += e;
            }
            s_m[tid] = m_new;
            s_l[tid] = l_new;
            s_alpha[tid] = alpha;
        }
        __syncthreads();

        // Rescale accumulators and run PV (2 WMMA ops per wave = 32 dims).
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float a = s_alpha[2 * i + hi];
            acc0[i] *= a;
            acc1[i] *= a;
        }
        QsaFrag pf = {};
        if (r < 8) {
            const uint4* pp4 = reinterpret_cast<const uint4*>(&s_p[r][0]);
            uint4* ap4 = reinterpret_cast<uint4*>(&pf);
            ap4[0] = pp4[0]; ap4[1] = pp4[1];
        }
        QsaFrag vf0 = {}, vf1 = {};
        #pragma unroll
        for (int kk = 0; kk < 16; ++kk) {
            const int kp = s_kp[kk];
            if (kp >= 0) {
                const _Float16* vp = reinterpret_cast<const _Float16*>(v + (size_t(kp) * kv_heads + kv) * dim + first);
                vf0[kk] = vp[r];
                vf1[kk] = vp[16 + r];
            }
        }
        acc0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(pf, vf0, acc0);
        acc1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(pf, vf1, acc1);
        __syncthreads();
    }

    // Finalize: normalize by 1/l, apply sigmoid(gate), and pack 32 dims per wave.
    #pragma unroll
    for (int hh = 0; hh < 8; ++hh) {
        const float inv_l = 1.f / s_l[hh];
        const int i = hh >> 1;
        if ((hh & 1) == hi) {
            s_row[wave][r] = acc0[i] * inv_l * sigmoid_f32(gate[size_t(tok * 16 + h0 + hh) * dim + first + r]);
            s_row[wave][16 + r] = acc1[i] * inv_l * sigmoid_f32(gate[size_t(tok * 16 + h0 + hh) * dim + first + 16 + r]);
        }
        __syncthreads();
        pack_gqa_head(s_row[wave], output, size_t(tok * 16 + h0 + hh) * 8 + wave, lane, 32);
        __syncthreads();
    }
}

// Phase 9-2: Split-KV Fused RDNA3 FP16 WMMA Sparse FlashAttention-2 (32-key tiles,
// 256-thread wave-parallel online softmax, coalesced uint4 K/V LDS staging, 0 B extra VRAM).
// Grid: (split_k, kv_heads=2, m), Block: 256 (8 waves x 32 dims = 256 head_dim).
extern "C" __global__ __launch_bounds__(256) void qsa_gqa_flash_splitk(
        const float* __restrict__ q, const __half* __restrict__ k,
        const __half* __restrict__ v, const int* __restrict__ pos,
        const int* __restrict__ compact_idx, float* __restrict__ scratch,
        int kv_heads, int dim, float scale, int split_k) {
    __shared__ _Float16 s_q[8][256];
    __shared__ _Float16 s_kv[32][264];
    __shared__ float s_qk[8][8][32];
    __shared__ float s_m[8];
    __shared__ float s_l[8];
    __shared__ float s_alpha[8];
    __shared__ _Float16 s_p[8][32];
    __shared__ int s_kp[32];

    const int sp = blockIdx.x;
    const int kv = blockIdx.y;
    const int tok = blockIdx.z;
    const int h0 = kv * 8;
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int r = lane & 15;
    const int hi = lane >> 4;
    const int n = pos[tok] + 1;
    const int active = n <= 2051 ? n : (2048 + (n & 3));
    const int total_tiles = (active + 31) >> 5;
    const int t_per_sp = (total_tiles + split_k - 1) / split_k;
    const int tile_begin = sp * t_per_sp;
    const int tile_end = (tile_begin + t_per_sp) < total_tiles ? (tile_begin + t_per_sp) : total_tiles;
    float* dst = scratch + ((size_t(tok) * kv_heads + kv) * split_k + sp) * 2064;

    if (tile_begin >= tile_end) {
        if (tid < 8) {
            dst[2048 + tid] = -INFINITY;
            dst[2056 + tid] = 0.f;
        }
        return;
    }

    // Load Q[8, 256] once with coalesced float4 bursts.
    for (int idx = tid; idx < 8 * 64; idx += 256) {
        const int hh = idx >> 6;
        const int d4 = (idx & 63) * 4;
        const float4 qv = *reinterpret_cast<const float4*>(q + size_t(tok * 16 + h0 + hh) * 256 + d4);
        s_q[hh][d4 + 0] = _Float16(qv.x);
        s_q[hh][d4 + 1] = _Float16(qv.y);
        s_q[hh][d4 + 2] = _Float16(qv.z);
        s_q[hh][d4 + 3] = _Float16(qv.w);
    }
    if (tid < 8) { s_m[tid] = -INFINITY; s_l[tid] = 0.f; }
    __syncthreads();

    const int* crow = compact_idx + size_t(tok) * 512;
    const int first = wave * 32;
    const int kv_d8 = (tid & 31) * 8;
    const int kv_r0 = tid >> 5;

    // Preload Q fragments for this wave's 32 dims (reused across all tiles!).
    QsaFrag qf0 = {}, qf1 = {};
    if (r < 8) {
        const uint4* qp0 = reinterpret_cast<const uint4*>(&s_q[r][first]);
        const uint4* qp1 = reinterpret_cast<const uint4*>(&s_q[r][first + 16]);
        uint4* a0 = reinterpret_cast<uint4*>(&qf0);
        uint4* a1 = reinterpret_cast<uint4*>(&qf1);
        a0[0] = qp0[0]; a0[1] = qp0[1];
        a1[0] = qp1[0]; a1[1] = qp1[1];
    }

    QsaAcc acc0 = {}, acc1 = {};
    for (int tile = tile_begin; tile < tile_end; ++tile) {
        const int base = tile * 32;
        if (tid < 32) {
            s_kp[tid] = (base + tid < active) ? qsa_compact_key(base + tid, n, crow) : -1;
        }
        __syncthreads();
        // Coalesced 128-bit load of K[32, 256] into s_kv[32][264].
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int kr = p * 8 + kv_r0;
            const int kp = s_kp[kr];
            uint4 v4 = uint4{0, 0, 0, 0};
            if (kp >= 0) {
                v4 = *reinterpret_cast<const uint4*>(k + (size_t(kp) * kv_heads + kv) * 256 + kv_d8);
            }
            *reinterpret_cast<uint4*>(&s_kv[kr][kv_d8]) = v4;
        }
        __syncthreads();

        // QK^T partial (32 dims per wave x 32 keys = 4 WMMAs).
        #pragma unroll
        for (int kb = 0; kb < 2; ++kb) {
            QsaFrag kf0, kf1;
            const uint4* kp0 = reinterpret_cast<const uint4*>(&s_kv[kb * 16 + r][first]);
            const uint4* kp1 = reinterpret_cast<const uint4*>(&s_kv[kb * 16 + r][first + 16]);
            uint4* b0 = reinterpret_cast<uint4*>(&kf0);
            uint4* b1 = reinterpret_cast<uint4*>(&kf1);
            b0[0] = kp0[0]; b0[1] = kp0[1];
            b1[0] = kp1[0]; b1[1] = kp1[1];
            QsaAcc qk = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(qf0, kf0, QsaAcc{});
            qk = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(qf1, kf1, qk);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                s_qk[wave][2 * i + hi][kb * 16 + r] = qk[i];
            }
        }
        __syncthreads();

        // 256-thread wave-parallel online softmax (1 wave = 1 head, 32 lanes = 32 keys)
        // overlapped with coalesced V[32, 256] load into s_kv (K is no longer needed).
        {
            const float s = (base + lane < active)
                ? (((s_qk[0][wave][lane] + s_qk[1][wave][lane]) + (s_qk[2][wave][lane] + s_qk[3][wave][lane]))
                 + ((s_qk[4][wave][lane] + s_qk[5][wave][lane]) + (s_qk[6][wave][lane] + s_qk[7][wave][lane]))) * scale
                : -INFINITY;
            float m_blk = s;
            #pragma unroll
            for (int off = 16; off >= 1; off >>= 1) m_blk = fmaxf(m_blk, __shfl_xor(m_blk, off, 32));
            const float m_old = s_m[wave];
            const float m_new = fmaxf(m_old, m_blk);
            const float alpha = (m_old == -INFINITY) ? 0.f : expf(m_old - m_new);
            const float e = (base + lane < active) ? expf(s - m_new) : 0.f;
            const float l_blk = wave_reduce_sum(e);
            s_p[wave][lane] = _Float16(e);
            if (lane == 0) {
                s_m[wave] = m_new;
                s_l[wave] = s_l[wave] * alpha + l_blk;
                s_alpha[wave] = alpha;
            }
        }
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int kr = p * 8 + kv_r0;
            const int kp = s_kp[kr];
            uint4 v4 = uint4{0, 0, 0, 0};
            if (kp >= 0) {
                v4 = *reinterpret_cast<const uint4*>(v + (size_t(kp) * kv_heads + kv) * 256 + kv_d8);
            }
            *reinterpret_cast<uint4*>(&s_kv[kr][kv_d8]) = v4;
        }
        __syncthreads();

        // Rescale accumulators and run PV (4 WMMAs per wave).
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float a = s_alpha[2 * i + hi];
            acc0[i] *= a;
            acc1[i] *= a;
        }
        #pragma unroll
        for (int kb = 0; kb < 2; ++kb) {
            QsaFrag pf = {};
            if (r < 8) {
                const uint4* pp = reinterpret_cast<const uint4*>(&s_p[r][kb * 16]);
                uint4* ap = reinterpret_cast<uint4*>(&pf);
                ap[0] = pp[0]; ap[1] = pp[1];
            }
            QsaFrag vf0, vf1;
            #pragma unroll
            for (int kk = 0; kk < 16; ++kk) {
                vf0[kk] = s_kv[kb * 16 + kk][first + r];
                vf1[kk] = s_kv[kb * 16 + kk][first + 16 + r];
            }
            acc0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(pf, vf0, acc0);
            acc1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(pf, vf1, acc1);
        }
        __syncthreads();
    }

    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int hh = 2 * i + hi;
        dst[hh * 256 + first + r] = acc0[i];
        dst[hh * 256 + first + 16 + r] = acc1[i];
    }
    if (tid < 8) {
        dst[2048 + tid] = s_m[tid];
        dst[2056 + tid] = s_l[tid];
    }
}

// Phase 9-2: Combine Split-KV partials with exact log-sum-exp, gate, and wave-parallel Q8_1 pack.
// Grid: (8, kv_heads=2, m), Block: 256 (8 waves = 8 heads, 32 lanes = 32 dims).
extern "C" __global__ __launch_bounds__(256) void qsa_gqa_flash_reduce(
        const float* __restrict__ scratch, const float* __restrict__ gate,
        Q8ActBlock* __restrict__ output, int kv_heads, int dim, int split_k) {
    __shared__ float s_row[8][32];
    const int d_blk = blockIdx.x;
    const int kv = blockIdx.y;
    const int tok = blockIdx.z;
    const int hh = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int dd = d_blk * 32 + lane;
    const int gh = tok * (kv_heads * 8) + kv * 8 + hh;
    const size_t base_slot = (size_t(tok) * kv_heads + kv) * split_k;

    float m_max = -INFINITY;
    for (int sp = 0; sp < split_k; ++sp) {
        m_max = fmaxf(m_max, scratch[(base_slot + sp) * 2064 + 2048 + hh]);
    }
    float l_tot = 0.f;
    float acc = 0.f;
    for (int sp = 0; sp < split_k; ++sp) {
        const float* src = scratch + (base_slot + sp) * 2064;
        const float mp = src[2048 + hh];
        if (mp > -INFINITY) {
            const float w = expf(mp - m_max);
            l_tot += src[2056 + hh] * w;
            acc = fmaf(src[hh * 256 + dd], w, acc);
        }
    }
    s_row[hh][lane] = (l_tot > 0.f ? (acc / l_tot) : 0.f) * sigmoid_f32(gate[size_t(gh) * dim + dd]);
    __builtin_amdgcn_wave_barrier();
    pack_gqa_head(s_row[hh], output, size_t(gh) * (dim >> 5) + d_blk, lane, 32);
}

// Phase 6-A2: FP16 WMMA QSA indexer score (4 tokens x 64 pools per CTA = 16x16x16 WMMA).
extern "C" __global__ __launch_bounds__(128) void qsa_score_stride_wmma(
        const float* __restrict__ q, const __half* __restrict__ pool,
        float* __restrict__ score, int start, int max_pools, int m) {
    __shared__ _Float16 q_lds[16][136];
    const int t0 = blockIdx.y * 4;
    const int nt = (m - t0) < 4 ? (m - t0) : 4;
    const int b0 = blockIdx.x * 64;
    const int max_b_cta = (start + t0 + nt) / 4;
    if (nt <= 0 || b0 >= max_b_cta) return;

    const int id = threadIdx.x;
    const int qi = id >> 3;
    const int qk = (id & 7) * 16;
    const int dt_q = qi >> 2;
    if (dt_q < nt) {
        const float* qp = q + size_t(4 * (t0 + dt_q) + (qi & 3)) * 128 + qk;
        #pragma unroll
        for (int j = 0; j < 16; ++j) q_lds[qi][qk + j] = _Float16(qp[j]);
    } else {
        #pragma unroll
        for (int j = 0; j < 16; ++j) q_lds[qi][qk + j] = _Float16(0.f);
    }
    __syncthreads();

    const int f = id >> 5, l = id & 31, hi = l >> 4, lo = l & 15;
    const int b_wave = b0 + f * 16;
    if (b_wave >= max_b_cta) return;
    const int b_col = b_wave + lo;
    const int b_clamped = b_col < max_b_cta ? b_col : (max_b_cta - 1);
    const _Float16* pp = reinterpret_cast<const _Float16*>(pool + size_t(b_clamped) * 128);

    QsaAcc acc = {};
    #pragma unroll
    for (int ks = 0; ks < 8; ++ks) {
        QsaFrag af, bf;
        const int kb = ks * 16;
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            af[j] = q_lds[lo][kb + j];
            bf[j] = pp[kb + j];
        }
        acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af, bf, acc);
    }

    const float inv_s = 1.f / sqrtf(128.f);
    #pragma unroll
    for (int dt = 0; dt < 4; ++dt) {
        const int t = t0 + dt;
        const float s_pair = fmaxf(acc[2 * dt], 0.f) + fmaxf(acc[2 * dt + 1], 0.f);
        const float s_other = __shfl_xor(s_pair, 16);
        if (dt < nt && b_col < (start + t + 1) / 4 && hi == 0) {
            score[size_t(t) * max_pools + b_col] = (s_pair + s_other) * inv_s;
        }
    }
}
#endif
#endif
