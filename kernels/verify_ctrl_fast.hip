#include <hip/hip_runtime.h>
#include "reference_tanh.h"

// Build with -ffp-contract=off -fno-unsafe-math-optimizations to preserve
// bit-exact IEEE-754 parity with batch_control, control_conv_params, and
// decode_batch_layer_conv.

namespace {

// ---------------------------------------------------------------------------
// 1. Precompute RMS inverse once per (vector, channel) instead of 64x per row.
//    Grid: (2 * count, channels, 1), Block: (256, 1, 1)
//    inv_out layout: [channels][16] (slots 0..count-1 = states, 8..8+count-1 = msgs)
// ---------------------------------------------------------------------------
static __device__ __forceinline__ void control_rms_body(
    const float* s0, const float* s1, const float* s2,
    const float* m0, const float* m1, const float* m2,
    float* inv_out, int count
) {
    constexpr int WIDTH = 2304;
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int vec = blockIdx.x; // 0..count-1: state, count..2*count-1: msg
    const int ch = blockIdx.y;

    const bool is_msg = vec >= count;
    const int t = is_msg ? (vec - count) : vec;
    const float* base = is_msg
        ? (ch == 0 ? m0 : (ch == 1 ? m1 : m2))
        : (ch == 0 ? s0 : (ch == 1 ? s1 : s2));
    const float4* __restrict__ row4 = reinterpret_cast<const float4*>(base + size_t(t) * WIDTH);

    // Exact bit-identical FP64 reduction matching batch_control_down / parallel_rms_inverse.
    double partial = 0.;
    for (int i = tid; i < WIDTH / 4; i += 256) {
        const float4 v = row4[i];
        partial += double(__fmul_rn(v.x, v.x));
        partial += double(__fmul_rn(v.y, v.y));
        partial += double(__fmul_rn(v.z, v.z));
        partial += double(__fmul_rn(v.w, v.w));
    }
    for (int d = 16; d; d >>= 1) partial += __shfl_down(partial, d, 32);

    __shared__ double waves[8];
    if (lane == 0) waves[wave] = partial;
    __syncthreads();
    if (tid == 0) {
        double sum = 0.;
        for (int w = 0; w < 8; ++w) sum += waves[w];
        const float mean = float(sum / double(WIDTH));
        inv_out[ch * 16 + (is_msg ? (8 + t) : t)] =
            float(1.0 / double(float(sqrt(double(mean + 1.e-6f)))));
    }
}

// ---------------------------------------------------------------------------
// 2. Control gain/forget specialized for M in {7, 8} (branchless inner loops).
//    Grid: (288, channels, 1), Block: (256, 1, 1)
// ---------------------------------------------------------------------------
template<int M>
static __device__ __forceinline__ void control_gain_body(
    const float* g0, const float* g1, const float* g2,
    const float* f0, const float* f1, const float* f2,
    const float* __restrict__ intermediate,
    const float* s0, const float* s1, const float* s2,
    const float* m0, const float* m1, const float* m2,
    float* __restrict__ out
) {
    constexpr int WIDTH = 2304;
    constexpr int RANK = 64;
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int row = blockIdx.x * 8 + wave;
    const int ch = blockIdx.y;

    const float* __restrict__ inter = intermediate + size_t(ch) * M * RANK;
    __shared__ float inter_lds[M * RANK];
    for (int i = tid; i < M * RANK; i += 256) inter_lds[i] = inter[i];
    __syncthreads();

    if (row >= WIDTH) return;
    const float* __restrict__ gain = (ch == 0 ? g0 : (ch == 1 ? g1 : g2)) + size_t(row) * RANK;
    const float* __restrict__ forget = (ch == 0 ? f0 : (ch == 1 ? f1 : f2)) + size_t(row) * RANK;
    const float* __restrict__ state = ch == 0 ? s0 : (ch == 1 ? s1 : s2);
    const float* __restrict__ msg = ch == 0 ? m0 : (ch == 1 ? m1 : m2);
    float* __restrict__ dst = out + size_t(ch) * M * WIDTH;

    float a[M], b[M];
    const float gw0 = gain[lane], fw0 = forget[lane];
    const float gw1 = gain[lane + 32], fw1 = forget[lane + 32];
    #pragma unroll
    for (int t = 0; t < M; ++t) {
        const float x0 = inter_lds[t * RANK + lane];
        const float x1 = inter_lds[t * RANK + lane + 32];
        a[t] = fmaf(gw1, x1, fmaf(gw0, x0, 0.f));
        b[t] = fmaf(fw1, x1, fmaf(fw0, x0, 0.f));
    }
    float g_val = 0.f, f_val = 0.f;
    #pragma unroll
    for (int t = 0; t < M; ++t) {
        for (int d = 16; d >= 4; d >>= 1) {
            a[t] += __shfl_xor(a[t], d, 32);
            b[t] += __shfl_xor(b[t], d, 32);
        }
        a[t] += __shfl_xor(a[t], 1, 32);
        b[t] += __shfl_xor(b[t], 1, 32);
        a[t] += __shfl_xor(a[t], 2, 32);
        b[t] += __shfl_xor(b[t], 2, 32);
        const float gx = __shfl(a[t], 0, 32);
        const float fx = __shfl(b[t], 0, 32);
        if (lane == t) { g_val = gx; f_val = fx; }
    }
    if (lane < M) {
        const size_t idx = size_t(lane) * WIDTH + row;
        const float s = state[idx];
        const float m = msg[idx];
        dst[idx] = (s - reference_tanh(f_val) * s) + reference_tanh(g_val) * m;
    }
}

// ---------------------------------------------------------------------------
// 3. Sliding-window register layer convolution for M in {7, 8} (O & FFN)
//    Grid: (72, 1, 1), Block: (32, 1, 1) [2304 cols; 1x weight, 1x raw, 1x ring]
// ---------------------------------------------------------------------------
template<int M>
static __device__ __forceinline__ void layer_conv_body(
    const float* __restrict__ raw,
    const float* __restrict__ ring,
    const float* __restrict__ weight,
    const float* __restrict__ residual,
    float* __restrict__ out,
    int history,
    int next,
    int capacity
) {
    constexpr int WIDTH = 2304;
    const int col = blockIdx.x * 32 + threadIdx.x;
    const float4 w = reinterpret_cast<const float4*>(weight)[col];

    // Precompute the 3 ring seed rows once in registers (zero modulo inside token loop).
    const int r1 = (capacity + next - 1) % capacity;
    const int r2 = (capacity + next - 2) % capacity;
    const int r3 = (capacity + next - 3) % capacity;
    float p1 = (history >= 1) ? ring[size_t(r1) * WIDTH + col] : 0.f;
    float p2 = (history >= 2) ? ring[size_t(r2) * WIDTH + col] : 0.f;
    float p3 = (history >= 3) ? ring[size_t(r3) * WIDTH + col] : 0.f;

    if (history >= 3) {
        #pragma unroll
        for (int t = 0; t < M; ++t) {
            const size_t idx = size_t(t) * WIDTH + col;
            const float x = raw[idx];
            float sum = __fadd_rn(0.f, __fmul_rn(x, w.w));
            sum = __fadd_rn(sum, __fmul_rn(p1, w.z));
            sum = __fadd_rn(sum, __fmul_rn(p2, w.y));
            sum = __fadd_rn(sum, __fmul_rn(p3, w.x));
            const float value = __fmul_rn(__fadd_rn(x, sum), 0.4472135901451111f);
            out[idx] = residual ? __fadd_rn(residual[idx], value) : value;
            p3 = p2;
            p2 = p1;
            p1 = x;
        }
    } else {
        #pragma unroll
        for (int t = 0; t < M; ++t) {
            const size_t idx = size_t(t) * WIDTH + col;
            const float x = raw[idx];
            const int avail = history + t;
            float sum = __fadd_rn(0.f, __fmul_rn(x, w.w));
            if (avail >= 1) sum = __fadd_rn(sum, __fmul_rn(p1, w.z));
            if (avail >= 2) sum = __fadd_rn(sum, __fmul_rn(p2, w.y));
            if (avail >= 3) sum = __fadd_rn(sum, __fmul_rn(p3, w.x));
            const float value = __fmul_rn(__fadd_rn(x, sum), 0.4472135901451111f);
            out[idx] = residual ? __fadd_rn(residual[idx], value) : value;
            p3 = p2;
            p2 = p1;
            p1 = x;
        }
    }
}

} // namespace

// ===========================================================================
// Exported entry points
// ===========================================================================

// Grid: (2 * count, channels, 1), Block: (256, 1, 1)
extern "C" __global__ __launch_bounds__(256) void verify_control_rms(
    const float* s0, const float* s1, const float* s2,
    const float* m0, const float* m1, const float* m2,
    float* inv_out, int count
) {
    control_rms_body(s0, s1, s2, m0, m1, m2, inv_out, count);
}

// Grid: (64, channels, 1), Block: (256, 1, 1)
extern "C" __global__ __launch_bounds__(256) void verify_control_down_fast(
    const float* s0, const float* s1, const float* s2,
    const float* m0, const float* m1, const float* m2,
    const float* w0, const float* w1, const float* w2,
    const float* __restrict__ inv_in,
    float* __restrict__ out, int count
) {
    constexpr int WIDTH = 2304;
    constexpr int RANK = 64;
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int row = blockIdx.x;
    const int ch = blockIdx.y;

    const float* __restrict__ state = ch == 0 ? s0 : (ch == 1 ? s1 : s2);
    const float* __restrict__ msg = ch == 0 ? m0 : (ch == 1 ? m1 : m2);
    const float* __restrict__ w = (ch == 0 ? w0 : (ch == 1 ? w1 : w2)) + size_t(row) * (2 * WIDTH);

    __shared__ __align__(16) float w_lds[WIDTH];
    const float4* __restrict__ w4 = reinterpret_cast<const float4*>(w);
    float4* __restrict__ wl4 = reinterpret_cast<float4*>(w_lds);
    for (int i = tid; i < WIDTH / 4; i += 256) wl4[i] = w4[i];
    __syncthreads();

    float acc = 0.f;
    if (wave < count) {
        const float inv_s = inv_in[ch * 16 + wave];
        const float* __restrict__ sr = state + size_t(wave) * WIDTH;
        #pragma unroll 4
        for (int i = lane; i < WIDTH; i += 32) {
            acc = fmaf(w_lds[i], __fmul_rn(sr[i], inv_s), acc);
        }
    }
    __syncthreads();

    const float4* __restrict__ w4_hi = reinterpret_cast<const float4*>(w + WIDTH);
    for (int i = tid; i < WIDTH / 4; i += 256) wl4[i] = w4_hi[i];
    __syncthreads();

    if (wave < count) {
        const float inv_m = inv_in[ch * 16 + 8 + wave];
        const float* __restrict__ mr = msg + size_t(wave) * WIDTH;
        #pragma unroll 4
        for (int i = lane; i < WIDTH; i += 32) {
            acc = fmaf(w_lds[i], __fmul_rn(mr[i], inv_m), acc);
        }
        for (int delta = 16; delta >= 4; delta >>= 1) acc += __shfl_xor(acc, delta, 32);
        acc += __shfl_xor(acc, 1, 32);
        acc = acc + __shfl_xor(acc, 2, 32);
        if (lane == 0) {
            out[(size_t(ch) * count + wave) * RANK + row] = acc;
        }
    }
}

// Grid: (288, channels, 1), Block: (256, 1, 1)
extern "C" __global__ __launch_bounds__(256) void verify_control_gain_m7(
    const float* g0, const float* g1, const float* g2,
    const float* f0, const float* f1, const float* f2,
    const float* intermediate,
    const float* s0, const float* s1, const float* s2,
    const float* m0, const float* m1, const float* m2,
    float* out
) {
    control_gain_body<7>(g0, g1, g2, f0, f1, f2, intermediate, s0, s1, s2, m0, m1, m2, out);
}

// Grid: (288, channels, 1), Block: (256, 1, 1)
extern "C" __global__ __launch_bounds__(256) void verify_control_gain_m8(
    const float* g0, const float* g1, const float* g2,
    const float* f0, const float* f1, const float* f2,
    const float* intermediate,
    const float* s0, const float* s1, const float* s2,
    const float* m0, const float* m1, const float* m2,
    float* out
) {
    control_gain_body<8>(g0, g1, g2, f0, f1, f2, intermediate, s0, s1, s2, m0, m1, m2, out);
}

// Coalesced 18-KB LDS BF16 dynamic KV conv projection (replaces strided control_conv_params).
// Grid: (32, 2, count), Block: (64, 1, 1)
extern "C" __global__ __launch_bounds__(64) void verify_conv_params_fast(
    const float* __restrict__ rows,
    const unsigned short* __restrict__ kw,
    const unsigned short* __restrict__ vw,
    float* __restrict__ out,
    int count,
    int planar
) {
    constexpr int WIDTH = 2304;
    const int row = blockIdx.x;     // 0..31
    const int channel = blockIdx.y; // 0: K, 1: V
    const int token = blockIdx.z;   // 0..count-1
    const int tid = threadIdx.x;

    __shared__ __align__(16) float w_lds[WIDTH];
    __shared__ __align__(16) float x_lds[WIDTH];

    const ushort4* __restrict__ sw4 = reinterpret_cast<const ushort4*>(
        (channel == 0 ? kw : vw) + size_t(row) * WIDTH);
    const float4* __restrict__ xi4 = reinterpret_cast<const float4*>(
        rows + size_t((channel + 1) * count + token) * WIDTH);
    float4* __restrict__ wl4 = reinterpret_cast<float4*>(w_lds);
    float4* __restrict__ xl4 = reinterpret_cast<float4*>(x_lds);

    #pragma unroll
    for (int i = tid; i < WIDTH / 4; i += 64) {
        const ushort4 s = sw4[i];
        wl4[i] = make_float4(
            __uint_as_float(unsigned(s.x) << 16),
            __uint_as_float(unsigned(s.y) << 16),
            __uint_as_float(unsigned(s.z) << 16),
            __uint_as_float(unsigned(s.w) << 16)
        );
        xl4[i] = xi4[i];
    }
    __syncthreads();

    if (tid == 0) {
        float acc = 0.f;
        float4 wv = wl4[0];
        float4 xv = xl4[0];
        #pragma unroll 4
        for (int j = 0; j < WIDTH / 4; ++j) {
            const float4 wn = (j + 1 < WIDTH / 4) ? wl4[j + 1] : make_float4(0.f, 0.f, 0.f, 0.f);
            const float4 xn = (j + 1 < WIDTH / 4) ? xl4[j + 1] : make_float4(0.f, 0.f, 0.f, 0.f);
            acc = fmaf(wv.x, xv.x, acc);
            acc = fmaf(wv.y, xv.y, acc);
            acc = fmaf(wv.z, xv.z, acc);
            acc = fmaf(wv.w, xv.w, acc);
            wv = wn;
            xv = xn;
        }
        out[(planar ? channel * count + token : token * 2 + channel) * 32 + row] = acc;
    }
}

// Grid: (72, 1, 1), Block: (32, 1, 1)
extern "C" __global__ __launch_bounds__(32) void verify_layer_conv_m7(
    const float* raw, const float* ring, const float* weight,
    const float* residual, float* out, int history, int next, int capacity
) {
    layer_conv_body<7>(raw, ring, weight, residual, out, history, next, capacity);
}

// Grid: (72, 1, 1), Block: (32, 1, 1)
extern "C" __global__ __launch_bounds__(32) void verify_layer_conv_m8(
    const float* raw, const float* ring, const float* weight,
    const float* residual, float* out, int history, int next, int capacity
) {
    layer_conv_body<8>(raw, ring, weight, residual, out, history, next, capacity);
}
