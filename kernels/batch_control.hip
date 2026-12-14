#include <hip/hip_runtime.h>
#include "reference_tanh.h"

// Build with -ffp-contract=off -fno-unsafe-math-optimizations to match
// loop_planar_norm (parallel_rms_inverse) + inkling_control + loop_gain_tile8 bit for bit.

// One block (256 threads = 8 wave32) per (Down row, channel).
// Computes parallel_rms_inverse (256-thread FP64 reduction) for all count<=8 states and messages,
// cooperatively stages each 2304-float weight half into 9 KB LDS, and runs all count waves in parallel
// preserving row_dot's exact FMA and butterfly shuffle reduction order.
extern "C" __global__ void batch_control_down(
        const float *s0, const float *s1, const float *s2,
        const float *m0, const float *m1, const float *m2,
        const float *w0, const float *w1, const float *w2,
        float *out, int count) {
    constexpr int WIDTH = 2304;
    constexpr int RANK = 64;
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int row = blockIdx.x;
    const int ch = blockIdx.y;

    const float *state = ch == 0 ? s0 : (ch == 1 ? s1 : s2);
    const float *msg = ch == 0 ? m0 : (ch == 1 ? m1 : m2);
    const float *w = (ch == 0 ? w0 : (ch == 1 ? w1 : w2)) + size_t(row) * (2 * WIDTH);

    __shared__ double waves[16][8];
    __shared__ float inv[16];
    __shared__ float w_lds[WIDTH];

    // Match parallel_rms_inverse(row, 2304) with blockDim.x == 256 bit for bit.
    for (int t = 0; t < count; ++t) {
        const float4 *sr = reinterpret_cast<const float4 *>(state + size_t(t) * WIDTH);
        double ps = 0.;
        for (int i = tid; i < WIDTH / 4; i += 256) {
            const float4 v = sr[i];
            ps += double(__fmul_rn(v.x, v.x));
            ps += double(__fmul_rn(v.y, v.y));
            ps += double(__fmul_rn(v.z, v.z));
            ps += double(__fmul_rn(v.w, v.w));
        }
        for (int d = 16; d; d >>= 1) ps += __shfl_down(ps, d, 32);
        if (lane == 0) waves[t][wave] = ps;

        const float4 *mr = reinterpret_cast<const float4 *>(msg + size_t(t) * WIDTH);
        double pm = 0.;
        for (int i = tid; i < WIDTH / 4; i += 256) {
            const float4 v = mr[i];
            pm += double(__fmul_rn(v.x, v.x));
            pm += double(__fmul_rn(v.y, v.y));
            pm += double(__fmul_rn(v.z, v.z));
            pm += double(__fmul_rn(v.w, v.w));
        }
        for (int d = 16; d; d >>= 1) pm += __shfl_down(pm, d, 32);
        if (lane == 0) waves[8 + t][wave] = pm;
    }
    // Stage first half of weights while waiting for wave partials.
    for (int c = tid; c < WIDTH; c += 256) w_lds[c] = w[c];
    __syncthreads();

    if (tid < 16) {
        const int t = tid & 7;
        if (t < count) {
            double sum = 0.;
            for (int widx = 0; widx < 8; ++widx) sum += waves[tid][widx];
            const float mean = float(sum / double(WIDTH));
            inv[tid] = float(1.0 / double(float(sqrt(double(mean + 1.e-6f)))));
        }
    }
    __syncthreads();

    float acc = 0.f;
    if (wave < count) {
        const float inv_s = inv[wave];
        const float *sr = state + size_t(wave) * WIDTH;
        #pragma unroll 4
        for (int i = lane; i < WIDTH; i += 32) {
            acc = fmaf(w_lds[i], __fmul_rn(sr[i], inv_s), acc);
        }
    }
    __syncthreads();

    for (int c = tid; c < WIDTH; c += 256) w_lds[c] = w[WIDTH + c];
    __syncthreads();

    if (wave < count) {
        const float inv_m = inv[8 + wave];
        const float *mr = msg + size_t(wave) * WIDTH;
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

// One block (256 threads = 8 wave32 = 8 output rows) per (row-group, channel).
// Loads all count<=8 rank-64 intermediates into 2 KB LDS and shares each gain/forget
// weight across all count tokens in exact row_dot order.
extern "C" __global__ void batch_control_gain(
        const float *g0, const float *g1, const float *g2,
        const float *f0, const float *f1, const float *f2,
        const float *intermediate,
        const float *s0, const float *s1, const float *s2,
        const float *m0, const float *m1, const float *m2,
        float *out, int count) {
    constexpr int WIDTH = 2304;
    constexpr int RANK = 64;
    const int tid = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int row = blockIdx.x * 8 + wave;
    const int ch = blockIdx.y;

    const float *inter = intermediate + size_t(ch) * count * RANK;
    __shared__ float inter_lds[8 * RANK];
    const int total = count * RANK;
    for (int i = tid; i < total; i += 256) inter_lds[i] = inter[i];
    __syncthreads();

    if (row >= WIDTH) return;
    const float *gain = (ch == 0 ? g0 : (ch == 1 ? g1 : g2)) + size_t(row) * RANK;
    const float *forget = (ch == 0 ? f0 : (ch == 1 ? f1 : f2)) + size_t(row) * RANK;
    const float *state = ch == 0 ? s0 : (ch == 1 ? s1 : s2);
    const float *msg = ch == 0 ? m0 : (ch == 1 ? m1 : m2);
    float *dst = out + size_t(ch) * count * WIDTH;

    float a[8] = {}, b[8] = {};
    const float gw0 = gain[lane], fw0 = forget[lane];
    const float gw1 = gain[lane + 32], fw1 = forget[lane + 32];
    #pragma unroll
    for (int t = 0; t < 8; ++t) {
        if (t >= count) continue;
        const float x0 = inter_lds[t * RANK + lane];
        const float x1 = inter_lds[t * RANK + lane + 32];
        a[t] = fmaf(gw0, x0, 0.f);
        b[t] = fmaf(fw0, x0, 0.f);
        a[t] = fmaf(gw1, x1, a[t]);
        b[t] = fmaf(fw1, x1, b[t]);
    }
    float g_val = 0.f, f_val = 0.f;
    #pragma unroll
    for (int t = 0; t < 8; ++t) {
        if (t >= count) continue;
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
    if (lane < count) {
        const size_t idx = size_t(lane) * WIDTH + row;
        const float s = state[idx];
        const float m = msg[idx];
        dst[idx] = (s - reference_tanh(f_val) * s) + reference_tanh(g_val) * m;
    }
}
