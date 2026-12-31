// Input in token, PLE head, IQ4_NL block order. Each quant block holds
// a half scale followed by 16 pairs of nibbles for positions j and j+16.
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#define GGML_COMMON_IMPL_HIP
#include "ggml-common.h"

extern "C" __global__ void ple_unpack_iq4_nl(
        const unsigned char* input, float* output, unsigned blocks) {
    const unsigned idx = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned block = idx / 32, lane = idx % 32;
    if (block >= blocks) return;
    const auto* base = input + size_t(block) * 18;
    const float d = __half2float(*reinterpret_cast<const __half*>(base));
    const unsigned q = base[2 + lane % 16];
    output[idx] = d * float(kvalues_iq4nl[(q >> (4 * (lane / 16))) & 15]);
}

// Phase 26-D: System-coherent wait for CPU-gathered mapped pinned PLE bytes.
// Runs right before Layer 1 so CPU PLE gather overlaps 100% with Layer 0 GPU execution.
// Grid: (1, 1, 1), Block: (32, 1, 1).
extern "C" __global__ __launch_bounds__(32) void ple_wait_ready(
        const unsigned int* __restrict__ ctrl_seq,
        const unsigned int* __restrict__ host_ple_ready,
        unsigned int* __restrict__ host_timeout_flag) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        const unsigned int target = __hip_atomic_load(ctrl_seq, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
        const unsigned long long t0 = wall_clock64();
        unsigned int got = 0u;
        // ~1.5 s safety guard at ~100 MHz wall_clock64 (well below Windows 2 s WDDM TDR).
        while (true) {
            got = __hip_atomic_load(host_ple_ready, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
            if (got >= target) break;
            if ((wall_clock64() - t0) > 150000000ULL) break;
            asm volatile("s_sleep 2");
        }
        const unsigned int timed_out = (got < target) ? 1u : 0u;
        __hip_atomic_store(host_timeout_flag, timed_out, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
    }
}

// Phase 26-D: System-coherent IQ4_NL unpack directly from zero-copy mapped host PLE buffer.
// Loads 288 u32 words (1152 B = 64 IQ4_NL blocks) per token with system-scope loads to bypass
// stale GPU L0/L2 lines, then unpacks with the exact 0-bit identical formula of ple_unpack_iq4_nl.
// Grid: (m, 1, 1), Block: (256, 1, 1).
extern "C" __global__ __launch_bounds__(256) void ple_unpack_iq4_nl_coherent(
        const unsigned int* __restrict__ host_ple_u32,
        float* __restrict__ output) {
    __shared__ unsigned int s_words[288];
    const unsigned tok = blockIdx.x;
    const unsigned tid = threadIdx.x;
    const unsigned int* src = host_ple_u32 + size_t(tok) * 288;
    for (unsigned i = tid; i < 288; i += 256) {
        s_words[i] = __hip_atomic_load(src + i, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
    }
    __syncthreads();
    const unsigned char* s_raw = reinterpret_cast<const unsigned char*>(s_words);
    float* dst = output + size_t(tok) * 2048;
    for (unsigned elem = tid; elem < 2048; elem += 256) {
        const unsigned blk = elem >> 5;
        const unsigned lane = elem & 31;
        const unsigned char* base = s_raw + blk * 18;
        const float d = __half2float(*reinterpret_cast<const __half*>(base));
        const unsigned q = base[2 + (lane & 15)];
        dst[elem] = d * float(kvalues_iq4nl[(q >> (4 * (lane >> 4))) & 15]);
    }
}
