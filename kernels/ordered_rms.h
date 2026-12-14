#pragma once
#ifdef INKLING_PARALLEL_CONTROL_RMS
#include "parallel_rms.h"
#endif
// One block per row, preserving the CPU square and accumulation order.
__device__ static float ordered_rms_inverse(const float *row) {
    constexpr int width = 2304;
#ifdef INKLING_PARALLEL_CONTROL_RMS
    return parallel_rms_inverse(row, width);
#else
    __shared__ float squared[width];
    __shared__ float inverse;
    for (int i=threadIdx.x; i<width; i+=blockDim.x) {
        const float x=row[i];
        squared[i]=x*x;
    }
    __syncthreads();
    if (threadIdx.x==0) {
        double sum=0.;
        for (int i=0; i<width; ++i) sum+=static_cast<double>(squared[i]);
        float mean=static_cast<float>(sum / static_cast<double>(width));
        float root=static_cast<float>(sqrt(static_cast<double>(mean+1.e-6f)));
        inverse=static_cast<float>(1.0/static_cast<double>(root));
    }
    __syncthreads();
    return inverse;
#endif
}
