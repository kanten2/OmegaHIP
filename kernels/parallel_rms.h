#pragma once
__device__ static float parallel_rms_inverse(const float* row, int width) {
    // Float4 rows are aligned (device allocations, stride divisible by four).
    // Preserve FP32 rounding of squares and accumulate them in FP64.
    double partial=0.;
    if ((width & 3) == 0) {
        for (int i=threadIdx.x; i<width/4; i+=blockDim.x) {
            const float4 v=reinterpret_cast<const float4 *>(row)[i];
            partial+=double(__fmul_rn(v.x,v.x)); partial+=double(__fmul_rn(v.y,v.y));
            partial+=double(__fmul_rn(v.z,v.z)); partial+=double(__fmul_rn(v.w,v.w));
        }
    } else {
        for (int i=threadIdx.x; i<width; i+=blockDim.x) partial+=double(__fmul_rn(row[i], row[i]));
    }
    for (int delta=16;delta;delta/=2) partial+=__shfl_down(partial,delta,32);
    __shared__ double waves[32];
    if ((threadIdx.x%32)==0) waves[threadIdx.x/32]=partial;
    __syncthreads();
    __shared__ float inverse;
    if (!threadIdx.x) {
        double sum=0.;
        for (int w=0;w<blockDim.x/32;++w) sum+=waves[w];
        const float mean=float(sum/double(width));
        inverse=float(1.0/double(float(sqrt(double(mean+1.e-6f)))));
    }
    __syncthreads();
    return inverse;
}
