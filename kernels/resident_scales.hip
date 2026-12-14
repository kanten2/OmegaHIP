#include <hip/hip_runtime.h>
struct Matrix { const void *data, *scales; int stride; float scale; };
static_assert(sizeof(Matrix) == 24);
extern "C" __global__ void resident_scales(Matrix *down, float *coefficients,
        const float *gate_scale, const float *down_scale, int slots) {
    int slot = blockIdx.x * blockDim.x + threadIdx.x;
    if (slot < slots) {
        unsigned id = static_cast<unsigned>(coefficients[slot]);
        down[slot].scale = down_scale ? down_scale[id] : 1.f;
        coefficients[slot] = gate_scale ? gate_scale[id] : 1.f;
    }
}
