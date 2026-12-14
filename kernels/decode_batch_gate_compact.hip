#include "expert_gate_tile4.hip"

template<bool apply_scale>
static __device__ __forceinline__ void project_active_slots(const nvfp4_matrix *bank,
        const int *groups,const uint16_t *input,float *output,int rows,int cols,int routes) {
    const int group=blockIdx.y;
    if (group>=groups[0]) return;
    const int *slots=groups+1+4*group;
    if (slots[1]<0) project_group<1,true>(bank,groups,input,output,group,rows,cols,apply_scale,routes);
    else if (slots[2]<0) project_group<2,true>(bank,groups,input,output,group,rows,cols,apply_scale,routes);
    else if (slots[3]<0) project_group<3,true>(bank,groups,input,output,group,rows,cols,apply_scale,routes);
    else project_group<4,true>(bank,groups,input,output,group,rows,cols,apply_scale,routes);
}

extern "C" __global__ void decode_batch_gate_compact(const nvfp4_matrix *bank,
        const int *groups,const uint16_t *input,float *output,int rows,int cols,int routes) {
    project_active_slots<true>(bank,groups,input,output,rows,cols,routes);
}

extern "C" __global__ void decode_batch_down_compact(const nvfp4_matrix *bank,
        const int *groups,const uint16_t *input,float *output,int rows,int cols) {
    // SiTU produces a distinct input row per routed slot.
    project_active_slots<false>(bank,groups,input,output,rows,cols,1);
}
