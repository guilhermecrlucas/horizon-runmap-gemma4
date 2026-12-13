#include <cuda_runtime.h>

// Match the float32 mean reduction for a contiguous 2816-element row in the
// installed ATen CUDA build: 512 lanes, four accumulators, one output CTA.
__global__ void normalize_vector(const float *x,const float *weight,float *out) {
    __shared__ float partial[512];
    const int tid=threadIdx.x;
    float acc[4]={};
    for(int base=tid*4;base<2816;base+=2048) {
        #pragma unroll
        for(int k=0;k<4;++k) acc[k]=__fadd_rn(acc[k],__fmul_rn(x[base+k],x[base+k]));
    }
    float sum=((acc[0]+acc[1])+acc[2])+acc[3];
    partial[tid]=sum;
    for(int stride=256;stride>=32;stride/=2) {
        __syncthreads();
        if(tid<stride) {sum+=partial[tid+stride];partial[tid]=sum;}
    }
    __syncthreads();
    if(tid<32) {
        for(int stride=16;stride;stride/=2) sum+=__shfl_down_sync(0xffffffff,sum,stride);
        if(!tid) partial[0]=rsqrtf(sum*(1.f/2816.f)+1e-6f);
    }
    __syncthreads();
    for(int i=tid;i<2816;i+=512) out[i]=x[i]*partial[0]*weight[i];
}

extern "C" __declspec(dllexport) int vector_norm(const float *x,const float *w,float *y,cudaStream_t st) {
    normalize_vector<<<1,512,0,st>>>(x,w,y);
    return cudaGetLastError();
}
