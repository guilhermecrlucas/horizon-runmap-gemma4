#include "device_cache.cu"

API int start_fills(const long long *ids, int capacity, int *state,
                    const uint4 *host_gate, const uint4 *host_down, uint4 *gpu_gate, uint4 *gpu_down,
                    bool q5, cudaEvent_t ready, cudaEvent_t copied, cudaStream_t compute, cudaStream_t transfer) {
    int *slots = state + 256, *miss = slots + 8;
    acquire<<<1,1,0,compute>>>(ids,capacity,state,state+128,slots,miss,state+272,state+273);
    cudaError_t status = cudaGetLastError();
    if (status != cudaSuccess) return status;
    if ((status = cudaEventRecord(ready, compute)) != cudaSuccess) return status;
    if ((status = cudaStreamWaitEvent(transfer, ready, 0)) != cudaSuccess) return status;
    fill<<<dim3(32,8),128,0,transfer>>>(host_gate,ids,gpu_gate,slots,miss,1408*1584/16);
    if ((status = cudaGetLastError()) != cudaSuccess) return status;
    fill<<<dim3(32,8),128,0,transfer>>>(host_down,ids,gpu_down,slots,miss,2816*22*(q5?24:34)/16);
    if ((status = cudaGetLastError()) != cudaSuccess) return status;
    return cudaEventRecord(copied, transfer);
}

API int expert_partition(const int *state, const byte *gu, const byte *dn, const float *x,
                         float *act, float *out, signed char *qx, float *sx,
                         bool wide, bool q5, bool misses, cudaEvent_t copied, cudaStream_t stream) {
    if (misses) {
        const cudaError_t status = cudaStreamWaitEvent(stream, copied, 0);
        if (status != cudaSuccess) return status;
    }
    const int *slots = state + 256, *missing = slots + 8;
    quantize<<<11,256,0,stream>>>(x,qx,sx,2816,wide);
    gate_up<<<352,512,0,stream>>>(gu,slots,reinterpret_cast<const int *>(qx),sx,act,missing,misses);
    quantize<<<22,256,0,stream>>>(act,qx,sx,5632,false,missing,misses);
    if (q5) down<true><<<1408,512,0,stream>>>(dn,slots,reinterpret_cast<const int *>(qx),sx,out,missing,misses);
    else down<false><<<1408,512,0,stream>>>(dn,slots,reinterpret_cast<const int *>(qx),sx,out,missing,misses);
    return cudaGetLastError();
}
