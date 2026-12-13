#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdint>

__global__ void unpack_dense(const int8_t *weights, const half *scales, half *out, int count) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) out[i] = __hmul(__int2half_rn(weights[i]), scales[i / 32]);
}

extern "C" __declspec(dllexport) int dense_weights(const int8_t *w, const half *s, half *out,
                                                   int count, cudaStream_t stream) {
    if (count <= 0 || count % 32) return cudaErrorInvalidValue;
    unpack_dense<<<(count+255)/256,256,0,stream>>>(w,s,out,count);
    return cudaGetLastError();
}

// Prefer frequency, breaking ties by expert ID. Identity slots that already
// contain a winning expert can be retained without moving its packed planes.
__global__ void rank_cache(const long long *freq,int *state,int *dest,int cap,int fixed) {
    __shared__ int rank[128],keep[128];
    const int e=threadIdx.x;
    int ahead=0;
    for(int j=0;j<128;++j) ahead += freq[j]>freq[e] || (freq[j]==freq[e] && j<e);
    rank[e]=ahead;
    keep[e]=freq[e] && ahead<cap;
    __syncthreads();
    int slot=-1;
    if(keep[e] && e<fixed) slot=e;
    if(keep[e] && e>=fixed) {
        int k=0;
        for(int j=fixed;j<e;++j) k+=keep[j];
        for(int j=0;j<cap;++j) if((j>=fixed || !keep[j]) && k--==0) {slot=j;break;}
    }
    dest[e]=slot;
    if(e<cap){state[e]=-1;state[128+e]=0;}
    __syncthreads();
    if(slot>=0){state[slot]=e;state[128+slot]=state[272]-rank[e];}
}
__global__ void install_cache(const uint4 *hg,const uint4 *hd,uint4 *pg,uint4 *pd,
                              const int *dest,int fixed,int down_bytes) {
    int e=blockIdx.y,slot=dest[e];
    if(slot<0 || (e<fixed && slot==e)) return;
    bool down=blockIdx.x>=16;
    int stride=(down?down_bytes:1408*1584)/16;
    const uint4 *src=(down?hd:hg)+size_t(e)*stride;
    uint4 *dst=(down?pd:pg)+size_t(slot)*stride;
    for(int j=(blockIdx.x%16)*128+threadIdx.x;j<stride;j+=2048) dst[j]=src[j];
}
extern "C" __declspec(dllexport) int retain(const long long *freq,int *state,const uint4 *hg,const uint4 *hd,
       uint4 *pg,uint4 *pd,int *dest,int cap,int fixed,int down_bytes,cudaStream_t st) {
    if(cap<1 || cap>128 || fixed<0 || fixed>cap || (down_bytes!=2816*22*24 && down_bytes!=2816*22*34))
        return cudaErrorInvalidValue;
    rank_cache<<<1,128,0,st>>>(freq,state,dest,cap,fixed);
    auto rc=cudaGetLastError();
    if(rc!=cudaSuccess) return rc;
    install_cache<<<dim3(32,128),128,0,st>>>(hg,hd,pg,pd,dest,fixed,down_bytes);
    return cudaGetLastError();
}
