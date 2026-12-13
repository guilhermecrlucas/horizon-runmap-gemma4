#include <cuda_runtime.h>
#include <cstdint>

// A complete short prompt is one chunk. Last uses are unique (token*8+rank).
// Keep winners already at identity slots and pair other winners with free slots.
__global__ void last_use_plan(const long long *offset,const long long *entries,
                              int *slot_for,int *state,int cap) {
    __shared__ int last[128],selected[128];
    const int e=threadIdx.x;
    last[e]=offset[e]<offset[e+1]?int(entries[offset[e+1]-1])+1:0;
    __syncthreads();
    int ahead=0;
    for(int i=0;i<128;++i)ahead+=last[i]>last[e];
    selected[e]=last[e]!=0 && ahead<cap;
    __syncthreads();
    int dest=-1;
    if(selected[e]){
        if(e<cap) dest=e;
        else {
            int ordinal=0;
            for(int i=cap;i<e;++i)ordinal+=selected[i];
            for(int i=0;i<cap;++i)if(!selected[i] && ordinal--==0){dest=i;break;}
        }
    }
    slot_for[e]=dest;
    if(e<cap){state[e]=-1;state[128+e]=0;}
    __syncthreads();
    if(dest>=0){state[dest]=e;state[128+dest]=last[e];}
}

__global__ void retain_group(const uint4 *sg,const uint4 *sd,uint4 *pg,uint4 *pd,
                             const int *slots,int first,int cap,int dwords) {
    const int rank=blockIdx.y,e=first+rank,dest=slots[e];
    if(e<cap || dest<0)return;
    bool down=blockIdx.x>=32;
    int stride=down?dwords:1408*1584/16;
    const uint4 *src=(down?sd:sg)+size_t(rank)*stride;
    uint4 *out=(down?pd:pg)+size_t(dest)*stride;
    for(int j=(blockIdx.x%32)*128+threadIdx.x;j<stride;j+=4096)out[j]=src[j];
}

#define API extern "C" __declspec(dllexport)
API int choose_last_use(const long long *o,const long long *idx,int *slots,int *state,int cap,cudaStream_t stream){
    if(cap<0||cap>128)return cudaErrorInvalidValue;
    last_use_plan<<<1,128,0,stream>>>(o,idx,slots,state,cap);
    return cudaGetLastError();
}
API int keep_last_use(const uint4 *sg,const uint4 *sd,uint4 *pg,uint4 *pd,const int *slots,
                      int first,int cap,bool q5,cudaStream_t stream){
    if(first<0||first>120||first%8||cap<0||cap>128)return cudaErrorInvalidValue;
    if(first+8<=cap||!cap)return cudaSuccess;
    retain_group<<<dim3(64,8),128,0,stream>>>(sg,sd,pg,pd,slots,first,cap,2816*22*(q5?24:34)/16);
    return cudaGetLastError();
}
