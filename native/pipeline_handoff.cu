#include "packed_prefill.cu"

extern "C" __declspec(dllexport) int rank_dest(const long long *freq,int *state,int *dest,
        int cap,int fixed,cudaStream_t stream) {
    if(cap<1 || cap>128 || fixed<0 || fixed>cap) return cudaErrorInvalidValue;
    rank_cache<<<1,128,0,stream>>>(freq,state,dest,cap,fixed);
    return cudaGetLastError();
}

// dest is a completed pinned-host snapshot of the device's exact rank result.
extern "C" __declspec(dllexport) int copy_dest(const int *dest,const uint8_t *hg,
        const uint8_t *hd,uint8_t *pg,uint8_t *pd,int cap,int fixed,int downbytes,
        cudaStream_t stream) {
    if(cap<1 || cap>128 || fixed<0 || fixed>cap ||
       (downbytes!=2816*22*24 && downbytes!=2816*22*34)) return cudaErrorInvalidValue;
    for(int e=0;e<128;) {
        const int slot=dest[e];
        if(slot<0 || (e<fixed && slot==e)) {++e;continue;}
        if(slot>=cap) return cudaErrorInvalidValue;
        int count=1;
        while(e+count<128 && slot+count<cap && dest[e+count]==slot+count &&
              !(e+count<fixed && slot==e)) ++count;
        for(int i=0;i<2;++i) {
            size_t bytes=i?downbytes:1408*1584;
            cudaError_t rc=cudaMemcpyAsync((i?pd:pg)+size_t(slot)*bytes,
                    (i?hd:hg)+size_t(e)*bytes,count*bytes,cudaMemcpyHostToDevice,stream);
            if(rc!=cudaSuccess) return rc;
        }
        e+=count;
    }
    return cudaSuccess;
}
