#include "decode_prefill.cu"

__global__ void map_directory(const int *state, int *slots, int cap) {
    int e = threadIdx.x;
    int slot = -1;
    for (int s=0; s<cap; ++s) if (state[s]==e) slot=s;
    slots[e]=slot;
}
API int resident_map(const int *state,int *slots,int cap,cudaStream_t stream) {
    if(cap<0 || cap>128) return cudaErrorInvalidValue;
    map_directory<<<1,128,0,stream>>>(state,slots,cap);
    return cudaGetLastError();
}

// A missing expert has a fixed bank position, even for sparse groups. Only
// active misses issue PCIe reads. Directory entries and pool bytes are read-only.
__global__ void copy_misses(const uint4 *hg,const uint4 *hd,uint4 *sg,uint4 *sd,
        const long long *offset,const int *slots,int first,int downwords) {
    int r=blockIdx.y,e=first+r;
    if(slots[e]>=0 || offset[e]==offset[e+1]) return;
    bool down=blockIdx.x>=32;
    int words=down ? downwords : gate_stride/16;
    const uint4 *src=(down?hd:hg)+size_t(e)*words;
    uint4 *dst=(down?sd:sg)+size_t(r)*words;
    for(int i=(blockIdx.x%32)*128+threadIdx.x;i<words;i+=4096) dst[i]=src[i];
}
API int resident_stage(const uint4 *hg,const uint4 *hd,uint4 *sg,uint4 *sd,
        const long long *offset,const int *slots,int first,bool q5,cudaStream_t stream) {
    if(first<0 || first>120 || first%8) return cudaErrorInvalidValue;
    copy_misses<<<dim3(64,8),128,0,stream>>>(hg,hd,sg,sd,offset,slots,first,2816*22*(q5?24:34)/16);
    return cudaGetLastError();
}
API int resident_group(const byte *pg,const byte *pd,const byte *sg,const byte *sd,
        const long long *off,const long long *entries,const int *x,const float *s,
        float *act,signed char *qa,float *sa,float *out,int first,const int *slots,bool q5,cudaStream_t st) {
    if(first<0 || first>120 || first%8) return cudaErrorInvalidValue;
    mmq_gate<<<dim3(64,8),256,0,st>>>(pg,sg,off,entries,x,s,act,first,0,slots);
    quant_outputs<<<128,256,0,st>>>(off,entries,act,qa,sa,first);
    auto q=reinterpret_cast<const int*>(qa);
    if(q5) mmq_down<true><<<dim3(96,8),256,0,st>>>(pd,sd,off,entries,q,sa,out,first,0,slots);
    else mmq_down<false><<<dim3(96,8),256,0,st>>>(pd,sd,off,entries,q,sa,out,first,0,slots);
    return cudaGetLastError();
}
