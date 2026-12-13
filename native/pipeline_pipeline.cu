#include "decode_prefill.cu"

// Host pointer plans reference exclusive stage groups of eight slots. Adjacent
// missing IDs with consecutive addresses can share a copy-engine submission.
API int fetch_layer(const int *slots,const uintptr_t *dest,const byte *hg,const byte *hd,
        int downbytes,cudaStream_t stream) {
    if(downbytes!=2816*22*24 && downbytes!=2816*22*34) return cudaErrorInvalidValue;
    for(int plane=0;plane<2;++plane) {
        const size_t bytes=plane?downbytes:gate_stride;
        const byte *src=plane?hd:hg;
        const uintptr_t *dst=dest+plane*128;
        for(int e=0;e<128;) {
            if(slots[e]>=0) {++e;continue;}
            int count=1;
            while(e+count<128 && slots[e+count]<0 && dst[e+count]==dst[e]+count*bytes) ++count;
            auto rc=cudaMemcpyAsync(reinterpret_cast<void*>(dst[e]),src+e*bytes,count*bytes,
                                    cudaMemcpyHostToDevice,stream);
            if(rc!=cudaSuccess) return rc;
            e+=count;
        }
    }
    return cudaSuccess;
}
API int table_group(const byte *pg,const byte *pd,const byte *sg,const byte *sd,
        const long long *off,const long long *entries,const int *x,const float *s,
        float *act,signed char *qa,float *sa,float *out,int first,int cap,bool q5,cudaStream_t st) {
    if(first<0 || first>120 || first%8 || cap!=-1) return cudaErrorInvalidValue;
    mmq_gate<<<dim3(64,8),256,0,st>>>(pg,sg,off,entries,x,s,act,first,-1);
    quant_outputs<<<128,256,0,st>>>(off,entries,act,qa,sa,first);
    auto q=reinterpret_cast<const int*>(qa);
    if(q5) mmq_down<true><<<dim3(96,8),256,0,st>>>(pd,sd,off,entries,q,sa,out,first,-1);
    else mmq_down<false><<<dim3(96,8),256,0,st>>>(pd,sd,off,entries,q,sa,out,first,-1);
    return cudaGetLastError();
}
