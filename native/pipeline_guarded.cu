#define GEMMA_ROUNDING_REPLAY
#include "packed_tensor.cu"

API int guarded_table(const byte *pg,const byte *pd,const byte *sg,const byte *sd,const long long *off,
         const long long *entries,const int *x,const float *s,float *act,signed char *qa,float *sa,
         float *out,int first,int cap,bool q5,cudaStream_t st) {
    if(first<0 || first>120 || first%8 || cap!=-1) return cudaErrorInvalidValue;
    tensor_rows<4><<<dim3(64,8),128,0,st>>>(pg,sg,off,entries,x,s,act,first,-1);
    quant_outputs<<<128,256,0,st>>>(off,entries,act,qa,sa,first);
    auto q=reinterpret_cast<const int*>(qa);
    if(q5) tensor_rows<5><<<dim3(96,8),128,0,st>>>(pd,sd,off,entries,q,sa,out,first,-1);
    else tensor_rows<8><<<dim3(96,8),128,0,st>>>(pd,sd,off,entries,q,sa,out,first,-1);
    return cudaGetLastError();
}
