#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math_constants.h>
#define API extern "C" __declspec(dllexport)

// Two batches, one per KV head. Fold its eight Q heads into GEMM columns.
template<bool gather> __global__ void transpose_heads(const half *q,half *qbuf,
        const float *obuf,float *out,int rows){
    int i=blockIdx.x*256+threadIdx.x;
    if(i>=rows*16*512)return;
    int k=i%512,h=(i/512)%16,t=i/(16*512);
    int j=((h/8*rows+t)*8+h%8)*512+k;
    if constexpr(gather)qbuf[j]=q[i];else out[i]=obuf[j];
}
__device__ float max_warp(float v){
    for(int d=16;d;d/=2)v=fmaxf(v,__shfl_xor_sync(~0u,v,d));
    return v;
}
__device__ float sum_warp(float v){
    for(int d=16;d;d/=2)v+=__shfl_xor_sync(~0u,v,d);
    return v;
}
__global__ void causal_softmax(const float *scores,half *p,int nkeys,int pitch,int first,int batch){
    int row=blockIdx.x,tid=threadIdx.x;
    int end=first+(row%batch)/8+1;
    scores+=row*pitch;p+=row*pitch;
    __shared__ float tmp[8];
    float peak=-CUDART_INF_F;
    for(int i=tid;i<end;i+=256)peak=fmaxf(peak,scores[i]);
    peak=max_warp(peak);
    if(tid%32==0)tmp[tid/32]=peak;
    __syncthreads();
    peak=max_warp(tid%32<8?tmp[tid%32]:-CUDART_INF_F);
    __syncthreads();
    float sum=0;
    for(int i=tid;i<end;i+=256)sum+=expf(scores[i]-peak);
    sum=sum_warp(sum);
    if(tid%32==0)tmp[tid/32]=sum;
    __syncthreads();
    sum=sum_warp(tid%32<8?tmp[tid%32]:0.f);
    for(int i=tid;i<nkeys;i+=256)p[i]=__float2half_rn(i<end?expf(scores[i]-peak)/sum:0.f);
}
API int init_blas(cublasHandle_t *handle,void *workspace,cudaStream_t stream){
    auto rc=cublasCreate(handle);
    if(rc==0)rc=cublasSetStream(*handle,stream);
    if(rc==0)rc=cublasSetWorkspace(*handle,workspace,4<<20);
    return rc;
}
API int free_blas(cublasHandle_t handle){return cublasDestroy(handle);}
API int prefill_blas(const half *q,const half *k,const half *v,float *out,int n,int start,int capacity,
                     cudaStream_t st,cublasHandle_t h,half *qb,float *scores,half *p,float *yb){
    if(n<1||n>512||start+n>capacity)return -1;
    float one=1,zero=0;
    for(int first=0;first<n;first+=32){
        int rows=min(32,n-first),batch=rows*8;
        int extent=start+first+rows,pitch=(extent+7)/8*8;
        transpose_heads<true><<<rows*32,256,0,st>>>(q+first*8192,qb,nullptr,nullptr,rows);
        auto rc=cublasGemmStridedBatchedEx(h,CUBLAS_OP_T,CUBLAS_OP_N,extent,batch,512,&one,
            k,CUDA_R_16F,1024,512,qb,CUDA_R_16F,512,batch*512,&zero,
            scores,CUDA_R_32F,pitch,batch*pitch,2,CUBLAS_COMPUTE_32F,CUBLAS_GEMM_DEFAULT_TENSOR_OP);
        if(rc!=0)return 100+rc;
        causal_softmax<<<2*batch,256,0,st>>>(scores,p,extent,pitch,start+first,batch);
        rc=cublasGemmStridedBatchedEx(h,CUBLAS_OP_N,CUBLAS_OP_N,512,batch,extent,&one,
            v,CUDA_R_16F,1024,512,p,CUDA_R_16F,pitch,batch*pitch,&zero,
            yb,CUDA_R_32F,512,batch*512,2,CUBLAS_COMPUTE_32F,CUBLAS_GEMM_DEFAULT_TENSOR_OP);
        if(rc!=0)return 200+rc;
        transpose_heads<false><<<rows*32,256,0,st>>>(nullptr,nullptr,yb,out+first*8192,rows);
    }
    return cudaGetLastError();
}
