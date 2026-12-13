#include <cublas_v2.h>
#define API extern "C" __declspec(dllexport)
API int prefill_cublas(void *handle,const void *w,const void *a,void *y,int rows,int cols,int n) {
    const float alpha=1,beta=0;
    return cublasGemmEx((cublasHandle_t)handle,CUBLAS_OP_T,CUBLAS_OP_N,rows,n,cols,
                        &alpha,w,CUDA_R_16F,cols,a,CUDA_R_16F,cols,&beta,y,CUDA_R_16F,rows,
                        CUBLAS_COMPUTE_32F,CUBLAS_GEMM_DEFAULT_TENSOR_OP);
}
