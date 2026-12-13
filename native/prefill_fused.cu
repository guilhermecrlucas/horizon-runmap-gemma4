// Additional b13077 operators for the native layer loop, using the same RC stream.
#include "prefill_ggml_bridge.cu"
#include "norm.cuh"
#include "unary.cuh"
#include "moe-weighted-reduction.cuh"

API int prefill_norm(PrefillContext *ctx,void *x,void *weights,void *out,int channels,int rows) {
    if(!ctx || !x || !out || channels<=0 || rows<=0)return -1;
    auto src=tensor(x,GGML_TYPE_F32,channels,rows);
    auto rms=tensor(out,GGML_TYPE_F32,channels,rows);
    rms.src[0]=&src;
    float eps=1e-6f;
    std::memcpy(rms.op_params,&eps,sizeof(eps));
    if(weights) {
        auto scale=tensor(weights,GGML_TYPE_F32,channels,1);
        auto product=rms;
        product.src[0]=&rms;
        product.src[1]=&scale;
        ggml_cuda_op_rms_norm_fused(ctx->gg,&rms,&product);
    } else {
        ggml_cuda_op_rms_norm(ctx->gg,&rms);
    }
    return cudaGetLastError();
}
API int prefill_geglu(PrefillContext *ctx,void *gate,void *up,void *out,int channels,int rows) {
    if(!ctx || !gate || !out || channels<=0 || rows<=0)return -1;
    auto a=tensor(gate,GGML_TYPE_F32,up?channels:channels*2,rows);
    auto b=tensor(up,GGML_TYPE_F32,channels,rows);
    auto y=tensor(out,GGML_TYPE_F32,channels,rows);
    y.src[0]=&a;
    y.src[1]=up?&b:nullptr;
    ggml_cuda_op_geglu(ctx->gg,&y);
    return cudaGetLastError();
}
API int prefill_reduce(PrefillContext *ctx,void *experts,void *weights,void *out,int rows) {
    if(!ctx || !experts || !weights || !out || rows<=0)return -1;
    auto e=tensor(experts,GGML_TYPE_F32,2816,8,rows);
    auto w=tensor(weights,GGML_TYPE_F32,8,rows);
    auto y=tensor(out,GGML_TYPE_F32,2816,rows);
    ggml_cuda_op_moe_weighted_reduction(ctx->gg,&e,nullptr,&w,&y);
    return cudaGetLastError();
}
