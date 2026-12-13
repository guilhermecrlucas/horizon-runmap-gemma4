// b13077 prefill operators on RC-owned storage and stream.
#include "common.cuh"
#include "fattn.cuh"
#include "mmq.cuh"
#include <algorithm>
#include <cstring>
#include <new>

#define API extern "C" __declspec(dllexport)
class RequestPool final : public ggml_cuda_pool {
public:
    char *base;
    size_t capacity, cursor=0, peak=0;
    RequestPool(void *p,size_t bytes):base(static_cast<char *>(p)),capacity(bytes){}
    void *alloc(size_t bytes,size_t *actual) override {
        size_t span=(bytes+255)&~size_t(255);
        if(span>capacity-cursor) throw std::bad_alloc();
        char *addr=base+cursor;
        cursor+=span;
        peak=std::max(peak,cursor);
        *actual=span;
        return addr;
    }
    void free(void *,size_t) override {}
};
struct PrefillContext {
    ggml_backend_cuda_context gg;
    RequestPool *pool;
    PrefillContext(void *base,size_t bytes,cudaStream_t stream):gg(ggml_cuda_get_device()) {
        auto p=std::make_unique<RequestPool>(base,bytes);
        pool=p.get();
        gg.pools[gg.device][0]=std::move(p);
        gg.streams[gg.device][0]=stream;
    }
    ~PrefillContext(){gg.streams[gg.device][0]=nullptr;}
};
API void *prefill_open(void *base,size_t bytes,cudaStream_t stream) {
    if(!base || !stream || (uintptr_t(base)%256) || !bytes) return nullptr;
    try { return new PrefillContext(base,bytes,stream); } catch(...) { return nullptr; }
}
API void prefill_close(PrefillContext *ctx){delete ctx;}
API size_t prefill_peak(PrefillContext *ctx){return ctx->pool->peak;}
static ggml_tensor tensor(void *data,ggml_type type,int d0,int d1,int d2=1) {
    ggml_tensor t{};
    t.data=data;t.type=type;t.ne[0]=d0;t.ne[1]=d1;t.ne[2]=d2;t.ne[3]=1;
    t.nb[0]=ggml_type_size(type);t.nb[1]=ggml_row_size(type,d0);
    t.nb[2]=t.nb[1]*d1;t.nb[3]=t.nb[2]*d2;
    return t;
}
// Token-major RC tensors, exposed as ggml [dim,tokens,heads,1] views.
static ggml_tensor attention_view(void *p,ggml_type type,int width,int heads,int rows) {
    auto t=tensor(p,type,width,heads,rows);
    std::swap(t.ne[1],t.ne[2]);
    std::swap(t.nb[1],t.nb[2]);
    return t;
}
API int prefill_attention(PrefillContext *ctx,void *query,void *key,void *value,void *mask,void *output,
                      int count,int padded_keys,int heads,int width) {
    if(!ctx || !query || !key || !value || !mask || !output || count<1 || count>2048 ||
       padded_keys<count || padded_keys>32768 || padded_keys%256 ||
       !((width==256 && heads==8)||(width==512 && heads==2)))return -1;
    auto q=attention_view(query,GGML_TYPE_F32,width,16,count);
    auto k=attention_view(key,GGML_TYPE_F16,width,heads,padded_keys);
    auto v=attention_view(value,GGML_TYPE_F16,width,heads,padded_keys);
    auto m=tensor(mask,GGML_TYPE_F16,padded_keys,count);
    auto out=tensor(output,GGML_TYPE_F32,width,16,count);
    out.op=GGML_OP_FLASH_ATTN_EXT;
    out.src[0]=&q;out.src[1]=&k;out.src[2]=&v;out.src[3]=&m;
    float scale=1.f;
    std::memcpy(out.op_params,&scale,sizeof(scale));
    if(!ggml_cuda_flash_attn_ext_supported(ctx->gg.device,&out))return -2;
    ctx->pool->cursor=0;
    try {ggml_cuda_flash_attn_ext(ctx->gg,&out);} catch(const std::bad_alloc &) {return -3;}
    return cudaGetLastError();
}
API int prefill_matrix(PrefillContext *ctx,void *weights,void *x,void *ids,void *y,
                   int type,int cols,int rows,int count,int mode) {
    if(!ctx || !weights || !x || !y || count<1 || count>2048 || cols<=0 || rows<=0) return -1;
    if(type!=GGML_TYPE_Q4_K && type!=GGML_TYPE_Q5_1 && type!=GGML_TYPE_Q8_0) return -1;
    if(cols%ggml_blck_size((ggml_type)type))return -1;
    bool gate=type==GGML_TYPE_Q4_K;
    if(ids && ((gate && (rows!=1408 || cols!=2816)) || (!gate && (rows!=2816 || cols!=704)))) return -1;
    if(mode<0 || mode>2 || (mode && !ids) || (mode==2 && type!=GGML_TYPE_Q5_1))return -1;
    auto w=tensor(weights,(ggml_type)type,cols,rows,ids?128:1);
    // Nonzero tags request pointer-table indexing and optionally A2 planar reads.
    w.extra=reinterpret_cast<void *>(uintptr_t(mode));
    auto a=ids?tensor(x,GGML_TYPE_F32,cols,gate?1:8,count):tensor(x,GGML_TYPE_F32,cols,count);
    auto index=tensor(ids,GGML_TYPE_I32,8,count);
    auto out=ids?tensor(y,GGML_TYPE_F32,rows,8,count):tensor(y,GGML_TYPE_F32,rows,count);
    out.op=ids?GGML_OP_MUL_MAT_ID:GGML_OP_MUL_MAT;
    out.src[0]=&w;out.src[1]=&a;out.src[2]=ids?&index:nullptr;
    ctx->pool->cursor=0;
    try {ggml_cuda_mul_mat_q(ctx->gg,&w,&a,ids?&index:nullptr,&out);} catch(const std::bad_alloc &) {return -3;}
    return cudaGetLastError();
}
