#include "prefill_native.h"
#include <ATen/ATen.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <stdexcept>

// Optional ggml epilogues are bound for the duration of one synchronous host submission.
struct Aux {
    void *ctx;
    int (*norm)(void *,void *,void *,void *,int,int);
    int (*geglu)(void *,void *,void *,void *,int,int);
    int (*reduce)(void *,void *,void *,void *,int);
    int (*convert)(void *,int,bool,cudaStream_t);
    uintptr_t *converted_host,*converted_device;
    int stock;
#ifdef PREFILL_SHORT_MAP
    uintptr_t *mapped_sources;
#endif
};
using at::Tensor;
using at::indexing::Slice;
#define API extern "C" __declspec(dllexport)
namespace {
Tensor tensor(Handle h) {
    if(!h) throw std::invalid_argument("missing tensor handle");
    using Impl=c10::intrusive_ptr<at::TensorImpl,at::UndefinedTensorImpl>;
    return Tensor(Impl::reclaim_copy(static_cast<at::TensorImpl *>(h)));
}
void checked(int code,const char *where) {
    if(code) throw std::runtime_error(std::string(where)+" ("+std::to_string(code)+")");
}
thread_local const Aux *active=nullptr;
#ifdef PREFILL_COMPAT
thread_local bool stable_arithmetic=false;
bool fused_math(){return active && !stable_arithmetic;}
int dense_method(const Matrix &w) {
    if(stable_arithmetic && ((w.rows==2816 && w.cols==8192)||(w.rows==8192 && w.cols==2816)))return 2;
    return w.method;
}
#else
bool fused_math(){return active!=nullptr;}
int dense_method(const Matrix &w){return w.method;}
#endif
Tensor normalized(const Tensor &x,Handle weight) {
    if(fused_math() && x.is_contiguous()) {
        auto out=at::empty_like(x);
        auto w=weight?tensor(weight):Tensor();
        if(weight && (w.scalar_type()!=at::kFloat || w.numel()!=x.size(-1) || !w.is_contiguous()))
            throw std::invalid_argument("RMSNorm weight");
        checked(active->norm(active->ctx,x.data_ptr(),weight?w.data_ptr():nullptr,out.data_ptr(),
                             int(x.size(-1)),int(x.numel()/x.size(-1))),"ggml rms");
        return out;
    }
    auto v=x*at::rsqrt(x.square().mean(-1,true)+1e-6);
    return weight?v*tensor(weight):v;
}
Tensor rms(const Tensor &x) {return normalized(x,nullptr);}
Tensor norm(const Tensor &x,Handle weight) {return normalized(x,weight);}
Tensor geglu(const Tensor &gate,const Tensor &up=Tensor()) {
    if(!fused_math()) {
        if(up.defined())return at::gelu(gate,"tanh")*up;
        auto halves=gate.chunk(2,-1);
        return at::gelu(halves[0],"tanh")*halves[1];
    }
    auto shape=gate.sizes().vec();
    if(!up.defined())shape.back()/=2;
    auto out=at::empty(shape,gate.options());
    checked(active->geglu(active->ctx,gate.data_ptr(),up.defined()?up.data_ptr():nullptr,out.data_ptr(),
                          int(shape.back()),int(out.numel()/shape.back())),"ggml geglu");
    return out;
}
Tensor reduce_experts(const Tensor &x,const Tensor &mix) {
    if(!fused_math())return (x*mix.unsqueeze(-1)).sum(1);
    auto out=at::empty({x.size(0),x.size(2)},x.options());
    checked(active->reduce(active->ctx,x.data_ptr(),mix.data_ptr(),out.data_ptr(),int(x.size(0))),"ggml reduce");
    return out;
}
Tensor rows(const Tensor &x,int first,int size) {return x.narrow(0,first,size);}
Tensor act_q8(const Tensor &x) {
    auto blocks=x.reshape({-1,32});
    auto scale=blocks.abs().amax(-1,true)/127;
    return (at::round(blocks/scale.clamp_min(1e-30))*scale).reshape_as(x);
}

void prepare_weight(NativePlan &p,Matrix &w) {
    if(!w.codes)return;
    auto bytes=tensor(w.codes),scales=tensor(w.scales),storage=tensor(w.storage);
    if(dense_method(w)==1) {
        int blocks=w.rows*w.cols/32;
        auto span=storage.view(at::kByte);
        auto dst=span.narrow(0,0,blocks*34).view({blocks,34});
        dst.narrow(1,0,2).copy_(scales.view({-1,2}));
        dst.narrow(1,2,32).copy_(bytes.view({-1,32}));
        span.narrow(0,blocks*34,256).zero_();
        if(w.vector_layout) {
            auto words=bytes.view(at::kInt).view({w.rows,-1});
            int size=int(words.size(1))/128*128;
            auto restored=words.narrow(1,0,size).reshape({w.rows,-1,32,4}).transpose(2,3).contiguous();
            dst.view({w.rows,-1,34}).narrow(1,0,size/8).narrow(2,2,32).copy_(
                    restored.view(at::kByte).reshape({w.rows,-1,32}));
        }
    } else if(w.vector_layout) {
        checked(p.fn.vec_unpack(bytes.data_ptr(),scales.data_ptr(),storage.data_ptr(),w.rows*w.cols,w.cols,p.compute),"unpack vector");
    } else {
        checked(p.fn.unpack(bytes.data_ptr(),scales.data_ptr(),storage.data_ptr(),w.rows*w.cols,p.compute),"unpack");
    }
}
Tensor dense(NativePlan &p,const Matrix &w,const Tensor &x) {
    auto storage=tensor(w.storage);
    int n=int(x.size(0));
    if(dense_method(w)==1) {
        auto out=at::empty({n,w.rows},x.options());
        checked(p.fn.matrix(p.ctx,storage.data_ptr(),x.contiguous().data_ptr(),nullptr,out.data_ptr(),8,w.cols,w.rows,n,0),"dense MMQ");
        return out;
    }
    auto a=(dense_method(w)==3?x:act_q8(x)).to(at::kHalf);
    auto weight=storage.narrow(0,0,w.rows*w.cols).view({w.rows,w.cols});
    if(dense_method(w)==2 || dense_method(w)==3) {
        auto out=at::empty({n,w.rows},a.options());
        checked(p.fn.blas(p.blas_handle,weight.data_ptr(),a.data_ptr(),out.data_ptr(),w.rows,w.cols,n),"dense cuBLAS");
        return out.to(at::kFloat);
    }
    return at::linear(a,weight).to(at::kFloat);
}
Tensor rotate(const Tensor &x,Handle weight,const Tensor &cos,const Tensor &sin) {
    auto halves=norm(x,weight).chunk(2,-1);
    return at::cat({halves[0]*cos-halves[1]*sin,halves[1]*cos+halves[0]*sin},-1);
}
Tensor attention(NativePlan &p,Layer &l,const Tensor &x,int start,bool local) {
    int n=int(x.size(0)),d=local?256:512,h=local?8:2;
    int past=local?std::min(start,1024):start;
    int extent=(past+n+255)/256*256;
    auto a=norm(x,l.attn_norm);
    auto raw=dense(p,l.dense[1],a).view({n,h,d});
    auto cos=rows(tensor(p.cos[local]),start,n).unsqueeze(1);
    auto sin=rows(tensor(p.sin[local]),start,n).unsqueeze(1);
    auto q=rotate(dense(p,l.dense[0],a).view({n,16,d}),l.q_norm,cos,sin);
    auto k=rotate(raw,l.k_norm,cos,sin).to(at::kHalf);
    auto v=rms(local?dense(p,l.dense[2],a).view({n,h,d}):raw).to(at::kHalf);
    std::array<Tensor,2> kv={tensor(l.key),tensor(l.value)};
    std::array<Tensor,2> input={k,v};
    std::array<Tensor,2> view;
    for(int j=0;j<2;j++) {
        auto &ring=kv[j], &src=input[j];
        if(local) {
            view[j]=rows(tensor(j?p.local_v:p.local_k),0,extent);
            int first=(start-past)%1024, lead=std::min(past,1024-first);
            int pos=start%1024, front=std::min(n,1024-pos);
            rows(view[j],0,lead).copy_(rows(ring,first,lead));
            rows(view[j],lead,past-lead).copy_(rows(ring,0,past-lead));
            rows(view[j],past,n).copy_(src);
            rows(ring,pos,front).copy_(rows(src,0,front));
            rows(ring,0,n-front).copy_(rows(src,front,n-front));
        } else {
            view[j]=rows(ring,0,extent);
            rows(ring,start,n).copy_(src);
        }
        rows(view[j],past+n,extent-past-n).zero_();
    }
    auto mask=tensor(p.mask).narrow(0,0,n*extent).view({n,extent});
    mask.zero_();
    auto pos=tensor(p.positions);
    auto row=rows(pos,0,n).unsqueeze(1);
    mask.narrow(1,past,extent-past).masked_fill_(rows(pos,0,extent-past).unsqueeze(0)>row,-INFINITY);
    if(local && past+n>1024) {
        mask.narrow(1,0,past).masked_fill_(rows(pos,0,past).unsqueeze(0)<=past+row-1024,-INFINITY);
    }
    auto out=at::empty_like(q);
    checked(p.fn.attention(p.ctx,q.data_ptr(),view[0].data_ptr(),view[1].data_ptr(),mask.data_ptr(),out.data_ptr(),n,extent,h,d),"flash");
    return norm(dense(p,l.dense[3],out.reshape({n,-1})),l.attn_post);
}
#ifdef PREFILL_LAST
// The final global layer needs KV for every position. Only its last query
// contributes to the prefill head, as in the final-logit reference graph.
void fill_last_kv(NativePlan &p,Layer &l,int n) {
    for(int start=0;start<n;start+=512) {
        int size=std::min(512,n-start);
        auto x=rows(tensor(p.residual[start/512]),0,size).to(at::kFloat);
        auto raw=dense(p,l.dense[1],norm(x,l.attn_norm)).view({size,2,512});
        auto cos=rows(tensor(p.cos[0]),start,size).unsqueeze(1);
        auto sin=rows(tensor(p.sin[0]),start,size).unsqueeze(1);
        rows(tensor(l.key),start,size).copy_(rotate(raw,l.k_norm,cos,sin));
        rows(tensor(l.value),start,size).copy_(rms(raw));
    }
}
Tensor last_attention(NativePlan &p,Layer &l,const Tensor &x,int pos) {
    const int extent=(pos+256)/256*256;
    auto qraw=dense(p,l.dense[0],norm(x,l.attn_norm)).view({1,16,512});
    auto q=rotate(qraw,l.q_norm,rows(tensor(p.cos[0]),pos,1).unsqueeze(1),
                  rows(tensor(p.sin[0]),pos,1).unsqueeze(1));
    auto k=rows(tensor(l.key),0,extent),v=rows(tensor(l.value),0,extent);
    const int pad=extent-pos-1;
    rows(k,pos+1,pad).zero_();
    rows(v,pos+1,pad).zero_();
    auto mask=tensor(p.mask).narrow(0,0,extent);
    mask.zero_();
    rows(mask,pos+1,pad).fill_(-INFINITY);
    auto out=at::empty_like(q);
    checked(p.fn.attention(p.ctx,q.data_ptr(),k.data_ptr(),v.data_ptr(),mask.data_ptr(),out.data_ptr(),1,extent,2,512),"last flash");
    return norm(dense(p,l.dense[3],out.reshape({1,-1})),l.attn_post);
}
#endif
constexpr int gate_bytes=1408*1584;
int down_bytes(const Layer &l){return 2816*22*(l.down_type==7?24:34);}
bool mapped_short(int n) {
#ifdef PREFILL_SHORT_MAP
    return active && active->mapped_sources && n<=256;
#else
    return false;
#endif
}
void plan_tables(NativePlan &p,int n) {
    for(int i=0;i<30;i++) {
        Layer &l=p.layers[i];
        auto state=tensor(l.state);
        state.copy_(tensor(l.saved));
        checked(p.fn.map(state.data_ptr(),p.device_directory+i*128,l.slots,p.compute),"directory");
    }
    checked(cudaMemcpyAsync(p.saved_directory,p.device_directory,30*128*sizeof(int),cudaMemcpyDeviceToHost,p.compute),"snapshot");
    checked(cudaStreamSynchronize(p.compute),"directory ready");
    p.fetch_bytes=p.restore_bytes=0;
    for(int i=0;i<30;i++) {
        Layer &l=p.layers[i];
        for(int e=0;e<128;e++) {
            int slot=p.saved_directory[i*128+e];
            if(slot< -1 || slot>=l.slots)throw std::runtime_error("invalid slot directory");
            // Workspace reservations consume a prefix of each expert plane.
            // A slot is usable only when both of its planes are outside that prefix.
            const bool missing=slot<l.overwritten_slots;
            p.host_directory[i*128+e]=missing?-1:slot;
            for(int j=0;j<2;j++) {
                int bytes=j?down_bytes(l):gate_bytes;
                auto addr=missing?p.stages[((i%2)*2+j)*128+e]:uintptr_t(l.gpu[j])+size_t(slot)*bytes;
                if(active && active->stock)addr=p.stages[((i%2)*2+j)*128]+size_t(e)*bytes;
#ifdef PREFILL_SHORT_MAP
                if(mapped_short(n) && missing)addr=active->mapped_sources[i*2+j]+size_t(e)*bytes;
#endif
                p.host_table[(i*2+j)*128+e]=addr;
                if(missing && !mapped_short(n))p.fetch_bytes+=bytes;
            }
        }
    }
    checked(cudaMemcpyAsync(p.device_table,p.host_table,30*2*128*sizeof(uintptr_t),cudaMemcpyHostToDevice,p.compute),"upload table");
    checked(cudaEventRecord(p.ready,p.compute),"table ready");
    checked(cudaStreamWaitEvent(p.transfer,p.ready),"transfer dependency");
}
void fetch(NativePlan &p,int i,int n) {
    auto &l=p.layers[i];
    if(i>=2)checked(cudaStreamWaitEvent(p.transfer,p.layers[i-2].finished),"staging reuse");
    if(!mapped_short(n))checked(p.fn.fetch(p.host_directory+i*128,p.host_table+i*256,l.host[0],l.host[1],down_bytes(l),p.transfer),"fetch");
    if(active && active->stock) {
        for(int j=0;j<2;j++) {
            int bytes=j?down_bytes(l):gate_bytes;
            for(int e=0;e<128;e++) {
                int slot=p.host_directory[i*128+e];
                if(slot<0)continue;
                auto dst=reinterpret_cast<void *>(p.host_table[(i*2+j)*128+e]);
                auto src=reinterpret_cast<char *>(l.gpu[j])+size_t(slot)*bytes;
                checked(cudaMemcpyAsync(dst,src,bytes,cudaMemcpyDeviceToDevice,p.transfer),"stage resident");
            }
        }
        auto *down=reinterpret_cast<char *>(p.host_table[(i*2+1)*128]);
        if(l.down_type==7)checked(active->convert(down,128,false,p.transfer),"stage A2");
        checked(cudaMemsetAsync(down+size_t(128)*down_bytes(l),0,512,p.transfer),"down tail padding");
    }
    checked(cudaEventRecord(l.fetched,p.transfer),"fetched");
}
Tensor compute_layer(NativePlan &p,int i,int n) {
    auto &l=p.layers[i];
    for(auto &w:l.dense)prepare_weight(p,w);
    Tensor last;
#ifdef PREFILL_LAST
    const bool last_only=fused_math() && i==29 && n>256;
    if(last_only)fill_last_kv(p,l,n);
#else
    const bool last_only=false;
#endif
    const int work=last_only?1:n;
    const bool stock=active && active->stock;
    bool convert=active && active->converted_device && l.down_type==7 && n>=16384;
    for(int base=0;base<work;base+=p.group_size) {
        int count=std::min(work-base,p.group_size);
        auto ids=rows(tensor(p.group_ids),0,count), a=rows(tensor(p.group_in),0,count);
        auto mix=rows(tensor(p.mix),0,count);
        auto attended=tensor(p.attended),shared=tensor(p.shared);
        for(int off=0;off<count;off+=512) {
            int start=last_only?n-1:base+off,size=std::min(512,count-off);
            auto x=rows(tensor(p.residual[start/512]),last_only?start%512:0,size).to(at::kFloat);
#ifdef PREFILL_LAST
            auto v=x+(last_only?last_attention(p,l,x,start):attention(p,l,x,start,(i+1)%6!=0));
#else
            auto v=x+attention(p,l,x,start,(i+1)%6!=0);
#endif
            rows(attended,off,size).copy_(v);
            auto s=norm(v,l.ffn_norm);
            auto gated=geglu(dense(p,l.dense[4],s),dense(p,l.dense[5],s));
            rows(shared,off,size).copy_(norm(dense(p,l.dense[6],gated),l.shared_post));
            auto input=(rms(v)*tensor(l.route_scale)/std::sqrt(2816.)).to(at::kHalf);
            auto top=at::linear(input,tensor(l.router)).to(at::kFloat).softmax(-1).topk(8);
            auto prob=std::get<0>(top),index=std::get<1>(top);
            rows(mix,off,size).copy_(prob/prob.sum(-1,true)*tensor(l.expert_scale).index({index}));
            rows(ids,off,size).copy_(index);
            rows(a,off,size).copy_(norm(v,l.expert_pre));
        }
        if(!base)checked(cudaStreamWaitEvent(p.compute,l.fetched),"weights ready");
        if(!base && convert) {
            const int bytes=down_bytes(l);
            for(int e=0;e<128;e++) {
                auto src=reinterpret_cast<void *>(p.host_table[i*256+128+e]);
                auto dst=reinterpret_cast<void *>(active->converted_host[e]);
                checked(cudaMemcpyAsync(dst,src,bytes,cudaMemcpyDeviceToDevice,p.compute),"A2 staging");
            }
            for(int e=0;e<128;e+=16)
                checked(active->convert(reinterpret_cast<void *>(active->converted_host[e]),16,false,p.compute),"A2 to ggml");
        }
        auto output=tensor(p.group_out);
        auto gu=output.narrow(0,0,count*8*1408).view({count,8,1408});
        void *gate_weights=stock?reinterpret_cast<void *>(p.host_table[i*256]):p.device_table+i*256;
        checked(p.fn.matrix(p.ctx,gate_weights,a.data_ptr(),ids.data_ptr(),gu.data_ptr(),12,2816,1408,count,stock?0:1),"experts gate/up");
        auto act=geglu(gu);
        auto down=output.narrow(0,0,count*8*2816).view({count,8,2816});
        void *down_weights=stock?reinterpret_cast<void *>(p.host_table[i*256+128]):
                           (convert?active->converted_device:p.device_table+i*256+128);
        int layout=stock?0:(l.down_type==7 && !convert?2:1);
        checked(p.fn.matrix(p.ctx,down_weights,act.data_ptr(),ids.data_ptr(),down.data_ptr(),l.down_type,704,2816,count,layout),"experts down");
        if(base+count==work)checked(cudaEventRecord(l.finished,p.compute),"release stage");
        for(int off=0;off<count;off+=512) {
            int start=last_only?n-1:base+off,size=std::min(512,count-off);
            auto routed=norm(reduce_experts(rows(down,off,size),rows(mix,off,size)),l.expert_post);
            auto value=(rows(attended,off,size)+norm(rows(shared,off,size)+routed,l.post))*tensor(l.layer_scale);
            if(i==29 && start+size==n)last=value.select(0,size-1).clone();
            if(!last_only)rows(tensor(p.residual[start/512]),0,size).copy_(value);
        }
    }
    return last;
}
}
API size_t prefill_aux_size(){return sizeof(Aux);}
API size_t prefill_plan_size(){return sizeof(NativePlan);}
API int prefill_request(NativePlan *plan,const int *ids,int n,bool fixed,char *error,size_t size) {
    if(!plan || !ids || n<1 || n>plan->capacity || n>32768 || !error || !size)return -1;
    auto &p=*plan;
    try {
        checked(cudaStreamSynchronize(p.compute),"request boundary");
        checked(cudaStreamSynchronize(p.transfer),"copy boundary");
        for(int j=0;j<n;j++)if(ids[j]<0 || ids[j]>=262144)throw std::invalid_argument("token ID");
        std::memcpy(p.host_input,ids,n*sizeof(int));
        checked(cudaMemcpyAsync(p.device_input,p.host_input,n*sizeof(int),cudaMemcpyHostToDevice,p.compute),"input");
        plan_tables(p,n);
        fetch(p,0,n);
        for(int start=0;start<n;start+=512) {
            int count=std::min(512,n-start);
            auto dst=rows(tensor(p.residual[start/512]),0,count);
            auto x=at::empty({count,2816},dst.options().dtype(at::kFloat));
            checked(p.fn.embed(p.embedding,p.device_input+start,x.data_ptr(),count,p.compute),"embedding");
            dst.copy_(x);
        }
        Tensor last;
        for(int i=0;i<30;i++) {
            if(i+1<30)fetch(p,i+1,n);
            last=compute_layer(p,i,n);
        }
        auto normalized=norm(last,p.output_norm);
        checked(p.fn.gemv(p.head_w,p.head_s,normalized.data_ptr(),p.head_out,p.head_q,p.head_scale,262144,2816,p.compute),"Q8 head");
        auto logits=tensor(p.logits);
        auto raw=at::from_blob(p.head_out,{262144},logits.options());
        logits.copy_(30*(raw/30).tanh());
        auto pick=fixed?logits.clone():logits;
        if(fixed) for(int id:{1,50,106})pick.select(0,id).fill_(-INFINITY);
        auto token=tensor(p.token_id);
        at::argmax_out(token,pick.view({-1,1}),0);
        tensor(p.token_pos).fill_(n);
        for(int i=0;i<30;i++) {
            auto &l=p.layers[i];
            const int overwritten=std::min(l.slots,l.overwritten_slots);
            if(overwritten) {
                // Decode refills these slots from immutable host weights on demand.
                auto state=tensor(l.state);
                state.narrow(0,0,overwritten).fill_(-1);
                state.narrow(0,128,overwritten).zero_();
            }
        }
        checked(cudaStreamSynchronize(p.compute),"cache invalidation complete");
        return 0;
    } catch(const std::exception &e) {
        const auto transfer_status=cudaStreamSynchronize(p.transfer);
        const auto compute_status=cudaStreamSynchronize(p.compute);
        std::snprintf(error,size,"%s; stream transfer=%s compute=%s",e.what(),
                cudaGetErrorString(transfer_status),cudaGetErrorString(compute_status));
        return -2;
    }
}
API int prefill_request_fused(NativePlan *p,const Aux *aux,const int *ids,int n,bool fixed,char *err,size_t bytes) {
    if(active || !aux || !aux->norm || !aux->geglu || !aux->reduce || !aux->ctx)return -1;
    struct Scope { ~Scope(){
        active=nullptr;
#ifdef PREFILL_COMPAT
        stable_arithmetic=false;
#endif
    } } scope;
    active=aux;
#ifdef PREFILL_COMPAT
    stable_arithmetic=n<=PREFILL_COMPAT;
#endif
    return prefill_request(p,ids,n,fixed,err,bytes);
}
