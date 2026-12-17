#include "fast.cu"
#include <cuda_fp16.h>

// Per-slot last access. Reserve every current hit before selecting any victim.
__global__ void acquire(const long long *ids,int cap,int *owner,int *age,
                        int *slots,int *missing,int *clock,int *miss_count) {
    if (threadIdx.x) return;
    int stamp=*clock;
    for (int r=0;r<8;r++) {
        int s=0;
        while (s<cap && owner[s]!=ids[r]) ++s;
        missing[r]=(s==cap);
        slots[r]=s;
        if (s<cap) age[s]=stamp+r+1;
    }
    for (int r=0;r<8;r++) if (missing[r]) {
        int s=0;
        if (cap) {
            for (int j=1;j<cap;j++) if (age[j]<age[s]) s=j;
            owner[s]=ids[r];
            age[s]=stamp+r+1;
        } else s=r;
        slots[r]=s;
        ++*miss_count;
    }
    *clock=stamp+8;
}

#include "acquire_warp.cuh"

static inline void launch_acquire(const long long *ids, int cap, int *state, cudaStream_t stream) {
    if (cap > 0 && cap <= 64)
        acquire_warp<false><<<1,32,0,stream>>>(ids,cap,state);
    else
        acquire<<<1,1,0,stream>>>(ids,cap,state,state+128,state+256,state+264,state+272,state+273);
}

__global__ void fill(const uint4 *host,const long long *ids,uint4 *gpu,
                     const int *slots,const int *missing,int words) {
    int rank=blockIdx.y;
    if (!missing[rank]) return;
    for (int i=blockIdx.x*blockDim.x+threadIdx.x;i<words;i+=blockDim.x*gridDim.x)
        gpu[size_t(slots[rank])*words+i]=host[size_t(ids[rank])*words+i];
}

API int cached(const long long *ids,int cap,int *state,const uint4 *hg,const uint4 *hd,
               byte *gu,byte *dn,const float *x,float *act,float *out,signed char *qx,
               float *sx,bool wide,bool q5,cudaStream_t stream) {
    int *slots=state+256,*miss=slots+8;
    launch_acquire(ids,cap,state,stream);
    fill<<<dim3(32,8),128,0,stream>>>(hg,ids,(uint4*)gu,slots,miss,1408*1584/16);
    fill<<<dim3(32,8),128,0,stream>>>(hd,ids,(uint4*)dn,slots,miss,2816*22*(q5?24:34)/16);
    quantize<<<11,256,0,stream>>>(x,qx,sx,2816,wide);
    gate_up<<<704,256,0,stream>>>(gu,slots,(int*)qx,sx,act);
    quantize<<<22,256,0,stream>>>(act,qx,sx,5632,false);
    if(q5) down<true><<<2816,256,0,stream>>>(dn,slots,(int*)qx,sx,out);
    else down<false><<<2816,256,0,stream>>>(dn,slots,(int*)qx,sx,out);
    return cudaGetLastError();
}

__global__ void embed(const byte *base,const long long *token,float *out) {
    int i=blockIdx.x*256+threadIdx.x;
    const byte *b=base+(size_t(*token)*88+i/32)*34;
    float v=hf(*(const halfbits*)b)*((const signed char*)(b+2))[i%32];
    out[i]=hf(hr(v))*sqrtf(2816.f);
}
API int embed_token(const byte *base,const long long *token,float *out,cudaStream_t stream) {
    embed<<<11,256,0,stream>>>(base,token,out);
    return cudaGetLastError();
}

__global__ void advance(cudaGraphConditionalHandle handle,int *count,const int *limit,
                        const long long *token,long long *history,const int *stop) {
    int i=(*count)++;
    history[i]=*token;
    bool eos=*token==1 || *token==50 || *token==106;
    cudaGraphSetConditional(handle,*count<*limit && !(*stop && eos));
}

#define TRY(call) do { if ((err=(call))!=cudaSuccess) goto cleanup; } while(0)
API int make_loop(cudaGraph_t step,int *count,const int *limit,const long long *token,
                  long long *history,const int *stop,cudaGraphExec_t *exec) {
    cudaGraph_t root=nullptr;
    cudaGraphNode_t loop,body,tail,clear;
    cudaGraphConditionalHandle handle;
    cudaGraphNodeParams branch{};
    cudaKernelNodeParams kernel{};
    cudaMemsetParams reset{};
    cudaError_t err=cudaSuccess;
    void *args[]={&handle,&count,&limit,&token,&history,&stop};
    TRY(cudaGraphCreate(&root,0));
    TRY(cudaGraphConditionalHandleCreate(&handle,root,1,cudaGraphCondAssignDefault));
    reset.dst=count; reset.width=1; reset.height=1; reset.elementSize=4;
    TRY(cudaGraphAddMemsetNode(&clear,root,nullptr,0,&reset));
    branch.type=cudaGraphNodeTypeConditional;
    branch.conditional.handle=handle;
    branch.conditional.type=cudaGraphCondTypeWhile;
    branch.conditional.size=1;
    TRY(cudaGraphAddNode(&loop,root,&clear,1,&branch));
    TRY(cudaGraphAddChildGraphNode(&body,branch.conditional.phGraph_out[0],nullptr,0,step));
    kernel.func=(void*)advance; kernel.gridDim=dim3(1); kernel.blockDim=dim3(1); kernel.kernelParams=args;
    TRY(cudaGraphAddKernelNode(&tail,branch.conditional.phGraph_out[0],&body,1,&kernel));
    TRY(cudaGraphInstantiate(exec,root,0));
cleanup:
    if(root) cudaGraphDestroy(root);
    return err;
}
