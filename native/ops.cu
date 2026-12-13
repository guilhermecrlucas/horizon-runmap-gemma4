#include "fast.cu"
#include <cuda_fp16.h>
#include <cfloat>

__device__ float rms_sum(float part,float *buf) {
    int lane=threadIdx.x%32,warp=threadIdx.x/32;
    part=sumwarp(part);
    if (!lane) buf[warp]=part;
    __syncthreads();
    if (!warp) {
        part=lane<blockDim.x/32?buf[lane]:0;
        part=sumwarp(part);
        if (!lane) buf[0]=rsqrtf(part/2816.f+1e-6f);
    }
    __syncthreads();
    return buf[0];
}

// A single CTA owns the full vector and each warp owns consecutive Q8 groups.
__global__ void norm_quant(const float *x,const float *w,signed char *q,float *sx,bool wide) {
    __shared__ float work[32],values[2816];
    int tid=threadIdx.x,lane=tid%32;
    float part=0;
    for(int i=tid;i<2816;i+=blockDim.x) part+=x[i]*x[i];
    float inv=rms_sum(part,work);
    for(int i=tid;i<2816;i+=blockDim.x) values[i]=x[i]*inv*w[i];
    __syncthreads();
    int width=wide?256:32;
    for(int base=tid/32*width;base<2816;base+=blockDim.x/32*width) {
        float peak=0;
        for(int j=lane;j<width;j+=32) peak=fmaxf(peak,fabsf(values[base+j]));
        for(int d=16;d;d/=2) peak=fmaxf(peak,__shfl_xor_sync(0xffffffff,peak,d));
        float scale=__fdiv_rn(peak,127.f);
        for(int j=lane;j<width;j+=32) {
            q[base+j]=scale?__float2int_rn(__fdiv_rn(values[base+j],scale)):0;
            if(!lane) sx[(base+j)/32]=scale;
        }
    }
}

__global__ void route_all(const float *x,const float *scale,const halfbits *matrix,
        const float *experts,float *weights,long long *ids) {
    __shared__ float work[32],a[2816],scores[128];
    int tid=threadIdx.x,warp=tid/32,lane=tid%32;
    float p=0;
    for(int i=tid;i<2816;i+=blockDim.x) p+=x[i]*x[i];
    float inv=rms_sum(p,work);
    for(int i=tid;i<2816;i+=blockDim.x) a[i]=hf(hr(x[i]*inv*scale[i]/sqrtf(2816.f)));
    __syncthreads();
    for(int row=warp;row<128;row+=blockDim.x/32) {
        float dot=0;
        for(int i=lane;i<2816;i+=32) dot=fmaf(a[i],hf(matrix[row*2816+i]),dot);
        dot=sumwarp(dot);
        if(!lane) scores[row]=hf(hr(dot));
    }
    __syncthreads();
    if(!tid) {
        float peak=-FLT_MAX,den=0,total=0;
        for(int j=0;j<128;j++) peak=fmaxf(peak,scores[j]);
        for(int j=0;j<128;j++){scores[j]=expf(scores[j]-peak); den+=scores[j];}
        for(int rank=0;rank<8;rank++) {
            int best=0;
            for(int j=1;j<128;j++) if(scores[j]>scores[best]) best=j;
            ids[rank]=best; weights[rank]=scores[best]/den;
            total+=weights[rank]; scores[best]=-1;
        }
        for(int r=0;r<8;r++) weights[r]=weights[r]/total*experts[ids[r]];
    }
}

__global__ void post(const float *x,const float *a,const float *b,const float *weight,
                     const float *scale,float *out) {
    __shared__ float work[32];
    float part=0;
    for(int i=threadIdx.x;i<2816;i+=blockDim.x) {
        float v=a[i]+b[i]; part+=v*v;
    }
    float inv=rms_sum(part,work);
    for(int i=threadIdx.x;i<2816;i+=blockDim.x)
        out[i]=(x[i]+(a[i]+b[i])*inv*weight[i])*scale[0];
}

__global__ void up_act(const int *w,const halfbits *ws,const int *x,const float *xs,
                       const float *gate,float *out) {
    int row=blockIdx.x*8+threadIdx.x/32,lane=threadIdx.x%32;
    float acc=0;
    for(int word=lane;word<704;word+=32) {
        float s=hf(ws[row*88+word/8])*xs[word/8];
        acc=fmaf(float(dp(w[row*704+word],x[word],0)),s,acc);
    }
    acc=sumwarp(acc);
    if(!lane) {
        float g=gate[row],u=hf(hr(acc));
        out[row]=.5f*g*(1.f+tanhf(.7978845608f*g*(1.f+.044715f*g*g)))*u;
    }
}

API int norm_q(const float *x,const float *w,signed char *q,float *s,bool wide,cudaStream_t st) {
    norm_quant<<<1,256,0,st>>>(x,w,q,s,wide); return cudaGetLastError();
}
API int shared_gu(const int *g,const halfbits *gs,const int *u,const halfbits *us,const int *q,
        const float *s,float *go,float *out,cudaStream_t st) {
    dense<<<264,256,0,st>>>(g,gs,q,s,go,2112,2816);
    up_act<<<264,256,0,st>>>(u,us,q,s,go,out); return cudaGetLastError();
}
API int router(const float *x,const float *scale,const halfbits *w,const float *es,float *weights,
               long long *ids,cudaStream_t st) {
    route_all<<<1,512,0,st>>>(x,scale,w,es,weights,ids); return cudaGetLastError();
}
API int finish_layer(const float *x,const float *a,const float *b,const float *w,const float *s,
        float *out,cudaStream_t st) {
    post<<<1,256,0,st>>>(x,a,b,w,s,out); return cudaGetLastError();
}
API int expert_pre(const byte *gu,const byte *dn,Slots slots,float *act,float *out,signed char *qx,
                   float *sx,bool q5,cudaStream_t st) {
    gate_up<<<704,256,0,st>>>(gu,slots,(int*)qx,sx,act);
    quantize<<<22,256,0,st>>>(act,qx,sx,5632,false);
    if(q5) down<true><<<2816,256,0,st>>>(dn,slots,(int*)qx,sx,out);
    else down<false><<<2816,256,0,st>>>(dn,slots,(int*)qx,sx,out);
    return cudaGetLastError();
}
