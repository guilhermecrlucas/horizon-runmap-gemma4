#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <math_constants.h>

template<int D,int GROUP,int WARPS,bool NORMALIZE_FIRST=false>
__global__ void attend(const float *q,const half *k,const half *v,float *y,int extent,
                       const long long *position=nullptr) {
    const int n=position ? int(min(*position+1, static_cast<long long>(extent))) : extent;
    extern __shared__ float scores[];
    __shared__ float partial[WARPS];
    int h=blockIdx.x, tid=threadIdx.x, lane=tid%32, warp=tid/32;
    constexpr int stride=16/GROUP*D;
    int kv=(h/GROUP)*D;
    float query[D/32];
    for(int j=0;j<D/32;j++) query[j]=q[h*D+j*32+lane];
    float local=-CUDART_INF_F;
    for(int t=warp;t<n;t+=WARPS) {
        float dot=0;
        for(int j=0;j<D/32;j++) dot=fmaf(query[j],__half2float(k[t*stride+kv+j*32+lane]),dot);
        for(int s=16;s;s/=2) dot+=__shfl_down_sync(0xffffffff,dot,s);
        if(!lane){scores[t]=dot; local=fmaxf(local,dot);}
    }
    if(!lane) partial[warp]=local;
    __syncthreads();
    float peak=partial[0];
    for(int i=1;i<WARPS;i++) peak=fmaxf(peak,partial[i]);
    __syncthreads();
    float sum=0;
    for(int t=tid;t<n;t+=blockDim.x) {
        float p=expf(scores[t]-peak); scores[t]=p; sum+=p;
    }
    for(int s=16;s;s/=2) sum+=__shfl_down_sync(0xffffffff,sum,s);
    if(!lane) partial[warp]=sum;
    __syncthreads();
    sum=0;
    for(int j=0;j<WARPS;j++) sum+=partial[j];
    if constexpr(NORMALIZE_FIRST) {
        for(int t=tid;t<n;t+=blockDim.x) scores[t]=scores[t]/sum;
        __syncthreads();
    }
    for(int j=tid;j<D;j+=blockDim.x) {
        float acc=0;
        for(int t=0;t<n;t++) acc=fmaf(scores[t],__half2float(v[t*stride+kv+j]),acc);
        y[h*D+j]=NORMALIZE_FIRST?acc:acc/sum;
    }
}

extern "C" __declspec(dllexport) int attention_position(const float *q,const half *k,const half *v,
        float *y,int d,int capacity,const long long *position,bool normalize_first,cudaStream_t stream) {
    if (!position || capacity<1 || capacity>4096 || (d!=256 && d!=512)) return cudaErrorInvalidValue;
    const size_t shared=capacity*sizeof(float);
    if (d==256) {
        if (normalize_first) attend<256,2,16,true><<<16,512,shared,stream>>>(q,k,v,y,capacity,position);
        else attend<256,2,16><<<16,512,shared,stream>>>(q,k,v,y,capacity,position);
    } else {
        if (normalize_first) attend<512,8,16,true><<<16,512,shared,stream>>>(q,k,v,y,capacity,position);
        else attend<512,8,16><<<16,512,shared,stream>>>(q,k,v,y,capacity,position);
    }
    return cudaGetLastError();
}

extern "C" __declspec(dllexport) int attention(const float *q,const half *k,const half *v,
        float *y,int d,int n,int warps,cudaStream_t stream) {
    if(n<1 || n>4096 || (d!=256 && d!=512) || (warps!=4 && warps!=16 && warps!=32)) return cudaErrorInvalidValue;
    if(d==256 && warps==4) attend<256,2,4><<<16,128,n*4,stream>>>(q,k,v,y,n);
    if(d==256 && warps==16) attend<256,2,16><<<16,512,n*4,stream>>>(q,k,v,y,n);
    if(d==512 && warps==4) attend<512,8,4><<<16,128,n*4,stream>>>(q,k,v,y,n);
    if(d==512 && warps==16) attend<512,8,16><<<16,512,n*4,stream>>>(q,k,v,y,n);
    if(d==256 && warps==32) attend<256,2,16,true><<<16,512,n*4,stream>>>(q,k,v,y,n);
    if(d==512 && warps==32) attend<512,8,16,true><<<16,512,n*4,stream>>>(q,k,v,y,n);
    return cudaGetLastError();
}
