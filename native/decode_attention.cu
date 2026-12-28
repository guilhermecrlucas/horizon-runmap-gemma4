#include "attention.cu"

// Stage one splits the key sequence between CTAs. Each dot uses the oracle warp order.
template<int D, int G>
__global__ void split_scores(const float *query, const half *keys, const long long *pos,
                             float *scores, int extent) {
    int h=blockIdx.y, lane=threadIdx.x%32;
    int t=blockIdx.x*8+threadIdx.x/32;
    if (t >= extent || t > *pos) return;
    int base=(t*(16/G)+h/G)*D;
    float dot=0;
    for (int j=lane;j<D;j+=32)
        dot=fmaf(query[h*D+j], __half2float(keys[base+j]), dot);
    for (int d=16;d;d/=2) dot+=__shfl_down_sync(0xffffffff,dot,d);
    if (!lane) scores[h*extent+t]=dot;
}

// The denominator uses the same 16 warp partials as attend<...,16>.
__global__ void split_probabilities(float *scores, float *den, int extent, const long long *pos) {
    __shared__ float work[16];
    int h=blockIdx.x, tid=threadIdx.x, lane=tid%32, warp=tid/32;
    int n=int(min(*pos+1,static_cast<long long>(extent)));
    float *row=scores+h*extent;
    float peak=-CUDART_INF_F;
    for(int t=tid;t<n;t+=512) peak=fmaxf(peak,row[t]);
    for(int d=16;d;d/=2) peak=fmaxf(peak,__shfl_xor_sync(0xffffffff,peak,d));
    if(!lane) work[warp]=peak;
    __syncthreads();
    peak=work[0];
    for(int i=1;i<16;i++) peak=fmaxf(peak,work[i]);
    __syncthreads();
    float sum=0;
    for(int t=tid;t<n;t+=512){float p=expf(row[t]-peak);row[t]=p;sum+=p;}
    for(int d=16;d;d/=2) sum+=__shfl_down_sync(0xffffffff,sum,d);
    if(!lane) work[warp]=sum;
    __syncthreads();
    if(!tid){sum=0;for(int w=0;w<16;++w)sum+=work[w];den[h]=sum;}
}

template<int D,int G>
__global__ void split_values(const half *values,const float *scores,const float *den,
                             float *out,int extent,const long long *pos) {
    int h=blockIdx.y,j=blockIdx.x*32+threadIdx.x;
    int n=int(min(*pos+1,static_cast<long long>(extent)));
    float acc=0;
    for(int t=0;t<n;++t)
        acc=fmaf(scores[h*extent+t],__half2float(values[(t*(16/G)+h/G)*D+j]),acc);
    out[h*D+j]=acc/den[h];
}

// One warp computes both QK dots sharing a KV head.
__global__ void local_scores(const float *q,const half *k,const long long *pos,
                             float *scores,int extent) {
    int kv=blockIdx.y, lane=threadIdx.x%32;
    int t=blockIdx.x*8+threadIdx.x/32;
    if(t>=extent || t>*pos) return;
    float a=0,b=0;
    #pragma unroll
    for(int j=lane;j<256;j+=32) {
        float x=__half2float(k[(t*8+kv)*256+j]);
        a=fmaf(q[2*kv*256+j],x,a);
        b=fmaf(q[(2*kv+1)*256+j],x,b);
    }
    for(int d=16;d;d/=2) {
        a+=__shfl_down_sync(0xffffffff,a,d);
        b+=__shfl_down_sync(0xffffffff,b,d);
    }
    if(!lane) {
        scores[(2*kv)*extent+t]=a;
        scores[(2*kv+1)*extent+t]=b;
    }
}

// Each thread still visits the physical cache slots in order.
template<int N>
__device__ __forceinline__ float window_chunk(const half *v,const float *p,float acc) {
    half tile[N];
    #pragma unroll
    for(int r=0;r<N;r++) tile[r]=v[r*2048];
    // Keep the strided loads together, ahead of the dependent FMA chain.
    __syncwarp();
    #pragma unroll
    for(int r=0;r<N;r++) acc=fmaf(p[r],__half2float(tile[r]),acc);
    return acc;
}

__global__ void local_values(const half *values,const float *scores,const float *den,
                             float *out,int extent,const long long *pos) {
    int h=blockIdx.y, j=blockIdx.x*32+threadIdx.x;
    int n=int(min(*pos+1,static_cast<long long>(extent)));
    const half *v=values+(h/2)*256+j;
    const float *p=scores+h*extent;
    float acc=0;
    int t=0;
    for(;t+128<=n;t+=128) acc=window_chunk<128>(v+t*2048,p+t,acc);
    for(;t+32<=n;t+=32) acc=window_chunk<32>(v+t*2048,p+t,acc);
    for(;t<n;t++) acc=fmaf(p[t],__half2float(v[t*2048]),acc);
    out[h*256+j]=acc/den[h];
}

extern "C" __declspec(dllexport) int local_attend(const float *q,const half *k,const half *v,float *y,
                  int width,int capacity,const long long *pos,float *scores,float *den,bool split,cudaStream_t st) {
    if(capacity<1 || capacity>4608 || (width!=256 && width!=512)) return cudaErrorInvalidValue;
    if(width==256 && capacity==1024 && pos && scores && den) {
        local_scores<<<dim3(128,8),256,0,st>>>(q,k,pos,scores,capacity);
        split_probabilities<<<16,512,0,st>>>(scores,den,capacity,pos);
        local_values<<<dim3(8,16),32,0,st>>>(v,scores,den,y,capacity,pos);
    } else if(width==256 || !split) {
        if(width==256) attend<256,2,16><<<16,512,capacity*4,st>>>(q,k,v,y,capacity,pos);
        else attend<512,8,16><<<16,512,capacity*4,st>>>(q,k,v,y,capacity,pos);
    } else {
        split_scores<512,8><<<dim3((capacity+7)/8,16),256,0,st>>>(q,k,pos,scores,capacity);
        split_probabilities<<<16,512,0,st>>>(scores,den,capacity,pos);
        split_values<512,8><<<dim3(16,16),32,0,st>>>(v,scores,den,y,capacity,pos);
    }
    return cudaGetLastError();
}
