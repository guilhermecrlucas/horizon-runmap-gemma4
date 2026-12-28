#define long_decode historical_decode
#define long_prefill historical_prefill
#include "context_attention.cu"
#undef long_decode
#undef long_prefill

constexpr int block_keys=256;
// ordered_full reads each KV head once per query. Above this length partials + combine is faster.
constexpr int ordered_limit=512;
__global__ void partials(const float *q,const half *k,const half *v,const long long *position,
                         float *parts,int capacity) {
    int length=int(min(*position+1,(long long)capacity));
    int first=blockIdx.x*block_keys;
    if(length<=ordered_limit || first>=length) return;
    int kv=blockIdx.y,tid=threadIdx.x,warp=tid/32,lane=tid%32;
    int count=min(block_keys,length-first);
    __shared__ float query[8][512],scores[8][block_keys];
    for(int j=tid;j<8*512;j+=256) query[j/512][j%512]=q[kv*8*512+j];
    __syncthreads();
    for(int i=warp;i<count;i+=8) {
        float dots[8]={};
        const half *key=k+((first+i)*2+kv)*512;
        #pragma unroll
        for(int j=0;j<512;j+=32) {
            float x=__half2float(key[j+lane]);
            #pragma unroll
            for(int h=0;h<8;h++) dots[h]=fmaf(query[h][j+lane],x,dots[h]);
        }
        #pragma unroll
        for(int h=0;h<8;h++) {
            for(int delta=16;delta;delta/=2) dots[h]+=__shfl_down_sync(0xffffffff,dots[h],delta);
            if(!lane) scores[h][i]=dots[h];
        }
    }
    __syncthreads();
    int blocks=capacity/block_keys;
    float *base=parts+(kv*8*blocks+blockIdx.x)*514;
    float peak=-CUDART_INF_F;
    for(int i=lane;i<count;i+=32) peak=fmaxf(peak,scores[warp][i]);
    for(int d=16;d;d/=2) peak=fmaxf(peak,__shfl_xor_sync(0xffffffff,peak,d));
    float sum=0.f;
    for(int i=lane;i<count;i+=32) {
        float p=expf(scores[warp][i]-peak);
        scores[warp][i]=p;
        sum+=p;
    }
    for(int d=16;d;d/=2) sum+=__shfl_down_sync(0xffffffff,sum,d);
    if(!lane) { base[warp*blocks*514+512]=peak; base[warp*blocks*514+513]=sum; }
    __syncthreads();
    float2 acc[8]={};
    // Let the compiler issue several V loads ahead of the ordered accumulations.
    // Keep one accumulator per output and the same 256-key reduction boundaries.
    #pragma unroll 32
    for(int i=0;i<count;i++) {
        float2 x=__half22float2(reinterpret_cast<const half2*>(v+((first+i)*2+kv)*512)[tid]);
        #pragma unroll
        for(int h=0;h<8;h++) {
            acc[h].x=fmaf(scores[h][i],x.x,acc[h].x);
            acc[h].y=fmaf(scores[h][i],x.y,acc[h].y);
        }
    }
    #pragma unroll
    for(int h=0;h<8;h++) {
        base[h*blocks*514+2*tid]=acc[h].x;
        base[h*blocks*514+2*tid+1]=acc[h].y;
    }
}

__global__ void combine(const float *parts,float *out,const long long *pos,int capacity) {
    int n=int(min(*pos+1,(long long)capacity));
    if(n<=ordered_limit) return;
    int h=blockIdx.x,tid=threadIdx.x,count=(n+block_keys-1)/block_keys;
    const float *base=parts+h*(capacity/block_keys)*514;
    __shared__ float scale[128],den;
    if(!tid) {
        float peak=-CUDART_INF_F;
        for(int i=0;i<count;i++) peak=fmaxf(peak,base[i*514+512]);
        float s=0;
        for(int i=0;i<count;i++) {
            scale[i]=expf(base[i*514+512]-peak);
            s=fmaf(scale[i],base[i*514+513],s);
        }
        den=s;
    }
    __syncthreads();
    float a=0,b=0;
    for(int i=0;i<count;i++) {
        a=fmaf(scale[i],base[i*514+tid],a);
        b=fmaf(scale[i],base[i*514+256+tid],b);
    }
    out[h*512+tid]=a/den;
    out[h*512+256+tid]=b/den;
}

extern "C" __declspec(dllexport) int flash_decode(const float *q,const half *k,const half *v,float *y,
        const long long *pos,float *scratch,float *parts,int capacity,cudaStream_t st) {
    if(capacity<8192 || capacity>32768 || capacity%block_keys) return cudaErrorInvalidValue;
    ordered_full<512,8,16><<<16,512,4096*sizeof(float),st>>>(q,k,v,y,capacity,pos,scratch,ordered_limit);
    partials<<<dim3(capacity/block_keys,2),256,0,st>>>(q,k,v,pos,parts,capacity);
    combine<<<16,256,0,st>>>(parts,y,pos,capacity);
    return cudaGetLastError();
}
