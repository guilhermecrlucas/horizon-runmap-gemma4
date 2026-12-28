#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <mma.h>
#include <math_constants.h>
using namespace nvcuda;

// Each CTA owns sixteen consecutive queries for one GQA head. Scores, the
// rolling maximum and normalizer never leave shared memory.
template<int width>
__global__ void attention_tiles(const half *q,const half *keys,const half *values,float *out,
        int n,int nk,int stride,int heads,int origin,int window) {
    __shared__ __align__(32) float scores[16][64],tile[16][width];
    __shared__ __align__(32) half probs[16][64];
    __shared__ float maximum[16],denom[16],rescale[16];
    int qb=blockIdx.x*16,head=blockIdx.y,kh=head/(16/heads);
    int warp=threadIdx.x/32,lane=threadIdx.x%32;
    auto result=out+(qb*16+head)*width;
    auto queries=q+(qb*16+head)*width;
    keys+=kh*width;
    values+=kh*width;
    if(threadIdx.x<16) { maximum[threadIdx.x]=-CUDART_INF_F; denom[threadIdx.x]=0; }
    int begin=max(0,origin+qb-window+1)/64*64;
    int end=min(nk,origin+qb+16);
    for(int first=begin;first<end;first+=64) {
        wmma::fragment<wmma::accumulator,16,16,16,float> score;
        wmma::fill_fragment(score,0.f);
        for(int h=0;h<width;h+=16) {
            wmma::fragment<wmma::matrix_a,16,16,16,half,wmma::row_major> a;
            wmma::fragment<wmma::matrix_b,16,16,16,half,wmma::col_major> b;
            wmma::load_matrix_sync(a,queries+h,16*width);
            wmma::load_matrix_sync(b,keys+(first+16*warp)*heads*width+h,heads*width);
            wmma::mma_sync(score,a,b,score);
        }
        wmma::store_matrix_sync(&scores[0][16*warp],score,64,wmma::mem_row_major);
        __syncthreads();
        for(int r=warp;r<16;r+=4) {
            int pos=origin+qb+r;
            int key=first+lane;
            float a=key<=pos && key>pos-window && key<nk?scores[r][lane]:-CUDART_INF_F;
            key+=32;
            float b=key<=pos && key>pos-window && key<nk?scores[r][lane+32]:-CUDART_INF_F;
            float peak=fmaxf(a,b);
            for(int d=16;d;d/=2) peak=fmaxf(peak,__shfl_xor_sync(0xffffffff,peak,d));
            float prev=maximum[r],now=fmaxf(prev,peak);
            float factor=isfinite(prev)?expf(prev-now):0.f;
            a=isfinite(a)?expf(a-now):0.f;
            b=isfinite(b)?expf(b-now):0.f;
            probs[r][lane]=__float2half_rn(a);
            probs[r][lane+32]=__float2half_rn(b);
            float sum=a+b;
            for(int d=16;d;d/=2) sum+=__shfl_xor_sync(0xffffffff,sum,d);
            if(!lane) {rescale[r]=factor; maximum[r]=now; denom[r]=denom[r]*factor+sum;}
        }
        __syncthreads();
        for(int h=16*warp;h<width;h+=64) {
            wmma::fragment<wmma::accumulator,16,16,16,float> weighted;
            wmma::fill_fragment(weighted,0.f);
            for(int j=0;j<64;j+=16) {
                wmma::fragment<wmma::matrix_a,16,16,16,half,wmma::row_major> p;
                wmma::fragment<wmma::matrix_b,16,16,16,half,wmma::row_major> v;
                wmma::load_matrix_sync(p,&probs[0][j],64);
                wmma::load_matrix_sync(v,values+(first+j)*heads*width+h,heads*width);
                wmma::mma_sync(weighted,p,v,weighted);
            }
            wmma::store_matrix_sync(&tile[0][h],weighted,width,wmma::mem_row_major);
        }
        __syncthreads();
        for(int j=threadIdx.x;j<16*width;j+=blockDim.x) {
            int r=j/width,h=j%width;
            float value=tile[r][h];
            if(first!=begin) value+=result[r*16*width+h]*rescale[r];
            if(first+64>=end) value/=denom[r];
            result[r*16*width+h]=value;
        }
        __syncthreads();
    }
}
template<int D,int GROUP,int WARPS,bool NORMALIZE_FIRST=false>
__global__ void ordered_full(const float *q,const half *k,const half *v,float *y,int extent,
                       const long long *position,float *workspace,int short_limit) {
    const int n=position ? int(min(*position+1, static_cast<long long>(extent))) : extent;
    if (short_limit && n>short_limit) return;
    extern __shared__ float short_scores[]; float *scores=n<=4096?short_scores:workspace+blockIdx.x*extent;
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


#include "context_split.cuh"

extern "C" __declspec(dllexport) int long_prefill(const half *q,const half *k,const half *v,float *out,
        int n,int start,int capacity,cudaStream_t stream) {
    if(n<1 || n>512 || start<0 || start+n>capacity || capacity%64) return cudaErrorInvalidValue;
    attention_tiles<512><<<dim3((n+15)/16,16),128,0,stream>>>(
        q,k,v,out,n,start+n,capacity,2,start,capacity);
    return cudaGetLastError();
}

extern "C" __declspec(dllexport) int long_decode(const float *q,const half *k,const half *v,float *out,
        const long long *pos,float *scratch,float *den,int capacity,bool split,cudaStream_t stream) {
    if(capacity<4096 || capacity>32768) return cudaErrorInvalidValue;
    {
        ordered_full<512,8,16><<<16,512,4096*sizeof(float),stream>>>(q,k,v,out,capacity,pos,scratch,split?4096:0);
    }
    if(split) {
        split_scores<512,8><<<dim3((capacity+7)/8,16),256,0,stream>>>(q,k,pos,scratch,capacity);
        split_probabilities<<<16,512,0,stream>>>(scratch,den,capacity,pos);
        split_values<512,8><<<dim3(16,16),32,0,stream>>>(v,scratch,den,out,capacity,pos);
    }
    return cudaGetLastError();
}
