// Adapted from Horizon perf/dp4a-9, decode_dp4a.cu (8867af2838374a862a8e9452b26392fe7464c98d).
#include <cuda_runtime.h>
#include <cstdint>
#include "dp4a_math.cuh"
using byte = unsigned char;
using halfbits = unsigned short;
struct Slots { int rank[8]; };
#define API extern "C" __declspec(dllexport)

// One warp owns a group of 32. For Q4_K CPU-reference layers one CTA shares a 256-value scale.
__global__ void quantize(const float *x, signed char *q, float *sc, int n, bool wide,
                         const int *missing=nullptr, bool fill_partition=false) {
    int i=blockIdx.x*256+threadIdx.x, lane=threadIdx.x%32, warp=threadIdx.x/32;
    // Partitioned calls use narrow scales. A whole warp belongs to one expert (704 % 32 == 0).
    if (missing && bool(missing[i/704]) != fill_partition) return;
    float v=i<n?x[i]:0.f, m=fabsf(v);
    for (int k=16;k;k/=2) m=fmaxf(m,__shfl_xor_sync(0xffffffff,m,k));
    if (wide) {
        __shared__ float maxima[8];
        if (!lane) maxima[warp]=m;
        __syncthreads();
        m=0;
        for (int k=0;k<8;k++) m=fmaxf(m,maxima[k]);
    }
    if (i<n) {
        float s=__fdiv_rn(m,127.f);
        q[i]=s>0?__float2int_rn(__fdiv_rn(v,s)):0;
        if (!lane) sc[i/32]=s;
    }
}

// Horizon Q8 GEMV, split scale/weight planes, variable K.
__global__ void dense(const int *w, const halfbits *ws, const int *x, const float *xs,
                      float *out, int rows, int cols) {
    int row=blockIdx.x*8+threadIdx.x/32, lane=threadIdx.x%32;
    if (row>=rows) return;
    float acc=0;
    for (int word=lane;word<cols/4;word+=32) {
        int block=word/8;
        float s=hf(ws[(size_t)row*(cols/32)+block])*xs[block];
        acc=fmaf(float(dp(w[(size_t)row*(cols/4)+word],x[word],0)),s,acc);
    }
    acc=sumwarp(acc);
    if (!lane) out[row]=hf(hr(acc));
}

__device__ inline int slot_at(Slots s,int r) { return s.rank[r]; }
__device__ inline int slot_at(const int *s,int r) { return s[r]; }

template<class SlotMap>
__global__ void gate_up(const byte *pool, SlotMap slots, const int *x, const float *sx, float *act,
                        const int *missing=nullptr, bool fill_partition=false) {
    int i=blockIdx.x*(blockDim.x/32)+threadIdx.x/32, lane=threadIdx.x%32;
    int rank=i/704, row=i%704, group=lane/4, word=lane%4;
    if (missing && bool(missing[rank]) != fill_partition) return;
    const byte *gate=pool+((size_t)slot_at(slots,rank)*1408+row)*1584;
    const byte *up=gate+704*1584;
    float g=0,u=0;
    for (int b=0;b<11;b++) {
        const int *xx=x+b*64+8*group+2*word;
        int sum=dp(0x01010101,xx[1],dp(0x01010101,xx[0],0));
        float s=sx[b*8+group];
        g+=dotblock(gate+b*144,group,word,xx[0],xx[1],sum,s);
        u+=dotblock(up+b*144,group,word,xx[0],xx[1],sum,s);
    }
    g=sumwarp(g); u=sumwarp(u);
    if (!lane) {
        g=hf(hr(g)); u=hf(hr(u));
        act[i]=.5f*g*(1.f+tanhf(.7978845608f*g*(1.f+.044715f*g*g)))*u;
    }
}

__device__ int four(const byte *p) {
    return int(unsigned(p[0]) | unsigned(p[1])<<8 | unsigned(p[2])<<16 | unsigned(p[3])<<24);
}

template<bool q5,class SlotMap>
__global__ void down(const byte *pool, SlotMap slots, const int *x, const float *sx, float *out,
                     const int *missing=nullptr, bool fill_partition=false) {
    int i=blockIdx.x*(blockDim.x/32)+threadIdx.x/32, lane=threadIdx.x%32;
    int rank=i/2816, row=i%2816;
    if (missing && bool(missing[rank]) != fill_partition) return;
    constexpr int bytes=q5?24:34;
    const byte *base=pool+((size_t)slot_at(slots,rank)*2816+row)*22*bytes;
    float acc=0;
    for (int word=lane; word<176; word+=32) {
        int b=word/8, w=word%8;
        const byte *p=base+b*bytes;
        int xx=x[rank*176+word];
        float s=sx[rank*22+b], d=hf(*reinterpret_cast<const halfbits *>(p));
        if constexpr (q5) {
            unsigned high=(unsigned(four(p+4))>>(4*w))&15;
            unsigned low=(unsigned(four(p+8+4*(w%4)))>>(4*(w/4)))&0x0f0f0f0f;
            unsigned h=((high&1)<<4)|((high&2)<<11)|((high&4)<<18)|((high&8)<<25);
            float m=hf(*reinterpret_cast<const halfbits *>(p+2));
            acc+=s*(d*dp(int(low|h),xx,0)+m*dp(0x01010101,xx,0));
        } else {
            acc+=s*d*dp(four(p+2+4*w),xx,0);
        }
    }
    acc=sumwarp(acc);
    if (!lane) out[i]=hf(hr(acc));
}

API int gemv(const void *w,const halfbits *ws,const float *x,float *out,signed char *qx,float *sx,
             int rows,int cols,cudaStream_t stream) {
    quantize<<<(cols+255)/256,256,0,stream>>>(x,qx,sx,cols,false);
    dense<<<(rows+7)/8,256,0,stream>>>(static_cast<const int *>(w),ws,
            reinterpret_cast<const int *>(qx),sx,out,rows,cols);
    return cudaGetLastError();
}

API int routed(const byte *gu,const byte *dn,Slots slots,const float *x,float *act,float *out,
               signed char *qx,float *sx,bool wide,bool q5,cudaStream_t stream) {
    quantize<<<11,256,0,stream>>>(x,qx,sx,2816,wide);
    gate_up<<<704,256,0,stream>>>(gu,slots,reinterpret_cast<const int *>(qx),sx,act);
    quantize<<<22,256,0,stream>>>(act,qx,sx,5632,false);
    if (q5) down<true><<<2816,256,0,stream>>>(dn,slots,reinterpret_cast<const int *>(qx),sx,out);
    else down<false><<<2816,256,0,stream>>>(dn,slots,reinterpret_cast<const int *>(qx),sx,out);
    return cudaGetLastError();
}

