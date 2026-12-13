#include "fast.cu"

constexpr int ranks = 8, hidden = 2816, inner = 704, tile_tokens = 4;
constexpr int gate_stride = 1408 * 1584;
constexpr int stage_slots = 8;

__global__ void prompt_embedding(const byte *base,const int *ids,float *out,int n) {
    int t=blockIdx.y, i=blockIdx.x*256+threadIdx.x;
    const byte *w=base+(size_t(ids[t])*88+i/32)*34;
    out[size_t(t)*hidden+i]=hf(hr(hf(*reinterpret_cast<const halfbits *>(w))*reinterpret_cast<const signed char *>(w+2)[i%32]))*sqrtf(2816.f);
}

API int embed_prompt(const byte *base,const int *ids,float *out,int n,cudaStream_t stream) {
    if(n<1 || n>4608) return cudaErrorInvalidValue;
    prompt_embedding<<<dim3(11,n),256,0,stream>>>(base,ids,out,n);
    return cudaGetLastError();
}

// Sorted entries contain token*8 + router rank. Experts below cap own fixed
// slots throughout prefill; decode subsequently resumes the ordinary device LRU.
__global__ void plan_chunk(const long long *offset,const long long *entries,int *state,int *need,
                           int cap,int start,int n) {
    int e=threadIdx.x;
    bool used=offset[e]<offset[e+1];
    need[e]=used && (e>=cap || state[e]!=e);
    if(used && e<cap) {
        state[e]=e;
        state[128+e]=start*8+int(entries[offset[e+1]-1])+1;
    }
    if(!e) state[272]=(start+n)*8;
}

API int plan_experts(const long long *offset,const long long *entries,int *state,int *need,
                     int cap,int start,int n,cudaStream_t stream) {
    if(cap<0 || cap>128 || n<1 || n>512 || start<0 || start+n>4608) return cudaErrorInvalidValue;
    plan_chunk<<<1,128,0,stream>>>(offset,entries,state,need,cap,start,n);
    return cudaGetLastError();
}

__global__ void stage_weights(const uint4 *host_g,const uint4 *host_d,uint4 *g,uint4 *d,
                              uint4 *stage_g,uint4 *stage_d,const int *need,int first,int cap,int down_words) {
    int r=blockIdx.y,e=first+r;
    if(!need[e]) return;
    bool down=blockIdx.x>=32;
    int words=down ? down_words : gate_stride/16;
    const uint4 *src=(down ? host_d : host_g)+size_t(e)*words;
    uint4 *base=e<cap ? (down ? d : g) : (down ? stage_d : stage_g);
    uint4 *dst=base+size_t(e<cap ? e : r)*words;
    for(int i=(blockIdx.x%32)*128+threadIdx.x;i<words;i+=4096) dst[i]=src[i];
}

API int stage_group(const uint4 *host_g,const uint4 *host_d,uint4 *g,uint4 *d,uint4 *stage_g,
                    uint4 *stage_d,const int *need,int first,int cap,bool q5,cudaStream_t stream) {
    if(first<0 || first>120 || first%8 || cap<0 || cap>128) return cudaErrorInvalidValue;
    stage_weights<<<dim3(64,8),128,0,stream>>>(host_g,host_d,g,d,stage_g,stage_d,need,first,cap,2816*22*(q5?24:34)/16);
    return cudaGetLastError();
}

struct KBlock {
    int lo,hi,scale,minimum;
    float d,m;
};

__device__ KBlock read_k(const byte *p,int group,int w) {
    KBlock k;
    sm(group,p+4,k.scale,k.minimum);
    const auto packed=reinterpret_cast<const uint2 *>(p+16+32*(group>>1))[w];
    int shift=4*(group&1);
    k.lo=(packed.x>>shift)&0x0f0f0f0f;
    k.hi=(packed.y>>shift)&0x0f0f0f0f;
    k.d=hf(*reinterpret_cast<const halfbits *>(p));
    k.m=hf(*reinterpret_cast<const halfbits *>(p+2));
    return k;
}

__device__ float product(KBlock k,int a,int b,int sum,float s) {
    int dot=dp(k.hi,b,dp(k.lo,a,0));
    return s*(k.d*float(k.scale*dot)-k.m*float(k.minimum*sum));
}

// Four routed tokens share the same packed weight fetch and scale decode.
__global__ void mmq_gate(const byte *pool,const byte *stage,const long long *offset,const long long *entries,
                         const int *x,const float *sx,float *act,int first,int cap,const int *slot_map=nullptr) {
    int rank=blockIdx.y,e=first+rank,lane=threadIdx.x%32,warp=threadIdx.x/32;
    int start=int(offset[e]),count=int(offset[e+1])-start;
    const int slot=slot_map ? slot_map[e] : (e<cap ? e : -1);
    const byte *w=cap==-1 ? reinterpret_cast<const byte *const *>(pool)[e] :
                  slot>=0 ? pool+size_t(slot)*gate_stride : stage+size_t(rank)*gate_stride;
    constexpr int row_tiles=inner/8;
    for(int task=blockIdx.x;task<((count+3)/4)*row_tiles;task+=gridDim.x) {
        int row=(task%row_tiles)*8+warp, base=4*(task/row_tiles);
        int entry[4];
        float g[4]={},u[4]={};
        #pragma unroll
        for(int j=0;j<4;++j) entry[j]=int(entries[start+min(base+j,count-1)]);
        for(int b=0;b<11;++b) {
            KBlock gate=read_k(w+row*1584+b*144,lane/4,lane%4);
            KBlock up=read_k(w+(row+inner)*1584+b*144,lane/4,lane%4);
            #pragma unroll
            for(int j=0;j<4;++j) {
                int token=entry[j]/8;
                const int *a=x+token*704+b*64+8*(lane/4)+2*(lane%4);
                int sum=dp(0x01010101,a[1],dp(0x01010101,a[0],0));
                float s=sx[token*88+b*8+lane/4];
                g[j]+=product(gate,a[0],a[1],sum,s);
                u[j]+=product(up,a[0],a[1],sum,s);
            }
        }
        #pragma unroll
        for(int j=0;j<4;++j) {
            float gate=hf(hr(sumwarp(g[j]))),up=hf(hr(sumwarp(u[j])));
            if(!lane && base+j<count) act[entry[j]*inner+row]=.5f*gate*(1.f+tanhf(.7978845608f*gate*(1.f+.044715f*gate*gate)))*up;
        }
    }
}

__global__ void quant_outputs(const long long *offset,const long long *entries,const float *act,
                              signed char *q,float *sc,int first) {
    int begin=int(offset[first]),end=int(offset[first+8]),lane=threadIdx.x%32;
    for(int g=blockIdx.x*8+threadIdx.x/32;g<(end-begin)*22;g+=gridDim.x*8) {
        int idx=int(entries[begin+g/22])*22+g%22;
        float v=act[idx*32+lane],peak=fabsf(v);
        for(int d=16;d;d/=2) peak=fmaxf(peak,__shfl_xor_sync(0xffffffff,peak,d));
        float scale=__fdiv_rn(peak,127.f);
        q[idx*32+lane]=scale?__float2int_rn(__fdiv_rn(v,scale)):0;
        if(!lane) sc[idx]=scale;
    }
}

#ifdef GEMMA_RC_PLANAR
#include "planar_planar.cuh"
#endif

template<bool q5>
__global__ void mmq_down(const byte *pool,const byte *stage,const long long *offset,const long long *entries,
                         const int *x,const float *sx,float *out,int first,int cap,const int *slot_map=nullptr) {
    int rank=blockIdx.y,e=first+rank,lane=threadIdx.x%32,warp=threadIdx.x/32;
    int start=int(offset[e]),count=int(offset[e+1])-start;
    constexpr int row_tiles=hidden/8,bytes=q5?24:34,stride=hidden*22*bytes;
    const int slot=slot_map ? slot_map[e] : (e<cap ? e : -1);
    const byte *w=cap==-1 ? reinterpret_cast<const byte *const *>(pool)[e] :
                  slot>=0 ? pool+size_t(slot)*stride : stage+size_t(rank)*stride;
    for(int task=blockIdx.x;task<((count+3)/4)*row_tiles;task+=gridDim.x) {
        int row=(task%row_tiles)*8+warp,base=4*(task/row_tiles);
        int entry[4];float acc[4]={};
        #pragma unroll
        for(int j=0;j<4;++j) entry[j]=int(entries[start+min(base+j,count-1)]);
        for(int word=lane;word<176;word+=32) {
            int b=word/8,k=word%8;
            const byte *p=w+(row*22+b)*bytes;
            #ifdef GEMMA_RC_PLANAR
            const byte *dm = q5 ? PlanarQ5(w,p).dm : p;
#else
            const byte *dm = p;
#endif
            float d=hf(*reinterpret_cast<const halfbits *>(dm)),m=0;
            int packed;
            if constexpr(q5) {
#ifdef GEMMA_RC_PLANAR
                packed=PlanarQ5(w,p).word(k);
#else
                unsigned high=(unsigned(four(p+4))>>(4*k))&15;
                unsigned low=(unsigned(four(p+8+4*(k%4)))>>(4*(k/4)))&0x0f0f0f0f;
                packed=int(low|((high&1)<<4)|((high&2)<<11)|((high&4)<<18)|((high&8)<<25));
#endif
                m=hf(*reinterpret_cast<const halfbits *>(dm+2));
            } else packed=four(p+2+4*k);
            #pragma unroll
            for(int j=0;j<4;++j) {
                int a=x[entry[j]*176+word];float s=sx[entry[j]*22+b];
                if constexpr(q5) acc[j]+=s*(d*dp(packed,a,0)+m*dp(0x01010101,a,0));
                else acc[j]+=s*d*dp(packed,a,0);
            }
        }
        #pragma unroll
        for(int j=0;j<4;++j) {
            float v=hf(hr(sumwarp(acc[j])));
            if(!lane && base+j<count) out[entry[j]*hidden+row]=v;
        }
    }
}

API int quant_prompt(const float *a,signed char *q,float *s,int n,bool wide,cudaStream_t st) {
    if(n<1 || n>512) return cudaErrorInvalidValue;
    quantize<<<11*n,256,0,st>>>(a,q,s,n*hidden,wide);
    return cudaGetLastError();
}

API int mmq_group(const byte *pg,const byte *pd,const byte *sg,const byte *sd,const long long *offset,
                  const long long *entries,const int *x,const float *sx,float *act,signed char *qa,
                  float *sa,float *out,int first,int cap,bool q5,cudaStream_t st) {
    if(first<0 || first>120 || first%8 || cap<0 || cap>128) return cudaErrorInvalidValue;
    mmq_gate<<<dim3(64,8),256,0,st>>>(pg,sg,offset,entries,x,sx,act,first,cap);
    quant_outputs<<<128,256,0,st>>>(offset,entries,act,qa,sa,first);
    if(q5) mmq_down<true><<<dim3(96,8),256,0,st>>>(pd,sd,offset,entries,reinterpret_cast<int *>(qa),sa,out,first,cap);
    else mmq_down<false><<<dim3(96,8),256,0,st>>>(pd,sd,offset,entries,reinterpret_cast<int *>(qa),sa,out,first,cap);
    return cudaGetLastError();
}
