#include "decode_prefill.cu"

// One warp contracts sixteen packed weight rows against eight routed tokens.
// Keep the integer dot exact over each group of 32 before applying its scale.
struct Int4 { int x[4]; };
struct Pair { float d,m; };
__device__ __forceinline__ Int4 mma32(Int4 a,int b0,int b1) {
    Int4 v;
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};"
                 :"=r"(v.x[0]),"=r"(v.x[1]),"=r"(v.x[2]),"=r"(v.x[3])
                 :"r"(a.x[0]),"r"(a.x[1]),"r"(a.x[2]),"r"(a.x[3]),"r"(b0),"r"(b1),"r"(0));
    return v;
}
template<int type>
__device__ __forceinline__ int weight4(const byte *p,int group,int word) {
    if constexpr(type==4) return (unsigned(four(p+16+32*((group%8)/2)+4*word))>>(4*(group%2)))&0x0f0f0f0f;
    if constexpr(type==8) return four(p+2+4*word);
    unsigned high=(unsigned(four(p+4))>>(4*word))&15;
    unsigned low=(unsigned(four(p+8+4*(word%4)))>>(4*(word/4)))&0x0f0f0f0f;
    return int(low|((high&1)<<4)|((high&2)<<11)|((high&4)<<18)|((high&8)<<25));
}
template<int type>
__device__ __forceinline__ Pair scales(const byte *p,int group) {
    float d=hf(*reinterpret_cast<const halfbits *>(p));
    if constexpr(type==8)return {d,0.f};
    float m=hf(*reinterpret_cast<const halfbits *>(p+2));
    if constexpr(type==5)return {d,m};
    int a,b;sm(group%8,p+4,a,b);
    return {d*a,-m*b};
}

template<int type>
__device__ __forceinline__ int expert_word(const byte *base,const byte *p,int group,int k) {
#ifdef GEMMA_RC_PLANAR
    if constexpr(type==5) return PlanarQ5(base,p).word(k);
#endif
    return weight4<type>(p,group,k);
}
template<int type>
__device__ __forceinline__ Pair expert_scales(const byte *base,const byte *p,int group) {
#ifdef GEMMA_RC_PLANAR
    if constexpr(type==5) return scales<5>(PlanarQ5(base,p).dm,group);
#endif
    return scales<type>(p,group);
}

#ifdef GEMMA_ROUNDING_REPLAY
#include "pipeline_rounding.cuh"
#endif

template<int type>
__global__ void tensor_rows(const byte *pool,const byte *stage,const long long *offset,const long long *entries,
         const int *x,const float *sx,float *out,int first,int cap,const int *slot_map=nullptr) {
    constexpr bool gate=type==4;
    constexpr int width=gate?2816:704, rows=gate?704:2816, ng=width/32;
    constexpr int rowbytes=gate?1584:22*(type==5?24:34);
    int e=first+blockIdx.y,rank=blockIdx.y,lane=threadIdx.x%32,g=lane/4,k=lane%4;
    int slot=slot_map?slot_map[e]:(e<cap?e:-1);
    const byte *w=cap==-1?reinterpret_cast<const byte *const *>(pool)[e]:
        slot>=0?pool+size_t(slot)*rowbytes*(gate?2*rows:rows):stage+size_t(rank)*rowbytes*(gate?2*rows:rows);
    int off=offset[e],count=offset[e+1]-off;
    int total=((count+7)/8)*(rows/16);
    for(int task=4*blockIdx.x+threadIdx.x/32;task<total;task+=4*gridDim.x) {
        int row=16*(task%(rows/16))+g, base=8*(task/(rows/16));
        int entry=entries[off+min(base+g,count-1)];
        int token=gate?entry/8:entry;
        float acc[2][4]={};
#ifdef GEMMA_ROUNDING_REPLAY
        float mass[2][4]={};
#endif
        for(int group=0;group<ng;++group){
            int addr=(token*ng+group)*8+k;
            int b0=x[addr],b1=x[addr+4];
            int sum=dp(0x01010101,b1,dp(0x01010101,b0,0));
            sum+=__shfl_xor_sync(0xffffffff,sum,1);
            sum+=__shfl_xor_sync(0xffffffff,sum,2);
            float as=sx[token*ng+group];
            float as0=__shfl_sync(0xffffffff,as,8*k), as1=__shfl_sync(0xffffffff,as,8*k+4);
            int sum0=__shfl_sync(0xffffffff,sum,8*k), sum1=__shfl_sync(0xffffffff,sum,8*k+4);
            #pragma unroll
            for(int projection=0;projection<(gate?2:1);++projection){
                int byteoff=gate?(group/8)*144:group*(type==5?24:34);
                const byte *p=w+size_t(row+projection*rows)*rowbytes+byteoff;
                const byte *r=p+8*rowbytes;
                Int4 a={{expert_word<type>(w,p,group,k),expert_word<type>(w,r,group,k),
                         expert_word<type>(w,p,group,k+4),expert_word<type>(w,r,group,k+4)}};
                Int4 dots=mma32(a,b0,b1);
                Pair lo=expert_scales<type>(w,p,group),hi=expert_scales<type>(w,r,group);
#ifdef GEMMA_ROUNDING_REPLAY
                float term[4]={as0*(lo.d*dots.x[0]+lo.m*sum0),as1*(lo.d*dots.x[1]+lo.m*sum1),
                               as0*(hi.d*dots.x[2]+hi.m*sum0),as1*(hi.d*dots.x[3]+hi.m*sum1)};
                #pragma unroll
                for(int j=0;j<4;++j) {
                    acc[projection][j]+=term[j];
                    mass[projection][j]+=fabsf(term[j]);
                }
#else
                acc[projection][0]+=as0*(lo.d*dots.x[0]+lo.m*sum0);
                acc[projection][1]+=as1*(lo.d*dots.x[1]+lo.m*sum1);
                acc[projection][2]+=as0*(hi.d*dots.x[2]+hi.m*sum0);
                acc[projection][3]+=as1*(hi.d*dots.x[3]+hi.m*sum1);
#endif
            }
        }
        #pragma unroll
        for(int j=0;j<4;++j){
            int col=base+2*k+(j%2);
#ifdef GEMMA_ROUNDING_REPLAY
            bool uncertain=near_half_boundary(acc[0][j],mass[0][j]);
            if constexpr(gate) uncertain|=near_half_boundary(acc[1][j],mass[1][j]);
            unsigned todo=__ballot_sync(0xffffffff,col<count && uncertain);
            while(todo) {
                int owner=__ffs(todo)-1;
                int rr=__shfl_sync(0xffffffff,row+8*(j/2),owner);
                int cc=__shfl_sync(0xffffffff,col,owner);
                float fixed=0,other=0;
                replay_lane<type>(w,rr,entries[off+cc],x,sx,fixed,other);
                if(lane==owner) {
                    acc[0][j]=fixed;
                    if constexpr(gate) acc[1][j]=other;
                }
                todo&=todo-1;
            }
#endif
            if(col<count){
                float v=hf(hr(acc[0][j]));
                if constexpr(gate){
                    float u=hf(hr(acc[1][j]));
                    v=.5f*v*(1.f+tanhf(.7978845608f*v*(1.f+.044715f*v*v)))*u;
                }
                out[entries[off+col]*rows+row+8*(j/2)]=v;
            }
        }
    }
}
API int tensor_group(const byte *pg,const byte *pd,const byte *sg,const byte *sd,const long long *off,
         const long long *entries,const int *x,const float *s,float *act,signed char *qa,float *sa,
         float *out,int first,int cap,bool q5,cudaStream_t st) {
    if(first<0 || first>120 || first%8 || cap<0 || cap>128)return cudaErrorInvalidValue;
    tensor_rows<4><<<dim3(64,8),128,0,st>>>(pg,sg,off,entries,x,s,act,first,cap);
    quant_outputs<<<128,256,0,st>>>(off,entries,act,qa,sa,first);
    if(q5)tensor_rows<5><<<dim3(96,8),128,0,st>>>(pd,sd,off,entries,reinterpret_cast<int*>(qa),sa,out,first,cap);
    else tensor_rows<8><<<dim3(96,8),128,0,st>>>(pd,sd,off,entries,reinterpret_cast<int*>(qa),sa,out,first,cap);
    return cudaGetLastError();
}

