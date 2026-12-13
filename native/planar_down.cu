#include "decode_shared.cu"
#include "decode_norm.cu"
#include <cuda_fp16.h>
// One warp loads the 22 low-bit blocks as uint4, then distributes words to
// the same lanes and summation tree used by base. Multiple rows expose ILP.
template<int rows,bool expanded,bool resident=false>
__global__ void planar_down(const uint4 *qs,const unsigned *qh,const unsigned *dm,
                            const int *x,const float *sx,float *y,const int *state=nullptr,bool misses=false) {
    int lane=threadIdx.x%32, first=(blockIdx.x*(blockDim.x/32)+threadIdx.x/32)*rows;
    int rank=first/2816;
    int local_first=first;
    if constexpr(resident){
        if(bool(state[264+rank])!=misses)return;
        int phys=state[256+rank]*2816+first%2816;
        auto tile=reinterpret_cast<const byte*>(qs)+(phys/4)*88*24;
        qs=reinterpret_cast<const uint4*>(tile);
        qh=reinterpret_cast<const unsigned*>(tile+88*16);
        dm=reinterpret_cast<const unsigned*>(tile+88*20);
        local_first=phys%4;
    }
    float acc[rows]={};
    #pragma unroll
    for(int r=0;r<rows;r++){
        int row=local_first+r, word_index=row*22+lane;
        unsigned scale=lane<22?dm[word_index]:0;
        unsigned high=(!expanded && lane<22)?qh[word_index]:0;
        uint4 low={},second={};
        if(lane<22){
            low=qs[word_index*(expanded?2:1)];
            if constexpr(expanded) second=qs[word_index*2+1];
        }
        #pragma unroll
        for(int tile=0;tile<6;tile++){
            int b=4*tile+lane/8,w=lane%8;
            // Shuffle each component before selection: source lanes represent blocks.
            unsigned lo0=__shfl_sync(~0u,low.x,b),lo1=__shfl_sync(~0u,low.y,b);
            unsigned lo2=__shfl_sync(~0u,low.z,b),lo3=__shfl_sync(~0u,low.w,b);
            unsigned words[4]={lo0,lo1,lo2,lo3};
            unsigned quant=words[w%4];
            if constexpr(expanded) {
                unsigned hi[4]={__shfl_sync(~0u,second.x,b),__shfl_sync(~0u,second.y,b),
                                __shfl_sync(~0u,second.z,b),__shfl_sync(~0u,second.w,b)};
                if(w>=4)quant=hi[w%4];
            } else {
                unsigned bits=(__shfl_sync(~0u,high,b)>>(4*w))&15;
                quant=((quant>>(4*(w/4)))&0x0f0f0f0f)|((bits&1)<<4)|((bits&2)<<11)|
                      ((bits&4)<<18)|((bits&8)<<25);
            }
            unsigned sm=__shfl_sync(~0u,scale,b);
            if(b<22){
                int xx=x[rank*176+tile*32+lane];
                acc[r]+=sx[rank*22+b]*(hf(sm&65535)*dp(quant,xx,0)+hf(sm>>16)*dp(0x01010101,xx,0));
            }
        }
    }
    #pragma unroll
    for(int r=0;r<rows;r++){
        float v=sumwarp(acc[r]);
        if(!lane)y[first+r]=hf(hr(v));
    }
}

API int partition10(const int *state,const byte *gu,const byte *dn,const float *x,float *act,float *out,
                    signed char *qx,float *sx,bool wide,bool q5,bool miss,cudaEvent_t copied,cudaStream_t st){
    if(!q5)return cudaErrorInvalidValue;
    if(miss){auto rc=cudaStreamWaitEvent(st,copied,0);if(rc)return rc;}
    quantize<<<11,256,0,st>>>(x,qx,sx,2816,wide);
    gate_up<<<352,512,0,st>>>(gu,state+256,(int*)qx,sx,act,state+264,miss);
    quantize<<<22,256,0,st>>>(act,qx,sx,5632,false,state+264,miss);
    planar_down<4,false,true><<<704,256,0,st>>>((const uint4*)dn,nullptr,nullptr,(int*)qx,sx,out,state,miss);
    return cudaGetLastError();
}

// Shuffle four rows per CTA in place; every tile and all three planes are 16-byte aligned.
template<bool encode> __global__ void convert_rows(unsigned *base){
    __shared__ unsigned tmp[528];
    auto dst=base+528*blockIdx.x;
    for(int i=threadIdx.x;i<528;i+=blockDim.x)tmp[i]=dst[i];
    __syncthreads();
    for(int i=threadIdx.x;i<528;i+=blockDim.x){
        int block=i/6,word=i%6;
        int p=word>=2?4*block+word-2:(word==1?352:440)+block;
        if constexpr(encode)dst[p]=tmp[i];else dst[i]=tmp[p];
    }
}
API int convert_cache(unsigned *base,int slots,bool encode,cudaStream_t st){
    if(encode)convert_rows<true><<<slots*704,128,0,st>>>(base);
    else convert_rows<false><<<slots*704,128,0,st>>>(base);
    return cudaGetLastError();
}
