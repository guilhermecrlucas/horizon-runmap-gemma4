#include "decode_shared.cu"
#include "decode_norm.cu"

#include <cuda_fp16.h>
// Dense weights can be tiled offline so each lane obtains four successive
// values of its original FMA chain with a single aligned 128-bit load.
template<bool vector>
__device__ float product(const int *w,const halfbits *ws,const int *x,const float *xs,int row,int cols) {
    int lane=threadIdx.x%32, words=cols/4;
    w+=size_t(row)*words;
    ws+=size_t(row)*(cols/32);
    float a=0;
    int i=0;
    if constexpr(vector) {
        for(;i+128<=words;i+=128) {
            int4 v=reinterpret_cast<const int4*>(w+i)[lane];
            int vals[]={v.x,v.y,v.z,v.w};
            #pragma unroll
            for(int j=0;j<4;j++) {
                int k=i+j*32+lane;
                a=fmaf(float(dp(vals[j],x[k],0)),hf(ws[k/8])*xs[k/8],a);
            }
        }
    }
    for(int k=i+lane;k<words;k+=32)
        a=fmaf(float(dp(w[k],x[k],0)),hf(ws[k/8])*xs[k/8],a);
    return hf(hr(sumwarp(a)));
}

struct Mat {const int *w; const halfbits *s; int rows,cols;};
template<bool vector, bool pair>
__global__ void project(Mat q,Mat k,Mat v,const int *x,const float *s,float *a,float *b,float *c) {
    int r=blockIdx.x*(blockDim.x/32)+threadIdx.x/32;
    if constexpr(pair) {
        if(r>=q.rows)return;
        float g=product<vector>(q.w,q.s,x,s,r,q.cols),u=product<vector>(k.w,k.s,x,s,r,k.cols);
        if(threadIdx.x%32==0)a[r]=.5f*g*(1.f+tanhf(.7978845608f*g*(1.f+.044715f*g*g)))*u;
    } else {
        Mat m=q; float *out=a;
        if(r>=q.rows){r-=q.rows;m=k;out=b;if(r>=k.rows){r-=k.rows;m=v;out=c;}}
        if(r>=m.rows)return;
        float f=product<vector>(m.w,m.s,x,s,r,m.cols);
        if(threadIdx.x%32==0)out[r]=f;
    }
}

template<bool pair> void launch_projection(int arm,Mat a,Mat b,Mat c,const int *x,const float *s,
                                            float *y,float *z,float *v,cudaStream_t st) {
    int rows=pair?a.rows:a.rows+b.rows+c.rows;
    if(arm==1) project<false,pair><<<(rows+15)/16,512,0,st>>>(a,b,c,x,s,y,z,v);
    else project<true,pair><<<(rows+7)/8,256,0,st>>>(a,b,c,x,s,y,z,v);
}

// k=0 QKV, 1 output projection, 2 shared and router. For the control,
// call the frozen kernels with the original launch shapes and arithmetic.
// Decode reads four consecutive words of the original FMA chain per lane.
API int vec_qkv(const int *qw,const halfbits *qs,const int *kw,const halfbits *ks,
                const int *vw,const halfbits *vs,const float *a,signed char *q,float *s,
                float *yo,float *ko,float *vo,int nr,int nk,int nv,cudaStream_t st) {
    quantize<<<11,256,0,st>>>(a,q,s,2816,false);
    launch_projection<false>(2,{qw,qs,nr,2816},{kw,ks,nk,2816},{vw,vs,nv,2816},
                             (int*)q,s,yo,ko,vo,st);
    return cudaGetLastError();
}
API int vec_output(const int *w,const halfbits *ws,const float *a,float *y,signed char *q,float *s,
                   int rows,int cols,cudaStream_t st) {
    quantize<<<(cols+255)/256,256,0,st>>>(a,q,s,cols,false);
    launch_projection<false>(2,{w,ws,rows,cols},{},{},(int*)q,s,y,nullptr,nullptr,st);
    return cudaGetLastError();
}
__global__ void unpack_vec(const signed char *w,const half *s,half *y,int count,int width) {
    int i=blockIdx.x*256+threadIdx.x;
    if(i>=count)return;
    int col=i%width,word=col/4,tile=word/128;
    int j=(tile+1)*512<=width ? i-col+tile*512+((word%32)*4+(word%128)/32)*4+col%4 : i;
    y[i]=__hmul(__int2half_rn(w[j]),s[i/32]);
}
API int vec_unpack(const signed char *w,const half *s,half *y,int count,int width,cudaStream_t st) {
    unpack_vec<<<(count+255)/256,256,0,st>>>(w,s,y,count,width);
    return cudaGetLastError();
}
