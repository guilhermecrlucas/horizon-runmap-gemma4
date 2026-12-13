
// Independently authored Q4_K x group32 signed-Q8 decode. Default off.
__device__ __forceinline__ float hf(unsigned short x){float y;asm("cvt.f32.f16 %0,%1;":"=f"(y):"h"(x));return y;}
__device__ __forceinline__ unsigned short hr(float x){unsigned short y;asm("cvt.rn.f16.f32 %0,%1;":"=h"(y):"f"(x));return y;}
__device__ __forceinline__ int dp(int a,int b,int c){int y;asm("dp4a.s32.s32 %0,%1,%2,%3;":"=r"(y):"r"(a),"r"(b),"r"(c));return y;}
__device__ __forceinline__ void sm(int j,const unsigned char* s,int& a,int& b){
 if(j<4){a=s[j]&63;b=s[j+4]&63;}else{a=(s[j+4]&15)|((s[j-4]>>6)<<4);b=(s[j+4]>>4)|((s[j]>>6)<<4);}}
__device__ __forceinline__ float sumwarp(float v){
 #pragma unroll
 for(int d=16;d;d>>=1)v=__fadd_rn(v,__shfl_down_sync(0xffffffff,v,d));return v;}
__device__ __forceinline__ float dotblock(const unsigned char* w,int group,int word,int x0,int x1,int sx,float dx){
 int a,b;sm(group,w+4,a,b);int shift=4*(group&1);
 const unsigned int* p=reinterpret_cast<const unsigned int*>(w+16+32*(group>>1)+8*word);
 int q0=(p[0]>>shift)&0x0f0f0f0f,q1=(p[1]>>shift)&0x0f0f0f0f;
 int v=dp(q1,x1,dp(q0,x0,0));
 float scaled=__fmul_rn(hf(*reinterpret_cast<const unsigned short*>(w)),(float)(a*v));
 float offset=__fmul_rn(hf(*reinterpret_cast<const unsigned short*>(w+2)),(float)(b*sx));
 return __fmul_rn(dx,__fsub_rn(scaled,offset));
}
