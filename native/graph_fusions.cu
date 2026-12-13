#include "ops.cu"

API int quant_only(const float *x,signed char *qx,float *sx,cudaStream_t stream) {
    quantize<<<11,256,0,stream>>>(x,qx,sx,2816,false);
    return cudaGetLastError();
}

API int gemv_prequantized(const int *w,const halfbits *ws,const int *x,const float *xs,
                         float *out,int rows,int cols,cudaStream_t stream) {
    dense<<<(rows+7)/8,256,0,stream>>>(w,ws,x,xs,out,rows,cols);
    return cudaGetLastError();
}

__global__ void shared_gate_up(const int *gate,const halfbits *gs,const int *up,const halfbits *us,
                              const int *x,const float *xs,float *out,int rows,int words) {
    int row=blockIdx.x*8+threadIdx.x/32,lane=threadIdx.x%32;
    if (row>=rows) return;
    float g=0, u=0;
    for (int word=lane;word<words;word+=32) {
        const int group=word/8;
        const size_t scale_index=size_t(row)*(words/8)+group;
        const size_t weight_index=size_t(row)*words+word;
        g=fmaf(float(dp(gate[weight_index],x[word],0)),hf(gs[scale_index])*xs[group],g);
        u=fmaf(float(dp(up[weight_index],x[word],0)),hf(us[scale_index])*xs[group],u);
    }
    g=sumwarp(g); u=sumwarp(u);
    if (!lane) {
        g=hf(hr(g)); u=hf(hr(u));
        out[row]=.5f*g*(1.f+tanhf(.7978845608f*g*(1.f+.044715f*g*g)))*u;
    }
}

API int fused_shared_gate_up(const int *g,const halfbits *gs,const int *u,const halfbits *us,
                            const int *qx,const float *sx,float *out,int rows,int cols,cudaStream_t stream) {
    shared_gate_up<<<(rows+7)/8,256,0,stream>>>(g,gs,u,us,qx,sx,out,rows,cols/4);
    return cudaGetLastError();
}

template<int width>
__global__ void fused_qkv(const float *q,const float *k,const float *v,const float *qw,const float *kw,
                          const float *cos,const float *sin,const long long *position,float *query,
                          half *key_cache,half *value_cache,int capacity,int heads) {
    int head=blockIdx.x, i=threadIdx.x, lane=i%32, warp=i/32;
    bool is_q=head<16, is_k=head>=16 && head<16+heads;
    int index=is_q ? head : (head-16)%heads;
    const float *source=(is_q ? q : (is_k ? k : v))+index*width;
    const float *weights=is_q ? qw : kw;
    float x=source[i];
    __shared__ float work[width/32];
    float part=sumwarp(x*x);
    if(!lane) work[warp]=part;
    __syncthreads();
    if(!warp) {
        part=sumwarp(lane<width/32 ? work[lane] : 0.f);
        if(!lane) work[0]=rsqrtf(part/width+1e-6f);
    }
    __syncthreads();
    long long pos=*position;
    if(is_q || is_k) {
        int other=i^(width/2), angle=i%(width/2);
        float paired=source[other]*work[0]*weights[other];
        x=x*work[0]*weights[i];
        x=x*cos[pos*(width/2)+angle]+(i<width/2 ? -paired : paired)*sin[pos*(width/2)+angle];
    } else x*=work[0];
    if(is_q) query[index*width+i]=x;
    else (is_k ? key_cache : value_cache)[(pos%capacity*heads+index)*width+i]=__float2half_rn(x);
}

API int fused_qkv_cache(const float *q,const float *k,const float *v,const float *qw,const float *kw,
                        const float *cos,const float *sin,const long long *position,float *query,
                        half *keys,half *values,int capacity,int width,int heads,cudaStream_t stream) {
    if (capacity<1 || (width==256 && heads!=8) || (width==512 && heads!=2)) return cudaErrorInvalidValue;
    if (width==256) fused_qkv<256><<<16+2*heads,256,0,stream>>>(q,k,v,qw,kw,cos,sin,position,query,keys,values,capacity,heads);
    else if (width==512) fused_qkv<512><<<16+2*heads,512,0,stream>>>(q,k,v,qw,kw,cos,sin,position,query,keys,values,capacity,heads);
    else return cudaErrorInvalidValue;
    return cudaGetLastError();
}

// Copy the arithmetic of route_all(), but schedule independent projection rows on several SMs.
__global__ void route_input(const float *x,const float *scale,halfbits *activation) {
    __shared__ float work[32];
    float total=0;
    for(int i=threadIdx.x;i<2816;i+=blockDim.x) total+=x[i]*x[i];
    const float inv=rms_sum(total,work);
    for(int i=threadIdx.x;i<2816;i+=blockDim.x) activation[i]=hr(x[i]*inv*scale[i]/sqrtf(2816.f));
}

__global__ void route_projection(const halfbits *x,const halfbits *matrix,float *scores) {
    const int row=blockIdx.x*8+threadIdx.x/32,lane=threadIdx.x%32;
    float dot=0;
    for(int i=lane;i<2816;i+=32) dot=fmaf(hf(x[i]),hf(matrix[row*2816+i]),dot);
    dot=sumwarp(dot);
    if(!lane) scores[row]=hf(hr(dot));
}

__global__ void route_selection(float *scores,const float *experts,float *weights,long long *ids) {
    float peak=-FLT_MAX,den=0,total=0;
    for(int j=0;j<128;j++) peak=fmaxf(peak,scores[j]);
    for(int j=0;j<128;j++){scores[j]=expf(scores[j]-peak); den+=scores[j];}
    for(int rank=0;rank<8;rank++) {
        int best=0;
        for(int j=1;j<128;j++) if(scores[j]>scores[best]) best=j;
        ids[rank]=best;
        weights[rank]=scores[best]/den;
        total+=weights[rank];
        scores[best]=-1;
    }
    for(int r=0;r<8;r++) weights[r]=weights[r]/total*experts[ids[r]];
}

API int router_parallel(const float *x,const float *scale,const halfbits *matrix,const float *experts,
                        float *weights,long long *ids,halfbits *activation,float *scores,cudaStream_t stream) {
    route_input<<<1,512,0,stream>>>(x,scale,activation);
    route_projection<<<16,256,0,stream>>>(activation,matrix,scores);
    route_selection<<<1,1,0,stream>>>(scores,experts,weights,ids);
    return cudaGetLastError();
}

__global__ void project_qkv(const int *q,const halfbits *qs,const int *k,const halfbits *ks,
                            const int *v,const halfbits *vs,const int *x,const float *xs,
                            float *qo,float *ko,float *vo,int nq,int nk,int nv) {
    const int index=blockIdx.x*8+threadIdx.x/32,lane=threadIdx.x%32;
    if (index>=nq+nk+nv) return;
    const bool query=index<nq, key=index>=nq && index<nq+nk;
    const int row=query ? index : index-nq-(key?0:nk);
    const int *values=(query ? q : (key ? k : v))+size_t(row)*704;
    const halfbits *scales=(query ? qs : (key ? ks : vs))+size_t(row)*88;
    float value=0;
    for(int word=lane;word<704;word+=32) {
        const float scale=hf(scales[word/8])*xs[word/8];
        value=fmaf(float(dp(values[word],x[word],0)),scale,value);
    }
    value=sumwarp(value);
    if(!lane) (query ? qo : (key ? ko : vo))[row]=hf(hr(value));
}

API int qkv_projection(const int *q,const halfbits *qs,const int *k,const halfbits *ks,
                       const int *v,const halfbits *vs,const float *a,signed char *qx,float *sx,
                       float *qo,float *ko,float *vo,int nq,int nk,int nv,cudaStream_t stream) {
    if(nq<1 || nk<1 || nv<0) return cudaErrorInvalidValue;
    quantize<<<11,256,0,stream>>>(a,qx,sx,2816,false);
    project_qkv<<<(nq+nk+nv+7)/8,256,0,stream>>>(q,qs,k,ks,v,vs,reinterpret_cast<const int *>(qx),sx,
                                               qo,ko,vo,nq,nk,nv);
    return cudaGetLastError();
}
