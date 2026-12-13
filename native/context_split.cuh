// Stage one splits the key sequence between CTAs. Each dot uses the oracle warp order.
template<int D, int G>
__global__ void split_scores(const float *query, const half *keys, const long long *pos,
                             float *scores, int extent) {
    if (*pos < 4096) return;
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
    if (*pos < 4096) return;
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
    if (*pos < 4096) return;
    int h=blockIdx.y,j=blockIdx.x*32+threadIdx.x;
    int n=int(min(*pos+1,static_cast<long long>(extent)));
    float acc=0;
    for(int t=0;t<n;++t)
        acc=fmaf(scores[h*extent+t],__half2float(values[(t*(16/G)+h/G)*D+j]),acc);
    out[h*D+j]=acc/den[h];
}
