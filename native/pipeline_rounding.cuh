// Replay the incumbent warp reduction where a small FP32 perturbation could
// change the half result. The margin is empirical and requires quality gates.
__device__ __forceinline__ bool near_half_boundary(float value,float mass) {
    float a=fabsf(value);
    unsigned h=hr(a);
    if(h>=0x7bff) return true;
    float center=hf(h);
    unsigned neighbor=a>=center?h+1:h-1;
    float midpoint=(center+hf(neighbor))*.5f;
    return fabsf(a-midpoint)<=4.e-7f*mass;
}

template<int type>
__device__ __forceinline__ void replay_lane(const byte *w,int row,int entry,const int *x,
        const float *sx,float &gate,float &up) {
    int lane=threadIdx.x%32;
    float a=0,b=0;
    if constexpr(type==4) {
        for(int block=0;block<11;++block) {
            const byte *p=w+row*1584+block*144;
            KBlock g=read_k(p,lane/4,lane%4);
            KBlock u=read_k(p+704*1584,lane/4,lane%4);
            int token=entry/8;
            auto v=x+token*704+block*64+8*(lane/4)+2*(lane%4);
            int sum=dp(0x01010101,v[1],dp(0x01010101,v[0],0));
            float scale=sx[token*88+block*8+lane/4];
            a+=product(g,v[0],v[1],sum,scale);
            b+=product(u,v[0],v[1],sum,scale);
        }
        b=sumwarp(b);
        up=__shfl_sync(0xffffffff,b,0);
    } else {
        constexpr int bytes=type==5?24:34;
        for(int word=lane;word<176;word+=32) {
            int block=word/8;
            const byte *p=w+(row*22+block)*bytes;
            int packed=expert_word<type>(w,p,block,word%8);
            int v=x[entry*176+word];
#ifdef GEMMA_RC_PLANAR
            if constexpr(type==5) p=PlanarQ5(w,p).dm;
#endif
            float d=hf(*reinterpret_cast<const halfbits*>(p));
            float s=sx[entry*22+block];
            if constexpr(type==5) {
                float m=hf(*reinterpret_cast<const halfbits*>(p+2));
                a+=s*(d*dp(packed,v,0)+m*dp(0x01010101,v,0));
            } else a+=s*d*dp(packed,v,0);
        }
    }
    a=sumwarp(a);
    gate=__shfl_sync(0xffffffff,a,0);
}
