#include "graph_fusions.cu"

// Preserve the two reduction trees used by the incumbent (256 and 512 threads).
// Both CTAs read the post-attention residual. Only the shared path quantizes to Q8.
__global__ void prepare_branches(const float *x, const float *ff_scale, const float *router_scale,
                                 signed char *qx, float *sx, halfbits *activation) {
    __shared__ float work[32];
    const int tid = threadIdx.x;
    const int width = blockIdx.x == 0 ? 256 : 512;
    float part = 0;
    for (int i = tid; i < 2816 && tid < width; i += width) part += x[i] * x[i];
    part = sumwarp(part);
    if (tid % 32 == 0) work[tid / 32] = part;
    __syncthreads();
    if (tid < 32) {
        part = sumwarp(tid < width / 32 ? work[tid] : 0.f);
        if (!tid) work[0] = rsqrtf(part / 2816.f + 1e-6f);
    }
    __syncthreads();
    const float inv = work[0];
    if (blockIdx.x == 1) {
        for (int i = tid; i < 2816; i += 512)
            activation[i] = hr(x[i] * inv * router_scale[i] / sqrtf(2816.f));
    } else if (tid < 256) {
        for (int i = tid; i < 2816; i += 256) {
            float v = x[i] * inv * ff_scale[i];
            float peak = fabsf(v);
            for (int d = 16; d; d /= 2) peak = fmaxf(peak, __shfl_xor_sync(0xffffffff, peak, d));
            float s = __fdiv_rn(peak, 127.f);
            qx[i] = s ? __float2int_rn(__fdiv_rn(v, s)) : 0;
            if (tid % 32 == 0) sx[i / 32] = s;
        }
    }
}

// The original softmax denominator and top-eight mass sum in index order.
__global__ void choose_routes(const float *scores, const float *scale, float *weights, long long *ids) {
    __shared__ float probabilities[128];
    int lane = threadIdx.x;
    float peak = -FLT_MAX;
    for (int i = lane; i < 128; i += 32) peak = fmaxf(peak, scores[i]);
    for (int d = 16; d; d /= 2) peak = fmaxf(peak, __shfl_xor_sync(0xffffffff, peak, d));
    for (int i = lane; i < 128; i += 32) probabilities[i] = expf(scores[i] - peak);
    __syncwarp();
    float denominator = 0, total = 0;
    if (!lane) for (int i = 0; i < 128; ++i) denominator += probabilities[i];
    __syncwarp();
    for (int rank = 0; rank < 8; ++rank) {
        int id = lane;
        float best = probabilities[id];
        for (int i = lane + 32; i < 128; i += 32) {
            if (probabilities[i] > best) { best = probabilities[i]; id = i; }
        }
        for (int d = 16; d; d /= 2) {
            float other = __shfl_xor_sync(0xffffffff, best, d);
            int index = __shfl_xor_sync(0xffffffff, id, d);
            if (other > best || (other == best && index < id)) { best = other; id = index; }
        }
        if (!lane) {
            weights[rank] = best / denominator;
            ids[rank] = id;
            probabilities[id] = -1;
            total += weights[rank];
        }
        __syncwarp();
    }
    if (!lane) for (int r = 0; r < 8; ++r) weights[r] = weights[r] / total * scale[ids[r]];
}

API int shared_route(const float *x, const float *ff, const float *rs, const halfbits *matrix,
                     const float *es, signed char *qx, float *sx, halfbits *a, float *scores,
                     float *weights, long long *ids, cudaStream_t stream) {
    prepare_branches<<<2,512,0,stream>>>(x,ff,rs,qx,sx,a);
    route_projection<<<16,256,0,stream>>>(a,matrix,scores);
    choose_routes<<<1,32,0,stream>>>(scores,es,weights,ids);
    return cudaGetLastError();
}
