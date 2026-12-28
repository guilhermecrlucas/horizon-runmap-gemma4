#include "graph_fusions.cu"

// The two reductions have different associations. Each CTA reproduces one
// complete tree. No partial sums cross blocks, even on the striped Q8 path.
template<int width>
__device__ __forceinline__ float branch_rms(const float *x, float *work) {
    const int tid = threadIdx.x;
    float part = 0;
    if (tid < width) {
        #pragma unroll
        for (int base = 0; base < 2816; base += width) {
            const int i = base + tid;
            if (i < 2816) part += x[i] * x[i];
        }
        part = sumwarp(part);
        if (tid % 32 == 0) work[tid / 32] = part;
    }
    __syncthreads();
    if (tid < 32) {
        part = sumwarp(tid < width / 32 ? work[tid] : 0.f);
        if (!tid) work[0] = rsqrtf(part / 2816.f + 1e-6f);
    }
    __syncthreads();
    return work[0];
}

__global__ void prepare_branches(const float *x, const float *ff_scale, const float *router_scale,
                                 signed char *qx, float *sx, halfbits *activation) {
    __shared__ float work[16];
    const int tid = threadIdx.x;
    if (blockIdx.x == 0) {
        const float inv = branch_rms<512>(x, work);
        #pragma unroll
        for (int i = tid; i < 2816; i += 512)
            activation[i] = hr(x[i] * inv * router_scale[i] / sqrtf(2816.f));
    } else {
        const float inv = branch_rms<256>(x, work);
        if (tid >= 256) return;
        const int i = tid + 256 * (blockIdx.x - 1);
        const float v = x[i] * inv * ff_scale[i];
        float peak = fabsf(v);
        for (int d = 16; d; d /= 2) peak = fmaxf(peak, __shfl_xor_sync(0xffffffff, peak, d));
        const float s = __fdiv_rn(peak, 127.f);
        qx[i] = s ? __float2int_rn(__fdiv_rn(v, s)) : 0;
        if (tid % 32 == 0) sx[i / 32] = s;
    }
}

// Rows are independent. Unroll loads, retaining every lane's 88 ordered FMAs.
__global__ void route_projection_rows(const halfbits *x, const halfbits *matrix, float *scores) {
    const int row = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    const int lane = threadIdx.x % 32;
    float dot = 0;
    #pragma unroll 8
    for (int i = lane; i < 2816; i += 32) dot = fmaf(hf(x[i]), hf(matrix[row*2816+i]), dot);
    dot = sumwarp(dot);
    if (!lane) scores[row] = hf(hr(dot));
}

// Warp 0 chooses eight IDs while warp 1 sums the denominator in index order.
// Only nonnegative expf results are ordered by their integer representations.
// Preserve the original comparison tree for unordered inputs.
__global__ void choose_routes(const float *scores, const float *scale, float *weights, long long *ids) {
    constexpr unsigned full = 0xffffffff;
    __shared__ float probabilities[128], denominator;
    const int lane = threadIdx.x % 32;
    float p[4];
    if (threadIdx.x < 32) {
        float peak = -FLT_MAX;
        #pragma unroll
        for (int j = 0; j < 4; ++j) peak = fmaxf(peak, scores[lane + 32*j]);
        for (int d = 16; d; d /= 2) peak = fmaxf(peak, __shfl_xor_sync(full, peak, d));
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            p[j] = expf(scores[lane + 32*j] - peak);
            probabilities[lane + 32*j] = p[j];
        }
    }
    __syncthreads();
    int chosen = 0;
    if (threadIdx.x == 32) {
        float den = 0;
        #pragma unroll
        for (int i = 0; i < 128; ++i) den += probabilities[i];
        denominator = den;
    } else if (threadIdx.x < 32) {
        const bool unordered = __any_sync(full, isnan(p[0]) || isnan(p[1]) || isnan(p[2]) || isnan(p[3]));
        for (int rank = 0; rank < 8; ++rank) {
            int id = lane;
            float best = p[0];
            #pragma unroll
            for (int j = 1; j < 4; ++j) {
                if (p[j] > best) { best = p[j]; id = lane + 32*j; }
            }
            if (!unordered) {
                int maximum = __reduce_max_sync(full, __float_as_int(best));
                id = __reduce_min_sync(full, __float_as_int(best) == maximum ? id : 128);
            } else {
                for (int d = 16; d; d /= 2) {
                    float other = __shfl_xor_sync(full, best, d);
                    int index = __shfl_xor_sync(full, id, d);
                    if (other > best || (other == best && index < id)) { best = other; id = index; }
                }
                id = __shfl_sync(full, id, 0);
            }
            if (rank == lane) chosen = id;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                if (id == lane + 32*j) p[j] = -1.f;
            }
        }
    }
    __syncthreads();
    if (threadIdx.x < 32) {
        const float weight = probabilities[chosen] / denominator;
        float total = 0;
        #pragma unroll
        for (int r = 0; r < 8; ++r) total += __shfl_sync(full, weight, r);
        if (lane < 8) {
            ids[lane] = chosen;
            weights[lane] = weight / total * scale[chosen];
        }
    }
}

API int shared_route_rows(const float *x, const float *ff, const float *rs, const halfbits *matrix,
                          const float *es, signed char *qx, float *sx, halfbits *a, float *scores,
                          float *weights, long long *ids, cudaStream_t stream, int rows) {
    if (rows != 1 && rows != 2) return cudaErrorInvalidValue;
    prepare_branches<<<12,512,0,stream>>>(x,ff,rs,qx,sx,a);
    route_projection_rows<<<128 / rows,32 * rows,0,stream>>>(a,matrix,scores);
    choose_routes<<<1,64,0,stream>>>(scores,es,weights,ids);
    return cudaGetLastError();
}
