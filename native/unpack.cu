#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>

// GGML types Q4_0=2, Q8_0=8 and Q4_K=12. The output is an execution view.
template<int Type>
__global__ void unpack_rows(const uint8_t *raw, half *dst, int count) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    constexpr int width = Type == 12 ? 256 : 32;
    constexpr int bytes = Type == 12 ? 144 : (Type == 8 ? 34 : (Type == 7 ? 24 : 18));
    const uint8_t *p = raw + size_t(i / width) * bytes;
    int j = i % width;
    float d = __half2float(*reinterpret_cast<const half *>(p));
    float value;
    if constexpr (Type == 8) {
        value = d * reinterpret_cast<const int8_t *>(p + 2)[j];
     } else if constexpr (Type == 7) {
        float minimum = __half2float(*reinterpret_cast<const half *>(p + 2));
        int hi = (p[4 + j / 8] >> (j % 8)) & 1;
        int lo = (p[8 + j % 16] >> (4 * (j / 16))) & 15;
        value = d * (lo + 16 * hi) + minimum;
    } else if constexpr (Type == 2) {
        int nibble = (p[2 + j % 16] >> (4 * (j / 16))) & 15;
        value = d * (nibble - 8);
    } else {
        const int group = j / 32;
        const auto *s = p + 4;
        int scale = group < 4 ? s[group] & 63 : (s[group+4] & 15) | ((s[group-4] >> 6) << 4);
        int minimum = group < 4 ? s[group+4] & 63 : (s[group+4] >> 4) | ((s[group] >> 6) << 4);
        int q = (p[16 + (group / 2) * 32 + j % 32] >> (4 * (group % 2))) & 15;
        float m = __half2float(*reinterpret_cast<const half *>(p + 2));
        value = (d * scale) * q - m * minimum;
    }
    dst[i] = __float2half_rn(value);
}

extern "C" __declspec(dllexport) int unpack(int type, const uint8_t *src, half *dst,
                                            int count, cudaStream_t stream) {
    if (count < 0 || (type != 2 && type != 7 && type != 8 && type != 12)) return cudaErrorInvalidValue;
    if (!count) return cudaSuccess;
    if (!src || !dst || (reinterpret_cast<uintptr_t>(src) & 1) || (reinterpret_cast<uintptr_t>(dst) & 1)) return cudaErrorInvalidValue;
    int blocks = 1 + (count - 1) / 256;
    switch (type) {
        case 2: unpack_rows<2><<<blocks,256,0,stream>>>(src,dst,count); break;
        case 7: unpack_rows<7><<<blocks,256,0,stream>>>(src,dst,count); break;
        case 8: unpack_rows<8><<<blocks,256,0,stream>>>(src,dst,count); break;
        case 12: unpack_rows<12><<<blocks,256,0,stream>>>(src,dst,count); break;
        default: return cudaErrorInvalidValue;
    }
    return cudaGetLastError();
}
