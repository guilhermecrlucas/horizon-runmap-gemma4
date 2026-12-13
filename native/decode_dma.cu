#include <cuda_runtime.h>
#include <cstdint>

// Each group is contiguous in the pinned GGUF layout. Initial chunks populate
// the persistent prefix of slots; later chunks only transfer the transient suffix.
extern "C" __declspec(dllexport) int stage_dma(const uint8_t *host_g,const uint8_t *host_d,
        uint8_t *pool_g,uint8_t *pool_d,uint8_t *stage_g,uint8_t *stage_d,
        int first,int cap,bool q5,bool initial,cudaStream_t stream) {
    if(first<0 || first>120 || first%8 || cap<0 || cap>128) return cudaErrorInvalidValue;
    const int resident=cap<=first ? 0 : (cap-first>=8 ? 8 : cap-first);
    const size_t strides[]={size_t(1408)*1584,size_t(2816)*22*(q5?24:34)};
    const uint8_t *src[]={host_g,host_d};
    uint8_t *fixed[]={pool_g,pool_d};
    uint8_t *transient[]={stage_g,stage_d};
    for(int plane=0;plane<2;++plane) {
        const size_t stride=strides[plane];
        if(initial && resident) {
            auto status=cudaMemcpyAsync(fixed[plane]+first*stride,src[plane]+first*stride,
                                        resident*stride,cudaMemcpyHostToDevice,stream);
            if(status!=cudaSuccess) return status;
        }
        if(resident<8) {
            auto status=cudaMemcpyAsync(transient[plane]+resident*stride,src[plane]+(first+resident)*stride,
                                        (8-resident)*stride,cudaMemcpyHostToDevice,stream);
            if(status!=cudaSuccess) return status;
        }
    }
    return cudaSuccess;
}
