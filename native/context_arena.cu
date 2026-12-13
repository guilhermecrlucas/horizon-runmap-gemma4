#include <cuda_runtime.h>
#include <cstdint>
#include <mutex>
#include <unordered_map>

// First use the original base donor allocator. Only an allocation the base arena
// would reject can consume dedicated fallback memory.
using Take = void *(*)(size_t,int,void *);
using Release = void (*)(void *,size_t,int,void *);
static Take take=nullptr;
static Release release_span=nullptr;
static std::mutex guard;
static std::unordered_map<void *,size_t> extra;
static size_t live=0,peak=0;
#define API extern "C" __declspec(dllexport)

API int bind_arena(Take alloc,Release free_span) {
    std::lock_guard<std::mutex> lock(guard);
    if (!alloc || !free_span || !extra.empty()) return 1;
    take=alloc;
    release_span=free_span;
    live=peak=0;
    return 0;
}
API void *allocate(size_t bytes,int device,void *stream) {
    if (!take || !bytes || device!=0) return nullptr;
    if (void *p=take(bytes,device,stream)) return p;
    void *p=nullptr;
    if (cudaMalloc(&p,bytes)!=cudaSuccess) {
        cudaGetLastError();
        return nullptr;
    }
    std::lock_guard<std::mutex> lock(guard);
    extra.emplace(p,bytes);
    live+=bytes;
    if (live>peak) peak=live;
    return p;
}
API void relinquish(void *p,size_t bytes,int device,void *stream) {
    {
        std::lock_guard<std::mutex> lock(guard);
        auto it=extra.find(p);
        if(it!=extra.end()) {
            live-=it->second;
            extra.erase(it);
            cudaFree(p);
            return;
        }
    }
    release_span(p,bytes,device,stream);
}
API size_t fallback_peak() {
    std::lock_guard<std::mutex> lock(guard);
    return peak;
}
