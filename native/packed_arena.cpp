#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <map>
#include <mutex>
#include <vector>

// Torch's private prefill pool borrows segments from reserved expert slots.
// Its CUDA allocator must never cudaFree a pointer owned by the decoder.
namespace {
struct Span { uintptr_t begin, end; };
std::vector<Span> spans;
std::map<uintptr_t,size_t> live;
std::mutex guard;
}
#define API extern "C" __declspec(dllexport)
API int arena_reset() {
    std::lock_guard<std::mutex> lock(guard);
    if (!live.empty()) return 1;
    spans.clear();
    return 0;
}
API int arena_span(void *address,size_t bytes) {
    std::lock_guard<std::mutex> lock(guard);
    uintptr_t p=reinterpret_cast<uintptr_t>(address);
    if (!p || bytes<512 || p%512 || p+bytes<p) return 1;
    for (const auto &s:spans) if (p<s.end && s.begin<p+bytes) return 2;
    spans.push_back({p,p+bytes});
    return 0;
}
API void *arena_alloc(size_t bytes,int device,void *stream) {
    std::lock_guard<std::mutex> lock(guard);
    if (device!=0 || !bytes || bytes>SIZE_MAX-511) return nullptr;
    bytes=(bytes+511)&~size_t(511);
    for (const auto &s:spans) {
        uintptr_t p=s.begin;
        for (auto it=live.lower_bound(p);it!=live.end() && it->first<s.end;++it) {
            if (bytes<=it->first-p) break;
            p=it->first+it->second;
        }
        if (p<=s.end && bytes<=s.end-p) {
            live.emplace(p,bytes);
            return reinterpret_cast<void *>(p);
        }
    }
    return nullptr;
}
API void arena_free(void *p,size_t bytes,int device,void *stream) {
    std::lock_guard<std::mutex> lock(guard);
    live.erase(reinterpret_cast<uintptr_t>(p));
}

