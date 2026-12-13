#include <windows.h>
#include <dxgi1_4.h>
#include <wrl/client.h>
#include <cstdint>
using Microsoft::WRL::ComPtr;
#define API extern "C" __declspec(dllexport)
static ComPtr<IDXGIAdapter3> adapter;
API int dxgi_init() {
    ComPtr<IDXGIFactory1> factory;
    if (FAILED(CreateDXGIFactory1(IID_PPV_ARGS(&factory)))) return -1;
    for (UINT i=0; ; ++i) {
        ComPtr<IDXGIAdapter1> a;
        if (factory->EnumAdapters1(i,&a) != S_OK) return -2;
        DXGI_ADAPTER_DESC1 d{};
        if (SUCCEEDED(a->GetDesc1(&d)) && d.VendorId==0x10de && wcsstr(d.Description,L"RTX 5070"))
            return FAILED(a.As(&adapter)) ? -3 : 0;
    }
}


API void dxgi_close() { adapter.Reset(); }

API int read_memory(uint64_t *values) {
    if (!adapter || !values) return -1;
    for (int i = 0; i < 2; ++i) {
        DXGI_QUERY_VIDEO_MEMORY_INFO info{};
        auto segment = i ? DXGI_MEMORY_SEGMENT_GROUP_NON_LOCAL : DXGI_MEMORY_SEGMENT_GROUP_LOCAL;
        if (FAILED(adapter->QueryVideoMemoryInfo(0, segment, &info))) return -2;
        values[2*i] = info.Budget;
        values[2*i+1] = info.CurrentUsage;
    }
    return 0;
}
