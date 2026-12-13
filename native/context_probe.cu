#include <cuda_runtime.h>

// Teacher forcing is diagnostic. Submit all 127 graph replays from native code.
extern "C" __declspec(dllexport) int teacher_logits(cudaGraph_t graph, long long *token,
        const long long *truth, const float *first, const float *step, float *host,
        int rows, int vocab, cudaStream_t stream) {
    if (!graph || !token || !truth || !first || !step || !host || rows!=128 || vocab!=262144)
        return cudaErrorInvalidValue;
    cudaGraphExec_t exec=nullptr;
    auto rc=cudaGraphInstantiate(&exec,graph,0);
    if(rc!=cudaSuccess) return rc;
    const size_t bytes=size_t(vocab)*sizeof(float);
    rc=cudaMemcpyAsync(host,first,bytes,cudaMemcpyDeviceToHost,stream);
    for(int i=1;i<rows && rc==cudaSuccess;++i) {
        rc=cudaMemcpyAsync(token,truth+i-1,sizeof(*token),cudaMemcpyDeviceToDevice,stream);
        if(rc==cudaSuccess) rc=cudaGraphLaunch(exec,stream);
        if(rc==cudaSuccess) rc=cudaMemcpyAsync(host+size_t(i)*vocab,step,bytes,cudaMemcpyDeviceToHost,stream);
    }
    const auto done=cudaStreamSynchronize(stream);
    const auto clean=cudaGraphExecDestroy(exec);
    return rc!=cudaSuccess?rc:done!=cudaSuccess?done:clean;
}
