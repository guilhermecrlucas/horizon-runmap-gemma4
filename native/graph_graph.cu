#include <cuda_runtime.h>

constexpr int block_tokens = 8;
struct Request {
    int total, in_block, remaining, stop_eog;
};

__global__ void initialize(Request *request, int tokens, bool stop_eog) {
    *request = {0, 0, tokens, stop_eog};
}

__global__ void begin_block(cudaGraphConditionalHandle handle, Request *request) {
    request->in_block = 0;
    cudaGraphSetConditional(handle, request->remaining > 0);
}

__global__ void save_token(cudaGraphConditionalHandle handle, Request *request,
                           const long long *token, long long *history) {
    const long long id = *token;
    history[request->total++] = id;
    ++request->in_block;
    --request->remaining;
    if (request->stop_eog && (id == 1 || id == 50 || id == 106)) request->remaining = 0;
    cudaGraphSetConditional(handle, request->remaining > 0 && request->in_block < block_tokens);
}

static cudaError_t add_kernel(cudaGraphNode_t *node, cudaGraph_t graph,
                             const cudaGraphNode_t *dependency, void *function, void **args) {
    cudaKernelNodeParams params{};
    params.func = function;
    params.gridDim = dim3(1);
    params.blockDim = dim3(1);
    params.kernelParams = args;
    return cudaGraphAddKernelNode(node, graph, dependency, dependency ? 1 : 0, &params);
}

#define API extern "C" __declspec(dllexport)
#define TRY(call) do { if ((error = (call)) != cudaSuccess) goto cleanup; } while (0)

API int request_graph(cudaGraph_t step, Request *request, const long long *token,
                      long long *history, cudaGraphExec_t *exec) {
    cudaGraph_t root = nullptr;
    cudaGraphNode_t start, conditional, body, tail;
    cudaGraphConditionalHandle handle;
    cudaGraphNodeParams branch{};
    void *start_args[] = {&handle, &request};
    void *tail_args[] = {&handle, &request, &token, &history};
    cudaError_t error;
    TRY(cudaGraphCreate(&root, 0));
    TRY(cudaGraphConditionalHandleCreate(&handle, root));
    TRY(add_kernel(&start, root, nullptr, reinterpret_cast<void *>(begin_block), start_args));
    branch.type = cudaGraphNodeTypeConditional;
    branch.conditional.handle = handle;
    branch.conditional.type = cudaGraphCondTypeWhile;
    branch.conditional.size = 1;
    TRY(cudaGraphAddNode(&conditional, root, &start, 1, &branch));
    TRY(cudaGraphAddChildGraphNode(&body, branch.conditional.phGraph_out[0], nullptr, 0, step));
    TRY(add_kernel(&tail, branch.conditional.phGraph_out[0], &body,
                   reinterpret_cast<void *>(save_token), tail_args));
    TRY(cudaGraphInstantiate(exec, root, 0));
cleanup:
    if (root) cudaGraphDestroy(root);
    return error;
}

API int run_request(cudaGraphExec_t exec, Request *request, int count, int capacity,
                    bool stop_eog, cudaStream_t stream) {
    if (!exec || !request || count < 1 || count > capacity) return cudaErrorInvalidValue;
    initialize<<<1,1,0,stream>>>(request, count, stop_eog);
    cudaError_t status = cudaGetLastError();
    for (int start = 0; start < count && status == cudaSuccess; start += block_tokens) {
        status = cudaGraphLaunch(exec, stream);
    }
    return status;
}
