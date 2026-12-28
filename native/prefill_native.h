#pragma once
#include <cstdint>
#include <cuda_runtime_api.h>

// Tensor handles refer to ATen TensorImpl objects held by the RC session for
// the lifetime of the descriptor. All matrix and KV shapes are bound at ready.
using Handle = void *;
struct Matrix {
    Handle codes, scales, storage;
    int rows, cols, vector_layout, method;
};
struct Layer {
    Matrix dense[7]; // Q, K, V, O, shared gate, up, down.
    Handle attn_norm, q_norm, k_norm, attn_post, ffn_norm, shared_post;
    Handle route_scale, router, expert_scale, expert_pre, expert_post, post, layer_scale;
    Handle key, value, saved, state;
    void *host[2], *gpu[2];
    cudaEvent_t fetched, finished;
    int slots, overwritten_slots, down_type;
};
struct Functions {
    int (*matrix)(void *,void *,void *,void *,void *,int,int,int,int,int);
    int (*attention)(void *,void *,void *,void *,void *,void *,int,int,int,int);
    int (*embed)(void *,void *,void *,int,cudaStream_t);
    int (*map)(void *,void *,int,cudaStream_t);
    int (*fetch)(void *,void *,void *,void *,int,cudaStream_t);
    int (*restore)(void *,void *,void *,void *,void *,int,int,int,cudaStream_t);
    int (*gemv)(void *,void *,void *,void *,void *,void *,int,int,cudaStream_t);
    int (*unpack)(void *,void *,void *,int,cudaStream_t);
    int (*vec_unpack)(void *,void *,void *,int,int,cudaStream_t);
    int (*blas)(void *,void *,void *,void *,int,int,int);
};
struct NativePlan {
    Functions fn;
    Layer layers[30];
    Handle residual[64], cos[2], sin[2], positions, mask, local_k, local_v;
    Handle group_in, group_ids, group_out, mix, attended, shared;
    Handle token_pos, token_id, output_norm, logits;
    void *head_w,*head_s,*head_q,*head_scale,*head_out;
    void *ctx,*blas_handle,*embedding;
    int *host_input,*device_input,*device_directory,*saved_directory,*host_directory;
    uintptr_t *host_table,*device_table,*stages;
    cudaStream_t compute,transfer;
    cudaEvent_t ready;
    int capacity, group_size;
    uint64_t fetch_bytes,restore_bytes;
};

