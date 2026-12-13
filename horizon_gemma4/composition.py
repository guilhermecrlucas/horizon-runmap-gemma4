"""Compose the single qualified prefill and decode configuration."""

import json


def emit(log, row):
    if log:
        print(json.dumps(row, allow_nan=False), file=log, flush=True)


def candidate(stack, context, slots, fixed):
    if not 17 <= slots <= 63:
        raise ValueError(f"S={slots} fora do intervalo 17–63")
    from .native import install as create

    model, pre = create(stack, context, slots, fixed)
    if not pre.layer_enabled or pre.group_size != 2048 or pre.borrowed_bytes != 1817293824:
        raise ValueError("Geometria de staging inválida")
    return model, pre


def install(stack, context, slots, fixed):
    import torch

    from . import dense_layer, history
    from .flash import kernels

    class Ready(dense_layer.FastLayer):
        early_tables = True
        expanded_mid = False

    parent, attach = kernels("decoding", Ready, tiles=False)
    stack.enter_context(attach)
    torch.set_num_threads(1)
    stack.enter_context(torch.inference_mode())
    stack.enter_context(torch.cuda.stream(torch.cuda.Stream()))
    flags = ["rms", "gate", "residual", "qkv", "router_parallel", "matqkv"]
    model = history.decoder("planes+norm", context, True)(slots, context, False, flags, False)
    stack.callback(model.close)
    pre = parent(model, "ordered")
    stack.callback(pre.close)
    model.step(2, False)
    model.reset()
    model.prepare(fixed)
    pre.warmup()
    model.stream.synchronize()
    return model, pre
