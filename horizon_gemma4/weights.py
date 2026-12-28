"""Text-only Gemma 4 with a session-owned, mapped host weight bank."""

import ctypes as C
import math
import operator

import torch
import torch.nn.functional as F
from gguf import GGMLQuantizationType as Q

from .packing import OUT, pack

cuda = C.CDLL("cudart64_12.dll")
dll = C.CDLL(str(OUT / "unpack.dll"))
ptr = C.c_void_p
dll.unpack.argtypes = [C.c_int, ptr, ptr, C.c_int, ptr]
cuda.cudaHostAlloc.argtypes = [C.POINTER(ptr), C.c_size_t, C.c_uint]
cuda.cudaHostGetDevicePointer.argtypes = [C.POINTER(ptr), ptr, C.c_uint]
cuda.cudaFreeHost.argtypes = [ptr]


def check(status):
    if status:
        raise RuntimeError(f"CUDA status {status}")


def unpack(address, q, shape):
    result = torch.empty(shape, device="cuda", dtype=torch.float16)
    check(
        dll.unpack(
            q, address, result.data_ptr(), result.numel(), torch.cuda.current_stream().cuda_stream
        )
    )
    return result


def act_q8(x, block=32):
    rows = x.reshape(-1, block)
    scale = rows.abs().amax(-1, keepdim=True) / 127
    return (torch.round(rows / scale.clamp_min(1e-30)) * scale).reshape_as(x)


def linear(x, weight, quant=True):
    if hasattr(weight, "gemv"):
        return weight.gemv(x)
    if quant:
        x = act_q8(x)
    return F.linear(x.half(), weight).float()


def norm(x, weight=1):
    return x * torch.rsqrt(x.square().mean(dim=-1, keepdim=True) + 1e-06) * weight


def gelu(x):
    return F.gelu(x, approximate="tanh")


class Decoder:
    def __init__(self, down_type, max_context=4096, dense_factory=None):
        self.q = down_type
        self.capacity = max_context
        self.layers = [{} for _ in range(30)]
        self.raw = []
        self.closed = False
        self.kv = []
        self.stream = torch.cuda.current_stream()
        self.loader.load(self, self.host_bank, dense_factory, pack, unpack)
        self.angles = {}
        for local, dim in [(True, 256), (False, 512)]:
            base = 10000 if local else 1000000
            freq = base ** (-torch.arange(0, dim, 2, device="cuda").float() / dim)
            if not local:
                freq = freq / self.rope_freqs
            radians = torch.outer(torch.arange(max_context, device="cuda"), freq)
            self.angles[local] = (radians.cos(), radians.sin())
        for i in range(30):
            local = (i + 1) % 6 != 0
            shape = (
                min(max_context, 1024 if local else getattr(self, "kv_limit", max_context)),
                8 if local else 2,
                256 if local else 512,
            )
            self.kv.append([torch.empty(shape, device="cuda", dtype=torch.float16) for _ in range(2)])
        for i, layer in enumerate(self.layers):
            layer["cpu_reference"] = i < 17
        self.reset()

    def close(self):
        torch.cuda.synchronize()
        self.closed = True
        self.mapped = ptr()
        for pool in self.pools:
            pool.host_addr.clear()

    def reset(self):
        self.position = 0

    def rope(self, x, local):
        a, b = x.chunk(2, dim=-1)
        cos, sin = (v[self.position] for v in self.angles[local])
        return torch.cat((a * cos - b * sin, b * cos + a * sin), -1)

    def attention(self, x, i, layer):
        local = (i + 1) % 6 != 0
        d = 256 if local else 512
        x = norm(x, layer["attn_norm"])
        q = linear(x, layer["attn_q"]).view(16, d)
        k = linear(x, layer["attn_k"]).view(-1, d)
        v = linear(x, layer["attn_v"]).view(-1, d) if local else k
        q = self.rope(norm(q, layer["attn_q_norm"]), local)
        k = self.rope(norm(k, layer["attn_k_norm"]), local)
        keys, values = self.kv[i]
        slot = self.position % len(keys)
        keys[slot].copy_(k)
        values[slot].copy_(norm(v))
        n = min(self.position + 1, len(keys))
        q = q.view(keys.shape[1], -1, d)
        scores = q @ keys[:n].permute(1, 2, 0).float()
        result = scores.softmax(-1) @ values[:n].transpose(0, 1).float()
        return norm(linear(result.flatten(), layer["attn_output"]), layer["post_attention_norm"])

    def shared(self, x, layer):
        a = norm(x, layer["ffn_norm"])
        shared = linear(
            gelu(linear(a, layer["ffn_gate"])) * linear(a, layer["ffn_up"]), layer["ffn_down"]
        )
        return norm(shared, layer["post_ffw_norm_1"])

    def logits(self, x):
        logits = linear(norm(x, self.output_norm), self.head)
        return 30 * (logits / 30).tanh()

    def finish_layer(self, x, shared, routed, layer):
        return (x + norm(shared + routed, layer["post_ffw_norm"])) * layer["layer_output_scale"]

    def step(self, token, output=True):
        if self.closed:
            raise RuntimeError("Decoder closed")
        if self.position >= self.capacity:
            raise ValueError("context exhausted")
        token = operator.index(token)
        if not 0 <= token < 262144:
            raise ValueError("invalid input token")
        address = self.mapped.value + token * self.embed_stride
        x = unpack(address, Q.Q8_0, (2816,)).float() * math.sqrt(2816)
        for i, layer in enumerate(self.layers):
            x = x + self.attention(x, i, layer)
            shared = self.shared(x, layer)
            routed = self.experts(x, layer)
            x = self.finish_layer(x, shared, routed, layer)
        self.position += 1
        if output:
            return self.logits(x)
