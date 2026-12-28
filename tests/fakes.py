"""Deterministic CPU doubles. No GGUF, no CUDA.

The real Tokenizer runs on a tiny vocabulary, and the real requests.generate()
and measure() run on a fake session whose model follows the RequestDecoder
contract (launch/collect blocks, pending conditional stop).
"""

import threading
import time
import types
from contextlib import ExitStack, contextmanager

from horizon_gemma4 import requests as core
try:
    from horizon_gemma4.engine import Engine
except ImportError:  # The RC tree has no engine. Its CLI checks use only the session doubles.
    Engine = object
try:
    from horizon_gemma4.engine import Journal
except ImportError:  # The B-01 tree wrote text rows straight to the file.
    class Journal:
        """Text adapter, so the same fault injection reaches the B-01 engine (before/after runs)."""

        def __init__(self, path=None, *, raw=None):
            self.raw = raw if raw is not None else open(path, "xb")  # noqa: SIM115

        @property
        def closed(self):
            return self.raw.closed

        def write(self, text):
            return self.raw.write(text.encode("utf-8"))

        def flush(self):
            pass

        def close(self):
            self.raw.close()

        def __enter__(self):
            return self

        def __exit__(self, *_):
            self.close()
from horizon_gemma4.text import EOG, Tokenizer

MIB = 2**20
SPECIAL = {0: "<pad>", 1: "<eos>", 2: "<bos>", 3: "<unk>", 50: "<|tool_response>", 100: "<|channel>",
           101: "<channel|>", 105: "<|turn>", 106: "<turn|>", 107: "\n"}
BYTE0 = 108
SPACE = BYTE0 + 256
ASCII0 = SPACE + 1

# Gemma's turn layout in miniature, with the same render() arguments. Like the GGUF template,
# it trims each content part on its own and appends a space to each system part.
TEMPLATE = (
    "{{- bos_token -}}"
    "{%- set rest = messages -%}"
    "{%- if messages[0]['role'] in ['system', 'developer'] -%}"
    "{{- '<|turn>system\\n' -}}"
    "{%- if messages[0]['content'] is string -%}{{- messages[0]['content'] | trim -}}"
    "{%- else -%}{%- for p in messages[0]['content'] -%}{{- p['text'] | trim + ' ' -}}{%- endfor -%}{%- endif -%}"
    "{{- '<turn|>\\n' -}}"
    "{%- set rest = messages[1:] -%}"
    "{%- endif -%}"
    "{%- for m in rest -%}"
    "{{- '<|turn>' + ('model' if m['role'] == 'assistant' else m['role']) + '\\n' -}}"
    "{%- if m['content'] is string -%}{{- m['content'] | trim -}}"
    "{%- else -%}{%- for p in m['content'] -%}{{- p['text'] | trim -}}{%- endfor -%}{%- endif -%}"
    "{{- '<turn|>\\n' -}}"
    "{%- endfor -%}"
    "{%- if add_generation_prompt -%}{{- '<|turn>model\\n' -}}"
    "{%- if not enable_thinking -%}{{- '<|channel>thought\\n<channel|>' -}}{%- endif -%}{%- endif -%}"
)


def vocabulary():
    tokens = [SPECIAL.get(i, f"<unused{i}>") for i in range(BYTE0)]
    tokens += [f"<0x{b:02X}>" for b in range(256)]
    tokens.append("\u2581")
    tokens += [chr(c) for c in range(33, 127)]
    return tokens


def tokenizer():
    t = Tokenizer.__new__(Tokenizer)
    if hasattr(t, "_setup"):
        t._setup(vocabulary(), {}, TEMPLATE)
        return t
    # The RC Tokenizer builds the same fields inside __init__ from the GGUF.
    import re

    from jinja2.sandbox import ImmutableSandboxedEnvironment

    t.tokens, t.ranks = vocabulary(), {}
    t.ids = {token: i for i, token in enumerate(t.tokens)}
    t.template = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True).from_string(TEMPLATE)
    t.special = re.compile(r"(<bos>|<\|turn>|<turn\|>|<\|channel>|<channel\|>|\n+)")
    return t


def text_ids(text):
    """IDs a reply needs: printable ASCII and spaces as single tokens, the rest as bytes."""
    out = []
    for ch in text:
        if ch == " ":
            out.append(SPACE)
        elif ch == "\n":
            out.append(107)
        elif 33 <= ord(ch) < 127:
            out.append(ASCII0 + ord(ch) - 33)
        else:
            out.extend(BYTE0 + b for b in ch.encode())
    return out


def decode_prompt(ids):
    vocab = vocabulary()
    data = bytearray()
    for i in ids:
        piece = vocab[i]
        if piece.startswith("<0x") and len(piece) == 6:
            data.append(int(piece[3:5], 16))
        else:
            data.extend(piece.replace("\u2581", " ").encode())
    return data.decode("utf8", "replace")


def default_reply(prompt_text):
    """A reply that depends on the last user turn and spans multibyte UTF-8."""
    last = prompt_text.rsplit("<|turn>user\n", 1)[-1].split("<turn|>", 1)[0]
    if "Responda apenas com o nome do projeto" in last:
        return "Horizonte"
    if last.startswith("EOG"):
        return ""
    if last.startswith("LONG"):
        return "x" * 4000
    return f"Eco ({len(last)}): {last[:40]} · ação 🚀 ok"


class Clock:
    """Shared counters, read by the tests."""

    def __init__(self):
        self.prefills = []  # (kind, length) in call order
        self.inputs = []  # IDs of each real prefill
        self.launches = 0
        self.lock = threading.Lock()


class FakeModel:
    def __init__(self, clock, reply=default_reply, prefill_s=0.0, block_s=0.0, fail=None, endless=False):
        self.clock, self.reply, self.prefill_s, self.block_s, self.fail = clock, reply, prefill_s, block_s, fail
        self.endless = endless
        self.stream = types.SimpleNamespace(synchronize=lambda: None)
        self.token_id = types.SimpleNamespace(item=lambda: self._first)
        self.pending_stop = None
        self.reset()

    def reset(self):
        self.script, self.position, self.pending_stop, self.seeded, self._first = [], 0, None, False, 0
        self.block = None

    def seed(self, ids, synthetic):
        if synthetic:
            self.script = [5] * 4  # A warm prefill computes a head. Nobody reads it.
        else:
            self.script = text_ids(self.reply(decode_prompt(ids))) + [106]
        self._first = self.script[0]
        self.position = 1
        self.seeded = True

    def launch(self, count, stop=False):
        if self.pending_stop is not None or not self.seeded or count < 1 or count > 8:
            raise ValueError("invalid device decode request")
        if self.fail == "launch":
            raise RuntimeError("CUDA error: injected launch failure")
        time.sleep(self.block_s)
        with self.clock.lock:
            self.clock.launches += 1
        if self.endless:
            block = [ASCII0] * count
        else:
            block = []
            while len(block) < count and self.position < len(self.script):
                block.append(self.script[self.position])
                self.position += 1
                if block[-1] in EOG:
                    break
            if not block:
                block = [106]
        self.block = block
        self.pending_stop = count if stop else None

    def collect(self):
        if self.block is None:
            raise ValueError("no result in the current request")
        block, self.block, self.pending_stop = self.block, None, None
        return block


class FakePre:
    layer_threshold = 191

    def __init__(self, model, clock):
        self.model, self.clock = model, clock
        self.donor_fallback = types.SimpleNamespace(fallback_peak=lambda: self.spill)
        self.spill = 0
        self.expert_fetch_bytes = self.expert_restore_bytes = 0

    def first(self, ids, fixed):
        ids = list(ids)
        synthetic = ids == [2 + i % 511 for i in range(len(ids))]
        with self.clock.lock:
            self.clock.prefills.append(("synthetic" if synthetic else "real", len(ids)))
            if not synthetic:
                self.clock.inputs.append(ids)
        if self.model.fail == "prefill":
            raise RuntimeError("CUDA error: injected prefill failure")
        time.sleep(self.model.prefill_s)
        self.model.seed(ids, synthetic)


class FakeMonitor:
    def __init__(self):
        self.free_min = 1100 * MIB
        self.samples = 0

    @contextmanager
    def request(self):
        mem = {"begin": {"nonlocal_usage": 0}}
        try:
            yield mem
        finally:
            self.samples += 1
            mem.update(free_min=self.free_min, headroom_min=700 * MIB, nonlocal_peak=0, samples=3)


class FakeSession:
    def __init__(self, model, clock, slots=58):
        self.model, self.clock, self.slots = model, clock, slots
        self.pre = FakePre(model, clock)
        self.monitor = FakeMonitor()
        self.trace = types.SimpleNamespace(requests=0, mark=lambda *a, **k: None)
        self.auto = True
        self.fixed = False
        self.shared_ready = 0
        self.boundaries = []

    def boundary(self, *args):
        self.boundaries.append(args)

    def request_path(self, n):
        return "native" if n > self.pre.layer_threshold else "short-shared"


class FakeCuda:
    """torch.cuda.memory_stats stand-in. Tests may inject allocations."""

    def __init__(self):
        self.allocations = 0
        self.inject = 0

    def memory_stats(self):
        self.allocations += self.inject
        return {"num_device_alloc": self.allocations, "num_device_free": 0}


CUDA = FakeCuda()


def install():
    core.torch = types.SimpleNamespace(cuda=CUDA)


def session(**model):
    clock = Clock()
    return FakeSession(FakeModel(clock, **model), clock)


class FakeEngine(Engine):
    """The product Engine with fake resources; generate() is the real one."""

    instances = []

    def __init__(self, variant="A", context=32768, open_s=0.0, fail_open=False, log_path=None, log_raw=None,
                 **model):
        super().__init__(context, 1, variant, log_path)
        self.open_s, self.fail_open, self.model_kwargs = open_s, fail_open, model
        self.log_raw = log_raw  # a binary file stand-in for fault injection
        self.closed = threading.Event()
        self.threads = set()
        FakeEngine.instances.append(self)

    def open(self):
        install()
        self._owner = threading.get_ident()
        self.threads.add(threading.get_ident())
        time.sleep(self.open_s)
        if self.fail_open:
            raise RuntimeError("injected load failure")
        self.tokenizer = tokenizer()
        self.session = session(**self.model_kwargs)
        self.clock = self.session.clock
        stack = ExitStack()
        stack.callback(self.closed.set)
        if self.log_raw is not None:
            self.log = stack.enter_context(Journal(raw=self.log_raw))
        elif self.log_path:
            self.log = stack.enter_context(Journal(self.log_path))
        self._stack = stack
        self.identity = dict(created=1765000000)

    def generate(self, ids, limit, emit, cancelled):
        self.threads.add(threading.get_ident())
        return super().generate(ids, limit, emit, cancelled)
