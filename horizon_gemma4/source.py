"""Sequential custody of the one GGUF revision accepted by paths.py."""

import ctypes as C
import hashlib
import os
import struct
from contextlib import contextmanager
from dataclasses import dataclass
from math import prod

from .paths import SHA, SIZE

# Pinned GGUF v3, through the 32-byte alignment padding after tensor_info.
# These byte indices are used only after authenticating this entire prefix.
HEADER_BYTES = 15_824_672
HEADER_SHA = "8c2866153d0c44040a543dc00947904dcb8e3a7d73fb65331a4ff671d0801bcd"
TABLE = 15_784_342
WINDOW = 16 << 20
BLOCKS = {0: (1, 4), 7: (32, 24), 8: (32, 34), 12: (256, 144)}


@contextmanager
def guarded(path):
    """One read-only handle. Deny concurrent write/delete on Windows."""
    if os.name != "nt":
        with path.open("rb", buffering=0) as f:
            yield f
        return
    import msvcrt

    kernel = C.WinDLL("kernel32", use_last_error=True)
    create = kernel.CreateFileW
    create.argtypes = [
        C.c_wchar_p,
        C.c_uint32,
        C.c_uint32,
        C.c_void_p,
        C.c_uint32,
        C.c_uint32,
        C.c_void_p,
    ]
    create.restype = C.c_void_p
    handle = create(str(path), 0x80000000, 1, None, 3, 0x80, None)
    if handle == C.c_void_p(-1).value:
        raise C.WinError(C.get_last_error())
    try:
        fd = msvcrt.open_osfhandle(handle, os.O_BINARY | os.O_RDONLY)
    except BaseException:
        kernel.CloseHandle(C.c_void_p(handle))
        raise
    with os.fdopen(fd, "rb", buffering=0) as f:
        yield f


class Stream:
    def __init__(self, file, size=SIZE, expected=SHA):
        self.file, self.size, self.expected = file, size, expected
        self.digest = hashlib.sha256()
        self.position = 0
        self.verified = False
        self.failed = False

    def read(self, view):
        if self.verified or self.failed:
            raise RuntimeError("Closed GGUF stream")
        n = view.nbytes
        if not 0 < n <= WINDOW or self.position + n > self.size:
            self.failed = True
            raise ValueError("Invalid GGUF span")
        if self.file.readinto(view) != n:
            self.failed = True
            raise ValueError("Truncated GGUF")
        self.digest.update(view)
        self.position += n

    def finish(self):
        if (
            self.failed
            or self.position != self.size
            or self.file.read(1)
            or self.digest.hexdigest() != self.expected
        ):
            self.failed = True
            raise ValueError("GGUF length or SHA-256 mismatch")
        self.verified = True


def header(stream):
    data = bytearray(HEADER_BYTES)
    stream.read(memoryview(data))
    if stream.digest.hexdigest() != HEADER_SHA:
        raise ValueError("GGUF metadata SHA-256 mismatch")
    return data


def strings(data, start, end):
    while start < end:
        (n,) = struct.unpack_from("<Q", data, start)
        start += 8
        if start + n > end:
            raise ValueError("Invalid GGUF string")
        yield data[start : start + n].decode("utf8")
        start += n


def vocabulary(path):
    # The template is authenticated before any rendering. Weight loading
    # independently hashes the same pinned header as part of the full stream.
    from .ram import current

    with guarded(path) as f:
        data = header(Stream(f))
    current().tokenizer_bytes += len(data)
    tokens = list(strings(data, 2270, 4_415_717))
    ranks = {}
    for i, pair in enumerate(strings(data, 6_513_008, 15_764_727)):
        ranks.setdefault(tuple(pair.split(" ", 1)), i)
    (template,) = strings(data, 15_765_410, TABLE)
    return tokens, ranks, template


@dataclass(frozen=True)
class Tensor:
    name: str
    shape: tuple
    kind: int
    offset: int

    @property
    def packed(self):
        block, size = BLOCKS[self.kind]
        if self.shape[0] % block:
            raise ValueError("Partial quantization block")
        return (*self.shape[:0:-1], self.shape[0] // block * size)

    @property
    def nbytes(self):
        return prod(self.packed)


def validate(tensors, start, size):
    seen = set()
    for t in tensors:
        if (
            not t.name
            or t.name in seen
            or t.kind not in BLOCKS
            or not t.shape
            or min(t.shape) <= 0
            or t.offset != start
            or t.offset % 32
            or t.offset + t.nbytes > size
        ):
            raise ValueError(f"Invalid GGUF tensor span: {t.name}")
        seen.add(t.name)
        start += (t.nbytes + 31) & -32
    if start != size:
        raise ValueError("Incomplete GGUF tensor coverage")


def inventory(data):
    if struct.unpack_from("<4sIQQ", data) != (b"GGUF", 3, 658, 60):
        raise ValueError("Unexpected Gemma GGUF directory")
    pos = TABLE
    tensors = []
    for _ in range(658):
        (n,) = struct.unpack_from("<Q", data, pos)
        pos += 8
        name = data[pos : pos + n].decode("ascii")
        pos += n
        (rank,) = struct.unpack_from("<I", data, pos)
        pos += 4
        if not 1 <= rank <= 3:
            raise ValueError("Invalid tensor rank")
        shape = struct.unpack_from("<" + "Q" * rank, data, pos)
        pos += 8 * rank
        kind, offset = struct.unpack_from("<IQ", data, pos)
        pos += 12
        tensors.append(Tensor(name, shape, kind, HEADER_BYTES + offset))
    if (pos + 31) & -32 != HEADER_BYTES:
        raise ValueError("Unexpected tensor directory length")
    validate(tensors, HEADER_BYTES, SIZE)
    return tuple(tensors)
