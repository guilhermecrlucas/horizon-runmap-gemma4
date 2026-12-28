"""Read the Windows PE tables as data. Never load a Horizon DLL at setup."""
import json
import mmap
import os
from pathlib import Path
import struct

from assets import digest

SYMBOLS = json.loads(Path(__file__).with_name("abi.json").read_bytes())
NAMES = set(SYMBOLS) - {"cudart64_12.dll"}


def pe(path, dependencies=True):
    with path.open("rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as data:
        def read(fmt, offset):
            return struct.unpack_from("<" + fmt, data, offset)

        def u32(offset):
            return read("I", offset)[0]

        header = u32(60)
        opt = header + 24
        if (data[:2] != b"MZ" or data[header:header+4] != b"PE\x00\x00"
                or read("H", header+4)[0] != 0x8664 or read("H", opt)[0] != 0x20b
                or not read("H", header+22)[0] & 0x2000):
            raise ValueError(f"Expected a Windows x64 DLL at {path}")
        sections = opt + read("H", header+20)[0]
        spans = [read("III", sections+40*i+12) for i in range(read("H", header+6)[0])]

        def at(rva):
            for start, size, pos in spans:
                if start <= rva < start + size:
                    return pos + rva - start
            raise ValueError(f"Bad address in {path.name}")

        def string(offset):
            end = data.find(b"\0", offset, offset + 65536)
            if end < 0:
                raise ValueError("Invalid PE string")
            return data[offset:end].decode("ascii")

        exp = at(u32(opt+112))
        first, count, named, functions, names, ords = read("6I", exp+16)
        exports = {f"#{i+first}" for i in range(count) if u32(at(functions)+4*i)}
        for i in range(named):
            if f"#{first + read('H', at(ords)+2*i)[0]}" in exports:
                exports.add(string(at(u32(at(names)+4*i))))
        imports = {}
        if dependencies:
            for idx, width in ((1, 20), (13, 32)):
                addr = u32(opt+112+idx*8)
                if not addr:
                    continue
                pos = at(addr)
                while u32(pos+12 if idx == 1 else pos+4):
                    name = string(at(u32(pos+12 if idx == 1 else pos+4))).lower()
                    if Path(name).name != name:
                        raise ValueError("Unexpected import path")
                    table = at((u32(pos) or u32(pos+16)) if idx == 1 else u32(pos+16))
                    while (entry := read("Q", table)[0]):
                        symbol = f"#{entry & 65535}" if entry >> 63 else string(at(entry)+2)
                        imports.setdefault(name, set()).add(symbol)
                        table += 8
                    pos += width
        return exports, imports


DRIVER_SYMBOLS = ('cuDeviceGet', 'cuDeviceGetAttribute', 'cuGetErrorString', 'cuMemAddressFree', 'cuMemAddressReserve', 'cuMemCreate', 'cuMemGetAllocationGranularity', 'cuMemMap', 'cuMemRelease', 'cuMemSetAccess', 'cuMemUnmap')


def check_driver():
    # Read the driver import surface only. No GPU calls or driver installation.
    path = Path(os.environ["SystemRoot"]) / "System32/nvcuda.dll"
    message = ("A compatible NVIDIA graphics driver is required. Update the NVIDIA driver for your "
               "graphics card, restart Windows and run .\\setup.cmd again. No developer tools are needed from you.")
    try:
        symbols = pe(path, False)[0]
    except (OSError, ValueError, struct.error) as exc:
        raise RuntimeError(message) from exc
    if not set(DRIVER_SYMBOLS).issubset(symbols):
        raise RuntimeError(message)


def inventory(folder):
    paths = {f.relative_to(folder).as_posix() for f in folder.rglob("*.dll")}
    if paths != NAMES or len(paths) != 34:
        raise ValueError(f"Incorrect DLL set: {sorted(paths ^ NAMES)}")
    manifest = json.loads((folder / "build-manifest.json").read_bytes())
    if (manifest["schema"] != 1 or manifest["build"] != "local" or manifest["aliases"] != {}
            or set(manifest["dlls"]) != NAMES):
        raise ValueError("Incomplete local manifest or unexpected aliases")
    hashes = {n: digest(folder / n) for n in sorted(NAMES)}
    for n, sha in hashes.items():
        if sha != manifest["dlls"][n]["sha256"] or (folder / n).stat().st_size != manifest["dlls"][n]["bytes"]:
            raise ValueError(f"Corrupt local file {n}")
    if hashes["packed/arena.dll"] != hashes["workspace.dll"]:
        raise ValueError("Workspace copy mismatch")
    lines = (folder / "SHA256SUMS").read_text().splitlines()
    if sorted(lines) != sorted(f"{sha}  {n}" for n, sha in hashes.items()):
        raise ValueError("Wrong DLL checksums")
    return hashes


def validate(folder, torch):
    hashes = inventory(folder)
    system = Path(os.environ["SystemRoot"]) / "System32"
    exports, result = {}, {}
    for name in sorted(NAMES):
        symbols, imports = pe(folder / name)
        missing = set(SYMBOLS[name]) - symbols
        if missing:
            raise ValueError(f"Missing exports from {name}: {sorted(missing)}")
        if name == "stock.dll" and ("private-base.dll" not in imports or "ggml-base.dll" in imports):
            raise ValueError("Wrong stock base library")
        dependencies = {}
        for module, needed in imports.items():
            if module.startswith(("api-ms-win-", "ext-ms-")):
                dependencies[module] = "Windows API set (runtime resolution)"
                continue
            path = next((p / module for p in (folder, torch / "lib", system) if (p / module).is_file()), None)
            if not path:
                raise ValueError(f"Missing {module} for {name}. Check the Microsoft runtime and Windows updates.")
            if path not in exports:
                exports[path] = pe(path, False)[0]
            absent = needed - exports[path]
            if absent:
                raise ValueError(f"Incompatible {module} for {name}: {sorted(absent)[:4]}")
            dependencies[module] = {"file": str(path), "symbols": sorted(needed)}
        result[name] = dict(sha256=hashes[name], exports=len(symbols), required=SYMBOLS[name],
                            imports=dependencies)
    if set(SYMBOLS["cudart64_12.dll"]) - exports[torch / "lib/cudart64_12.dll"]:
        raise ValueError("Missing CUDA runtime functions in PyTorch")
    return result
