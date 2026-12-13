"""Validated model locations and native ABI aliases."""

import hashlib
import json
import os
import shutil
from pathlib import Path
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "horizon_gemma4" / "data"
BIN = Path(os.getenv("HORIZON_BIN", ROOT / "bin/win-x64-sm120")).resolve()
CACHE = Path(os.getenv("HORIZON_CACHE", ROOT / ".cache")).resolve()
CONTEXTS = (8192, 16384, 32768)
NAME = "gemma-4-26B-A4B-it-UD-Q4_K_M.gguf"
REV = "c099eb48e663fd284577b04978a94ffccb261841"
URL = f"https://huggingface.co/unsloth/gemma-4-26B-A4B-it-GGUF/resolve/{REV}/{NAME}"
SHA = "f2c28b3dc4776931ac6f879e11f203dec637ea0f14267a86ec8f6165f63f293f"
SIZE = 16947541728
MANIFEST = BIN / "build-manifest.json"


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def verify_model(path):
    if path.stat().st_size != SIZE or digest(path) != SHA:
        raise ValueError(f"GGUF inválido. Esperados {SIZE} bytes e SHA-256 {SHA}")


def fetch(gguf):
    CACHE.mkdir(parents=True, exist_ok=True)
    path = Path(gguf or os.getenv("HORIZON_GGUF", CACHE / NAME)).resolve()
    if not gguf and not os.getenv("HORIZON_GGUF") and not path.exists():
        part = path.with_suffix(".gguf.part")
        with urlopen(URL, timeout=120) as source, part.open("wb") as target:
            shutil.copyfileobj(source, target, 4 << 20)
        verify_model(part)
        part.rename(path)
    else:
        verify_model(path)
    (CACHE / "model.json").write_text(json.dumps(dict(path=str(path), sha256=SHA)))
    print(path)


def model_path():
    if "HORIZON_GGUF" in os.environ:
        return Path(os.environ["HORIZON_GGUF"]).resolve()
    record = CACHE / "model.json"
    if not record.exists():
        raise ValueError("Execute fetch ou forneça --gguf.")
    return Path(json.loads(record.read_bytes())["path"])


def check_native():
    manifest = json.loads(MANIFEST.read_bytes())
    if manifest["schema"] != 1 or not manifest["dlls"]:
        raise ValueError("Manifesto inválido")
    for name, row in manifest["dlls"].items():
        if digest(BIN / name) != row["sha256"]:
            raise ValueError(f"SHA-256 divergente em {name}")
    return digest(MANIFEST)


def abi(lib):
    for alias, symbol in json.loads(MANIFEST.read_bytes())["aliases"].items():
        if hasattr(lib, symbol):
            setattr(lib, alias, getattr(lib, symbol))
    return lib
