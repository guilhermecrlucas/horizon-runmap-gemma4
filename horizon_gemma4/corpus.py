"""Frozen, content-addressed input IDs."""

import gzip
import hashlib
import json

import numpy as np

from .paths import DATA, digest


def token_digest(ids):
    return hashlib.sha256(np.asarray(ids, dtype="<i4").tobytes()).hexdigest()


def read(name):
    path = DATA / (name + ".json.gz")
    expected = json.loads((DATA / "hashes.json").read_bytes())[name]
    if digest(path) != expected:
        raise ValueError(f"SHA-256 divergente em {path.name}")
    return json.loads(gzip.decompress(path.read_bytes()))
