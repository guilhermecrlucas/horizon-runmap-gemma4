"""Compare all FP32 logit bits at each teacher-forced position."""

import hashlib
import time
from contextlib import ExitStack

import torch

from .composition import emit
from .corpus import read, token_digest
from .probe import probe
from .requests import measure, warm
from .session import Session
from .text import Tokenizer


def check_chat(model):
    t = Tokenizer(model)
    for row in read("chat"):
        actual = t.chat(row["prompt"])
        if actual != row["ids"]:
            i = next(
                (i for i, (a, b) in enumerate(zip(actual, row["ids"])) if a != b),
                min(len(actual), len(row["ids"])),
            )
            raise ValueError(f"Tokenização divergente em {row['id']}, posição {i}")
    return True


def matrix(context, automatic):
    """Descend from the admitted capacity. Never map extra pages for a test."""
    fixed = (62, 56, 50, 40, 17) if context == 32768 else (17,)
    return [automatic, *(s for s in fixed if s != automatic)]


def exercise(session, rows, host, log, quick):
    start = time.perf_counter()
    c, s = session.context, session.slots
    for i, row in enumerate(rows):
        name, n, ids = row["id"], row["n"], row["ids"]
        if (quick or c < 32768) and row["suite"] == "long" and i != 10:
            continue
        if c < 32768 and row["suite"] == "short":
            continue
        if len(ids) != n + 127 or token_digest(ids) != row["input"]:
            raise ValueError(f"Entrada divergente em {name}")
        if row["suite"] != "short":
            warm(session, n)
        with measure(session, n, qualify=True) as stats:
            result = probe(session.pre, host, ids, n)
        emit(log, dict(phase="probe", context=c, id=name, **result, **stats))
        if result["sha256"] != row["sha256"] or result["positions"] != 128:
            pos = next(
                (
                    k
                    for k, x in enumerate(host.numpy())
                    if hashlib.sha256(x).hexdigest() != row["positions_sha256"][k]
                ),
                0,
            )
            raise ValueError(f"Divergência em C={c} S={s} {name} posição {n - 1 + pos}")
        if row["suite"] == "short" and result["sha256"] != row["zero_slot_sha256"]:
            raise ValueError(f"Divergência contra controle S=0 em {name}")
        if row["suite"] == "cross":
            session.model.reset()
            with measure(session, n, qualify=True) as stats:
                session.pre.first(ids[:n], False)
                first = int(session.model.token_id.item())
            emit(log, dict(phase="public", context=c, first_token=first, **stats))
            if first != 1558:
                raise ValueError(
                    f"Divergência em C={c} S={s} {name}, primeiro token {first}, esperado 1558"
                )
    print(
        f"C={c} S={s} | {time.perf_counter() - start:.2f} s após carga | público 4096 → 1558", flush=True
    )


def run(model, full, log):
    check_chat(model)
    rows = read("oracle")
    if len(rows) != 17 or len({r["id"] for r in rows}) != 17:
        raise ValueError("Oráculo incompleto")
    host = torch.empty((128, 262144), dtype=torch.float32, pin_memory=True)
    for c in ((32768, 8192, 16384) if full else (32768,)):
        with ExitStack() as stack:
            session = Session(stack, c, False, log)
            session.boundary()
            automatic = session.slots
            free = session.bank.after_fixed["nvml_free"] // 2**20
            emit(log, dict(schema=2, phase="matrix", context=c, automatic=automatic, free_mib=free))
            for s in (matrix(c, automatic) if full else [automatic]):
                if s > session.slots:
                    print(f"pulado: VRAM livre insuficiente para S={s} ({free} MiB livres)", flush=True)
                    emit(log, dict(schema=2, phase="skip", context=c, slots=s, free_mib=free))
                    continue
                if s < automatic:
                    # Keep this lower test point fixed across request boundaries.
                    session.auto = False
                    session.change_capacity(s)
                exercise(session, rows, host, log, not full)
        del session
    print("IDÊNTICO À REFERÊNCIA")
