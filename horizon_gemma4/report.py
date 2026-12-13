"""Verify and summarize the public paired run without loading the model."""

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from .official import CUDA_SHA, LLAMA_SHA
from .paths import DATA, SHA, digest
from .preview import ARMS, CELLS, CONFIGS, panel

SEED = 421337
DRAWS = 20_000
MIB = 2**20
LABELS = dict(zip(ARMS, ("Horizon", "llama P", "llama D"), strict=True))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def validate(rows):
    env = rows[0]
    require(env["phase"] == "environment" and env["schema"] == 2, "Missing environment")
    for field, expected in (("model", SHA), ("llama_zip", LLAMA_SHA), ("cudart_zip", CUDA_SHA),
                            ("configs", CONFIGS), ("corpus", digest(DATA / "bench.json.gz"))):
        require(env[field] == expected, f"Invalid {field}")
    requests = [r for r in rows if r["phase"] == "request"]
    expected = []
    for block, order in enumerate((ARMS, ARMS[::-1])):
        jobs = list(panel(block))
        expected.extend((arm, meta) for arm in order for _, meta in jobs)
    require(len(requests) == len(expected), "Incomplete panel")
    for i, (row, (arm, meta)) in enumerate(zip(requests, expected, strict=True)):
        require(row["engine"] == arm and all(row[k] == v for k, v in meta.items()),
                f"Pair, order or contract mismatch at request {i}")
        require(len(row["tokens"]) == row["limit"], "Incomplete output")
        require(row["ttft_s"] > 0 and row["decode_s"] > 0 and
                math.isclose(row["total_s"], row["ttft_s"] + row["decode_s"]) and
                math.isclose(row["decode_tps"], (row["limit"] - 1) / row["decode_s"]),
                "Inconsistent clock boundaries")
        if arm == "horizon":
            require(row["commit"] == env["commit"] and row["manifest"] == env["manifest"]
                    and 17 <= row["slots"] <= 63, "Unexpected Horizon identity or capacity")
        else:
            t = row["server_timings"]
            require(row["config"] == CONFIGS[arm] and t["prompt_n"] == row["n"]
                    and t["predicted_n"] == row["limit"] and not t.get("cache_n", 0),
                    "Unexpected server configuration or prompt reuse")
    cold = [r for r in rows if r["phase"] == "cold"]
    loads = [r for r in rows if r["phase"] == "load"]
    require([r["iteration"] for r in cold] == [0, 1, 2], "Missing process starts")
    require(sorted((r["engine"], r["block"]) for r in loads) ==
            sorted((a, b) for a in CONFIGS for b in range(2)), "Missing loads")
    require(len(rows) == 1 + len(requests) + len(cold) + len(loads), "Unexpected records")
    require(all(r["within_budget"] for r in cold), "Invalid cold run")
    return env, requests, cold, loads


def interval(values, digits=3):
    if any(not isinstance(v, (float, int)) for v in values):
        return "UNSUPPORTED" if "UNSUPPORTED" in values else "UNKNOWN"
    q1, median, q3 = np.quantile(values, [.25, .5, .75])
    return f"{median:.{digits}f} [{q1:.{digits}f}–{q3:.{digits}f}]"


def paired(a, b, rng):
    # Each index denotes the very same prompt in both arms.
    delta = np.array(a) - np.array(b)
    sampled = rng.choice(delta, size=(DRAWS, len(delta)), replace=True)
    low, high = np.quantile(sampled.mean(axis=1), [.025, .975])
    return f"{delta.mean():+.3f} [{low:+.3f}, {high:+.3f}]"


def nonlocal_mib(row):
    mem = row["memory"]
    usage = mem["end"]["nonlocal_usage"] if row["engine"] == "horizon" else mem["nonlocal_after"]
    return usage / MIB if isinstance(usage, int) else usage


def comparisons(requests):
    """Choose the better llama.cpp median independently for each metric and cell."""
    groups = {}
    for row in requests:
        if not row["warmup"]:
            groups.setdefault((row["n"], row["limit"], row["engine"]), []).append(row)
    ratios = {key: [] for key in ("total", "decode", "ttft_4k", "ttft_short")}
    tables = {}
    for key, field, digits in (("total", "total_s", 3), ("ttft", "ttft_s", 3), ("decode", "decode_tps", 2)):
        lines = ["| Input | Output | Horizon | llama P | llama D | Speedup vs best llama.cpp |",
                 "|---:|---:|---:|---:|---:|---:|"]
        for n, limit in CELLS:
            values = [float(np.median([r[field] for r in groups[n, limit, arm]])) for arm in ARMS]
            h, p, d = values
            ratio = h / max(p, d) if key == "decode" else min(p, d) / h
            bucket = ("ttft_4k" if n >= 4096 else "ttft_short") if key == "ttft" else key
            ratios[bucket].append(ratio)
            cells = " | ".join(f"{value:.{digits}f}" for value in values)
            lines.append(f"| {n} | {limit} | {cells} | {ratio:.2f}× |")
        tables[key] = "\n".join(lines)
    return tables, {key: [min(v), max(v)] for key, v in ratios.items()}


def speedups(ranges):
    def span(key):
        low, high = ranges[key]
        return f"{low:.2f}–{high:.2f}×"

    return (f"**Total** {span('total')} · **Decode** {span('decode')} · "
            f"**TTFT at 4,096+ inputs** {span('ttft_4k')} · **Short TTFT** {span('ttft_short')}")


def comparison_block(tables):
    return "\n\n".join([
        "### Total response time (s)", tables["total"],
        "### Time to first token (s)", tables["ttft"],
        "### Decode after the first token (tok/s)", tables["decode"],
    ])


def summaries(requests):
    rng = np.random.default_rng(SEED)
    metrics = [
        "| Input | Output | Engine | N | Total s | TTFT s | Decode tok/s | S | Free min MiB | Non-local end MiB |",
        "|---:|---:|:---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    contrasts = [
        "| Input | Output | Horizon − llama P (s) | Horizon − llama D (s) |",
        "|---:|---:|---:|---:|",
    ]
    for n, limit in CELLS:
        times = []
        for engine in ARMS:
            sample = [r for r in requests if not r["warmup"] and
                      (r["n"], r["limit"], r["engine"]) == (n, limit, engine)]
            total, ttft, rate = ([r[k] for r in sample] for k in ("total_s", "ttft_s", "decode_tps"))
            times.append(total)
            slots = interval([r["slots"] for r in sample], 1) if engine == "horizon" else "—"
            free = interval([r["memory"]["free_min"] / MIB for r in sample], 1)
            shared = interval([nonlocal_mib(r) for r in sample], 1)
            metrics.append(f"| {n} | {limit} | {LABELS[engine]} | {len(sample)} | {interval(total)} | "
                           f"{interval(ttft)} | {interval(rate, 2)} | {slots} | {free} | {shared} |")
        contrasts.append(f"| {n} | {limit} | {paired(times[0], times[1], rng)} | "
                         f"{paired(times[0], times[2], rng)} |")
    return tuple("\n".join(lines) for lines in (metrics, contrasts))


def render(rows):
    env, requests, cold, loads = validate(rows)
    metrics, contrasts = summaries(requests)
    tables, ranges = comparisons(requests)
    starts = ", ".join(f"{r['process_to_first_s']:.3f}" for r in cold)
    lines = [
        "# Preview measurements", "",
        speedups(ranges), "",
        "Medians per cell. P favors prefill and D favors decode. Both use llama.cpp b13077. "
        "Ratios use unrounded medians, choosing the better profile separately for every metric. "
        "Above 1× favors Horizon.", "", comparison_block(tables), "",
        "## Distribution by request", "",
        "Median [Q1–Q3] with linear interpolation. Two warmups per cell excluded. "
        "S counts cache slots per layer. Free memory is the sampled board minimum per request. "
        "Non-local usage is the process reading at completion from DXGI (Horizon) or PDH (server). "
        "It includes mapped memory. The absolute values do not quantify paging.", "", metrics, "",
        "## Paired total time", "",
        f"Mean paired difference [95% percentile interval], {DRAWS:,} prompt resamples "
        f"with replacement, NumPy default_rng({SEED}). Negative favors Horizon. "
        "Intervals describe variation over these synthetic inputs on this host. Related variants "
        "share records. The five-pair sample is exploratory.", "", contrasts, "",
        "## Startup and memory", "",
        f"Fresh Horizon process to first visible token (s), in order, {starts}. "
        "Includes interpreter, verification, load and warmup. File cache state UNKNOWN.", "",
        "| Engine | Peak working set GiB | Lowest sampled free MiB | Load s by block | Health s by block |",
        "|:---|---:|---:|:---|:---|",
    ]
    for arm in ARMS:
        data = [r for r in requests if r["engine"] == arm]
        peak = max(r["peak_rss"] for r in data + (cold if arm == "horizon" else []))
        free = min(r["memory"]["free_min"] for r in data)
        timings = []
        for k in ("load_s", "process_to_health_s"):
            timings.append(", ".join(f"{r[k]:.3f}" if isinstance(r[k], (int, float)) else r[k]
                                     for r in loads if r["engine"] == arm) or "—")
        lines.append(f"| {LABELS[arm]} | {peak / 2**30:.2f} | {free / MIB:.2f} | "
                     f"{timings[0]} | {timings[1]} |")
    lines += ["", "Peak working set and minimum include warmups. Peak includes fresh starts for "
              "Horizon. Server load uses its loading-model to model-loaded log timestamps. "
              "Health measures launch to the first successful poll. Neither measures first output.", ""]
    for arm in ARMS:
        data = [r for r in requests if r["engine"] == arm]
        if arm == "horizon":
            issues = sum(not r["within_budget"] for r in data)
            lines.append(f"- Horizon had {issues} requests outside the memory policy.")
        else:
            changes = [r["nonlocal_from_ready"] for r in data[1:] if isinstance(r["nonlocal_from_ready"], int)]
            count = sum(v > 0 for v in changes) if len(changes) == len(data) - 2 else "UNKNOWN"
            below = sum(r["memory"]["free_min"] < 300 * MIB for r in data)
            lines.append(f"- {LABELS[arm]} had {count} readings above the first response of each "
                         f"process and {below} requests below the comparator floor of 300 MiB.")
    lines += ["", f"Measured at {env['utc']} on {env['gpu']['name']}, driver {env['gpu']['driver']}. "
              "See the manifest for build identities and the README for timing boundaries.", ""]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    rows = [json.loads(line) for line in args.log.read_bytes().splitlines()]
    table = render(rows)
    if not args.out:
        print(table)
        return
    args.out.mkdir(parents=True, exist_ok=True)
    manifest = {**rows[0], "jsonl_sha256": digest(args.log),
                "environment_sha256": hashlib.sha256(json.dumps(rows[0], sort_keys=True).encode()).hexdigest(),
                "table_sha256": hashlib.sha256(table.encode()).hexdigest(),
                "bootstrap": dict(seed=SEED, draws=DRAWS, estimator="mean paired seconds")}
    for name, text in [("table.md", table), ("manifest.json", json.dumps(manifest, indent=2) + "\n")]:
        with (args.out / name).open("x", encoding="utf8", newline="\n") as dest:
            dest.write(text)


if __name__ == "__main__":
    main()
