"""Recalculate the Gemma 4 choice results with the Python standard library."""

import csv
import gzip
import hashlib
import json
import math
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
TASKS = {"arc_easy": 570, "piqa": 1838, "hellaswag": 10042}
ARMS = "RABCD"


def check(condition, label):
    if not condition:
        raise ValueError(f"Mismatch in {label}")


def load_rows(digest):
    path = HERE / "choices.csv.gz"
    check(hashlib.sha256(path.read_bytes()).hexdigest() == digest, "CSV SHA-256")
    questions = {}
    with gzip.open(path, "rt", encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            qid, arm = row["id"], row["arm"]
            label = f"{qid} / {arm}"
            check(row["phase"] == "full" and arm in ARMS, label)
            tokens = json.loads(row["tokens"])
            answer = int(row["answer"])
            key = (int(row["ordinal"]), row["task"], answer, tokens)
            original, picks = questions.setdefault(qid, (key, {}))
            check(original == key and arm not in picks, label)
            check(0 <= answer < len(tokens) and min(tokens) > 0, label)
            raw, norm = json.loads(row["raw"]), json.loads(row["norm"])
            check(all(math.isfinite(v) and v <= 0 for v in raw), label)
            check(norm == [v / n for v, n in zip(raw, tokens, strict=True)], label)
            picks[arm] = {}
            for mode, scores in (("norm", norm), ("raw", raw)):
                pick = scores.index(max(scores))
                check(pick == int(row[mode + "_pick"]), label)
                check(int(row[mode + "_correct"]) == (pick == answer), label)
                picks[arm][mode] = pick

    rows = list(questions.values())
    check(Counter(key[1] for key, _ in rows) == TASKS, "task counts")
    check(sorted(key[0] for key, _ in rows) == list(range(12450)), "ordinals")
    check(all(set(picks) == set(ARMS) for _, picks in rows), "coverage")
    check(sum(len(key[3]) for key, _ in rows) == 46125, "alternatives")
    return rows


def compare(rows, results, mode):
    n = len(rows)
    flags = {}
    for arm in ARMS:
        report = results["arms"][arm][mode]
        flags[arm, "agreement"] = [p[arm][mode] == p["R"][mode] for _, p in rows]
        flags[arm, "accuracy"] = [p[arm][mode] == key[2] for key, p in rows]
        for metric in ("agreement", "accuracy"):
            count = sum(flags[arm, metric])
            check(count == report[metric + "_count"], f"{arm} {mode} {metric} count")
            check(math.isclose(count / n, report[metric]), f"{arm} {mode} {metric}")
        misses = n - sum(flags[arm, "agreement"])
        check(math.isclose(100 * misses / n, report["flip_pct"]), "flip rate")

    for name, pair in results["pairs"][mode].items():
        arms, metric = name.split(".")
        left, right = arms.split("-")
        counts = Counter(zip(flags[left, metric], flags[right, metric]))
        for value, field in [((1, 0), "left_only"), ((0, 1), "right_only"),
                             ((1, 1), "both"), ((0, 0), "neither")]:
            check(counts[value] == pair[field], f"{name} {field}")
        delta = counts[1, 0] - counts[0, 1]
        check(math.isclose(100 * delta / n, pair["difference_pp"]), name)
    return flags


def main():
    stats = json.loads((HERE / "statistics.json").read_bytes())
    models = json.loads((HERE / "models.json").read_bytes())
    rows = load_rows(stats["choices_sha256"])
    print("Task         ID   BF16 matches    Agreement      Correct    Accuracy")
    for task in ["ALL", *TASKS]:
        subset = [r for r in rows if task == "ALL" or r[0][1] == task]
        results = stats["results"][task]
        n = len(subset)
        check(n == results["n"], task)
        compare(subset, results, "raw")
        flags = compare(subset, results, "norm")
        for arm in ARMS:
            matches = sum(flags[arm, "agreement"])
            correct = sum(flags[arm, "accuracy"])
            print(f"{task:12} {arm} {matches:14,} {matches/n:12.2%}"
                  f" {correct:12,} {correct/n:11.2%}")
        if task == "ALL":
            a, d = flags["A", "agreement"], flags["D", "agreement"]
            pairs = Counter(zip(a, d))
            delta = sum(a) - sum(d)
            print(f"A alone matched BF16 on {pairs[1, 0]:,} and D alone on {pairs[0, 1]:,}.")
            print(f"A vs D: {delta:,} extra matches, {100*delta/n:.2f} percentage points,"
                  f" {delta/(n-sum(d)):.2%} fewer disagreements.")
            print(f"Extra disk space: {(models['A']['bytes']-models['D']['bytes'])/1e9:.2f} GB")
    print(f"Verified {len(rows) * len(ARMS):,} rows across both scoring rules.")


if __name__ == "__main__":
    main()
