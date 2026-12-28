# Horizon RunMap v0.2.2 on the RTX 5070

**100 GSM8K questions · 300 complete responses · December 28, 2026**

Horizon v0.2.2 finished before llama.cpp on **97 of 100 questions** with Gemma 4 already loaded. The two Horizon versions generated the same text and token IDs on every question. v0.2.2 saved **101.53 seconds** across those 100 calls compared with v0.1.

[Per-request measurements](requests.csv) · [Process measurements](sessions.csv) · [Timing definitions](../../docs/TECHNICAL.md#measuring-natural-responses) · [Earlier benchmarks](../../docs/HISTORY.md)

## Time to a complete answer

Each row compares the same 100 questions. A positive reduction means the first runtime took less time. The percentage gives each question equal weight through a geometric mean of paired time ratios. The seconds column sums the actual time saved.

| Comparison | First runtime faster | Paired reduction | 95% interval | Seconds saved |
|---|---:|---:|---:|---:|
| v0.2.2 vs v0.1 | 100/100 | 33.86% | 32.90 to 34.84% | 101.53 |
| v0.2.2 vs llama.cpp CD | 97/100 | 21.36% | 19.99 to 22.65% | 57.90 |
| v0.1 vs llama.cpp CD | 3/100 | −18.90% | −21.61 to −16.30% | −43.63 |

## What the user waits for

| Metric | Horizon v0.1 | Horizon v0.2.2 | llama.cpp CD |
|---|---:|---:|---:|
| First visible text, median | 872 ms | 265 ms | 263 ms |
| First visible text, p95 | 1,027 ms | 335 ms | 311 ms |
| Complete call, median | 3.009 s | 2.027 s | 2.560 s |
| Complete call, p95 | 4.802 s | 3.547 s | 4.556 s |
| Decode after first token, aggregate | 94.74 tok/s | 115.88 tok/s | 88.30 tok/s |
| Content tokens, all answers | 21,317 | 21,317 | 21,366 |
| Sum of 100 complete calls | 312.08 s | 210.55 s | 268.45 s |
| Correct final numbers | 99/100 | 99/100 | 98/100 |

The median wait for visible text was within 2 ms for v0.2.2 and CD. The difference emerged as the answers unfolded. Across all 100 questions, v0.2.2 spent 57.93 fewer seconds between first visible text and return. Its aggregate decode rate was 31.2% higher.

### Does answer length explain the difference?

On the **49 questions with identical text**, Horizon v0.2.2 finished first on all 49. The paired reduction was **21.24%**. On the 98 questions where both final numbers matched the answer key, it finished first on 95 and reduced time by 21.37%. These subsets describe the same run.

CD finished first on dataset rows 591, 843 and 547. Horizon generated 191, 205 and 305 content tokens respectively, compared with 147, 151 and 200 for CD.

### Starting a session

| Metric across three evaluation processes | Horizon v0.1 | Horizon v0.2.2 | llama.cpp CD |
|---|---:|---:|---:|
| Median time from launch to ready | 56.77 s | 27.09 s | 5.28 s |
| Peak process working set, including startup | 41.55 GiB | 16.22 GiB | 15.03 GiB |
| Minimum sampled free VRAM, whole GPU | 956 MiB | 1,062 MiB | 815 MiB |

Horizon v0.2.2 cut its peak working set by **25.34 GiB** versus v0.1. For repeated requests, [keep a session open](../../docs/SERVER.md) so the model loads only once.

## How the test worked

**Hardware and builds.** One Windows 11 Pro PC with an Intel Core i7-14700, 64 GB RAM, GeForce RTX 5070 12 GB and driver 610.88. All runs used the same Gemma 4 26B-A4B-it UD-Q4_K_M GGUF, a 32,768-token context and one request at a time.

- Horizon [v0.1](https://github.com/guilhermecrlucas/horizon-runmap-gemma4/commit/a12f8d0bdbc971412fcbfb1715a797822b71e438) selected 58 expert slots per layer. [v0.2.2](https://github.com/guilhermecrlucas/horizon-runmap-gemma4/commit/83548e54fe6ea981e3739c01de2def8ad1a8692e) selected 57 with the default one-slot reserve and variant B. Capacity stayed constant.
- llama.cpp [b13077](https://github.com/ggml-org/llama.cpp/commit/9b2d8001a3c9a1451e5de7cc480833801b8f4b82) ran with expert caching enabled. Each implementation used its own internal arithmetic and memory management.
- GGUF SHA-256 `f2c28b3dc4776931ac6f879e11f203dec637ea0f14267a86ec8f6165f63f293f`.

**Questions.** The sample uses the [GSM8K main test split](https://huggingface.co/datasets/openai/gsm8k/tree/740312add88f781978c0658806c59bc2815b9866/main), with 20 questions from each quintile of character length. The CSV supplies zero-based row numbers in execution order. Identical formatted inputs ranged from 38 to 135 tokens. Both Horizon versions used their short-input path in all 100 cases. The [longer fixed-length workloads](../preview-v0.2/table.md) belong to v0.2.

**Generation.** Each question was a new single-user conversation with thinking disabled, greedy decoding and a safety cap of 2,048 output tokens. All 300 evaluation responses ended naturally. No prompt prefix was reused. Expert caches could retain state within a process.

**Scoring.** The score compares the final number with the dataset key. A rule-based extractor resolved six responses. A blinded review extracted the other 294 final numbers from 147 distinct question and response pairs, with runtime, timing and answer key hidden. Identical responses to the same question shared a decision. Both Horizon versions missed row 368. CD missed rows 368 and 307. The one-question gap describes this sample.

## How we selected llama.cpp CD

We tested three cache configurations on the same **12 separate calibration questions**. Each finished all 12 naturally. CD had the lowest geometric mean of complete-call time. We fixed that choice before the evaluation.

| Profile | MoE cache requested | CPU share | CPU MoE layers | Batch and microbatch | Threads | Context checkpoints | Time |
|---|---:|---:|---:|---:|---:|---:|---:|
| CT | 5,568 MiB | 0 | 30 | 2,048 | 28 | 0 | 2.525 s |
| CD | 6,208 MiB | 0 | 30 | 512 | 16 | 32 (default) | 2.348 s |
| CP | 960 MiB | 0.95 | 20 | 2,048 | 8 | 0 | 3.453 s |

CD reported 6,205.98 MiB of effective expert cache. The server options for that run were

```text
-m <GGUF> --host 127.0.0.1 --port <port> -np 1 --no-webui --fit off --load-mode none -fa on -ngl 99 -c 32768 --no-cache-prompt --cache-ram 0 -lv 4 -b 512 -ub 512 -ncmoe 30 -t 16 -tb 16 --moe-cache-mib 6208 --moe-cache-cpu-share 0
```

## Reading the data

The three evaluation blocks contained 34, 33 and 33 questions. Runtime order rotated from H01 → H022 → CD, to H022 → CD → H01, to CD → H01 → H022. Each runtime opened a fresh process per block, ran one excluded warmup, then answered the same questions in the same order. The paired reductions for H022 versus CD were 22.82%, 21.48% and 19.68% respectively.

- Filter [requests.csv](requests.csv) to `phase=test` for the 300 evaluation calls. The other rows are 36 calibration calls and 12 warmups. Pair by `dataset_row`. Blank score fields are outside the evaluation. The two equality flags compare full text and output IDs with v0.2.2. No prompt or response text is included.
- `complete_ns` measures dispatch of input IDs through return. Horizon used local Python calls. llama.cpp used HTTP streaming over loopback. `first_text_ns` measures the first non-whitespace text. `content_tokens` excludes the single terminal token. Aggregate decode rate is the sum of content tokens divided by the sum of `decode_s`, since the internal count drops the first token and includes the terminal one.
- In [sessions.csv](sessions.csv), block 0 is calibration. Use blocks 1–3 for startup and memory. Peak working set is the largest Windows process high-water mark. Free VRAM is the lowest device reading sampled about every 100 ms. The last three columns give intervals between Horizon's native startup events.
- For runtime X relative to Y, take the mean of `log(time_Y / time_X)` over paired questions. Call that mean m. The percentage reduction is `100 × (1 − exp(−m))`. Each question carries equal weight. Aggregate seconds saved are the sum of Y times minus the sum of X times.
- The exploratory 95% intervals use 10,000 paired resamples within blocks, preserving block sizes. Use NumPy `default_rng(421337)`, restart the generator per comparison, take the 2.5th and 97.5th percentiles of the mean log ratios, then transform both endpoints. Each question ran once per runtime. The intervals describe variation across these questions, conditional on the three runs and the selected profile.
