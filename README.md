# Horizon RunMap · Gemma 4 26B-A4B on a 12 GB GPU (Windows technical preview)

On a GeForce RTX 5070 (12 GB), Horizon RunMap (Horizon for short) completes Gemma 4 26B-A4B responses **1.51–1.88× faster end to end** than the faster of two tuned llama.cpp b13077 profiles, with **1.69–1.99× higher decode throughput**, using the same UD-Q4_K_M GGUF. Time to first token is faster from 4k input tokens up (up to 1.41×) and slower on short prompts. Across three held-out suites, we found no statistically significant drop in top-1 agreement with Q8_0 compared with llama.cpp.

A 26B mixture-of-experts model does not fit in 12 GB of VRAM. llama.cpp's usual answer (`--n-cpu-moe`) keeps part of the expert layers in system RAM and computes them on the CPU. Horizon keeps all computation on the GPU instead. It caches experts per layer in VRAM, picks evictions with a GPU-side LRU, streams missing experts from pinned RAM while other work runs, and executes each decode step as a single CUDA graph. The decode engine, expert cache, elastic VRAM management and prefill scheduler are Horizon's own; prefill reuses ggml's matrix and attention kernels (see [Credits](#credits-and-terms)).

llama.cpp was tuned by sweeping its settings, which produced two profiles: P (best prompt processing) and D (best decode). Every speedup compares Horizon with whichever profile was faster for that cell. Medians of warm requests; above 1× favors Horizon.

### Total response time (s)

| Input | Output | Horizon | llama P | llama D | Speedup vs best llama.cpp |
|---:|---:|---:|---:|---:|---:|
| 125 | 128 | 1.563 | 3.070 | 2.687 | 1.72× |
| 749 | 128 | 1.870 | 3.222 | 2.979 | 1.59× |
| 4096 | 128 | 2.385 | 4.121 | 4.443 | 1.73× |
| 16384 | 128 | 4.741 | 7.627 | 10.274 | 1.61× |
| 32000 | 128 | 8.544 | 12.900 | 18.594 | 1.51× |
| 4096 | 512 | 6.401 | 13.008 | 12.061 | 1.88× |
| 32000 | 512 | 13.075 | 22.169 | 26.480 | 1.70× |

### Time to first token (s)

| Input | Output | Horizon | llama P | llama D | Speedup vs best llama.cpp |
|---:|---:|---:|---:|---:|---:|
| 125 | 128 | 0.347 | 0.276 | 0.249 | 0.72× |
| 749 | 128 | 0.510 | 0.376 | 0.500 | 0.74× |
| 4096 | 128 | 0.999 | 1.189 | 1.948 | 1.19× |
| 16384 | 128 | 3.299 | 4.640 | 7.709 | 1.41× |
| 32000 | 128 | 6.984 | 9.845 | 15.937 | 1.41× |
| 4096 | 512 | 0.999 | 1.207 | 1.968 | 1.21× |
| 32000 | 512 | 6.981 | 9.845 | 15.878 | 1.41× |

### Decode after the first token (tok/s)

| Input | Output | Horizon | llama P | llama D | Speedup vs best llama.cpp |
|---:|---:|---:|---:|---:|---:|
| 125 | 128 | 103.69 | 45.46 | 52.08 | 1.99× |
| 749 | 128 | 93.39 | 44.72 | 51.26 | 1.82× |
| 4096 | 128 | 91.58 | 43.34 | 51.09 | 1.79× |
| 16384 | 128 | 88.08 | 42.49 | 50.40 | 1.75× |
| 32000 | 128 | 81.70 | 41.57 | 48.22 | 1.69× |
| 4096 | 512 | 94.65 | 43.37 | 50.61 | 1.87× |
| 32000 | 512 | 84.07 | 41.61 | 48.38 | 1.74× |

## Hardware and versions

**2026-12-13 UTC** · NVIDIA GeForce RTX 5070 (12,227 MiB, driver 610.88), Intel Core i7-14700, 20 cores / 28 threads, 63.77 GiB usable RAM, Windows 11 Professional 10.0.26300.9974. Horizon ran with Python 3.13.5 and PyTorch 2.11.0+cu128. It automatically set S, the number of expert slots per layer kept in VRAM, to 58 for all measured requests. llama.cpp b13077 Windows CUDA 13.5. P uses -b/-ub 2048, -ncmoe 20 and -t/-tb 20. D uses -b/-ub 512, -ncmoe 16 and -t/-tb 28. Both use -ngl 99, -c 32768, -fa on, --load-mode none (mmap off) and one server slot.

The timing log records build `75ae9ab`, made before this repository's history was rewritten for publication. Its source matches commit `6997378` here. The Release uses DLLs rebuilt from the same source and requalified (≤0.45% total-time change); the original binary hashes remain in the log.

## Methodology

Greedy, fixed output, EOG suppressed. Each length has two warmups, then ten measured prompts for 128 outputs or five for 512. Times exclude loading. Horizon synchronizes the first and last token on the host. llama.cpp reports prompt evaluation and generation internally, excluding HTTP. These different timing boundaries tend to favor llama.cpp. The size of that effect was not measured.

[Quartiles, paired confidence intervals, startup and memory](results/preview-v0.1/table.md) · [Request log](results/preview-v0.1/requests.jsonl) · [Manifest](results/preview-v0.1/manifest.json) · [Technical notes](docs/TECHNICAL.md)

## Limits and requirements

- **One measured GPU.** Windows 11 x64, one primary GeForce RTX 5070, 12 GB VRAM and **64 GB system RAM**. Other RTX sm_120 cards with at least 12 GB are experimental. Different SM counts can change bitwise results. Windows changes its available GPU budget between sessions.
- **Startup takes about a minute per process** (model verification and warm-up; median 66.8 s over 3 starts). All timings above are for warm requests, and the llama.cpp timings also exclude loading.
- Batch one, single-turn text, greedy only. No API server. Choose `--context 8192`, `16384` or `32768` (default). The formatted input and requested output must fit together. The preview does not implement the model's full context or multimodal features.
- Python 3.13 x64 with the Windows `py` launcher, Microsoft Visual C++ Redistributable x64 and an NVIDIA driver compatible with the supplied CUDA 12.8 PyTorch wheel. The optional comparison uses the separate CUDA 13.5 build of llama.cpp. Allow space for the model, wheels, extracted binaries and logs. Close other large GPU workloads before starting.

## Install and run

By default, setup downloads `bin-win-x64-sm120.zip` from the `preview-v0.1` GitHub Release. For an existing download, run `.\setup.ps1 -BinZip ".\dist\bin-win-x64-sm120.zip"` instead. Both routes check the SHA-256 in [release.json](release.json) before extraction.

In PowerShell at the root of a clean clone, run the installer. It verifies the binary archive and DLLs, creates a virtual environment, installs hash-pinned wheels and records the checkout identity. No compiler is required. Repeat setup after changing revisions.

~~~powershell
.\setup.ps1
$py = ".\.venv\Scripts\python.exe"
& $py -m horizon_gemma4 fetch
& $py -m horizon_gemma4 selftest --quick
& $py -m horizon_gemma4 chat "Why do leaves change color?" --max-tokens 128
~~~

**Fetch** obtains the pinned [Unsloth GGUF](https://huggingface.co/unsloth/gemma-4-26B-A4B-it-GGUF). Use `fetch --gguf ".\models\gemma-4-26B-A4B-it-UD-Q4_K_M.gguf"` to verify an existing copy by size and SHA-256. The default model record lives in `.cache`. Override it with `HORIZON_GGUF`. The binary and cache directories accept `HORIZON_BIN` and `HORIZON_CACHE`.

**Selftest** checks template IDs, FP32 logit hashes over teacher-forced positions and the public 4096-token control. The expected values come from the frozen [input inventory](horizon_gemma4/data/ORIGINS.md). `selftest --full` checks several cache sizes up to the automatic maximum. Add `--log outputs.jsonl` to inspect actual S and memory per request. A match concerns these probes only.

**Chat** accepts a prompt or stdin. The first token is selected by argmax. Subsequent tokens arrive in blocks of up to eight until EOG or the requested limit. The displayed TTFT starts after session startup and shape warmup. A fresh command includes both.

**Bench** uses an external, loopback-only comparison server. Download `llama-b13077-bin-win-cuda-13.5-x64.zip` and `cudart-llama-bin-win-cuda-13.5-x64.zip` from [b13077](https://github.com/ggml-org/llama.cpp/releases/tag/b13077) into the same directory. The kit verifies both hashes. Use a new output path for each run.

~~~powershell
& $py -m horizon_gemma4 bench --preview --llama-zip ".\llama-b13077-bin-win-cuda-13.5-x64.zip" --output outputs\requests.jsonl
& $py -m horizon_gemma4.report outputs\requests.jsonl --out outputs\summary
~~~

To rebuild the published tables without inference, run `& $py -m horizon_gemma4.report results\preview-v0.1\requests.jsonl --out outputs\replay`. Compare `table.md` and `manifest.json` with the tracked copies. The first line below the report heading gives the ranges used here. The report checks the full paired order and timing arithmetic. New timings will vary.

## How it works

**Decode reuses experts.** Each layer has S GPU slots. A GPU directory protects current hits and picks least-recently-used victims for misses. CUDA unified virtual addressing (UVA) makes the pinned host bank visible to the device. A transfer stream fills missing slots while the compute stream works on the shared branch and resident experts. An event gates the work that needs the incoming weights.

**Memory follows the session.** CUDA virtual memory management (VMM) reserves addresses independently of physical pages. After allocating fixed buffers Horizon checks board-wide free memory and the Windows process budget. It maps what fits, up to 63 slots per layer, and requires at least 17 for staging. Between completed requests it can release or restore whole pages without moving graph addresses.

**The decode loop stays on the GPU.** A CUDA graph covers embedding, attention, routing, expert work, output projection and greedy selection. The device loop advances positions. Chat collects blocks for streaming. The benchmark collects a fixed output and masks end markers.

**Prefill changes the unit of reuse.** Up to 256 input tokens the short path shares decode machinery. Longer prompts use a native layer sweep. Each layer stages its expert bank once across prompt groups, reusing resident weights and fetching missing ones. Staging the next layer overlaps computation on the current layer. Borrowed cache storage is restored before decode. See the [historical PCIe copy counts and source files](docs/HISTORY.md#host-to-device-copies) for the instrumented comparison. Explicit H2D copies cover only part of bus traffic.

## Quality against Q8_0

A held-out evaluation of the measured build compares top-1 agreement at teacher-forced positions. Both columns use Q8_0 as reference. The last column gives the overall one-sided McNemar p-value for worse agreement by Horizon. The public timing run did not rerun these private suites.

| Suite | Positions | Horizon | llama.cpp Q4_K_M | Horizon-only / control-only matches | p |
|:---|---:|---:|---:|---:|---:|
| Short | 16,384 | 15,435 (94.21%) | 15,401 (94.00%) | 289 / 255 | 0.9333 |
| Medium | 6,144 | 5,788 (94.21%) | 5,797 (94.35%) | 111 / 120 | 0.2994 |
| Long | 5,632 | 5,302 (94.14%) | 5,293 (93.98%) | 119 / 110 | 0.7456 |

Horizon recovered **36/36 needles**. The tests measure agreement and retrieval on fixed inputs. They do not establish equal answer quality. The quality corpora are not redistributed.

The [receipts](results/preview-v0.1/evidence.json) record SHA-256 hashes of every grading file and its raw observations.

## Earlier work

Horizon RunMap started on OLMoE-1B-7B, where it was compared with llama.cpp on speed, memory and agreement with BF16:
[architecture](https://huggingface.co/blog/Zaptrapper/horizon-runmap-moe-inference) · [quality study](https://huggingface.co/blog/Zaptrapper/horizon-runmap-reaches-9512-bf16-choice).

## How this was built

Horizon RunMap was designed and directed by Lucas Ribeiro. Most of the implementation was written by AI coding agents (OpenAI Codex), working from written specifications, with Claude used for analysis and planning. No change was accepted on an agent's word. Each development cycle required bitwise checks against exact FP32 logit oracles, paired statistical quality tests against a Q8_0 reference, paired timing comparisons, memory-policy checks and an independent review pass. Tuning llama.cpp erased Horizon's initial prefill lead on long prompts. Horizon regained it by staging experts one layer at a time. The protocol is described in [docs/TECHNICAL.md](docs/TECHNICAL.md).

## FAQ

**Why disable mmap?** The Windows comparison sweep selected a non-mapped loading profile. Keeping it fixed controls the loading mode across both arms. The b13077 server spells the no-mmap setting `--load-mode none`.

**Why N=20 and N=16?** N is the number of MoE layers placed on the CPU. The larger prefill batches need room for temporary buffers. The smaller decode profile keeps more layers on the GPU while meeting the earlier memory screen. See [selection evidence](docs/HISTORY.md#comparator-selection).

**Why two profiles?** A setting that minimizes prompt latency can cost more on the following tokens. Both profiles run every prompt. Each column uses one unchanged configuration from start to finish.

## Credits and terms

Horizon's own code covers the full decode path (a single CUDA graph with fused kernels, a planar expert weight layout, flash decoding for global attention and greedy selection on the GPU), the per-layer expert cache with its GPU-side LRU and UVA miss handling, elastic VRAM management with CUDA VMM, and the layer-wise prefill scheduler. Inside prefill, quantized matrix multiplication and flash attention use modified ggml/llama.cpp b13077 kernels (MIT), and a separate ggml build supports weight packing. Parts of execution rely on PyTorch (ATen) and cuBLAS.

Horizon is distributed under [Apache-2.0](LICENSE). See [NOTICE](NOTICE) and [third-party notices](THIRD_PARTY_NOTICES.md). Weights are downloaded separately. Google's [Gemma 4 model card and license](https://huggingface.co/google/gemma-4-26B-A4B-it) identifies Apache-2.0 for this model.

For an optional local build, use a Visual Studio 2022 x64 developer prompt with CUDA Toolkit 12.8, Ninja and CMake. Set `TORCH` to the installed torch directory and `GGML_SRC` and `PACKING_SRC` to the two revisions in the notices. Run `native\build.cmd`, set `HORIZON_BIN` to the native output directory and qualify the new build with `selftest --full`. Use neutral source and Torch include paths for distribution builds. The benchmark manifest identifies the binaries used for the published tables.
