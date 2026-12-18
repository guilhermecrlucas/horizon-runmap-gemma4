# Horizon RunMap · Gemma 4 26B-A4B on a 12 GB GPU

**Windows technical preview v0.2** · [Changes](CHANGELOG.md) · [Install and run](#install-and-run) · [Full results](results/preview-v0.2/table.md)

On this GeForce RTX 5070, Horizon finished all seven fixed-length workloads sooner than either tuned llama.cpp b13077 profile. **llama.cpp delivered the first token sooner at 125 and 749 inputs.** Horizon led on first-token time at 4,096 inputs and above. All three configurations used the same Gemma 4 26B-A4B IT UD-Q4_K_M GGUF.

**Total** 1.50–1.92× · **Decode** 1.74–2.09× · **TTFT at 4,096+ inputs** 1.23–1.40× · **Short TTFT** 0.77–0.80×

Horizon keeps the expert bank in pinned host memory and caches a subset of each layer in VRAM. A GPU-side directory selects evictions, and the compute stream can work while missing experts arrive. Each decode step runs as a CUDA graph. Prefill uses modified ggml matrix and attention kernels. See [credits and terms](#credits-and-terms).

The tables show warm-request medians. P favors prefill and D favors decode. Each ratio compares Horizon with the better profile for that row and metric, using unrounded medians. Above 1× favors Horizon.

### Total response time (s)

| Input | Output | Horizon | llama P | llama D | Speedup vs best llama.cpp |
|---:|---:|---:|---:|---:|---:|
| 125 | 128 | 1.524 | 3.123 | 2.763 | 1.81× |
| 749 | 128 | 1.872 | 3.272 | 3.044 | 1.63× |
| 4096 | 128 | 2.369 | 4.189 | 4.531 | 1.77× |
| 16384 | 128 | 4.837 | 7.753 | 10.336 | 1.60× |
| 32000 | 128 | 8.773 | 13.126 | 18.603 | 1.50× |
| 4096 | 512 | 6.442 | 13.252 | 12.350 | 1.92× |
| 32000 | 512 | 13.325 | 22.560 | 26.725 | 1.69× |

### Time to first token (s)

| Input | Output | Horizon | llama P | llama D | Speedup vs best llama.cpp |
|---:|---:|---:|---:|---:|---:|
| 125 | 128 | 0.322 | 0.275 | 0.246 | 0.77× |
| 749 | 128 | 0.470 | 0.376 | 0.499 | 0.80× |
| 4096 | 128 | 0.968 | 1.193 | 1.939 | 1.23× |
| 16384 | 128 | 3.368 | 4.704 | 7.676 | 1.40× |
| 32000 | 128 | 7.185 | 9.992 | 15.891 | 1.39× |
| 4096 | 512 | 0.973 | 1.206 | 1.964 | 1.24× |
| 32000 | 512 | 7.189 | 9.966 | 15.841 | 1.39× |

### Decode after the first token (tok/s)

| Input | Output | Horizon | llama P | llama D | Speedup vs best llama.cpp |
|---:|---:|---:|---:|---:|---:|
| 125 | 128 | 105.36 | 44.56 | 50.49 | 2.09× |
| 749 | 128 | 90.70 | 43.88 | 49.96 | 1.82× |
| 4096 | 128 | 91.35 | 42.44 | 48.97 | 1.87× |
| 16384 | 128 | 86.41 | 41.55 | 47.81 | 1.81× |
| 32000 | 128 | 80.44 | 40.48 | 46.32 | 1.74× |
| 4096 | 512 | 93.44 | 42.43 | 49.20 | 1.90× |
| 32000 | 512 | 83.28 | 40.53 | 46.77 | 1.78× |

**v0.2 versus v0.1.** In the earlier two-round [V02-PROMO comparison](docs/TECHNICAL.md#earlier-v02-promo-comparison), median total time fell 0.62–3.46% across these cells. The 125 × 128 interval included a tie. The tables above use the final build.

## Hardware and versions

The run began on 2026-12-17 UTC. We used one NVIDIA GeForce RTX 5070 (12,227 MiB, driver 610.88) with an Intel Core i7-14700 (20 cores, 28 threads), 63.77 GiB of usable RAM and Windows 11 Professional 10.0.26300.10251. Horizon used Python 3.13.5 and PyTorch 2.11.0+cu128. The automatic expert cache used **54–57 slots per layer** across measured requests.

The [manifest](results/preview-v0.2/manifest.json) identifies runtime commit `0ed237c` and the DLLs in the release archive. Only results, documentation and packaging changed after that build. llama.cpp used the Windows CUDA 13.5 binaries from b13077.

## Methodology

We used greedy decoding, fixed output lengths, suppressed end markers and a 32,768-token context. Each cell has two excluded warmups and ten measured prompts for 128 outputs or five for 512. Horizon inherits the expert cache between requests within each process. The order matters (ORDER-1). llama.cpp prompt caching was disabled.

Loading is excluded. Horizon synchronizes the first and last token on the host. llama.cpp reports internal prompt and generation times, excluding HTTP. The effect of these different clock boundaries is unmeasured.

[Quartiles, paired intervals, startup and memory](results/preview-v0.2/table.md) · [Request log](results/preview-v0.2/requests.jsonl) · [Manifest](results/preview-v0.2/manifest.json) · [Technical notes](docs/TECHNICAL.md)

## What we claim and what remains untested

The tables describe one PC, one quantized model and a fixed synthetic panel. On this build all 74 Horizon requests, including warmups, matched the v0.1 output IDs and first and last FP32 logit hashes. **Responses may change for formatted inputs of 192–256 tokens**, where the selected prefill path changed. The panel contains no inputs in that interval. [Separate checks](results/preview-v0.2/evidence.json) cover three prompts at each of 160, 192, 224 and 256 tokens.

These checks do not establish answer quality, equivalent arithmetic for other prompts, performance on other machines, multi-user throughput or a minimum RAM requirement. The model uses quantized weights. Floating-point execution buffers cannot recover the original checkpoint values.

## Limits and requirements

We recommend **64 GB of RAM**. Aim for **at least 23 GiB available** when opening the model, with Windows managing the pagefile automatically. Allow **25 GiB of disk space** for the model and installation, plus **8 GiB free** on the pagefile drive for growth. Allow 33 GiB if they share a drive. These are planning allowances.

**32 GB is experimental.** One V02-PROMO candidate load completed with physical memory pressure simulating 32 GiB on our 64 GB machine. Windows and the GPU driver could still see the installed RAM. The pagefile grew automatically from 4.00 to 7.03 GiB. The smallest observed system commit margin was only 18.6 MiB. Keep other memory-intensive programs closed. A fixed 4 GiB pagefile and a physical 32 GB system remain unverified.

On this Windows 11 PC with an RTX 5070 and SSD, allow **about 50 seconds** to become ready with a cold file cache (49.47 s in the simulation, 49.42 s in an earlier 64 GB D-split test), or **about 25 seconds** with the model file cached (25.31 s median of four 64 GB panel starts). These estimates come from the earlier V02-PROMO and RAM-8 measurements. Startup includes verification and warm-up. The three fresh processes in the final run took 26.2–26.5 seconds to emit the first visible token. Their file cache state was unknown. Request timing starts separately. Drive-wide physical reads were consistent with one full model read in the simulation and zero reads during loading in the four warm starts. Cold and warm runs also differed in available RAM.

- Windows 11 x64 and one primary GeForce RTX 5070 with 12 GB of VRAM were tested. Other RTX sm_120 cards with at least 12 GB are experimental. Different SM counts can affect bitwise results.
- Batch one, single-turn text, greedy only. No API server. Choose `--context 8192`, `16384` or `32768` (default). The formatted input and requested output must fit together. The preview does not implement the model's full context or multimodal features.
- Use Python 3.13 x64 with the Windows `py` launcher, Microsoft Visual C++ Redistributable x64 and an NVIDIA driver compatible with the CUDA 12.8 PyTorch wheel. The optional comparator uses the separate CUDA 13.5 build. Close other large GPU workloads before starting.

## Install and run

By default, setup downloads `bin-win-x64-sm120.zip` from the `preview-v0.2` GitHub Release. For an existing download, run `.\setup.ps1 -BinZip ".\dist\bin-win-x64-sm120.zip"` instead. Both routes check the SHA-256 in [release.json](release.json) before extraction.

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

**Cache headroom.** Use `--reserve-slots N` with `chat`, `selftest` or a custom `bench` run. The automatic selector subtracts N whole slots per layer from its initial ceiling. The default is 1. Zero restores the earlier sizing rule. Accepted values are 0–46, and the runtime must still fit at least 17 slots. A larger reserve can prevent startup. The fixed `bench --preview` protocol requires 1.

~~~powershell
& $py -m horizon_gemma4 chat "Why do leaves change color?" --reserve-slots 2
~~~

The loader maps gate/up weights in 30 blocks by default, one per layer. Set `$env:HORIZON_GATE_UP_BLOCKS = "1"` for a single allocation or `"30"` to restore the default. This setting controls host allocation. It is independent of the GPU cache size.

**Bench** uses an external, loopback-only comparison server. Download `llama-b13077-bin-win-cuda-13.5-x64.zip` and `cudart-llama-bin-win-cuda-13.5-x64.zip` from [b13077](https://github.com/ggml-org/llama.cpp/releases/tag/b13077) into the same directory. The kit verifies both hashes. Use a new output path for each run.

~~~powershell
& $py -m horizon_gemma4 bench --preview --llama-zip ".\llama-b13077-bin-win-cuda-13.5-x64.zip" --output outputs\requests.jsonl
& $py -m horizon_gemma4.report outputs\requests.jsonl --out outputs\summary
~~~

To rebuild the published tables without inference, run `& $py -m horizon_gemma4.report results\preview-v0.2\requests.jsonl --out outputs\replay`. Compare `table.md` and `manifest.json` with the tracked copies. The first line below the report heading gives the ranges used here. The report checks the full paired order and timing arithmetic. New timings will vary.

## How it works

**Decode reuses experts.** Each layer has S GPU slots. One warp handles acquisition. The GPU directory protects current hits and picks least-recently-used victims for misses. CUDA unified virtual addressing (UVA) makes the pinned host bank visible to the device. A transfer stream fills missing slots while the compute stream works on the shared branch and resident experts. An event gates the work that needs the incoming weights.

**Memory follows the session.** CUDA virtual memory management (VMM) reserves addresses independently of physical pages. After allocating fixed buffers Horizon checks board-wide free memory and the Windows process budget. It caps capacity at 63 before subtracting the requested reserve and requires at least 17 slots for staging. Between completed requests it can release or restore whole pages without moving graph addresses.

**The decode loop stays on the GPU.** A CUDA graph covers embedding, attention, routing, expert work, output projection and greedy selection. The device loop advances positions. Chat collects blocks for streaming. The benchmark collects a fixed output and masks end markers.

**Prefill changes the unit of reuse.** Through 191 formatted input tokens the short path shares decode machinery. At 192 tokens and above, prompts use a native layer sweep. Each layer stages its expert bank once across prompt groups, reusing resident weights and fetching missing ones. Staging the next layer overlaps computation on the current layer. Horizon invalidates the overwritten entries and refills them on demand during decode. See the [historical PCIe copy counts and source files](docs/HISTORY.md#host-to-device-copies) for the instrumented comparison. Explicit H2D copies cover only part of bus traffic.

## Quality against Q8_0

**Historical v0.1 results.** The private suites were not rerun for v0.2. The original held-out evaluation compared top-1 agreement at teacher-forced positions. Both columns use Q8_0 as reference. The last column gives the overall one-sided McNemar p-value for worse agreement by Horizon.

| Suite | Positions | Horizon | llama.cpp Q4_K_M | Horizon-only / control-only matches | p |
|:---|---:|---:|---:|---:|---:|
| Short | 16,384 | 15,435 (94.21%) | 15,401 (94.00%) | 289 / 255 | 0.9333 |
| Medium | 6,144 | 5,788 (94.21%) | 5,797 (94.35%) | 111 / 120 | 0.2994 |
| Long | 5,632 | 5,302 (94.14%) | 5,293 (93.98%) | 119 / 110 | 0.7456 |

The earlier build recovered **36/36 needles**. The tests measure agreement and retrieval on fixed inputs. They do not establish equal answer quality. The quality corpora are not redistributed.

The [receipts](results/preview-v0.1/evidence.json) record SHA-256 hashes of every grading file and its raw observations.

## Earlier work

Horizon RunMap started on OLMoE-1B-7B, where it was compared with llama.cpp on speed, memory and agreement with BF16:
[architecture](https://huggingface.co/blog/Zaptrapper/horizon-runmap-moe-inference) · [quality study](https://huggingface.co/blog/Zaptrapper/horizon-runmap-reaches-9512-bf16-choice).

## How this was built

Lucas Ribeiro designed and directed Horizon RunMap. AI coding agents (OpenAI Codex) wrote most of the implementation from written specifications, with Claude used for analysis and planning. The [technical notes](docs/TECHNICAL.md) separate earlier quality studies, component experiments and the final preview benchmark.

## FAQ

**Why disable mmap?** The Windows comparison sweep selected a non-mapped loading profile. Keeping it fixed controls the loading mode across both arms. The b13077 server spells the no-mmap setting `--load-mode none`.

**Why N=20 and N=16?** N is the number of MoE layers placed on the CPU. The larger prefill batches need room for temporary buffers. The smaller decode profile keeps more layers on the GPU while meeting the earlier memory screen. See [selection evidence](docs/HISTORY.md#comparator-selection).

**Why two profiles?** A setting that minimizes prompt latency can cost more on the following tokens. Both profiles run every prompt. Each column uses one unchanged configuration from start to finish.

## Credits and terms

Horizon's own code covers the full decode path (a single CUDA graph with fused kernels, a planar expert weight layout, flash decoding for global attention and greedy selection on the GPU), the per-layer expert cache with its GPU-side LRU and UVA miss handling, elastic VRAM management with CUDA VMM, and the layer-wise prefill scheduler. Inside prefill, quantized matrix multiplication and flash attention use modified ggml/llama.cpp b13077 kernels (MIT), and a separate ggml build supports weight packing. Parts of execution rely on PyTorch (ATen) and cuBLAS.

Horizon is distributed under [Apache-2.0](LICENSE). See [NOTICE](NOTICE) and [third-party notices](THIRD_PARTY_NOTICES.md). Weights are downloaded separately. Google's [Gemma 4 model card and license](https://huggingface.co/google/gemma-4-26B-A4B-it) identifies Apache-2.0 for this model.

For an optional local build, use a Visual Studio 2022 x64 developer prompt with CUDA Toolkit 12.8, Ninja and CMake. Set `TORCH` to the installed torch directory and `GGML_SRC` and `PACKING_SRC` to the two revisions in the notices. Run `native\build.cmd`, set `HORIZON_BIN` to the native output directory and qualify the new build with `selftest --full`. Use neutral source and Torch include paths for distribution builds. The benchmark manifest identifies the binaries used for the published tables.
