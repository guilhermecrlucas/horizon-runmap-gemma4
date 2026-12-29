# Horizon RunMap · Gemma 4 26B-A4B on a 12 GB GPU

Run Gemma 4 locally on Windows. Chat in the terminal or keep the model loaded for apps that use the text endpoints of OpenAI Chat Completions.

**94.94% agreement with the original BF16 model, compared with 85.47% for Google's official QAT Q4_0.** In a [12,450-question evaluation](#why-we-chose-these-weights) using llama.cpp, the weights we chose for Horizon matched Gemma's original multiple-choice answers more often on all three tasks.

**How does a 16.95 GB model run on a 12 GB card?** Horizon uses VRAM as a cache for Gemma’s experts. Each layer keeps recently used experts on the GPU and brings missing weights in from system RAM. The GPU handles expert computation. Horizon overlaps transfers with other work and runs each decode step as a single CUDA graph.

[Install and run](#install-and-run) · [RTX 5070 results](#performance-on-the-rtx-5070) · [API examples](docs/SERVER.md#examples)

## What’s new in v0.2.2

- **One setup command.** Horizon downloads its build tools, compiles the native libraries on your PC and checks the installation.
- **A persistent local server.** Load Gemma once, then request a complete response or stream text as it arrives.
- **Shared chat and server behavior.** Both prepare the session once and process each message without an extra warmup.

## Requirements

| | Windows technical preview |
|---|---|
| GPU | NVIDIA RTX with compute capability 12.0 (`sm_120`), at least 12 GB of VRAM and a compatible driver |
| Operating system | Windows 11 x64 |
| Reference PC | GeForce RTX 5070, 64 GB RAM and a system-managed page file |
| Disk | 15 GiB free for setup, plus 17 GB if you download the model |
| Internet | About 3.61 GB for the first installation, plus any missing Microsoft tools |

## Install and run

Extract the full source ZIP to a writable folder or use a fresh clone of this version. Open PowerShell or Command Prompt in the folder containing `setup.cmd` and run

```powershell
.\setup.cmd
```

The first build takes several minutes. If Microsoft tools are missing, setup selects the components for you. Allow several extra GB on the Windows drive. Review the [Visual Studio Community terms](https://visualstudio.microsoft.com/license-terms/vs2026-ga-community/) if prompted. Continue only if you are eligible and agree. Windows may request administrator approval or a restart.

When setup asks for the [model](https://huggingface.co/unsloth/gemma-4-26B-A4B-it-GGUF), choose one option.

| Key | Action |
|---|---|
| **1** | Drag your copy of `gemma-4-26B-A4B-it-UD-Q4_K_M.gguf` into the terminal and press Enter. |
| **2** | Confirm the download. Horizon checks the [file size and SHA-256](horizon_gemma4/paths.py). |
| **Enter** | Finish without a model. Run `.\setup.cmd` again when you’re ready. |

### Ask a question

```powershell
.\horizon.cmd chat "Why does the Moon have phases?"
```

### Keep Gemma loaded

```powershell
.\horizon.cmd serve
```

Wait for `Ready.` and connect a local client to `http://127.0.0.1:8000/v1` using model ID `gemma-4-26b-a4b-it`. Horizon handles one text request at a time. Send the full conversation with each request. Press **Ctrl+C** to stop the server.

See the [server guide](docs/SERVER.md#examples) for PowerShell examples, streaming and [local access controls](SECURITY.md#local-access).

Keep the source and installation folders in place. Rerun `.\setup.cmd` to resume a download or repair the installation. Run `.\horizon.cmd --help` to see all commands. See [build details](docs/TECHNICAL.md#binary-provenance) for the toolchain and checks.

## Performance on the RTX 5070

**With Gemma loaded, Horizon v0.2.2 finished first on 97 of 100 questions** against llama.cpp b13077 with its MoE cache enabled. We tested short English math questions from GSM8K and let each answer finish naturally.

Horizon used **21.36% less time per answer** than llama.cpp CD and **33.86% less** than Horizon v0.1 by the geometric mean of paired times. The two Horizon versions produced identical text and token IDs on all 100 questions.

| Same Gemma 4 GGUF on one PC | Horizon v0.1 | Horizon v0.2.2 | llama.cpp CD |
|---|---:|---:|---:|
| First visible text, median | 872 ms | 265 ms | 263 ms |
| Complete response, median | 3.009 s | **2.027 s** | 2.560 s |
| Complete response, p95 | 4.802 s | **3.547 s** | 4.556 s |
| Decode after first token | 94.74 tok/s | **115.88 tok/s** | 88.30 tok/s |
| Peak process working set | 41.55 GiB | 16.22 GiB | 15.03 GiB |
| Correct final answers | 99/100 | 99/100 | 98/100 |
| Time to open a session, median | 56.77 s | 27.09 s | 5.28 s |

CD was the fastest of three cache profiles on 12 separate calibration questions. Horizon used local Python calls and llama.cpp streamed over loopback HTTP. Response times start with the input tokens ready. Startup is measured separately. On the 49 questions where v0.2.2 and CD produced identical text, Horizon finished first on all 49.

[Results and per-question data](results/preview-v0.2.2/table.md) · [Timing method](docs/TECHNICAL.md#measuring-natural-responses) · [Earlier fixed-length benchmarks](docs/HISTORY.md) · [Changelog](CHANGELOG.md)

## Why we chose these weights

We chose [Unsloth UD-Q4_K_M](https://huggingface.co/unsloth/gemma-4-26B-A4B-it-GGUF) to preserve the choices of Google's original Gemma 4 26B-A4B-it. We scored the same 12,450 questions from ARC-Easy, PIQA and HellaSwag in llama.cpp b13077, independently of Horizon.

| Gemma 4 weights | File size | BF16 agreement | Disagreements | Answer-key accuracy |
|---|---:|---:|---:|---:|
| [Original BF16](https://huggingface.co/google/gemma-4-26B-A4B-it) | 50.51 GB | 100.00% | 0 | 57.94% |
| **Unsloth UD-Q4_K_M · Horizon** | 16.95 GB | **94.94%** | **630** | 57.80% |
| [Google QAT Q4_0](https://huggingface.co/google/gemma-4-26B-A4B-it-qat-q4_0-gguf) | 14.44 GB | 85.47% | 1,809 | **59.25%** |

**65.17% fewer disagreements with BF16 for 2.51 GB more disk space.** UD-Q4_K_M matched BF16 on 11,820 questions, 1,179 more than Google's QAT Q4_0. Google's version got 181 more answers right against the answer key. Agreement includes cases where both models made the same mistake.

Horizon makes the larger file practical on a 12 GB RTX 5070 by caching selected experts in VRAM and overlapping transfers from system RAM with computation. The file sizes above describe storage. We did not measure the difference in VRAM requirements.

[All five configurations and per-task results](results/weight-fidelity/README.md) · [Methodology](results/weight-fidelity/methodology.md) · [Per-question scores (CSV.gz)](results/weight-fidelity/choices.csv.gz) · [Verify the results](results/weight-fidelity/README.md#check-the-numbers)

## Credits and terms

Lucas Ribeiro created and leads Horizon RunMap, with development assistance from OpenAI Codex and Claude.

Horizon uses modified ggml and llama.cpp code for prefill and weight packing. See the [Apache 2.0 license](LICENSE), [NOTICE](NOTICE) and [third-party credits and licenses](THIRD_PARTY_NOTICES.md).

[Gemma model information](https://huggingface.co/google/gemma-4-26B-A4B-it) · [NVIDIA CUDA terms](https://docs.nvidia.com/cuda/archive/12.8.1/eula/)
