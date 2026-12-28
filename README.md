# Horizon RunMap · Gemma 4 26B-A4B on a 12 GB GPU

Run Gemma 4 locally on Windows. Chat in the terminal or keep the model loaded for apps that use the text endpoints of OpenAI Chat Completions.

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

In the **v0.2 benchmark**, Horizon generated 512 tokens from a 4,096-token prompt in **6.01 seconds**. The faster of two tuned llama.cpp b13077 profiles took **12.53 seconds** on the same PC with the same UD-Q4_K_M file.

| Median for 4,096 input and 512 output tokens | Horizon v0.2 | llama.cpp P | llama.cpp D |
|---|---:|---:|---:|
| Time to first token | 0.967 s | 1.215 s | 1.996 s |
| Decode after the first token | 101.41 tok/s | 42.44 tok/s | 48.55 tok/s |
| Total generation time | 6.006 s | 13.256 s | 12.533 s |

Across seven workloads, Horizon’s generation speedup ranged from **1.53× to 2.09×**. Horizon returned the first token sooner at 4,096 inputs and above. llama.cpp returned it sooner at 125 and 749 inputs. These medians cover warm requests and exclude startup. P favors prompt processing and D favors decode.

[All seven workloads](results/preview-v0.2/table.md) · [Method and timing boundaries](docs/TECHNICAL.md#public-protocol) · [Earlier builds](docs/HISTORY.md) · [Changelog](CHANGELOG.md)

## Credits and terms

Lucas Ribeiro created and leads Horizon RunMap, with development assistance from OpenAI Codex and Claude.

Horizon uses modified ggml and llama.cpp code for prefill and weight packing. See the [Apache 2.0 license](LICENSE), [NOTICE](NOTICE) and [third-party credits and licenses](THIRD_PARTY_NOTICES.md).

[Gemma model information](https://huggingface.co/google/gemma-4-26B-A4B-it) · [NVIDIA CUDA terms](https://docs.nvidia.com/cuda/archive/12.8.1/eula/)
