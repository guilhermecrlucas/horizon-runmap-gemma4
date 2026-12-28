# Horizon RunMap · Technical notes for v0.2.2

## Opening a session

The loader authenticates the external GGUF. Gate/up storage defaults to 30 host blocks. Pinned RAM, process commit, board-wide free VRAM and the Windows local budget measure different resources. Automatic capacity caps the initial estimate at 63 slots per layer before subtracting `--reserve-slots` (default 1). At least 17 slots must fit. [Virtual memory management](../horizon_gemma4/vmm.py) can adjust physical backing at request boundaries while preserving graph addresses.

The fixed workspace prepares 125 and 256 token shapes. [Session startup](../horizon_gemma4/session.py) also primes with the smaller of 32,000 and context minus 128 synthetic tokens. During that prime, a 94 MiB compatibility block must fit in the existing 448 MiB arena. The check cannot guarantee freedom from later fragmentation.

## Routing and shared products

A [warp](../native/acquire_warp.cuh) protects hits before assigning victims. The [GPU directory](../native/device_cache.cu) tracks residency. Shared and routed products use separate streams with an event before the join. The graph includes greedy selection. The expert cache can carry over between calls. Conversation KV does not.

Through 191 formatted tokens the shared path uses decode machinery. At 192 the native layer sweep takes over, with compatibility arithmetic through 2,048. The sweep invalidates overwritten slots. Refilling them on demand can increase early decode misses. Copy counters omit mapped reads.

## Global attention above 512 positions

v0.2.1 moved the global switch from 4,096 to 512 positions. Above 512 the [global kernels](../native/history_decoding.cu) form partial sums and combine them. The changed reduction order can alter logits and greedy text relative to v0.2. The single-graph RC.1 change unrolled the partial loop and paired query heads in [local attention](../native/decode_attention.cu). These changes are retained here.

## Requests and timing

[Terminal chat](../horizon_gemma4/__main__.py) and the [server](../horizon_gemma4/server.py) default to variant B. After the initial session prime, each message runs one real prefill. Set `HORIZON_LAB_VARIANT=A` at startup to restore synthetic per-message prefill for diagnostics. Both use [greedy generation](../horizon_gemma4/requests.py). A server disconnect can be observed after prefill or after a collected block. Read [cancellation and failure handling](SERVER.md#scheduling-cancellation-and-failure) before retrying.

Separate loading and startup prime from queueing and request timing. Time to first token (TTFT) inside the engine excludes startup and does not measure first displayed text. Decode rate is (N − 1) divided by seconds after the first token. Overall rate is N divided by total request seconds. Report each median separately. JSON delivers a complete response. An initial streaming role event contains no text.

## Measuring natural responses

The [v0.2.2 comparison](../results/preview-v0.2.2/table.md) measured a persistent session per runtime and block. One user turn started with the same pre-tokenized IDs on all three paths. Each call reset the conversation while keeping the native expert cache policy. All 100 evaluation inputs were 38–135 tokens long and used Horizon's short path.

The external timer starts before `requests.chat` for Horizon and before building the local streaming `/completion` request for llama.cpp. It ends on return or completion of the HTTP read. Horizon writes to an in-memory collector. First visible text is the first non-whitespace emission on either path. The benchmark times these two interfaces with the model loaded. It excludes tokenization and startup. For an HTTP client of Horizon, see the [server guide](SERVER.md).

In v0.1, each [chat request](https://github.com/guilhermecrlucas/horizon-runmap-gemma4/blob/a12f8d0bdbc971412fcbfb1715a797822b71e438/horizon_gemma4/requests.py#L50-L62) ran a synthetic prefill before the internal timer started. The external measurements include that work. v0.2.2 defaults to [variant B](../horizon_gemma4/requests.py) and primes the session at startup. Across the same 100 answers, 41.05 s of the 101.53 s saved fell in decode, 36.75 s in the internal time to first token and 23.74 s outside the internal timer. These are time intervals rounded independently. Several parts of the runtime changed together.

Process startup covers launch through readiness, including loading, initialization and the session prime where applicable. The benchmark verified the shared GGUF before the runs. It left the operating system page cache intact. Peak working set includes startup and differs from total system RAM or a minimum hardware requirement.

## Numerical checks

[Self-test inputs](../horizon_gemma4/data/ORIGINS.md) use prescribed continuations. Class A compares FP32 logit bits at those positions. Record actual capacities and memory guards separately. Skipped capacities remain untested. The archived zero-slot references require no live zero-slot run. The [v0.1 receipts](../results/preview-v0.1/evidence.json) address top-choice agreement with a separate Q8_0 reference and retrieval. Neither check establishes semantic accuracy or completeness of a free response. A length stop can truncate an answer. Floating-point buffers derived from low-bit weights cannot recover the original checkpoint.

## Public protocol

This section describes the historical fixed-length benchmark. The [natural-response study](#measuring-natural-responses) has its own timing boundaries.

The historical [v0.2 report](../results/preview-v0.2/table.md) uses identical input IDs and one UD-Q4_K_M GGUF across arms. Internal arithmetic can differ. Two process blocks reverse the arm order. Each cell excludes one warmup per block and measures ten requests for 128 outputs or five for 512. Greedy generation suppresses end markers. Horizon retains expert cache history and measures synchronized host boundaries. llama.cpp b13077 reports internal prompt and generation times without HTTP.

[Profile P](../horizon_gemma4/preview.py) sets batch and microbatch to 2,048 with 20 CPU MoE layers and 20 threads. D uses 512, 16 and 28. [Both](../horizon_gemma4/official.py) request one server slot, 99 GPU layers, flash attention, fit off, `--load-mode none`, `--no-cache-prompt` and `--cache-ram 0`. No expert-cache size flag is passed. Treat synthetic variants as correlated. These timings exclude loading and cannot predict interactive latency.

## Comparison with v0.1

Change in Horizon median per cell, calculated from the archived request logs for v0.1 and v0.2 as 100 × (v0.2 / v0.1 − 1). Lower times and higher rates are better. These separate runs on the same PC include all changes between builds and any session effects.

| Input | Output | Total time | TTFT | Decode rate |
|---:|---:|---:|---:|---:|
| 125 | 128 | -4.64% | +7.31% | +8.48% |
| 749 | 128 | -4.79% | -8.27% | +3.56% |
| 4096 | 128 | -3.54% | -3.22% | +3.84% |
| 16384 | 128 | -0.65% | +0.72% | +3.91% |
| 32000 | 128 | +0.63% | +1.48% | +3.29% |
| 4096 | 512 | -6.17% | -3.18% | +7.14% |
| 32000 | 512 | -1.93% | +1.30% | +5.70% |

## Binary provenance

This local source build replaces the frozen binary installation procedure. It uses Python 3.13 x64, [22 locked packages](../requirements.lock) including PyTorch 2.11.0+cu128, Microsoft Visual Studio 2026 with v143 14.44, SDK 10.0.26100.0, the Visual C++ x64 runtime and CUDA Toolkit 12.8 Update 1 (12.8.93). A driver or Python runtime wheel cannot supply the compiler. Visual Studio 2026 is the reference host here. Check NVIDIA's [Windows guide](https://docs.nvidia.com/cuda/archive/12.8.1/cuda-installation-guide-microsoft-windows/) for its own support matrix.

[Input pins](../release.json) cover Python 3.13.17 from NuGet, the two build tools, CUDA components, 22 wheels and two upstream archives. Setup uses private Python, CMake 4.3.1 and Ninja 1.13.0 regardless of system installations. It verifies the NuGet SHA-256, checks the Python Software Foundation signature on extraction and checks the executable digest on each setup. The wheel digests come from PyPI and the PyTorch index. Both GitHub archives were pinned on first HTTPS retrieval against the full revisions in the [notices](../THIRD_PARTY_NOTICES.md). A change in bytes requires review.

Private NVIDIA tools come from six Windows x64 archives (including NVTX headers for CCCL instrumentation) in [NVIDIA's 12.8.1 manifest](https://developer.download.nvidia.com/compute/cuda/redist/redistrib_12.8.1.json). The installer validates each download, preserves the individual LICENSE files in the archives and builds in a fresh scratch directory. The driver and the PyTorch runtime remain separate. The driver check inspects PE exports only. A successful check does not prove hardware compatibility.

Setup discovers installed Microsoft tools through vswhere. If missing, it offers an explicit Community eligibility and terms prompt before using the signed Microsoft bootstrapper in passive mode. It requests v143 14.44, SDK 26100 and the x64 runtime. The official installer controls downstream payloads. A separate runtime dialog may be needed. Only Microsoft installers request elevation. Setup never reboots the machine. After a required restart, optional one-time resumption uses the current user's RunOnce entry only with consent. If unavailable, run `.\setup.cmd` again. Keep all local logs private.

Builds request sm_120. Upstream selects 120a for the stock operators. The build replaces one MMQ object and adds the fused unit, then links 154 objects. To match the reference recipe, the f16/f16 ncols1_8-ncols2_8 CUDA image uses speed compression and the other 153 use size. It does not need Git or a developer terminal. The CUDA ABI detection program is disabled to avoid probing devices during configuration. CPU compiler checks still run.

The active installation points to a Python environment and a validated application snapshot. A package change, lost installation or damaged file may require a new build. Setup checks the closed inventory, PE imports and exports, workspace copy and product manifest. Successful local builds retain a private repair copy and the generated recipe files. Inspect receipt.json and abi.json in the active application directory. The installer identifies source inputs by the SHA-256 of [the file inventory](../install/contents.json). It records the Git commit as `UNKNOWN` because the build also works from an extracted ZIP. Local checksums detect changes after compilation.

For maintainers, run the isolated setup tests with Python 3.13 on Windows using `python -I -B install\test_setup.py` and `python -I -B install\test_private.py`. The optional SDK suite runs separately from the product environment. See [the input inventory](../horizon_gemma4/data/ORIGINS.md) for the test data and [the version history](HISTORY.md) for benchmark details.
