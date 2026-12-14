# How an expert cache changes single-user Gemma 4 inference

**2026-12-13 UTC** · NVIDIA GeForce RTX 5070 (12,227 MiB, driver 610.88), Intel Core i7-14700, 20 cores / 28 threads, 63.77 GiB usable RAM, Windows 11 Professional 10.0.26300.9974. Horizon RunMap ran with Python 3.13.5 and PyTorch 2.11.0+cu128. It automatically set S, the number of expert slots per layer kept in VRAM, to 58 for all measured requests. llama.cpp b13077 Windows CUDA 13.5. P uses -b/-ub 2048, -ncmoe 20 and -t/-tb 20. D uses -b/-ub 512, -ncmoe 16 and -t/-tb 28. Both use -ngl 99, -c 32768, -fa on, --load-mode none (mmap off) and one server slot.

The timing log records build `75ae9ab`, made before this repository's history was rewritten for publication. Its source matches commit `6997378` here. The Release uses DLLs rebuilt from the same source and requalified (≤0.45% total-time change); the original binary hashes remain in the log. The separate requalification test used 56 slots per layer and five measured requests at each of 125, 4,096 and 32,000 input tokens, with 128 output tokens per request. The percentage is the largest absolute change in median total time across those three lengths.

## Start with the cost of one request

The first token and the next hundred tokens ask different things of a machine. Prefill processes the prompt in parallel. In decode, every new token depends on the previous choice. A system can finish a response sooner even when its first token arrives later. That distinction shaped both the implementation and the benchmark.

For 125 inputs and 128 outputs in the public run, Horizon took a median 0.347 s to deliver the first token and 1.563 s overall. The decode-oriented llama.cpp profile took 0.249 s and 2.687 s respectively. With 32,000 inputs and 512 outputs the corresponding totals were 13.075 s and 26.480 s. [Request-level measurements](../results/preview-v0.1/requests.jsonl) include all warmups.

The [development measurements](HISTORY.md#decode-history) trace the early eager decoder through the graph-based candidate. Those historical tests used different inputs and memory settings. The public measurements below come from a single frozen build. They do not establish a speedup factor between generations of the code.

## The capacity problem

A mixture-of-experts model activates a subset of its feed-forward weights for each token. The full bank still has to live somewhere. On a board that cannot hold the whole model, keeping a popular expert in VRAM can eliminate a host read on every subsequent hit. A faster matrix multiplication alone cannot remove that read. In development, losing slots to larger workspaces could erase a kernel-level gain. This is why the design treats VRAM capacity as a constraint on the algorithm. The public timings alone cannot locate a hardware bottleneck.

The [device directory](../native/device_cache.cu) resolves all routes for a layer. It stamps hits before choosing the oldest remaining entries for misses. That ordering prevents an early miss from evicting a hit needed later by the same token. A fill kernel reads packed weights from pinned host storage through UVA. The [stream schedule](../native/graph_overlap.cu) lets shared work and the resident partition run before the compute stream waits for missing experts. The GPU handles routing and replacement without a per-token Python decision.

The DP4A kernel in [fast.cu](../native/fast.cu) adapts `decode_dp4a.cu` from an external Horizon checkout (branch `perf/dp4a-9`, commit `8867af2838374a862a8e9452b26392fe7464c98d`).

The captured decode step includes the model head and greedy token choice. The graph loop advances token state on the device. A request boundary synchronizes outstanding work before changing capacity. [CUDA VMM](../horizon_gemma4/vmm.py) reserves the address range, then maps backing pages. The session subtracts a reserve from the tighter of NVML free space and Windows local-budget headroom. It never unmaps live staging regions. Shrinking invalidates retired directory entries. Growing restores backing before making slots eligible again.

On a shared Windows desktop a new process can receive a different budget even on the same card. Read the logged S for each request. DXGI non-local usage can include mapped host storage. It should not be interpreted as bytes transferred or evidence of paging.

## Why the prefill design changed

The first comparison depended heavily on the llama.cpp settings. A sweep of batch size, CPU placement, thread count and mapping mode found a better long-prompt baseline. The apparent prefill advantage disappeared. That result changed the optimization target from a single token to a complete layer.

The revised [native prefill](../native/prefill_native.cpp) began staging an expert bank once per layer across all prompt groups. Resident entries can be copied locally. Missing entries come from the host. The next layer's transfer overlaps the current layer's work, subject to stream dependencies. Contiguous staging lets the computation reuse ggml matrix kernels and flash attention. Restoring borrowed cache regions is part of the work. The [instrumented history](HISTORY.md#host-to-device-copies) separates explicit copies from estimates of total PCIe traffic.

Short prompts retain a shared path. Above 256 tokens the native path takes over. Intermediate prompts through 2048 tokens retain compatibility arithmetic after a candidate failed a length-specific quality check. Floating-point execution buffers derived from quantized weights remain distinct from original floating-point checkpoint values. Q8_0 in the quality test is a separate reference file.

## Numerical checks and promotion

**Class A** requires exact FP32 logit bits under teacher forcing at frozen positions. The public selftest also checks tokenization and a first-token control. Reference hashes are independent of cache capacity. Skipping an inadmissible capacity leaves that point untested on this machine.

**Class B** applies when arithmetic changes intentionally. On each suite the reference gives a top choice at each teacher-forced position. Horizon and the llama.cpp Q4_K_M control each either agree or disagree with Q8_0. McNemar's one-sided test uses positions where only one agrees. The prior gate screened for worse agreement in each length group and overall, with a separate retrieval test and arithmetic smoke. Failure to detect a decrease does not prove equivalence. The [quality table](../README.md#quality-against-q8_0) and [aggregate receipts](../results/preview-v0.1/evidence.json) describe the sealed candidate. This release did not rerun the private suites.

The historical promotion rule used paired total time from prefill through output 128. A candidate needed a confidence interval wholly below zero at a target length and an upper bound on regression within two percent elsewhere, alongside memory and numerical checks. TTFT and decode explained the result. They did not independently decide it. The smaller 512-output panel in this preview is descriptive.

## Public protocol

[The kit](../horizon_gemma4/preview.py) takes Portuguese, English, code and conversation inputs. It rotates spans inside each supplied record stream, keeping the question, template and exact length. These variants share material. They represent synthetic workloads and cannot estimate variation across all user prompts.

The first block runs Horizon, P, D. The second runs D, P, Horizon. Every process gets one excluded warmup per cell. The measured requests split five and five for 128 outputs and three and two for 512. Horizon additionally primes the session and prepares each shape outside timing. Server prompt caching is disabled. The same ordered prompt digests are required across arms. Sampling was omitted because chat fixes the first token by argmax.

Horizon times the first host token and completion of the fixed output with stream synchronization. The comparator uses server prompt and prediction times, excluding transport. Decode divides output count minus one by elapsed time after the first token. Total includes both stages. The median of a sum need not equal the sum of the medians.

The [report](../horizon_gemma4/report.py) checks prompt identity, arm order, lengths and timing arithmetic. It reports medians and linearly interpolated quartiles. Each confidence interval resamples entire matched prompt pairs 20,000 times with replacement and uses the percentile bounds of the mean total-time difference. Each prompt contributes one paired observation. Correlated synthetic variants and only two process blocks limit the interpretation.

[Full results](../results/preview-v0.1/table.md) include board-wide NVML minima, process non-local readings, peak working set and separate startup clocks. A fresh Horizon process includes file verification, loading and warmup through first emitted byte. Server loading spans its own log markers. Neither experiment controls the OS file cache. No estimate here extends to another GPU, multiple users or a different checkpoint.
