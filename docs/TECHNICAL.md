# How an expert cache changes single-user Gemma 4 inference

The run began on 2026-12-17 UTC. We used one NVIDIA GeForce RTX 5070 (12,227 MiB, driver 610.88) with an Intel Core i7-14700 (20 cores, 28 threads), 63.77 GiB of usable RAM and Windows 11 Professional 10.0.26300.10251. Horizon used Python 3.13.5 and PyTorch 2.11.0+cu128. The automatic expert cache used **54–57 slots per layer** across measured requests.

The [manifest](../results/preview-v0.2/manifest.json) identifies runtime commit `0ed237c` and the DLLs in the release archive. Only results, documentation and packaging changed after that build. llama.cpp used the Windows CUDA 13.5 binaries from b13077.

## Start with the cost of one request

Prefill processes the prompt and selects the first token. Each later decode step depends on the previous choice. The faster profile for one phase may take longer to finish the response.

At 125 inputs and 128 outputs, median TTFT was 0.322 s for Horizon and 0.246 s for llama.cpp D. Total times were 1.524 and 2.763 s respectively. At 32,000 inputs and 512 outputs, the same two configurations took 13.325 and 26.725 s overall. [Request-level measurements](../results/preview-v0.2/requests.jsonl) include all warmups.

## The capacity problem

A mixture-of-experts model activates a subset of its feed-forward weights for each token. The full bank still has to live somewhere. On a board that cannot hold the whole model, keeping a popular expert in VRAM can eliminate a host read on every subsequent hit. A faster matrix multiplication alone cannot remove that read. In development, losing slots to larger workspaces could erase a kernel-level gain. This is why the design treats VRAM capacity as a constraint on the algorithm. The public timings alone cannot locate a hardware bottleneck.

One [warp](../native/acquire_warp.cuh) acquires the routed experts using the [device directory](../native/device_cache.cu). It stamps hits before choosing the oldest remaining entries for misses. That ordering prevents an early miss from evicting a hit needed later by the same token. A fill kernel reads packed weights from pinned host storage through UVA. The [stream schedule](../native/graph_overlap.cu) lets shared work and the resident partition run before the compute stream waits for missing experts. The GPU handles routing and replacement without a per-token Python decision.

The DP4A kernel in [fast.cu](../native/fast.cu) adapts `decode_dp4a.cu` from an external Horizon checkout (branch `perf/dp4a-9`, commit `8867af2838374a862a8e9452b26392fe7464c98d`).

The captured decode step includes the model head and greedy token choice. The graph loop advances token state on the device. A request boundary synchronizes outstanding work before changing capacity. [CUDA VMM](../horizon_gemma4/vmm.py) reserves the address range, then maps backing pages. The session subtracts a reserve from the tighter of NVML free space and Windows local-budget headroom. It never unmaps live staging regions. Shrinking invalidates retired directory entries. Growing restores backing before making slots eligible again.

On a shared Windows desktop a new process can receive a different budget even on the same card. Read the logged S for each request. DXGI non-local usage can include mapped host storage. It should not be interpreted as bytes transferred or evidence of paging.

## Why the prefill design changed

The first comparison depended heavily on the llama.cpp settings. A sweep of batch size, CPU placement, thread count and mapping mode found a better long-prompt baseline. The apparent prefill advantage disappeared. That result changed the optimization target from a single token to a complete layer.

The revised [native prefill](../native/prefill_native.cpp) began staging an expert bank once per layer across all prompt groups. Resident entries can be copied locally. Missing entries come from the host. The next layer's transfer overlaps the current layer's work, subject to stream dependencies. Contiguous staging lets the computation reuse ggml matrix kernels and flash attention. In v0.2, the layer sweep invalidates only the slots it overwrote. Decode refills them on demand. The [instrumented history](HISTORY.md#host-to-device-copies) separates explicit copies from estimates of total PCIe traffic.

Short prompts retain a shared path. The native path takes over at 192 formatted tokens. The v0.1 boundary was 257. Intermediate prompts through 2048 tokens retain compatibility arithmetic after a candidate failed a length-specific quality check. Floating-point execution buffers derived from quantized weights remain distinct from original floating-point checkpoint values. Q8_0 in the quality test is a separate reference file.

The D loader maps the gate/up planes in 30 blocks by default. The automatic selector leaves one extra slot per layer free after capping the initial capacity. With `--reserve-slots 0` it uses the previous ceiling. The existing elastic policy can shrink the cache at request boundaries if other programs consume VRAM after loading. Reservation and resizing have different effects.

## Numerical checks and promotion

**Class A** requires exact FP32 logit bits under teacher forcing at frozen positions. The public selftest also checks tokenization and a first-token control. Reference hashes are independent of cache capacity. Skipping an inadmissible capacity leaves that point untested on this machine.

**Class B** applies when arithmetic changes intentionally. On each suite the reference gives a top choice at each teacher-forced position. Horizon and the llama.cpp Q4_K_M control each either agree or disagree with Q8_0. McNemar's one-sided test uses positions where only one agrees. The prior gate screened for worse agreement in each length group and overall, with a separate retrieval test and arithmetic smoke. Failure to detect a decrease does not prove equivalence. The [quality table](../README.md#quality-against-q8_0) and [aggregate receipts](../results/preview-v0.1/evidence.json) describe the sealed candidate. This release did not rerun the private suites.

The historical promotion rule used paired total time from prefill through output 128. A candidate needed a confidence interval wholly below zero at a target length and an upper bound on regression within two percent elsewhere, alongside memory and numerical checks. TTFT and decode explained the result. They did not independently decide it. The smaller 512-output panel in this preview is descriptive.

The v0.2 checks matched 865 weight digests, the 24 PREFILL-1 stage-zero requests and all 74 published requests including warmups. We also ran the 24 short and medium requests from that panel separately. The first measured request of each cell was repeated with exactly eight fewer slots than its observed automatic S. Output IDs and first and last FP32 hashes matched in all seven cases.

For the separate Portuguese, English and code prompts, the build matched the saved short-path outputs at 160 and the saved layer-path outputs at 192, 224 and 256. Each comparison used the SHA-256 of the complete sequence of 128 generated token IDs and the FP32 logit hashes at both ends. The checks do not establish agreement between the two paths. The [receipts](../results/preview-v0.2/evidence.json) identify these references and explicitly label the older quality data.

## Public protocol

[The kit](../horizon_gemma4/preview.py) takes Portuguese, English, code and conversation inputs. It rotates spans inside each supplied record stream, keeping the question, template and exact length. These variants share material. They represent synthetic workloads and cannot estimate variation across all user prompts.

The first block runs Horizon, P, D. The second runs D, P, Horizon. Every process gets one excluded warmup per cell. The measured requests split five and five for 128 outputs and three and two for 512. Horizon additionally primes the session and prepares each shape outside timing. Horizon **inherits its expert cache between requests** within each process (ORDER-1). Earlier prompts can change which experts are resident and affect later timings. Starting a new block creates a fresh session. The server runs with prompt caching disabled. The same ordered prompt digests are required across arms. Sampling was omitted because chat fixes the first token by argmax.

Horizon times the first host token and completion of the fixed output with stream synchronization. The comparator uses server prompt and prediction times, excluding transport. Decode divides output count minus one by elapsed time after the first token. Total includes both stages. The median of a sum need not equal the sum of the medians.

The [report](../horizon_gemma4/report.py) checks prompt identity, arm order, lengths and timing arithmetic. It reports medians and linearly interpolated quartiles. Each confidence interval resamples entire matched prompt pairs 20,000 times with replacement and uses the percentile bounds of the mean total-time difference. Each prompt contributes one paired observation. Correlated synthetic variants and only two process blocks limit the interpretation.

[Full results](../results/preview-v0.2/table.md) include board-wide NVML minima, process non-local readings, peak working set and separate startup clocks. A fresh Horizon process includes file verification, loading and warmup through first emitted byte. Server loading spans its own log markers. Neither experiment controls the OS file cache. No estimate here extends to another GPU, multiple users or a different checkpoint.

Each arm uses the same frozen GGUF, input IDs, context of 32,768, greedy decoding, fixed output lengths and suppressed end-of-generation stops. The unmodified b13077 server uses batch and microbatch 2,048, 20 CPU MoE layers and 20 threads in P, or 512, 16 and 28 in D. Both use one server slot, flash attention, 99 GPU layers and `--load-mode none`. Only one request runs at a time. The headline ratios use the better unrounded llama.cpp median separately for each cell and metric. The total-time intervals compare against each profile separately.

For this release run, an additional supervisor sampled NVML free memory and per-process non-local usage every 250 ms and at boundaries. Horizon used DXGI. For llama.cpp the supervisor queried the Windows kernel using the DXGI adapter LUID and server process handle. Before the first successful WDDM query, non-local usage was unknown. We excluded runs below 500 MiB free or with non-local growth after loading. Temporary server increases were allowed only if they cleared by the end of each request. The original report's 300 MiB server counter remains for comparison with v0.1. The [supervisor summary](../results/preview-v0.2/evidence.json) records the stricter screen. These observations are separate from the kit's per-request NVML and DXGI or PDH readings.

## Earlier V02-PROMO comparison

V02-PROMO ran two passes on the same PC, comparing the v0.1 D loader with the integrated candidate and both b13077 profiles. The candidate switched at 160 tokens. The published panel has no inputs from 160 to 256, so the final switch to 192 leaves its path choices unchanged. The threshold extension came after the main panel and is excluded from the official tables.

Pooling the two passes, median total time fell 1.30%, 3.46%, 2.94%, 0.96%, 0.62%, 2.61% and 1.56% in README row order. The paired 95% interval at 125 × 128 included a tie. At that length TTFT rose 2.19% in the panel and 2.82% in the extension. In this earlier study, each of 20,000 bootstrap draws resampled prompt indices with both repetitions together and recomputed median ratios and the winning profile. Two passes give limited information about variation between sessions. The public report above uses one pass and a different estimator.

In the separate timing extension, switching at 160 increased TTFT there by 5.06%. At 192, 224 and 256 the layer path reduced TTFT by 4.42%, 12.70% and 17.66% respectively and reduced total time by 2.18–5.80%. The output IDs changed for 10/10, 7/10 and 6/10 distinct prompts at those three lengths. Those prompts differ from the twelve saved validation cases.

In the isolated RESID-1 tests, refilling overwritten slots on demand increased early decode misses. Throughput after the first token fell by 2.23–2.58 tok/s for 4,096–32,000 inputs. Other changes in the integrated candidate offset this cost in the seven panel medians. The isolated effects cannot be added. V02-PROMO source hashes are listed in the [receipts](../results/preview-v0.2/evidence.json).
