# Reading the development evidence

These archived observations explain design decisions. They come from different builds and protocols. See the [v0.2 measurements](../results/preview-v0.2/table.md) for current timings and the [v0.1 run](../results/preview-v0.1/table.md) for the earlier preview. The [aggregate extract](../results/preview-v0.1/evidence.json) records the original filenames, SHA-256 digests and source revision. It omits private prompts and raw model answers.

## Decode history

The early eager implementation recorded a median **33.27 tok/s** in its greedy/128 test at S=73. The later graph-based candidate reached a median **101.19 tok/s** for 125 input tokens and 128 outputs at S=62. The workloads and builds differed. The two figures cannot support a matched speedup estimate.

Sources are `round2-final.json`, key `geo16/73/greedy/128`, and `accepted-r12-policy-decision.json`, candidate median under `comparison.rc.125.decode_tps`.

## Comparator selection

The R11 b13077 sweep selected a non-mapped profile with batch and microbatch 2048, N=20 and 20 threads. The long-prompt TTFT comparison then favored llama.cpp. After native layer staging, the R12 candidate recovered the long-prompt lead in that test. The initial decode baseline fell below the comparator memory floor. A subsequent screen selected N=16 for the smaller batch. That change rules out treating the earlier decode arm as an identical baseline.

Sources are `b13077-selection-v2.json`, `closing.json`, `accepted-r12-policy-decision.json` and `comparator.json`.

## Host-to-device copies

For the same 32,000-token input, CUPTI recorded **11.6 GB** of explicit host-to-device copies on the first integrated Horizon RunMap path and **133.8 GB** on the instrumented llama.cpp b13077 profile build. The accepted Horizon candidate recorded **11.549 GB**. Decimal GB. The first value belongs to an intermediate build.

These are prefill copy events. They do not count every PCIe transaction, reads through mapped memory or all host traffic. They cannot establish a bandwidth figure. The public kit does not run CUPTI.

Sources are `native-profile.jsonl`, `ggml-profile.jsonl`, `ggml-profile-components.json` and `accepted-r12-profile.jsonl`. All three input digests equal `88f8211ba891fa3bc32ef80dd3533733d6938eb1100e206ecd57a43a86b6b093`.
