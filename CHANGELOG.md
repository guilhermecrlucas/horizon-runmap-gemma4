# Changelog

## preview-v0.2.2 · Windows technical preview

- Keep one session loaded with `serve`. Clients can list the model, check health and request JSON or streamed text. Resend the full conversation for each turn. Text parts retain their separators. See the [server guide](docs/SERVER.md).
- Terminal `chat` now defaults to variant B, as `serve` already did. Both prime the session once and skip synthetic prefill on each message. Startup checks the compatibility workspace used for intermediate prompt lengths.
- Closing a stream requests cancellation. The owner drains outstanding work and checks memory before reuse. A completed response can win the race. Generation, memory or required log failures take the session out of service. Check health and restart after resolving the failure.
- Local attention shares key loads between paired query heads. Global attention unrolls the partial reduction loop. The original RC.1 build changed two DLLs relative to v0.2.1, namely `decode/attention.dll` and `decoding.dll`.
- Run `.\setup.cmd` to build and check all 34 native libraries locally. Setup can resume downloads, repair an installation and verify an existing or downloaded model.

### Measured changes from v0.1

On the [100-question GSM8K run](results/preview-v0.2.2/table.md), v0.2.2 reproduced all 100 v0.1 answers and cut the sum of loaded-session call times from 312.08 s to 210.55 s. Median time to first visible text fell from 872 ms to 265 ms. Peak process working set fell from 41.55 GiB to 16.22 GiB.

### Candidate history

`preview-v0.2.2-rc.1` introduced the single-graph attention changes. Its [record](results/preview-v0.2.2-rc.1/candidate.json) retains the review status at capture. `preview-v0.2.2-rc.2` introduced the server, shared greedy generation, text-part handling and required-log failure handling. The v0.2.2 preview adds cancellation diagnostics, recovery checks and workspace preparation. Earlier timings belong to their original builds.

## preview-v0.2.1 · Windows technical preview

[Global attention](docs/TECHNICAL.md#global-attention-above-512-positions) switched to a split reduction above 512 positions. Greedy responses can differ from v0.2. The changed binaries in that step were `context/attention.dll` and `decoding.dll`.

## preview-v0.2 · Windows technical preview

- Native prefill starts at 192 formatted tokens. Responses may differ from v0.1 at 192–256 tokens.
- Automatic sizing reserves one slot per layer by default. Gate/up storage uses 30 blocks by default. Physical 32 GB systems remain unqualified.
- Routing overlaps shared and routed work. One warp acquires routed experts. Prefill invalidates overwritten slots for refill on demand. The [archived panel](results/preview-v0.2/table.md) includes both gains and costs. See the [comparison with v0.1](docs/TECHNICAL.md#comparison-with-v01).

## preview-v0.1

[Original timing results](results/preview-v0.1/table.md) and [historical receipts](results/preview-v0.1/evidence.json).
