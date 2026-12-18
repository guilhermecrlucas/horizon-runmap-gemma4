# Changelog

## preview-v0.2 · Windows technical preview

### Changes for users

- **Prefill switches at 192 formatted input tokens.** Inputs through 191 keep the short path. Responses may change between 192 and 256 tokens inclusive. In V02-PROMO the layer path delayed the first token by 5.06% at 160, while both TTFT and total time fell at 192, 224 and 256.
- **Automatic capacity leaves one extra expert slot per layer free.** Use `--reserve-slots N` with chat, selftest or a custom benchmark. Zero restores the earlier sizing rule. Elastic VRAM management already reduces the slot count between requests when another program consumes memory after loading. The reserve does not guarantee a fixed amount of free VRAM.
- **Startup uses the validated D loader and D-split.** Mapped gate/up weights occupy 30 blocks by default, one per layer. Set `HORIZON_GATE_UP_BLOCKS=1` to use one block. We recommend 64 GB RAM. A 32 GB system remains experimental.

### Execution and measured trade-offs

- One warp now acquires routed experts in parallel. ACQ-1 measured 3.76% higher decode throughput at 125 × 128 in isolation. The integrated candidate matched the serial state on 11,430 captured calls and 4,096 synthetic cases.
- Layer prefill no longer restores overwritten slots before decode. It invalidates only those entries. RESID-1 measured 2.00 GB less prefill transfer per request in isolation, with more misses early in decode on long inputs.
- At 125 × 128, the V02-PROMO candidate took **about 2–3% longer to deliver the first token** (+2.19% on the panel, +2.82% on the extension). Median total time fell 1.30% on the panel. The paired interval for total time included a tie.

The [official tables](results/preview-v0.2/table.md) use the final build. The [methodology](docs/TECHNICAL.md) separates this run from earlier component and promotion tests. The private v0.1 quality suites were not repeated.

## preview-v0.1

[Original timing results](results/preview-v0.1/table.md) and [historical receipts](results/preview-v0.1/evidence.json).
