# Gemma 4 preview v0.2.2-rc.1

**Local release candidate** · [Build and evidence hashes](candidate.json) · December 22, 2026

The selected build combines the split local attention kernel with an unroll factor of 32 in global `partials`. It keeps the single CUDA graph and the v0.2.1 Python runtime. The two changed DLLs are `decode/attention.dll` and `decoding.dll`. All 32 others match v0.2.1.

## Paired measurements against preview-v0.2.1

| Input tokens | v0.2.1 total (s) | RC total (s) | Total change | 95% CI for total change | Decode rate change |
|---:|---:|---:|---:|---:|---:|
| 125 | 1.4971 | 1.4960 | -0.07% | [-1.74%, +1.65%] | +0.37% |
| 749 | 1.7751 | 1.6993 | -4.27% | [-6.30%, -2.82%] | +5.94% |
| 4,096 | 2.3293 | 2.2322 | -4.17% | [-5.23%, -3.05%] | +8.92% |
| 16,384 | 4.8163 | 4.6961 | -2.50% | [-3.61%, -1.37%] | +11.45% |
| 32,000 | 8.7778 | 8.5826 | -2.22% | [-3.01%, -1.58%] | +11.22% |
| **Panel** | **3.8391** | **3.7412** | **-2.55%** | **[-3.10%, -2.09%]** | **+7.81%** |

The panel used a GeForce RTX 5070, Gemma 4 26B-A4B IT UD-Q4_K_M, a 32,768-position context and 55 fixed slots per layer. Each version ran the same 12 prompts per length and generated 128 greedy tokens per request. The order was balanced across three versions. Caches were retained. Intervals use 20,000 paired bootstrap resamples within one session.

Total time includes prompt processing through output 128. Mean time to first token went from 2.4795 to 2.4801 s. Decode throughput uses 127 tokens divided by mean time after the first token and went from 93.41 to 100.70 tokens/s. Overall output rate went from 33.34 to 34.21 tokens/s.

## Decision

All four targets from 749 through 32,000 inputs had a total-time interval below zero. At 125 inputs the upper bound was +1.65%, within the +2% limit. The two-graph experiment reached +2.57% at that length. Its interval includes zero, so the result leaves a regression above the tolerance possible.

All 60 paired requests matched v0.2.1 on generated tokens and the first and last logit hashes. The separate 57-slot quality check matched all 2,944 FP32 logit positions per version. The candidate also matched the oracle and archived zero-slot hashes on 1,280 short positions at 40 slots. The memory checks passed in the shared session. The test does not establish standalone VRAM usage or performance on other GPUs.

The published v0.2 tables remain historical. Independent review and publication of this candidate are pending.
