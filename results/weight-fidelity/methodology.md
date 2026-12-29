# How we measured agreement with Gemma 4 BF16

[Results](README.md) · [Scores](choices.csv.gz) · [Statistics](statistics.json) · [Model inventory](models.json)

## What the comparison measures

For each question, we scored the same candidate continuations under each configuration of Gemma 4 26B-A4B-it. **Agreement** asks whether the highest-scoring option matches the one selected by the original BF16 model. **Accuracy** asks whether it matches the answer key. All five runs used llama.cpp. Horizon's inference engine played no role in scoring.

This is a descriptive comparison of specific files, software and inputs. It does not establish how often two chat responses will agree, which model writes better text, or how fast either runs. Other runtimes may produce similar rankings with the same weights and protocol. Differences in arithmetic can change close decisions.

## Weights

The [inventory](models.json) records the source repository, revision, evaluated GGUF filename, byte count, SHA-256, tensor sizes by type and placement of routed experts. Sizes use decimal GB. R and C are local conversions, so their hashes identify the resulting GGUF files. A, B and D are published GGUF files.

| ID | Preparation | Layers with routed experts on CPU |
|---|---|---|
| R | Google original checkpoint converted to BF16 GGUF | 0–26 |
| A | Unsloth UD-Q4_K_M, the file [pinned by Horizon](../../horizon_gemma4/paths.py) | 0–15 |
| B | Unsloth QAT UD-Q4_K_XL | 0–11 |
| C | Hybrid from [Google's unquantized QAT checkpoint](https://huggingface.co/google/gemma-4-26B-A4B-it-qat-q4_0-unquantized) | 0–13 |
| D | Google's official QAT Q4_0 GGUF | 0–11 |

In A, routed gate and up matrices use Q4_K. Down matrices use Q5_1 through layer 28 and Q8_0 in layer 29. Attention, the shared expert and the tied embedding and output matrix use Q8_0. The router and norms use F32.

For C, we converted to BF16 and applied Q8_0 quantization with a Q4_0 override on routed expert matrices, without an importance matrix. All 60 routed tensors matched D byte for byte. The tied embedding and output matrix uses Q4_0 in B, Q8_0 in C and Q6_K in D. Checkpoint training, quantization and CPU/GPU placement can vary together. The comparison cannot isolate the contribution of a single change.

## Inputs and scoring

We used the retained ExactMoE question set `horizon-olmoe12450-20261105-01` in its original order. It contains 570 ARC-Easy, 1,838 PIQA and 10,042 HellaSwag questions with 46,125 alternatives. No questions were removed. The overall score gives each question equal weight.

1. Apply R's tokenizer and user chat template with the generation prompt, thinking disabled, one beginning-of-sequence token (ID 2) and no appended end-of-sequence token. Tokenize each alternative separately with a leading space.
2. Freeze the token IDs once for all five runs. The longest prompt plus continuation was 251 tokens. No truncation was needed. The input hash in the statistics identifies the original compressed token file. This release contains question IDs and scores without prompt or option text.
3. Clear the logical KV cache for each question. Share the prefix across options and isolate each continuation in its own causal sequence. The final prompt position predicts the first continuation token.
4. Compute natural log probabilities with double-precision log-softmax. Sum the continuation token scores for each option (`raw`), then divide by its continuation token count (`norm`). Pick the largest value, breaking ties by the lowest option index. The primary result uses `norm`. The secondary analysis uses `raw` for both the reference and candidate.

The primary rule gave A and D 94.94% and 85.47% agreement respectively. With the sum rule, the same files scored 95.99% and 87.91%. The choice of scoring rule matters.

## Evaluation conditions

We ran the llama.cpp b13077 C API (commit `9b2d8001a`, Windows x64, CUDA 13.5) on an Intel Core i7-14700 and GeForce RTX 5070 with driver 610.88. Each run used eight threads, Flash Attention, memory mapping, unified F16 keys and values, 1,024 context and batch tokens, 512 microbatch tokens, and up to eight sequences. We requested 999 GPU layers with the CPU overrides above. Cache state was unknown.

A pilot sampled 100 questions per task with seed 20261219. A matched R on 286 of 300, above the 90% threshold. R reached 64.33% mean accuracy across tasks, above the 60% threshold. Twelve pilot checks compared shared-prefix scoring with isolated options. All choices agreed, with a maximum absolute score difference of 0.23980 nats per token. The full run scored every question once per file, including the pilot questions again. Pilot rows do not contribute extra observations.

## Statistical scope

The original analysis specified six primary paired comparisons across A, B and C, covering agreement and accuracy for each pair under the mean rule. It used exact two-sided McNemar tests and Holm correction across those six tests. **The comparison with Google's D is descriptive.** D was outside that family of tests. The per-task and sum analyses are exploratory.

The statistics include 95% percentile intervals from 10,000 paired question resamples using NumPy PCG64 with seed 20261219. Each draw resamples the counts of paired differences (−1, 0, +1) with a multinomial distribution. These intervals describe variation across questions. We ran one full pass per file, so variation across repeated runs is unknown.

## Reading the data

The gzip-compressed CSV has one row per question per configuration. Join on `id`. The original question order, answer key and token counts are shared across configurations.

| Column | Meaning |
|---|---|
| `phase`, `arm` | Full evaluation and configuration ID from the weights table |
| `ordinal`, `id`, `task` | Zero-based position, question ID and task name |
| `answer` | Zero-based answer key |
| `tokens` | JSON array of continuation lengths in option order |
| `norm`, `raw` | JSON arrays of mean and summed log probabilities |
| `norm_pick`, `raw_pick` | Zero-based choices under each rule |
| `norm_correct`, `raw_correct` | 1 when the corresponding choice matches the answer key, otherwise 0 |

In `statistics.json`, `results` contains the overall and task breakdowns. Agreement and accuracy are fractions, `flip_pct` is a percentage and paired differences use percentage points (left minus right). The mean and 95th percentile of absolute score differences from R use all alternatives, in nats per token. The [verifier](verify.py) checks the recorded counts and rates without re-running inference or bootstrap sampling.
