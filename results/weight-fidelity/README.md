# Choosing weights for Gemma 4 26B-A4B-it

**Unsloth UD-Q4_K_M matched the original BF16 choice on 11,820 of 12,450 questions (94.94%).** Google's official QAT Q4_0 matched on 10,641 (85.47%). We selected UD-Q4_K_M for Horizon because we wanted to preserve the original model's choices. We scored all five configurations in llama.cpp b13077 on December 19–20, 2026.

[Scoring method](methodology.md) · [All 62,250 results](choices.csv.gz) · [Model revisions and hashes](models.json) · [Detailed statistics](statistics.json)

## Agreement and accuracy

We picked the option with the highest mean log probability per continuation token. Agreement counts matches with the original BF16 model, including cases where both chose a wrong answer. Accuracy counts matches with the answer key.

| ID | Weights | GGUF size | BF16 matches | Agreement | Disagreements | Correct | Accuracy |
|---|---|---:|---:|---:|---:|---:|---:|
| R | [Original BF16](https://huggingface.co/google/gemma-4-26B-A4B-it) | 50.51 GB | 12,450 | 100.00% | 0 | 7,214 | 57.94% |
| A | [Unsloth UD-Q4_K_M](https://huggingface.co/unsloth/gemma-4-26B-A4B-it-GGUF) · Horizon | 16.95 GB | 11,820 | **94.94%** | 630 | 7,196 | 57.80% |
| D | [Google QAT Q4_0](https://huggingface.co/google/gemma-4-26B-A4B-it-qat-q4_0-gguf) | 14.44 GB | 10,641 | 85.47% | 1,809 | 7,377 | 59.25% |
| B | [Unsloth QAT UD-Q4_K_XL](https://huggingface.co/unsloth/gemma-4-26B-A4B-it-qat-GGUF) | 14.25 GB | 10,780 | 86.59% | 1,670 | 7,477 | 60.06% |
| C | [Hybrid QAT](methodology.md#weights) | 15.44 GB | 10,705 | 85.98% | 1,745 | **7,487** | **60.14%** |

### Where the two choices differ

On 1,468 questions only UD-Q4_K_M matched BF16. On 289 only Google's QAT Q4_0 did. The net difference was **1,179 matches**, or **9.47 percentage points**. Relative to Google's 1,809 disagreements, the reduction was (1,809 − 630) / 1,809 = **65.17%**.

Google's QAT Q4_0 got 181 more answers right. The hybrid scored highest against the answer key. The best choice depends on which outcome matters for your application.

UD-Q4_K_M takes 2.51 GB more disk space than Google's QAT Q4_0. Horizon caches a subset of the routed experts on the GPU so it can use this 16.95 GB file on the [12 GB RTX 5070](../../README.md#performance-on-the-rtx-5070). The study did not measure the difference in VRAM requirements between the two configurations.

## Results by task

Each cell shows **BF16 agreement / answer-key accuracy**. Every question carries equal weight in the overall result. HellaSwag accounts for 80.66% of the questions.

| Weights | ARC-Easy · 570 | PIQA · 1,838 | HellaSwag · 10,042 |
|---|---:|---:|---:|
| R · Original BF16 | 100.00% / 61.58% | 100.00% / 72.80% | 100.00% / 55.02% |
| A · Unsloth UD-Q4_K_M | **96.14%** / 60.88% | **95.65%** / 72.69% | **94.74%** / 54.90% |
| D · Google QAT Q4_0 | 87.72% / 63.68% | 91.08% / 72.58% | 84.32% / 56.56% |
| B · Unsloth QAT UD-Q4_K_XL | 87.37% / 64.91% | 91.35% / 73.07% | 85.67% / 57.40% |
| C · Hybrid QAT | 87.37% / 64.74% | 91.68% / 73.18% | 84.86% / 57.49% |

## Check the numbers

From the repository root, run this with Python 3.10 or later. It uses only the standard library and requires no model, GPU or network access.

```sh
python results/weight-fidelity/verify.py
```

The [verifier](verify.py) checks the compressed file, option scores, picks, answer keys across configurations, aggregate and per-task results, and paired counts. It prints the comparison with Google from the individual rows. This reproduces the arithmetic from the recorded scores. Repeating inference would also require the original inputs, model files and evaluation environment.

The [methodology](methodology.md) describes the inputs, both scoring rules, the scope of the statistical tests and the CSV columns. This evaluation covers multiple-choice behavior. See the [separate runtime benchmark](../preview-v0.2.2/table.md) for speed and generated answers.
