# Reading the development evidence

## Natural responses in v0.2.2

The [100-question comparison](../results/preview-v0.2.2/table.md) ran both released Horizon versions and llama.cpp b13077 on the same RTX 5070. Each question used the same input IDs. Responses ended naturally. Horizon v0.1 took 18.90% more time than llama.cpp CD on a paired geometric basis. v0.2.2 took 21.36% less. Both Horizon versions returned exactly the same 100 answers.

## Fixed-length workloads in v0.2

The [earlier comparison](../results/preview-v0.2/table.md) set the response length in advance. With 4,096 input and 512 output tokens, median generation time was 6.006 s for Horizon v0.2, 13.256 s for llama.cpp P and 12.533 s for D. The 1.53–2.09× range across seven workloads belongs to that comparison. The 100-question study uses a different input population, stopping rule, timing boundary and cache configuration.

## Decode history

The [v0.1 table](../results/preview-v0.1/table.md) and [v0.2 table](../results/preview-v0.2/table.md) summarize runs with fixed output lengths, warmups and recorded request order. The [v0.1](../results/preview-v0.1/manifest.json) and [v0.2](../results/preview-v0.2/manifest.json) manifests identify the logs by SHA-256. Compare like lengths and output counts. The [v0.1 receipts](../results/preview-v0.1/evidence.json) also describe earlier eager and graph experiments with different workloads and capacities. Their rates cannot establish a matched speedup.

## Comparator selection

The v0.2 [table](../results/preview-v0.2/table.md) compares two llama.cpp b13077 profiles selected for different phases. A previous sweep used other CPU placements and memory screens. P and D ran without an expert cache. The later natural-response study selected CD with a 6,208 MiB expert cache budget on a separate calibration set. See the [fixed-length protocol](TECHNICAL.md#public-protocol).

## Host-to-device copies

Earlier instrumented prefill work counted explicit copies. Reads from mapped host memory and other bus transactions are outside that counter. The public kit does not measure total PCIe traffic. Component studies used different cache states and cannot be added to a panel result.

## Attention and serving

v0.2.1 changed the global attention threshold. The [RC.1 table](../results/preview-v0.2.2-rc.1/table.md) compares its single-graph candidate with **v0.2.1**, using twelve paired prompts per length in one shared session at 55 slots. The total-time interval at 125 inputs includes zero. The [candidate record](../results/preview-v0.2.2-rc.1/candidate.json) and its pending-review wording are historical snapshots. The server, subsequent recovery work and the present package were outside that comparison.
