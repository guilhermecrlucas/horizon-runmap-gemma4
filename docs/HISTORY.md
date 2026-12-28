# Reading the development evidence

The tables below cover v0.1, v0.2 and the v0.2.2-rc.1 attention experiment. Each table identifies its own build and workload.

## Decode history

The [v0.1 table](../results/preview-v0.1/table.md) and [v0.2 table](../results/preview-v0.2/table.md) summarize runs with fixed output lengths, warmups and recorded request order. The [v0.1](../results/preview-v0.1/manifest.json) and [v0.2](../results/preview-v0.2/manifest.json) manifests identify the logs by SHA-256. Compare like lengths and output counts. The [v0.1 receipts](../results/preview-v0.1/evidence.json) also describe earlier eager and graph experiments with different workloads and capacities. Their rates cannot establish a matched speedup.

## Comparator selection

The v0.2 [table](../results/preview-v0.2/table.md) compares two llama.cpp b13077 profiles selected for different phases. A previous sweep used other CPU placements and memory screens. Neither a later expert-cache configuration nor earlier development settings are part of these tables. See the [protocol](TECHNICAL.md#public-protocol).

## Host-to-device copies

Earlier instrumented prefill work counted explicit copies. Reads from mapped host memory and other bus transactions are outside that counter. The public kit does not measure total PCIe traffic. Component studies used different cache states and cannot be added to a panel result.

## Attention and serving

v0.2.1 changed the global attention threshold. The [RC.1 table](../results/preview-v0.2.2-rc.1/table.md) compares its single-graph candidate with **v0.2.1**, using twelve paired prompts per length in one shared session at 55 slots. The total-time interval at 125 inputs includes zero. The [candidate record](../results/preview-v0.2.2-rc.1/candidate.json) and its pending-review wording are historical snapshots. The server, subsequent recovery work and the present package were outside that comparison.
