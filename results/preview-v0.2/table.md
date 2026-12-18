# Preview measurements

**Total** 1.50–1.92× · **Decode** 1.74–2.09× · **TTFT at 4,096+ inputs** 1.23–1.40× · **Short TTFT** 0.77–0.80×

Medians per cell. P favors prefill and D favors decode. Both use llama.cpp b13077. Ratios use unrounded medians, choosing the better profile separately for every metric. Above 1× favors Horizon.

### Total response time (s)

| Input | Output | Horizon | llama P | llama D | Speedup vs best llama.cpp |
|---:|---:|---:|---:|---:|---:|
| 125 | 128 | 1.524 | 3.123 | 2.763 | 1.81× |
| 749 | 128 | 1.872 | 3.272 | 3.044 | 1.63× |
| 4096 | 128 | 2.369 | 4.189 | 4.531 | 1.77× |
| 16384 | 128 | 4.837 | 7.753 | 10.336 | 1.60× |
| 32000 | 128 | 8.773 | 13.126 | 18.603 | 1.50× |
| 4096 | 512 | 6.442 | 13.252 | 12.350 | 1.92× |
| 32000 | 512 | 13.325 | 22.560 | 26.725 | 1.69× |

### Time to first token (s)

| Input | Output | Horizon | llama P | llama D | Speedup vs best llama.cpp |
|---:|---:|---:|---:|---:|---:|
| 125 | 128 | 0.322 | 0.275 | 0.246 | 0.77× |
| 749 | 128 | 0.470 | 0.376 | 0.499 | 0.80× |
| 4096 | 128 | 0.968 | 1.193 | 1.939 | 1.23× |
| 16384 | 128 | 3.368 | 4.704 | 7.676 | 1.40× |
| 32000 | 128 | 7.185 | 9.992 | 15.891 | 1.39× |
| 4096 | 512 | 0.973 | 1.206 | 1.964 | 1.24× |
| 32000 | 512 | 7.189 | 9.966 | 15.841 | 1.39× |

### Decode after the first token (tok/s)

| Input | Output | Horizon | llama P | llama D | Speedup vs best llama.cpp |
|---:|---:|---:|---:|---:|---:|
| 125 | 128 | 105.36 | 44.56 | 50.49 | 2.09× |
| 749 | 128 | 90.70 | 43.88 | 49.96 | 1.82× |
| 4096 | 128 | 91.35 | 42.44 | 48.97 | 1.87× |
| 16384 | 128 | 86.41 | 41.55 | 47.81 | 1.81× |
| 32000 | 128 | 80.44 | 40.48 | 46.32 | 1.74× |
| 4096 | 512 | 93.44 | 42.43 | 49.20 | 1.90× |
| 32000 | 512 | 83.28 | 40.53 | 46.77 | 1.78× |

## Distribution by request

Median [Q1–Q3] with linear interpolation. Two warmups per cell excluded. S counts cache slots per layer. Free memory is the sampled board minimum per request. Non-local usage is the process reading at completion from DXGI (Horizon) or PDH (server). It includes mapped memory. The absolute values do not quantify paging.

| Input | Output | Engine | N | Total s | TTFT s | Decode tok/s | S | Free min MiB | Non-local end MiB |
|---:|---:|:---|---:|---:|---:|---:|---:|---:|---:|
| 125 | 128 | Horizon | 10 | 1.524 [1.503–1.578] | 0.322 [0.315–0.337] | 105.36 [102.68–108.12] | 57.0 [57.0–57.0] | 1114.9 [1110.7–1114.9] | 14558.0 [14558.0–14558.0] |
| 125 | 128 | llama P | 10 | 3.123 [3.118–3.133] | 0.275 [0.273–0.277] | 44.56 [44.46–44.63] | — | 1824.8 [1824.7–1824.9] | 10120.0 [10120.0–10120.0] |
| 125 | 128 | llama D | 10 | 2.763 [2.729–2.770] | 0.246 [0.244–0.249] | 50.49 [50.32–51.12] | — | 642.9 [642.9–642.9] | 8130.0 [8130.0–8130.0] |
| 749 | 128 | Horizon | 10 | 1.872 [1.832–1.881] | 0.470 [0.465–0.474] | 90.70 [90.07–93.26] | 57.0 [57.0–57.0] | 1114.9 [1109.2–1114.9] | 14558.0 [14558.0–14558.0] |
| 749 | 128 | llama P | 10 | 3.272 [3.260–3.279] | 0.376 [0.373–0.382] | 43.88 [43.75–44.00] | — | 1824.8 [1824.7–1824.9] | 10120.0 [10120.0–10120.0] |
| 749 | 128 | llama D | 10 | 3.044 [3.018–3.066] | 0.499 [0.495–0.503] | 49.96 [49.42–50.32] | — | 642.9 [642.9–642.9] | 8130.0 [8130.0–8130.0] |
| 4096 | 128 | Horizon | 10 | 2.369 [2.355–2.421] | 0.968 [0.967–0.974] | 91.35 [87.34–91.97] | 57.0 [57.0–57.0] | 1114.9 [1111.9–1114.9] | 14558.0 [14558.0–14558.0] |
| 4096 | 128 | llama P | 10 | 4.189 [4.178–4.211] | 1.193 [1.184–1.213] | 42.44 [42.35–42.48] | — | 1824.8 [1824.7–1824.9] | 10120.0 [10120.0–10120.0] |
| 4096 | 128 | llama D | 10 | 4.531 [4.519–4.554] | 1.939 [1.930–1.958] | 48.97 [48.43–49.39] | — | 642.9 [642.9–642.9] | 8130.0 [8130.0–8130.0] |
| 16384 | 128 | Horizon | 10 | 4.837 [4.825–4.856] | 3.368 [3.358–3.372] | 86.41 [85.05–86.94] | 57.0 [57.0–57.0] | 1114.9 [1111.9–1114.9] | 14558.0 [14558.0–14558.0] |
| 16384 | 128 | llama P | 10 | 7.753 [7.730–7.795] | 4.704 [4.676–4.726] | 41.55 [41.50–41.57] | — | 1824.8 [1824.7–1824.9] | 10120.0 [10120.0–10120.0] |
| 16384 | 128 | llama D | 10 | 10.336 [10.318–10.393] | 7.676 [7.657–7.730] | 47.81 [47.35–48.40] | — | 642.9 [642.8–642.9] | 8130.0 [8130.0–8130.0] |
| 32000 | 128 | Horizon | 10 | 8.773 [8.753–8.796] | 7.185 [7.179–7.204] | 80.44 [79.97–80.94] | 57.0 [57.0–57.0] | 1114.9 [1109.6–1114.9] | 14558.0 [14558.0–14558.0] |
| 32000 | 128 | llama P | 10 | 13.126 [13.101–13.148] | 9.992 [9.966–10.014] | 40.48 [40.41–40.53] | — | 1824.8 [1824.7–1824.9] | 10120.0 [10120.0–10120.0] |
| 32000 | 128 | llama D | 10 | 18.603 [18.579–18.777] | 15.891 [15.842–16.018] | 46.32 [46.17–46.96] | — | 642.9 [642.8–642.9] | 8130.0 [8130.0–8130.0] |
| 4096 | 512 | Horizon | 5 | 6.442 [6.407–6.467] | 0.973 [0.965–0.998] | 93.44 [93.20–94.49] | 57.0 [57.0–57.0] | 1110.9 [1108.6–1114.9] | 14558.0 [14558.0–14558.0] |
| 4096 | 512 | llama P | 5 | 13.252 [13.249–13.256] | 1.206 [1.193–1.217] | 42.43 [42.38–42.45] | — | 1824.7 [1824.7–1824.9] | 10120.0 [10120.0–10120.0] |
| 4096 | 512 | llama D | 5 | 12.350 [12.293–12.402] | 1.964 [1.937–1.964] | 49.20 [49.05–49.31] | — | 642.9 [642.9–642.9] | 8130.0 [8130.0–8130.0] |
| 32000 | 512 | Horizon | 5 | 13.325 [13.315–13.573] | 7.189 [7.177–7.190] | 83.28 [80.19–83.40] | 57.0 [57.0–57.0] | 1110.9 [1108.6–1114.9] | 14558.0 [14558.0–14558.0] |
| 32000 | 512 | llama P | 5 | 22.560 [22.548–22.631] | 9.966 [9.953–9.981] | 40.53 [40.52–40.55] | — | 1824.7 [1824.7–1824.9] | 10120.0 [10120.0–10120.0] |
| 32000 | 512 | llama D | 5 | 26.725 [26.717–27.098] | 15.841 [15.821–16.013] | 46.77 [46.62–46.86] | — | 642.9 [642.9–642.9] | 8130.0 [8130.0–8130.0] |

## Paired total time

Mean paired difference [95% percentile interval], 20,000 prompt resamples with replacement, NumPy default_rng(421337). Negative favors Horizon. Intervals describe variation over these synthetic inputs on this host. Related variants share records. The five-pair sample is exploratory.

| Input | Output | Horizon − llama P (s) | Horizon − llama D (s) |
|---:|---:|---:|---:|
| 125 | 128 | -1.589 [-1.621, -1.557] | -1.221 [-1.258, -1.183] |
| 749 | 128 | -1.409 [-1.427, -1.390] | -1.198 [-1.234, -1.166] |
| 4096 | 128 | -1.812 [-1.839, -1.785] | -2.160 [-2.188, -2.131] |
| 16384 | 128 | -2.922 [-2.937, -2.907] | -5.513 [-5.557, -5.470] |
| 32000 | 128 | -4.366 [-4.396, -4.337] | -9.903 [-9.993, -9.820] |
| 4096 | 512 | -6.824 [-6.865, -6.792] | -5.932 [-6.011, -5.859] |
| 32000 | 512 | -9.143 [-9.273, -8.970] | -13.419 [-13.637, -13.161] |

## Startup and memory

Fresh Horizon process to first visible token (s), in order, 26.485, 26.201, 26.328. Includes interpreter, verification, load and warmup. File cache state UNKNOWN.

| Engine | Peak working set GiB | Lowest sampled free MiB | Load s by block | Health s by block |
|:---|---:|---:|:---|:---|
| Horizon | 16.06 | 1043.54 | — | — |
| llama P | 11.05 | 1759.60 | 4.980, 4.795 | 6.453, 5.103 |
| llama D | 9.10 | 577.66 | 4.846, 4.684 | 5.134, 5.096 |

Peak working set and minimum include warmups. Peak includes fresh starts for Horizon. Server load uses its loading-model to model-loaded log timestamps. Health measures launch to the first successful poll. Neither measures first output.

- Horizon had 0 requests outside the memory policy.
- llama P had 0 readings above the first response of each process and 0 requests below the comparator floor of 300 MiB.
- llama D had 0 readings above the first response of each process and 0 requests below the comparator floor of 300 MiB.

Measured at 2026-12-17T23:33:50.889432+00:00 on NVIDIA GeForce RTX 5070, driver 610.88. See the manifest for build identities and the README for timing boundaries.
