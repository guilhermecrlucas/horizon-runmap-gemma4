# Preview measurements

**Total** 1.51–1.88× · **Decode** 1.69–1.99× · **TTFT at 4,096+ inputs** 1.19–1.41× · **Short TTFT** 0.72–0.74×

Medians per cell. P favors prefill and D favors decode. Both use llama.cpp b13077. Ratios use unrounded medians, choosing the better profile separately for every metric. Above 1× favors Horizon.

### Total response time (s)

| Input | Output | Horizon | llama P | llama D | Speedup vs best llama.cpp |
|---:|---:|---:|---:|---:|---:|
| 125 | 128 | 1.563 | 3.070 | 2.687 | 1.72× |
| 749 | 128 | 1.870 | 3.222 | 2.979 | 1.59× |
| 4096 | 128 | 2.385 | 4.121 | 4.443 | 1.73× |
| 16384 | 128 | 4.741 | 7.627 | 10.274 | 1.61× |
| 32000 | 128 | 8.544 | 12.900 | 18.594 | 1.51× |
| 4096 | 512 | 6.401 | 13.008 | 12.061 | 1.88× |
| 32000 | 512 | 13.075 | 22.169 | 26.480 | 1.70× |

### Time to first token (s)

| Input | Output | Horizon | llama P | llama D | Speedup vs best llama.cpp |
|---:|---:|---:|---:|---:|---:|
| 125 | 128 | 0.347 | 0.276 | 0.249 | 0.72× |
| 749 | 128 | 0.510 | 0.376 | 0.500 | 0.74× |
| 4096 | 128 | 0.999 | 1.189 | 1.948 | 1.19× |
| 16384 | 128 | 3.299 | 4.640 | 7.709 | 1.41× |
| 32000 | 128 | 6.984 | 9.845 | 15.937 | 1.41× |
| 4096 | 512 | 0.999 | 1.207 | 1.968 | 1.21× |
| 32000 | 512 | 6.981 | 9.845 | 15.878 | 1.41× |

### Decode after the first token (tok/s)

| Input | Output | Horizon | llama P | llama D | Speedup vs best llama.cpp |
|---:|---:|---:|---:|---:|---:|
| 125 | 128 | 103.69 | 45.46 | 52.08 | 1.99× |
| 749 | 128 | 93.39 | 44.72 | 51.26 | 1.82× |
| 4096 | 128 | 91.58 | 43.34 | 51.09 | 1.79× |
| 16384 | 128 | 88.08 | 42.49 | 50.40 | 1.75× |
| 32000 | 128 | 81.70 | 41.57 | 48.22 | 1.69× |
| 4096 | 512 | 94.65 | 43.37 | 50.61 | 1.87× |
| 32000 | 512 | 84.07 | 41.61 | 48.38 | 1.74× |

## Distribution by request

Median [Q1–Q3] with linear interpolation. Two warmups per cell excluded. S counts cache slots per layer. Free memory is the sampled board minimum per request. Non-local usage is the process reading at completion from DXGI (Horizon) or PDH (server). It includes mapped memory. The absolute values do not quantify paging.

| Input | Output | Engine | N | Total s | TTFT s | Decode tok/s | S | Free min MiB | Non-local end MiB |
|---:|---:|:---|---:|---:|---:|---:|---:|---:|---:|
| 125 | 128 | Horizon | 10 | 1.563 [1.558–1.589] | 0.347 [0.335–0.355] | 103.69 [102.29–106.45] | 58.0 [58.0–58.0] | 1005.7 [1005.7–1005.7] | 24112.0 [24112.0–24112.0] |
| 125 | 128 | llama P | 10 | 3.070 [3.064–3.072] | 0.276 [0.273–0.279] | 45.46 [45.41–45.52] | — | 1831.7 [1831.7–1831.7] | 10120.0 [10120.0–10120.0] |
| 125 | 128 | llama D | 10 | 2.687 [2.649–2.697] | 0.249 [0.247–0.251] | 52.08 [51.82–52.88] | — | 649.7 [649.7–649.7] | 8130.0 [8130.0–8130.0] |
| 749 | 128 | Horizon | 10 | 1.870 [1.839–1.900] | 0.510 [0.509–0.511] | 93.39 [91.46–95.55] | 58.0 [58.0–58.0] | 1005.7 [1005.7–1005.7] | 24112.0 [24112.0–24112.0] |
| 749 | 128 | llama P | 10 | 3.222 [3.214–3.230] | 0.376 [0.375–0.383] | 44.72 [44.53–44.76] | — | 1831.7 [1831.7–1831.7] | 10120.0 [10120.0–10120.0] |
| 749 | 128 | llama D | 10 | 2.979 [2.941–2.990] | 0.500 [0.494–0.509] | 51.26 [51.17–52.08] | — | 649.7 [649.7–649.7] | 8130.0 [8130.0–8130.0] |
| 4096 | 128 | Horizon | 10 | 2.385 [2.350–2.403] | 0.999 [0.998–0.999] | 91.58 [90.39–93.93] | 58.0 [58.0–58.0] | 1005.7 [1005.7–1005.7] | 24112.0 [24112.0–24112.0] |
| 4096 | 128 | llama P | 10 | 4.121 [4.118–4.125] | 1.189 [1.179–1.192] | 43.34 [43.29–43.37] | — | 1831.7 [1831.7–1831.7] | 10120.0 [10120.0–10120.0] |
| 4096 | 128 | llama D | 10 | 4.443 [4.431–4.457] | 1.948 [1.943–1.964] | 51.09 [50.63–51.56] | — | 649.7 [649.7–649.7] | 8130.0 [8130.0–8130.0] |
| 16384 | 128 | Horizon | 10 | 4.741 [4.711–4.774] | 3.299 [3.298–3.303] | 88.08 [86.29–89.82] | 58.0 [58.0–58.0] | 1005.7 [1005.7–1005.7] | 24112.0 [24112.0–24112.0] |
| 16384 | 128 | llama P | 10 | 7.627 [7.614–7.639] | 4.640 [4.622–4.652] | 42.49 [42.41–42.55] | — | 1831.7 [1831.7–1831.7] | 10120.0 [10120.0–10120.0] |
| 16384 | 128 | llama D | 10 | 10.274 [10.229–10.351] | 7.709 [7.678–7.770] | 50.40 [48.44–50.43] | — | 649.7 [649.7–649.7] | 8130.0 [8130.0–8130.0] |
| 32000 | 128 | Horizon | 10 | 8.544 [8.508–8.569] | 6.984 [6.970–6.992] | 81.70 [80.64–82.97] | 58.0 [58.0–58.0] | 1005.7 [1005.7–1005.7] | 24112.0 [24112.0–24112.0] |
| 32000 | 128 | llama P | 10 | 12.900 [12.891–12.925] | 9.845 [9.836–9.869] | 41.57 [41.45–41.60] | — | 1831.7 [1831.7–1831.7] | 10120.0 [10120.0–10120.0] |
| 32000 | 128 | llama D | 10 | 18.594 [18.537–18.696] | 15.937 [15.877–16.071] | 48.22 [47.93–48.78] | — | 649.7 [649.7–649.7] | 8130.0 [8130.0–8130.0] |
| 4096 | 512 | Horizon | 5 | 6.401 [6.376–6.489] | 0.999 [0.999–0.999] | 94.65 [93.05–95.03] | 58.0 [58.0–58.0] | 1005.7 [1005.7–1005.7] | 24112.0 [24112.0–24112.0] |
| 4096 | 512 | llama P | 5 | 13.008 [12.980–13.019] | 1.207 [1.202–1.216] | 43.37 [43.26–43.44] | — | 1831.7 [1831.7–1831.7] | 10120.0 [10120.0–10120.0] |
| 4096 | 512 | llama D | 5 | 12.061 [12.046–12.100] | 1.968 [1.960–1.971] | 50.61 [50.59–50.71] | — | 649.7 [649.7–649.7] | 8130.0 [8130.0–8130.0] |
| 32000 | 512 | Horizon | 5 | 13.075 [13.039–13.289] | 6.981 [6.976–6.984] | 84.07 [80.95–84.20] | 58.0 [58.0–58.0] | 1005.7 [1005.7–1005.7] | 24112.0 [24112.0–24112.0] |
| 32000 | 512 | llama P | 5 | 22.169 [22.087–22.200] | 9.845 [9.826–9.849] | 41.61 [41.46–41.68] | — | 1831.7 [1831.7–1831.7] | 10120.0 [10120.0–10120.0] |
| 32000 | 512 | llama D | 5 | 26.480 [26.479–26.651] | 15.878 [15.857–16.088] | 48.38 [48.11–48.65] | — | 649.7 [649.7–649.7] | 8130.0 [8130.0–8130.0] |

## Paired total time

Mean paired difference [95% percentile interval], 20,000 prompt resamples with replacement, NumPy default_rng(421337). Negative favors Horizon. Intervals describe variation over these synthetic inputs on this host. Related variants share records. The five-pair sample is exploratory.

| Input | Output | Horizon − llama P (s) | Horizon − llama D (s) |
|---:|---:|---:|---:|
| 125 | 128 | -1.505 [-1.529, -1.484] | -1.119 [-1.147, -1.091] |
| 749 | 128 | -1.352 [-1.375, -1.329] | -1.108 [-1.142, -1.077] |
| 4096 | 128 | -1.744 [-1.766, -1.724] | -2.069 [-2.092, -2.049] |
| 16384 | 128 | -2.887 [-2.904, -2.870] | -5.551 [-5.604, -5.499] |
| 32000 | 128 | -4.380 [-4.401, -4.360] | -10.094 [-10.185, -10.014] |
| 4096 | 512 | -6.580 [-6.635, -6.522] | -5.611 [-5.693, -5.528] |
| 32000 | 512 | -8.986 [-9.108, -8.864] | -13.375 [-13.529, -13.193] |

## Startup and memory

Fresh Horizon process to first visible token (s), in order, 66.803, 67.342, 65.995. Includes interpreter, verification, load and warmup. File cache state UNKNOWN.

| Engine | Peak working set GiB | Lowest sampled free MiB | Load s by block | Health s by block |
|:---|---:|---:|:---|:---|
| Horizon | 41.55 | 1005.69 | — | — |
| llama P | 11.05 | 1831.69 | 4.982, 4.840 | 5.981, 5.129 |
| llama D | 9.10 | 644.62 | 4.618, 4.723 | 5.126, 5.102 |

Peak working set and minimum include warmups. Peak includes fresh starts for Horizon. Server load uses its loading-model to model-loaded log timestamps. Health measures launch to the first successful poll. Neither measures first output.

- Horizon had 0 requests outside the memory policy.
- llama P had 0 readings above the first response of each process and 0 requests below the comparator floor of 300 MiB.
- llama D had 0 readings above the first response of each process and 0 requests below the comparator floor of 300 MiB.

Measured at 2026-12-13T10:54:41.167167+00:00 on NVIDIA GeForce RTX 5070, driver 610.88. See the manifest for build identities and the README for timing boundaries.
