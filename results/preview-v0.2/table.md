# Preview measurements

**Total** 1.53–2.09× · **Decode** 1.85–2.25× · **TTFT at 4,096+ inputs** 1.24–1.42× · **Short TTFT** 0.68–0.82×

Medians per cell. P favors prefill and D favors decode. Both use llama.cpp b13077. Ratios use unrounded medians, choosing the better profile separately for every metric. Above 1× favors Horizon.

### Total response time (s)

| Input | Output | Horizon | llama P | llama D | Speedup vs best llama.cpp |
|---:|---:|---:|---:|---:|---:|
| 125 | 128 | 1.491 | 3.131 | 2.791 | 1.87× |
| 749 | 128 | 1.781 | 3.276 | 3.103 | 1.74× |
| 4096 | 128 | 2.301 | 4.195 | 4.599 | 1.82× |
| 16384 | 128 | 4.710 | 7.773 | 10.525 | 1.65× |
| 32000 | 128 | 8.598 | 13.144 | 18.989 | 1.53× |
| 4096 | 512 | 6.006 | 13.256 | 12.533 | 2.09× |
| 32000 | 512 | 12.822 | 22.570 | 27.293 | 1.76× |

### Time to first token (s)

| Input | Output | Horizon | llama P | llama D | Speedup vs best llama.cpp |
|---:|---:|---:|---:|---:|---:|
| 125 | 128 | 0.372 | 0.280 | 0.255 | 0.68× |
| 749 | 128 | 0.468 | 0.382 | 0.511 | 0.82× |
| 4096 | 128 | 0.967 | 1.203 | 1.982 | 1.24× |
| 16384 | 128 | 3.323 | 4.705 | 7.835 | 1.42× |
| 32000 | 128 | 7.087 | 10.010 | 16.155 | 1.41× |
| 4096 | 512 | 0.967 | 1.215 | 1.996 | 1.26× |
| 32000 | 512 | 7.072 | 9.990 | 16.093 | 1.41× |

### Decode after the first token (tok/s)

| Input | Output | Horizon | llama P | llama D | Speedup vs best llama.cpp |
|---:|---:|---:|---:|---:|---:|
| 125 | 128 | 112.48 | 44.60 | 50.08 | 2.25× |
| 749 | 128 | 96.71 | 43.86 | 48.88 | 1.98× |
| 4096 | 128 | 95.09 | 42.38 | 48.49 | 1.96× |
| 16384 | 128 | 91.53 | 41.51 | 47.25 | 1.94× |
| 32000 | 128 | 84.39 | 40.55 | 45.54 | 1.85× |
| 4096 | 512 | 101.41 | 42.44 | 48.55 | 2.09× |
| 32000 | 512 | 88.87 | 40.63 | 45.96 | 1.93× |

## Distribution by request

Median [Q1–Q3] with linear interpolation. Two warmups per cell excluded. S counts cache slots per layer. Free memory is the sampled board minimum per request. Non-local usage is the process reading at completion from DXGI (Horizon) or PDH (server). It includes mapped memory. The absolute values do not quantify paging.

| Input | Output | Engine | N | Total s | TTFT s | Decode tok/s | S | Free min MiB | Non-local end MiB |
|---:|---:|:---|---:|---:|---:|---:|---:|---:|---:|
| 125 | 128 | Horizon | 10 | 1.491 [1.490–1.521] | 0.372 [0.357–0.378] | 112.48 [110.96–115.88] | 58.0 [58.0–58.0] | 1129.1 [1129.1–1129.1] | 14558.0 [14558.0–14558.0] |
| 125 | 128 | llama P | 10 | 3.131 [3.120–3.133] | 0.280 [0.279–0.283] | 44.60 [44.52–44.69] | — | 1949.1 [1949.1–1949.1] | 10120.0 [10120.0–10120.0] |
| 125 | 128 | llama D | 10 | 2.791 [2.766–2.822] | 0.255 [0.251–0.256] | 50.08 [49.53–50.57] | — | 767.1 [767.1–767.1] | 8130.0 [8130.0–8130.0] |
| 749 | 128 | Horizon | 10 | 1.781 [1.741–1.806] | 0.468 [0.467–0.470] | 96.71 [95.08–100.02] | 58.0 [58.0–58.0] | 1129.1 [1129.1–1129.1] | 14558.0 [14558.0–14558.0] |
| 749 | 128 | llama P | 10 | 3.276 [3.272–3.280] | 0.382 [0.379–0.386] | 43.86 [43.85–43.96] | — | 1949.1 [1949.1–1949.1] | 10120.0 [10120.0–10120.0] |
| 749 | 128 | llama D | 10 | 3.103 [3.096–3.125] | 0.511 [0.507–0.514] | 48.88 [48.60–49.11] | — | 767.1 [767.1–767.1] | 8130.0 [8130.0–8130.0] |
| 4096 | 128 | Horizon | 10 | 2.301 [2.259–2.322] | 0.967 [0.965–0.969] | 95.09 [93.60–98.53] | 58.0 [58.0–58.0] | 1129.1 [1129.1–1129.1] | 14558.0 [14558.0–14558.0] |
| 4096 | 128 | llama P | 10 | 4.195 [4.188–4.214] | 1.203 [1.196–1.210] | 42.38 [42.34–42.49] | — | 1949.1 [1949.1–1949.1] | 10120.0 [10120.0–10120.0] |
| 4096 | 128 | llama D | 10 | 4.599 [4.582–4.648] | 1.982 [1.966–1.988] | 48.49 [47.91–48.76] | — | 767.1 [767.1–767.1] | 8130.0 [8130.0–8130.0] |
| 16384 | 128 | Horizon | 10 | 4.710 [4.686–4.736] | 3.323 [3.318–3.326] | 91.53 [89.27–93.27] | 58.0 [58.0–58.0] | 1129.1 [1129.1–1129.1] | 14558.0 [14558.0–14558.0] |
| 16384 | 128 | llama P | 10 | 7.773 [7.757–7.796] | 4.705 [4.697–4.743] | 41.51 [41.43–41.57] | — | 1949.1 [1949.1–1949.1] | 10120.0 [10120.0–10120.0] |
| 16384 | 128 | llama D | 10 | 10.525 [10.488–10.568] | 7.835 [7.782–7.847] | 47.25 [46.42–47.32] | — | 767.1 [767.1–767.1] | 8130.0 [8130.0–8130.0] |
| 32000 | 128 | Horizon | 10 | 8.598 [8.559–8.621] | 7.087 [7.083–7.095] | 84.39 [82.86–86.02] | 58.0 [58.0–58.0] | 1129.1 [1129.1–1129.1] | 14558.0 [14558.0–14558.0] |
| 32000 | 128 | llama P | 10 | 13.144 [13.129–13.178] | 10.010 [9.986–10.042] | 40.55 [40.44–40.62] | — | 1949.1 [1949.1–1949.1] | 10120.0 [10120.0–10120.0] |
| 32000 | 128 | llama D | 10 | 18.989 [18.885–19.079] | 16.155 [16.097–16.285] | 45.54 [45.11–46.03] | — | 767.1 [767.1–767.1] | 8130.0 [8130.0–8130.0] |
| 4096 | 512 | Horizon | 5 | 6.006 [5.998–6.112] | 0.967 [0.967–0.968] | 101.41 [99.27–101.61] | 58.0 [58.0–58.0] | 1129.1 [1129.1–1129.1] | 14558.0 [14558.0–14558.0] |
| 4096 | 512 | llama P | 5 | 13.256 [13.250–13.257] | 1.215 [1.207–1.216] | 42.44 [42.43–42.46] | — | 1949.1 [1949.1–1949.1] | 10120.0 [10120.0–10120.0] |
| 4096 | 512 | llama D | 5 | 12.533 [12.473–12.685] | 1.996 [1.977–2.008] | 48.55 [47.91–48.77] | — | 767.1 [767.1–767.1] | 8130.0 [8130.0–8130.0] |
| 32000 | 512 | Horizon | 5 | 12.822 [12.819–13.064] | 7.072 [7.069–7.093] | 88.87 [85.25–89.22] | 58.0 [58.0–58.0] | 1129.1 [1129.1–1129.1] | 14558.0 [14558.0–14558.0] |
| 32000 | 512 | llama P | 5 | 22.570 [22.558–22.571] | 9.990 [9.985–9.995] | 40.63 [40.60–40.66] | — | 1949.1 [1949.1–1949.1] | 10120.0 [10120.0–10120.0] |
| 32000 | 512 | llama D | 5 | 27.293 [27.151–27.555] | 16.093 [16.077–16.298] | 45.96 [45.62–46.14] | — | 767.1 [767.1–767.1] | 8130.0 [8130.0–8130.0] |

## Paired total time

Mean paired difference [95% percentile interval], 20,000 prompt resamples with replacement, NumPy default_rng(421337). Negative favors Horizon. Intervals describe variation over these synthetic inputs on this host. Related variants share records. The five-pair sample is exploratory.

| Input | Output | Horizon − llama P (s) | Horizon − llama D (s) |
|---:|---:|---:|---:|
| 125 | 128 | -1.637 [-1.662, -1.614] | -1.300 [-1.325, -1.272] |
| 749 | 128 | -1.501 [-1.523, -1.479] | -1.328 [-1.355, -1.299] |
| 4096 | 128 | -1.908 [-1.928, -1.889] | -2.320 [-2.346, -2.297] |
| 16384 | 128 | -3.067 [-3.084, -3.050] | -5.836 [-5.907, -5.773] |
| 32000 | 128 | -4.565 [-4.586, -4.543] | -10.399 [-10.476, -10.327] |
| 4096 | 512 | -7.213 [-7.277, -7.142] | -6.549 [-6.714, -6.399] |
| 32000 | 512 | -9.653 [-9.758, -9.537] | -14.392 [-14.577, -14.217] |

## Startup and memory

Fresh Horizon process to first visible token (s), in order, 26.218, 26.186, 26.213. Includes interpreter, verification, load and warmup. File cache state UNKNOWN.

| Engine | Peak working set GiB | Lowest sampled free MiB | Load s by block | Health s by block |
|:---|---:|---:|:---|:---|
| Horizon | 16.07 | 1129.12 | — | — |
| llama P | 11.05 | 1949.12 | 4.822, 4.596 | 5.585, 6.758 |
| llama D | 9.10 | 767.12 | 4.491, 4.483 | 5.073, 5.105 |

Peak working set and minimum include warmups. Peak includes fresh starts for Horizon. Server load uses its loading-model to model-loaded log timestamps. Health measures launch to the first successful poll. Neither measures first output.

- Horizon had 0 requests outside the memory policy.
- llama P had 0 readings above the first response of each process and 0 requests below the comparator floor of 300 MiB.
- llama D had 0 readings above the first response of each process and 0 requests below the comparator floor of 300 MiB.

Measured at 2026-12-21T06:50:42.669912+00:00 on NVIDIA GeForce RTX 5070, driver 610.88. See the manifest for build identities and the README for timing boundaries.
