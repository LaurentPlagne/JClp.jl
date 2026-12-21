# Benchmarks (vs C++ COIN-OR Clp)

Automated head-to-head benchmarks comparing pure-Julia **JClp.jl** against C++ **COIN-OR Clp** (`Clp_jll`), excluding MPS file I/O and taking the best warmed-up solve time per instance.

## Latest Multi-Architecture Summary

| Architecture | Mode | Suite | JClp (ms) | C++ Clp (ms) | Ratio (`JClp / Clp`) | GeoMean (`>=5ms`) | KKT Pass | Warm-Start Alloc | CPU / Julia |
|---|---|---|---:|---:|---:|---:|---:|---:|---|
| **macOS Apple Silicon** | `initial_solve!` (presolve) | fast (16) | **7,874.6** | 10,740.3 | **0.73× (1.36× faster)** | 0.78× | 16 / 16 | 0 B | Apple M1 Max / Julia 1.13.2 |
| **macOS Apple Silicon** | `dual!` (no presolve) | fast (16) | **11,722.9** | 19,517.0 | **0.60× (1.67× faster)** | 0.61× | 16 / 16 | 0 B | — |

## Historical Ratio Evolution

![Initial Solve Evolution](assets/benchmark_evolution_initial.svg)

![Dual Simplex Evolution](assets/benchmark_evolution_dual.svg)

## Representative Netlib Instance Breakdown

### Representative Netlib Instances — `initial_solve!` (Presolve ON)

| Instance | Size (`m × n`) | macOS Apple Silicon JClp (ms) | macOS Apple Silicon Clp (ms) | macOS Apple Silicon Ratio | macOS Apple Silicon Iters |
|---|---:|---:|---:|---:|---:|
| `czprob` | 929 × 3,523 | **4.6** | 6.3 | **0.73×** | 379 |
| `stocfor2` | 2,157 × 2,031 | **9.9** | 12.9 | **0.77×** | 619 |
| `perold` | 625 × 1,376 | **35.2** | 60.9 | **0.58×** | 1,109 |
| `25fv47` | 821 × 1,571 | **63.6** | 93.6 | **0.68×** | 1,928 |
| `degen3` | 1,503 × 1,818 | **70.7** | 106.4 | **0.66×** | 1,513 |
| `d2q06c` | 2,171 × 5,167 | **391.1** | 587.4 | **0.67×** | 4,777 |
| `fit2p` | 3,000 × 13,525 | **590.5** | 1,073.0 | **0.55×** | 5,994 |
| `pilot` | 1,441 × 3,652 | **484.6** | 677.3 | **0.72×** | 3,865 |
| `greenbea` | 2,392 × 5,405 | **173.7** | 123.7 | **1.40×** | 3,864 |
| `greenbeb` | 2,392 × 5,405 | **239.7** | 215.5 | **1.11×** | 4,554 |
| `pilot4` | 410 × 1,000 | **25.2** | 22.2 | **1.13×** | 1,110 |
| `fit1p` | 627 × 1,677 | **15.0** | 18.4 | **0.81×** | 779 |
| `grow15` | 300 × 645 | **14.6** | 10.6 | **1.37×** | 529 |
| `maros-r7` | 3,136 × 9,408 | **282.0** | 735.8 | **0.38×** | 2,423 |
| `pilot87` | 2,030 × 4,883 | **2,038.2** | 2,919.1 | **0.70×** | 8,342 |
| `dfl001` | 6,071 × 12,230 | **3,436.0** | 4,077.2 | **0.84×** | 19,884 |

### Representative Netlib Instances — `dual!` (Presolve OFF)

| Instance | Size (`m × n`) | macOS Apple Silicon JClp (ms) | macOS Apple Silicon Clp (ms) | macOS Apple Silicon Ratio | macOS Apple Silicon Iters |
|---|---:|---:|---:|---:|---:|
| `czprob` | 929 × 3,523 | **18.3** | 20.5 | **0.89×** | 846 |
| `stocfor2` | 2,157 × 2,031 | **13.0** | 52.3 | **0.25×** | 629 |
| `perold` | 625 × 1,376 | **33.0** | 60.6 | **0.55×** | 999 |
| `25fv47` | 821 × 1,571 | **81.5** | 107.2 | **0.76×** | 2,255 |
| `degen3` | 1,503 × 1,818 | **75.1** | 259.0 | **0.29×** | 1,329 |
| `d2q06c` | 2,171 × 5,167 | **499.4** | 977.3 | **0.51×** | 5,000 |
| `fit2p` | 3,000 × 13,525 | **601.3** | 1,130.2 | **0.53×** | 5,994 |
| `pilot` | 1,441 × 3,652 | **605.8** | 1,233.2 | **0.49×** | 4,478 |
| `greenbea` | 2,392 × 5,405 | **397.5** | 744.6 | **0.53×** | 5,211 |
| `greenbeb` | 2,392 × 5,405 | **489.9** | 548.2 | **0.89×** | 6,164 |
| `pilot4` | 410 × 1,000 | **28.4** | 19.9 | **1.43×** | 1,183 |
| `fit1p` | 627 × 1,677 | **15.2** | 18.7 | **0.81×** | 779 |
| `grow15` | 300 × 645 | **18.3** | 5.6 | **3.24×** | 673 |
| `maros-r7` | 3,136 × 9,408 | **288.0** | 3,991.0 | **0.07×** | 2,415 |
| `pilot87` | 2,030 × 4,883 | **2,281.2** | 2,459.1 | **0.93×** | 9,278 |
| `dfl001` | 6,071 × 12,230 | **6,276.9** | 7,889.4 | **0.80×** | 22,731 |

## Commit History (Latest 30 Commits)

| Commit | Date | Architecture | Suite | `initial_solve!` Ratio (JClp / Clp ms) | `dual!` Ratio (JClp / Clp ms) | KKT | Warm-Start Alloc |
|---|---|---|---|---|---|---|---|
| `f332a3a` | 2026-12-21 | macOS Apple Silicon | fast (16) | **0.73×** (7,874.6 / 10,740.3) | **0.60×** (11,722.9 / 19,517.0) | 16/16 | 0 B |
