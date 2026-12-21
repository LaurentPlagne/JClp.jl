# JClp.jl

![Lifecycle](https://img.shields.io/badge/lifecycle-experimental-orange.svg)
![Julia](https://img.shields.io/badge/Julia-1.10%2B-9558B2.svg)
![License](https://img.shields.io/badge/license-MIT-blue.svg)

**JClp.jl** is a pure-Julia, zero-dependency Linear Programming (LP) solver implementing the Dual and Primal Revised Simplex algorithms, LP Presolve/Postsolve, and Forrest-Tomlin Sparse LU factorization, inspired by [COIN-OR Clp](https://github.com/coin-or/Clp).

## Highlights

- **Pure, idiomatic 1-based Julia**: zero `unsafe_load`/`unsafe_store!`, zero runtime package dependencies (`[deps]` is empty in `Project.toml`).
- **Allocation-free simplex core**: zero dynamic dispatch and zero per-iteration heap allocations in the simplex loop (`0.0 ms` GC across Netlib benchmarks).
- **Full LP pipeline**:
  - Fixed- and free-format `.mps` reader (`MpsReader.jl`)
  - Flat-pool LP Presolve & exact primal/dual Postsolve (`Presolve.jl`: fixed/empty columns, row/column singletons, forcing/redundant rows, parallel/duplicate rows, sign-definite dual fixing, primal bound tightening with 1-for-1 dual postsolve & warm-start KKT polish, zero-cost slack singletons, doubletons, length-2/3 implied-free substitutions)
  - Dual Simplex with fused `SpMV-T` ratio test, Steepest-Edge row pricing, and zero-allocation triangular `crash_basis!` (`DualLoop.jl`, `DualRowPivot.jl`, `SimplexDual.jl`, `SimplexModel.jl`)
  - Primal Simplex with Steepest-Edge / Devex column pricing and piecewise-linear Phase-I cost (`PrimalLoop.jl`, `PrimalColumnPivot.jl`, `NonLinearCost.jl`, `SimplexPrimal.jl`)
  - Markowitz Sparse LU factorization with Forrest-Tomlin updates, adaptive-bailout hypersparse Gilbert-Peierls FTRAN/BTRAN, and cache-blocked `8×4` pure-Julia dense LU (`src/coinutils/SparseLU/`)
  - Zero-dependency `MathOptInterface` extension (`ext/JClpMOIExt.jl`) with in-place bound, RHS, coefficient, and objective updates routed directly into `reoptimize!` + `BasisCache`
- **Verified parity**: 9,167 unit & KKT fuzz tests and full Sample + Netlib LP benchmark parity against C++ Clp (all 116 Sample + Netlib models solved in **8.35 s vs 13.85 s** for C++ Clp `-O3 -DNDEBUG` — **1.66× faster** with presolve, **1.73× faster** in standalone `dual!`, and **111 / 111** optimal models passing full KKT check at `1e-6`).

## Installation

```julia
using Pkg
Pkg.add(url = "https://github.com/LaurentPlagne/JClp.jl")
```

## Quick Start

```julia
using JClp

m = JClp.ClpSimplexModel()
JClp.read_mps!(m, "path/to/problem.mps")

# Presolve + Dual Simplex + Postsolve (recommended)
status = JClp.initial_solve!(m; max_iterations = 200_000)

println("Status:     ", status)               # 0 = OPTIMAL, 1 = PRIMAL_INFEASIBLE, 2 = DUAL_INFEASIBLE
println("Iterations: ", m.number_iterations)
println("Objective:  ", m.objective_value)
```

You can also invoke the Dual or Primal simplex drivers directly (without presolve):

```julia
status = JClp.dual!(m; max_iterations = 200_000)
status = JClp.primal!(m; max_iterations = 200_000)
```

## Repeated solves

For a sequence of changes to bounds or objective coefficients on the same model,
`reoptimize!` accepts the caller's existing warm-start flag. Its three
experimental options can be enabled independently. With their defaults it calls
`dual!` with the supplied flag.

```julia
cache = JClp.BasisCache()   # create once per persistent model
options = (; cold_presolve=true, defer_warm_perturbation=true, basis_cache=cache)

status = JClp.reoptimize!(m; warm_start=false, options...)
# Apply the next point's bounds, RHS and objective coefficients to m.
status = JClp.reoptimize!(m; warm_start=(status == JClp.CLP_STATUS_OPTIMAL), options...)
```

| Option | Default | Effect |
| --- | --- | --- |
| `cold_presolve` | `false` | Uses `initial_solve!` for cold starts, including restarts after a failed solve. |
| `defer_warm_perturbation` | `false` | Starts a warm dual solve on the original costs in automatic mode. The existing stall and degeneracy triggers can still perturb later. |
| `basis_cache` | `nothing` | Remembers four optimal bases across bound, RHS, and objective changes. Scores their saved primal activities against the new bounds and refactorizes if it selects an older basis (`0` bytes allocated on hit and miss). |

For an A/B run, replay the same updates and scenario resets with all options at
their defaults, then enable one at a time. Record total solve time, the iterations
reported by each call, status and objective. Include infeasible points and cold
restarts in the totals. When downstream calculations use dual prices, compare
their outputs as well.

<!-- BENCHMARKS:START -->
## Representative Benchmarks (vs C++ Clp)

Measured head-to-head against C++ COIN-OR Clp (`Clp_jll`, warmed up, excluding MPS I/O; see [full historical charts & multi-architecture report](docs/src/benchmarks.md)):

### Multi-Architecture Summary

| Architecture | Mode | Suite | `JClp.jl` (ms) | C++ Clp (ms) | Ratio (`JClp / Clp`) | KKT Pass | Warm-Start Alloc |
|---|---|---|---:|---:|---:|---:|---:|
| **macOS Apple Silicon** | `initial_solve!` (presolve) | full (91) | **11,404.9** | 15,511.7 | **0.74× (1.36× faster)** | 91 / 91 | 0 B |
| **macOS Apple Silicon** | `dual!` (no presolve) | full (91) | **15,939.3** | 25,325.5 | **0.63× (1.59× faster)** | 91 / 91 | 0 B |
| **Linux x86_64** | `initial_solve!` (presolve) | full (91) | **11,500.3** | 13,565.5 | **0.85× (1.18× faster)** | 91 / 91 | 0 B |
| **Linux x86_64** | `dual!` (no presolve) | full (91) | **14,001.1** | 22,331.1 | **0.63× (1.59× faster)** | 91 / 91 | 0 B |
| **Linux ARM64** | `initial_solve!` (presolve) | full (91) | **9,561.3** | 14,238.0 | **0.67× (1.49× faster)** | 91 / 91 | 0 B |
| **Linux ARM64** | `dual!` (no presolve) | full (91) | **13,893.7** | 19,783.1 | **0.70× (1.42× faster)** | 91 / 91 | 0 B |
| **Windows x86_64** | `initial_solve!` (presolve) | full (91) | **10,795.7** | 12,894.2 | **0.84× (1.19× faster)** | 91 / 91 | 0 B |
| **Windows x86_64** | `dual!` (no presolve) | full (91) | **13,435.4** | 20,766.4 | **0.65× (1.55× faster)** | 91 / 91 | 0 B |

### Representative Instances (macOS Apple Silicon, Apple M1 (Virtual), Julia 1.13.5, `initial_solve!`)

| Instance | Size (`m × n`) | `JClp.jl` (ms) | C++ Clp (ms) | Ratio (`JClp / Clp`) | `JClp` Iters |
|---|---:|---:|---:|---:|---:|
| `czprob` | 929 × 3,523 | **5.5** | 7.2 | **0.76×** | 379 |
| `stocfor2` | 2,157 × 2,031 | **14.7** | 16.2 | **0.91×** | 619 |
| `perold` | 625 × 1,376 | **38.9** | 75.9 | **0.51×** | 1,109 |
| `25fv47` | 821 × 1,571 | **81.8** | 139.2 | **0.59×** | 1,928 |
| `degen3` | 1,503 × 1,818 | **99.8** | 138.9 | **0.72×** | 1,513 |
| `d2q06c` | 2,171 × 5,167 | **573.6** | 728.8 | **0.79×** | 4,777 |
| `fit2p` | 3,000 × 13,525 | **712.5** | 1,341.1 | **0.53×** | 5,994 |
| `pilot` | 1,441 × 3,652 | **599.6** | 830.9 | **0.72×** | 3,865 |
| `greenbea` | 2,392 × 5,405 | **214.2** | 153.1 | **1.40×** | 3,864 |
| `greenbeb` | 2,392 × 5,405 | **338.8** | 299.5 | **1.13×** | 4,554 |
| `pilot4` | 410 × 1,000 | **27.3** | 24.5 | **1.11×** | 1,110 |
| `fit1p` | 627 × 1,677 | **17.8** | 28.7 | **0.62×** | 779 |
| `grow15` | 300 × 645 | **15.7** | 12.2 | **1.29×** | 529 |
| `maros-r7` | 3,136 × 9,408 | **421.3** | 1,061.5 | **0.40×** | 2,423 |
| `pilot87` | 2,030 × 4,883 | **2,647.9** | 3,321.9 | **0.80×** | 8,342 |
| `dfl001` | 6,071 × 12,230 | **4,877.8** | 5,757.6 | **0.85×** | 19,884 |
| **Suite (full, 91 models, `initial_solve!`)** | — | **11,404.9** | 15,511.7 | **0.74× (1.36× faster)** | **87,430** |
| **Suite (full, 91 models, `dual!` no presolve)** | — | **15,939.3** | 25,325.5 | **0.63× (1.59× faster)** | **102,058** |

See [docs/src/benchmarks.md](docs/src/benchmarks.md) for full Netlib breakdowns, multi-architecture details, and commit-by-commit SVG evolution charts.
<!-- BENCHMARKS:END -->

## Architecture

```text
src/
├── JClp.jl                        # Module entry point
├── coinutils/SparseLU/            # Markowitz Sparse LU, adaptive hypersparse FTRAN/BTRAN, blocked dense LU
│   ├── SparseLU.jl
│   ├── types.jl
│   ├── factor.jl
│   ├── ftran.jl
│   ├── btran.jl
│   └── update.jl
└── clp/                           # Pure-Julia Simplex, Presolve & Reoptimization engine
    ├── PackedMatrix.jl            # CSC/CSR sparse matrix & fused transpose-times kernels
    ├── Factorization.jl           # Basis factorization wrapper
    ├── DualRowPivot.jl            # Dual steepest-edge pricing
    ├── PrimalColumnPivot.jl       # Primal steepest-edge / Devex pricing
    ├── NonLinearCost.jl           # Phase-I piecewise-linear infeasibility cost
    ├── SimplexBase.jl             # Basis housekeeping, tolerances, solution checks
    ├── SimplexDual.jl             # Dual ratio test & reduced-cost updates
    ├── SimplexPrimal.jl           # Primal ratio test & bound flips
    ├── SimplexProgress.jl         # Anti-cycling / progress tracking
    ├── DualLoop.jl                # Dual simplex inner loop
    ├── PrimalLoop.jl              # Primal simplex inner loop
    ├── MpsReader.jl               # Fixed/free-format MPS parser
    ├── SimplexModel.jl            # Model container, scaling, rim setup, crash_basis!
    ├── SimplexSolve.jl            # Top-level dual! / primal! drivers
    ├── Presolve.jl                # Flat-pool LP presolve, postsolve & initial_solve!
    └── Reoptimization.jl          # 0-alloc BasisCache & warm-start reoptimize!
ext/
└── JClpMOIExt.jl                  # Zero-dep MathOptInterface wrapper with in-place warm-start updates
```

## Running Tests

```julia
using Pkg
Pkg.test("JClp")
```

## Acknowledgements & License

JClp.jl is inspired by the algorithms and design of [COIN-OR Clp](https://github.com/coin-or/Clp) and [CoinUtils](https://github.com/coin-or/CoinUtils).

Licensed under the [MIT License](LICENSE.md) — Copyright (c) 2026 Laurent Plagne.
