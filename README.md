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

## Representative Benchmarks (vs C++ Clp)

Measured head-to-head on Apple Silicon (Julia 1.13.2 vs C++ COIN-OR Clp `-O3 -DNDEBUG`, `initial_solve!` with presolve enabled, warmed up, `0.0 ms` GC, `111/111` optimal models passing `1e-6` KKT):

| Instance | Size (`m × n`) | `JClp.jl` (ms) | C++ Clp (ms) | Ratio (`JClp / Clp`) | `JClp` Iters |
|---|---:|---:|---:|---:|---:|
| `czprob` | 929 × 3,523 | **4.7** | 6.6 | **0.72×** | 379 |
| `stocfor2` | 2,157 × 2,031 | **10.3** | 12.4 | **0.83×** | 619 |
| `perold` | 625 × 1,376 | **34.6** | 96.1 | **0.36×** | 1,062 |
| `25fv47` | 821 × 1,571 | **65.6** | 107.3 | **0.61×** | 1,928 |
| `degen3` | 1,503 × 1,818 | **70.7** | 99.4 | **0.71×** | 1,513 |
| `d2q06c` | 2,171 × 5,167 | **399.6** | 576.5 | **0.69×** | 4,777 |
| `fit2p` | 3,000 × 13,525 | **594.8** | 1,191.4 | **0.50×** | 5,994 |
| `maros-r7` | 3,136 × 9,408 | **291.7** | 1,475.0 | **0.20×** | 2,423 |
| `pilot87` | 2,030 × 4,883 | **2,029.6** | 3,408.1 | **0.60×** | 8,342 |
| `dfl001` | 6,071 × 12,230 | **3,417.0** | 4,346.5 | **0.79×** | 19,884 |
| **Suite (116 models, `initial_solve!`)** | — | **8,349.1** | 13,853.4 | **0.60× (1.66× faster)** | **88,793** |
| **Suite (116 models, `dual!` no presolve)** | — | **11,930.0** | 20,643.6 | **0.58× (1.73× faster)** | **104,038** |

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
