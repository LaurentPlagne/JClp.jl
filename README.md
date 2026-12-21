# JClp.jl

![Lifecycle](https://img.shields.io/badge/lifecycle-experimental-orange.svg)
![Julia](https://img.shields.io/badge/Julia-1.10%2B-9558B2.svg)
![License](https://img.shields.io/badge/license-MIT-blue.svg)

**JClp.jl** is a pure-Julia, zero-dependency Linear Programming (LP) solver implementing the Dual and Primal Revised Simplex algorithms, LP Presolve/Postsolve, and Forrest-Tomlin Sparse LU factorization. It originates from an **LLM-assisted translation and re-engineering** of core components of [COIN-OR Clp](https://github.com/coin-or/Clp) and [CoinUtils](https://github.com/coin-or/CoinUtils), combined with targeted algorithmic and Julia-specific performance adaptations verified against C++ Clp.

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

For a sequence of changes to bounds, objective coefficients, or matrix entries on the same model,
`reoptimize!` accepts the caller's existing warm-start flag, and cold starts (`warm_start=false`) are
strictly history-independent (`0` bytes allocated on repeat cold or warm solves):

```julia
cache = JClp.BasisCache()   # create once per persistent model (1 per thread)
options = (; cold_presolve=false, defer_warm_perturbation=true, basis_cache=cache)

status = JClp.reoptimize!(m; warm_start=false, options...)

# In-place 0-byte updates to bounds, RHS, objective, and matrix coefficients:
JClp.set_col_bounds!(m, 1, 0.0, 10.0)
JClp.set_row_bounds!(m, 1, -Inf, 6.0)
JClp.set_obj_coeff!(m, 1, 1.5)
JClp.set_coefficient!(m, 1, 1, 3.0)   # 0 B in-place if (row, col) exists, or inserts into CSC

status = JClp.reoptimize!(m; warm_start=(status == JClp.CLP_STATUS_OPTIMAL), options...)

# Optional explicit 0-byte scenario reset (preserves pre-allocated capacities):
JClp.reset_model!(m)
JClp.reset_cache!(cache)
```

| Option | Default | Effect |
| --- | --- | --- |
| `cold_presolve` | `false` | Uses `initial_solve!` for cold starts, including restarts after a failed solve. |
| `defer_warm_perturbation` | `false` | Starts a warm dual solve on the original costs in automatic mode. The existing stall and degeneracy triggers can still perturb later. |
| `basis_cache` | `nothing` | Remembers four optimal bases across bound, RHS, and objective changes. Scores their saved primal activities against the new bounds and refactorizes if it selects an older basis (`0` bytes allocated on hit, miss, and pool reset). |
| `crash` | `false` | Starts cold unpresolved `dual!` from `all_slack_basis!` (matching C++ `Clp_dual` dual trajectories); pass `crash=true` to use `crash_basis!`. |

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
| **macOS Apple Silicon** | `initial_solve!` (presolve) | full (91) | **12,962.6** | 17,741.0 | **0.73× (1.37× faster)** | 91 / 91 | 0 B |
| **macOS Apple Silicon** | `dual!` (no presolve) | full (91) | **18,724.4** | 30,261.5 | **0.62× (1.62× faster)** | 91 / 91 | 0 B |
| **Linux x86_64** | `initial_solve!` (presolve) | full (91) | **10,340.6** | 12,544.2 | **0.82× (1.21× faster)** | 91 / 91 | 0 B |
| **Linux x86_64** | `dual!` (no presolve) | full (91) | **13,789.4** | 20,664.0 | **0.67× (1.50× faster)** | 91 / 91 | 0 B |
| **Linux ARM64** | `initial_solve!` (presolve) | full (91) | **9,396.5** | 13,996.5 | **0.67× (1.49× faster)** | 91 / 91 | 0 B |
| **Linux ARM64** | `dual!` (no presolve) | full (91) | **13,632.6** | 19,390.6 | **0.70× (1.42× faster)** | 91 / 91 | 0 B |
| **Windows x86_64** | `initial_solve!` (presolve) | full (91) | **10,110.8** | 12,371.1 | **0.82× (1.22× faster)** | 91 / 91 | 0 B |
| **Windows x86_64** | `dual!` (no presolve) | full (91) | **13,674.2** | 20,437.8 | **0.67× (1.49× faster)** | 91 / 91 | 0 B |

### Representative Instances (macOS Apple Silicon, Apple M1 (Virtual), Julia 1.13.5, `initial_solve!`)

| Instance | Size (`m × n`) | `JClp.jl` (ms) | C++ Clp (ms) | Ratio (`JClp / Clp`) | `JClp` Iters |
|---|---:|---:|---:|---:|---:|
| `czprob` | 929 × 3,523 | **5.8** | 7.8 | **0.75×** | 379 |
| `stocfor2` | 2,157 × 2,031 | **11.6** | 15.7 | **0.74×** | 619 |
| `perold` | 625 × 1,376 | **50.0** | 90.3 | **0.55×** | 1,109 |
| `25fv47` | 821 × 1,571 | **98.4** | 163.8 | **0.60×** | 1,928 |
| `degen3` | 1,503 × 1,818 | **119.4** | 162.6 | **0.73×** | 1,513 |
| `d2q06c` | 2,171 × 5,167 | **626.4** | 913.6 | **0.69×** | 4,777 |
| `fit2p` | 3,000 × 13,525 | **894.1** | 1,599.5 | **0.56×** | 5,994 |
| `pilot` | 1,441 × 3,652 | **822.1** | 997.5 | **0.82×** | 3,865 |
| `greenbea` | 2,392 × 5,405 | **318.1** | 133.0 | **2.39×** | 3,864 |
| `greenbeb` | 2,392 × 5,405 | **382.1** | 369.1 | **1.04×** | 4,554 |
| `pilot4` | 410 × 1,000 | **48.7** | 44.3 | **1.10×** | 1,110 |
| `fit1p` | 627 × 1,677 | **20.8** | 27.2 | **0.77×** | 779 |
| `grow15` | 300 × 645 | **14.7** | 11.5 | **1.28×** | 529 |
| `maros-r7` | 3,136 × 9,408 | **438.1** | 1,194.7 | **0.37×** | 2,423 |
| `pilot87` | 2,030 × 4,883 | **3,268.2** | 3,835.2 | **0.85×** | 8,342 |
| `dfl001` | 6,071 × 12,230 | **5,159.4** | 6,227.8 | **0.83×** | 19,884 |
| **Suite (full, 91 models, `initial_solve!`)** | — | **12,962.6** | 17,741.0 | **0.73× (1.37× faster)** | **87,430** |
| **Suite (full, 91 models, `dual!` no presolve)** | — | **18,724.4** | 30,261.5 | **0.62× (1.62× faster)** | **102,058** |

See [docs/src/benchmarks.md](docs/src/benchmarks.md) for full Netlib breakdowns, multi-architecture details, and commit-by-commit SVG evolution charts.
<!-- BENCHMARKS:END -->

## Origin, Design Changes & Differences vs COIN-OR Clp

### 1. LLM-Assisted Translation & Verification Methodology
`JClp.jl` was built through an **extensive LLM-assisted translation and optimization workflow**:
- Core simplex, pricing, ratio-test, matrix, and sparse LU modules were ported from C++ COIN-OR Clp / CoinUtils with Clang AST-guided structural mapping (`tools/ast_graph/`).
- Every translated kernel and subsequent optimization was validated incrementally against C++ Clp using differential unit tests, a universal primal/dual KKT checker (`‖rc - (c - A'y)‖_∞ ≤ 1e-6`), warm-start KKT fuzzing (9,167 tests total), and continuous multi-architecture Netlib CI benchmarks.

### 2. Principal Implementation Changes (C++ → Pure Julia)
- **0-based (C++) → 1-based idiomatic indexing (Julia):** All row/column indices, CSC/CSR start pointers, pivot vectors, Markowitz LU permutations, Forrest-Tomlin eta records, and sentinels (`-1` → `0`) were converted to native 1-based Julia indexing (no `OffsetArrays` or `-1` runtime shims).
- **Zero raw pointers, zero FFI, zero runtime dependencies:** C++ pointer arithmetic, `unsafe_load`/`unsafe_store!`, `ccall`, and external `BLAS`/`LAPACK` dependencies were completely eliminated (`[deps]` in `Project.toml` is empty; `MathOptInterface` is a zero-cost `weakdep`).
- **Allocation-free, `--trim=safe`-compatible hot paths:** Dynamic C++ buffers were replaced by pre-allocated, type-stable flat Julia arrays (`ClpSimplexModel`, `SparseLU`, flat CSR/CSC pools in `_PresolveWork`), achieving strictly `0` bytes allocated per warm-start solve and `0.0 ms` GC in the simplex loop.
- **User-sense dual sign convention:** `delete_rim!` and `postsolve!` return `dual_row_sol` and `reduced_cost` directly signed according to `obj_sense` (matching C++ Clp's `dualRowSolution()` / `reducedCost()` and satisfying `reduced_cost ≈ objective - A' * dual_row_sol` directly in both `:min` and `:max`).

### 3. Algorithmic Differences Introduced vs COIN-OR Clp
While `JClp.jl` follows Clp's Revised Simplex and Markowitz/Forrest-Tomlin architecture, several components diverge from upstream C++ Clp:
- **Pure-Julia cache-blocked dense trailing LU (`SparseLU/types.jl`):** Instead of calling external LAPACK `dgetrf`/`dgetrs` on the dense trailing Markowitz block (`ndense > 40`), `JClp.jl` uses a pure-Julia right-looking L1-blocked LU (`NB = 32`, `MC = 128`, `NC = 64`) with an `8×4` register-tiled micro-kernel and an 8-way unrolled transpose solve (`lu_lapack_dgetrs!('T')`).
- **Adaptive-bailout hypersparse FTRAN/BTRAN (`SparseLU/factor.jl`, `ftran.jl`, `btran.jl`):** Unlike CoinUtils' `goSparse()` (which uses 8-row byte-bitmask `*_sparsish!` kernels up to 50% density and unbounded DFS), `JClp.jl` activates `go_sparse!` for `nrows ≥ 1000`, bypasses `*_sparsish!` in favor of SIMD-friendly `*_densish!` / `btran_l_by_row!`, and adds a **symbolic-phase Gilbert-Peierls DFS bailout** that aborts DFS early (in `< 0.2 µs`, before mutating `region`) whenever fill-in exceeds tight node/step thresholds, plus dual-column `ftran_two_u_densish!` for large bases.
- **Zero-allocation block-triangular `crash_basis!` (`SimplexModel.jl`):** Replaces Clp's multi-pass `ClpSimplex::crash()` heuristic with a lightweight $O(\text{nnz})$, 0-byte-allocation equality-row / column-singleton triangular crash enabled on cold `dual!` and `initial_solve!`.
- **Flat-pool LP Presolve with KKT-checked warm polish (`Presolve.jl`):** Implements a self-contained 10-pass reversible presolve (fixed/empty cols, row/col singletons, forcing/redundant rows with shadow implied bounds, parallel/duplicate rows, sign-definite dual fixing, slack singletons, doubletons, length-2/3 implied-free substitutions, and primal bound tightening `_PS_ACT_BOUND_TIGHTEN` with 1-for-1 dual postsolve swap). After `postsolve!`, `initial_solve!` runs a 0-allocation full KKT residual check (`_ps_kkt_residual`) and triggers a short warm-start dual polish on `m` only if multi-degenerate postsolve leaves a residual `> 1e-6`.
- **Parametric warm-start & multi-scale degeneracy handling (`Reoptimization.jl`, `DualLoop.jl`, `SimplexSolve.jl`):** Adds `reoptimize!` + 4-slot `BasisCache` (keyed only on matrix structure, so cached bases are reused across simultaneous bound, RHS, and objective changes with `0` bytes allocated), `defer_warm_perturbation`, per-variable mixed-cost perturbation bounds (`max(1e-4, 1e-6 * |c_j|)`), and micro-step objective-progress stall detection (`|\Delta z|`).
- **In-place MOI warm-start extension (`ext/JClpMOIExt.jl`):** Routes bound, RHS, matrix-coefficient, and objective modifications directly into `reoptimize!` + `BasisCache` without rebuilding CSC via `copy_to`.

### 4. Scope Differences (JClp.jl vs COIN-OR Clp C++)

| Capability | COIN-OR Clp (C++) | `JClp.jl` (Pure Julia) |
|---|---|---|
| **Standard LP (`Float64`), Dual & Primal Revised Simplex** | Yes | **Yes** |
| **Markowitz Sparse LU + Forrest-Tomlin updates** | Yes (with BLAS/LAPACK) | **Yes** (pure Julia, 0 deps) |
| **LP Presolve / exact primal-dual Postsolve** | Full `CoinPresolve` | **Core 10-pass engine** (omits general dominated/duplicate cols, probing, general aggregation) |
| **Parametric warm-start (`reoptimize!`, `BasisCache`)** | Manual via `ClpSimplex` | **Built-in 0-alloc API** + MOI in-place updates |
| **MPS reader (fixed & free format)** | Yes (+ `.lp` reader & MPS/LP writers) | **MPS reader only** (no `.lp` reader or file writers) |
| **Interior-Point / Barrier (`ClpInterior`, crossover)** | Yes | **Out of scope** (not implemented) |
| **Quadratic Programming (`ClpQuadraticObjective`)** | Yes | **Out of scope** (LP only) |
| **Specialized matrix formats (Network, GUB, `±1`, Dynamic)** | Yes | **Out of scope** (general CSC/CSR sparse matrix only) |
| **Idiot crash & intra-LP multi-threading** | Yes | **Out of scope** (thread-safe across independent models for outer parallelism) |
| **C API (`Clp_C_Interface`) / `OsiClp` / Cbc MIP integration** | Yes | **Out of scope** (native Julia API + `MathOptInterface`) |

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
