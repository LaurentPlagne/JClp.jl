```@meta
CurrentModule = JClp
```

# JClp.jl

**JClp.jl** is a pure-Julia, zero-dependency Linear Programming (LP) solver inspired by [COIN-OR Clp](https://github.com/coin-or/Clp) and CoinUtils.

## Overview

- **Pure, idiomatic 1-based Julia**: zero `Ptr`/`unsafe_load`/`unsafe_store!` and zero runtime package dependencies (`[deps]` is empty in `Project.toml`).
- **Dual and Primal Revised Simplex**: allocation-free simplex loops with Steepest-Edge / Devex pricing, Markowitz Sparse LU factorization with Forrest-Tomlin updates, hypersparse FTRAN/BTRAN, and triangular `crash_basis!`.
- **LP Presolve & Postsolve**: flat-pool presolve transformations with reversible primal and dual postsolve recovery via `initial_solve!`, `presolve`, and `postsolve!`.
- **Warm-Start Reoptimization**: `reoptimize!` and `BasisCache` enable zero-allocation basis reuse across sequences of bound, RHS, and objective modifications.
- **MathOptInterface Extension**: `JClpMOIExt` provides `JClp.Optimizer` automatically when `MathOptInterface` (or `JuMP`) is loaded, routing incremental modifications directly to `reoptimize!` + `BasisCache`.

See the [Benchmarks](benchmarks.md) page for automated multi-architecture performance comparisons against C++ COIN-OR Clp and the [API Reference](api.md) for solver entry points.

## Quick Start

```julia
using JClp

m = JClp.ClpSimplexModel()
JClp.read_mps!(m, "path/to/problem.mps")

# Presolve + Dual Simplex + Postsolve
status = JClp.initial_solve!(m; max_iterations = 200_000)

println("Status:     ", status)               # 0 = OPTIMAL, 1 = PRIMAL_INFEASIBLE, 2 = DUAL_INFEASIBLE
println("Iterations: ", m.number_iterations)
println("Objective:  ", m.objective_value)
```

## Warm-Start Reoptimization

```julia
cache = JClp.BasisCache()
options = (; cold_presolve = true, defer_warm_perturbation = true, basis_cache = cache)

status = JClp.reoptimize!(m; warm_start = false, options...)
# Modify bounds or objective coefficients in-place on m
status = JClp.reoptimize!(m; warm_start = (status == JClp.CLP_STATUS_OPTIMAL), options...)
```
