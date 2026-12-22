```@meta
CurrentModule = JClp
```

# API Reference

## Model Construction & Input

```@docs
JClp.ClpSimplexModel
JClp.read_mps!
JClp.load_problem!
```

## Solving & Basis Initialization

```@docs
JClp.initial_solve!
JClp.dual!
JClp.primal!
JClp.crash_basis!
```

## Presolve & Postsolve

```@docs
JClp.presolve
JClp.postsolve!
```

## Warm-Start Reoptimization & In-Place Updates

```@docs
JClp.reoptimize!
JClp.BasisCache
JClp.reset_model!
JClp.reset_cache!
JClp.set_coefficient!
JClp.set_row_coefficients!
JClp.set_col_bounds!
JClp.set_row_bounds!
JClp.set_obj_coeff!
JClp.set_perturbation!
```
