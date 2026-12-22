struct _BasisSnapshot
    status::Vector{UInt8}
    columns::Vector{Float64}
    rows::Vector{Float64}
end

"""
    BasisCache()

Keep the last four optimal solutions and basis statuses for bound changes.
Pass the same cache to `reoptimize!` on every solve of one model.
"""
mutable struct BasisCache
    matrix::Union{Nothing,Vector{Float64}}
    signature::UInt64
    history::Vector{_BasisSnapshot}
    pool::Vector{_BasisSnapshot}
end

BasisCache() = BasisCache(nothing, UInt64(0), _BasisSnapshot[], _BasisSnapshot[])

@inline function _recycle_history!(cache::BasisCache)::Nothing
    history = cache.history
    pool = cache.pool
    while !isempty(history)
        push!(pool, pop!(history))
    end
    return nothing
end

"""
    reset_cache!(cache::BasisCache) -> BasisCache

Clear active basis snapshots in `cache` while retaining their backing vector
allocations in an internal pool for zero-allocation reuse across solves.
"""
function reset_cache!(cache::BasisCache)::BasisCache
    _recycle_history!(cache)
    cache.matrix = nothing
    cache.signature = UInt64(0)
    return cache
end

function _basis_cache_signature(m::ClpSimplexModel, mat_hash::UInt64 = _sm_matrix_hash(m))::UInt64
    h = _sm_hash_mix(mat_hash, UInt64(m.nrows))
    return _sm_hash_mix(h, UInt64(m.ncols))
end

function _bound_violation(activity, lower, upper, tol)
    violation = 0.0
    @inbounds for i in eachindex(activity, lower, upper)
        violation += max(0.0, lower[i] - activity[i] - tol, activity[i] - upper[i] - tol)
    end
    return violation
end

function _basis_score(m::ClpSimplexModel, columns, rows)
    return _bound_violation(columns, m.col_lower, m.col_upper, m.primal_tol) +
           _bound_violation(rows, m.row_lower, m.row_upper, m.primal_tol)
end

function _select_cached_basis!(m::ClpSimplexModel, cache::BasisCache)
    # Score the saved primal points against the new bounds. Only the chosen
    # basis incurs a refactorization. A tie keeps the most recent basis.
    best_score = _basis_score(m, m.col_activity, m.row_activity)
    history = cache.history
    best_idx = 0
    for i in length(history):-1:1
        best_score <= m.primal_tol && break
        snapshot = history[i]
        snapshot.status == m.status && continue
        score = _basis_score(m, snapshot.columns, snapshot.rows)
        if score + m.primal_tol < best_score
            best_score = score
            best_idx = i
        end
    end
    if best_idx > 0
        best = history[best_idx]
        copyto!(m.status, best.status)
        copyto!(m.col_activity, best.columns)
        copyto!(m.row_activity, best.rows)
        m.fact_hash = UInt64(0)
        m.basis_hash = UInt64(0)
        m.drs_weights_stale = true
        m.fact_nonbasic_only = false
    end
    return nothing
end

function _copy_snapshot!(slot::_BasisSnapshot, m::ClpSimplexModel)::Nothing
    n_st = length(m.status)
    n_col = length(m.col_activity)
    n_row = length(m.row_activity)
    length(slot.status) == n_st || resize!(slot.status, n_st)
    length(slot.columns) == n_col || resize!(slot.columns, n_col)
    length(slot.rows) == n_row || resize!(slot.rows, n_row)
    copyto!(slot.status, m.status)
    copyto!(slot.columns, m.col_activity)
    copyto!(slot.rows, m.row_activity)
    return nothing
end

function _remember_basis!(cache::BasisCache, m::ClpSimplexModel)::Nothing
    history = cache.history
    if length(history) == 4
        slot = history[1]
        @inbounds for i in 1:3
            history[i] = history[i + 1]
        end
        _copy_snapshot!(slot, m)
        @inbounds history[4] = slot
    elseif !isempty(cache.pool)
        slot = pop!(cache.pool)
        _copy_snapshot!(slot, m)
        push!(history, slot)
    else
        slot = _BasisSnapshot(copy(m.status), copy(m.col_activity), copy(m.row_activity))
        push!(history, slot)
    end
    return nothing
end

"""
    reoptimize!(m; warm_start, cold_presolve=false, defer_warm_perturbation=false,
                basis_cache=nothing, max_iterations=m.max_iterations, crash=false) -> Int

Solve one LP in a sequence. Pass `warm_start=true` to reuse the previous basis.
`cold_presolve=true` calls `initial_solve!` on a cold start.
`defer_warm_perturbation=true` delays automatic cost perturbation on warm starts.
`crash=false` (default) uses `all_slack_basis!` on cold dual solves for parity with
C++ `Clp_dual`; pass `crash=true` to enable the singleton crash basis.
With a `BasisCache()`, warm starts can reuse an older basis when its saved primal
point violates the new bounds less. History is retained across `CLP_STATUS_PRIMAL_INFEAS`
warm starts; a cold start, other unsuccessful solve, model reload, or change of matrix
starts a new history. After a `cold_presolve=true` solve that finishes optimal without
scaling, `scale_model!` is applied so subsequent warm starts run scaled.
"""
function reoptimize!(
    m::ClpSimplexModel;
    warm_start::Bool,
    cold_presolve::Bool = false,
    defer_warm_perturbation::Bool = false,
    basis_cache::Union{Nothing,BasisCache} = nothing,
    max_iterations::Int = m.max_iterations,
    crash::Bool = false,
)::Int
    mat_hash = UInt64(0)
    if basis_cache !== nothing
        mat_hash = _sm_matrix_hash(m)
        signature = _basis_cache_signature(m, mat_hash)
        if warm_start &&
           (m.problem_status == CLP_STATUS_OPTIMAL || m.problem_status == CLP_STATUS_PRIMAL_INFEAS) &&
           !isempty(basis_cache.history) &&
           basis_cache.matrix === m.mat_elements && basis_cache.signature == signature
            _select_cached_basis!(m, basis_cache)
        else
            _recycle_history!(basis_cache)
        end
        basis_cache.matrix = m.mat_elements
        basis_cache.signature = signature
    end

    # Primal cleanup in dual! can set max_iterations to its remaining budget.
    # The next point in the sequence gets the model's configured limit again.
    configured_limit = m.max_iterations
    status = try
        if !warm_start && cold_presolve && _sm_bounds_feasible(m)
            initial_solve!(m; max_iterations)
        else
            dual!(m; warm_start, max_iterations, defer_warm_perturbation, crash,
                  mat_hash = warm_start ? mat_hash : UInt64(0))
        end
    finally
        m.max_iterations = configured_limit
    end

    # Ensure cold_presolve transitions smoothly into scaled warm starts.
    if !warm_start && cold_presolve && status == CLP_STATUS_OPTIMAL && !m.has_scale && m.scaling_flag > 0
        scale_model!(m; mode = m.scaling_flag)
        m.has_row_copy = false
    end

    if basis_cache !== nothing
        if status == CLP_STATUS_OPTIMAL
            # Cold simplex or cold_presolve scaling transition may have changed the matrix scaling.
            if !warm_start
                post_hash = m.fact_hash != UInt64(0) ? m.fact_hash : _sm_matrix_hash(m)
                basis_cache.signature = _basis_cache_signature(m, post_hash)
            end
            _remember_basis!(basis_cache, m)
        elseif status != CLP_STATUS_PRIMAL_INFEAS
            _recycle_history!(basis_cache)
        end
    end
    return status
end
