using JClp
using Random
using Test

if !isdefined(@__MODULE__, :check_kkt_optimal)
    include("kkt_utils.jl")
end

@testset "Reoptimization of consecutive LPs" begin
    # max x, x <= b1, x <= b2. The active row alternates between A and B.
    function load_pair!(m)
        return JClp.load_problem!(m, 2, 1, [1, 3], [1, 2], [1.0, 1.0],
            [0.0], [20.0], [-1.0], [-Inf, -Inf], [4.0, 10.0])
    end
    for cold_presolve in (false, true), defer_warm_perturbation in (false, true)
        m = load_pair!(JClp.ClpSimplexModel())
        cache = JClp.BasisCache()
        solve(warm) = JClp.reoptimize!(m; warm_start=warm, cold_presolve,
                                       defer_warm_perturbation, basis_cache=cache)
        @test solve(false) == JClp.CLP_STATUS_OPTIMAL
        @test m.objective_value ≈ -4.0
        @test check_kkt_optimal(m).ok
        m.row_upper .= (8.0, 6.0)
        @test solve(true) == JClp.CLP_STATUS_OPTIMAL
        @test m.objective_value ≈ -6.0
        @test check_kkt_optimal(m).ok
        m.row_upper .= (4.0, 10.0)
        @test solve(true) == JClp.CLP_STATUS_OPTIMAL
        @test m.number_iterations == 0
        @test m.objective_value ≈ -4.0
        @test check_kkt_optimal(m).ok

        m.objective[1] = 1.0
        @test solve(true) == JClp.CLP_STATUS_OPTIMAL
        @test iszero(m.objective_value)
        @test length(cache.history) == 4
        for _ in 1:5
            @test solve(true) == JClp.CLP_STATUS_OPTIMAL
        end
        @test length(cache.history) == 4
        m.col_lower[1] = 25.0
        @test solve(false) == JClp.CLP_STATUS_PRIMAL_INFEAS
        @test isempty(cache.history)
        load_pair!(m)
        @test solve(false) == JClp.CLP_STATUS_OPTIMAL
        # Reload a different-sized problem on the same model and explicitly warm-start.
        JClp.load_problem!(m, 1, 1, [1, 2], [1], [2.0], [0.0], [20.0],
                           [-1.0], [-Inf], [6.0])
        @test solve(true) == JClp.CLP_STATUS_OPTIMAL
        @test m.objective_value ≈ -3.0
        @test check_kkt_optimal(m).ok
        @test length(cache.history) == 1
    end

    limited = load_pair!(JClp.ClpSimplexModel())
    limited.max_iterations = 1000
    @test JClp.reoptimize!(limited; warm_start=false, max_iterations=0) == JClp.CLP_STATUS_MAX_ITERATIONS
    @test limited.max_iterations == 1000
    @test JClp.reoptimize!(limited; warm_start=false) == JClp.CLP_STATUS_OPTIMAL

    # Deferring the automatic heuristic must preserve explicitly selected modes.
    for mode in (100, 102)
        m = load_pair!(JClp.ClpSimplexModel())
        @test JClp.dual!(m; perturbation=mode) == JClp.CLP_STATUS_OPTIMAL
        m.row_upper .= (8.0, 6.0)
        reference = deepcopy(m)
        @test JClp.dual!(reference; warm_start=true, perturbation=mode) == JClp.CLP_STATUS_OPTIMAL
        @test JClp.dual!(m; warm_start=true, perturbation=mode,
                        defer_warm_perturbation=true) == JClp.CLP_STATUS_OPTIMAL
        @test m.number_iterations == reference.number_iterations
        @test m.status == reference.status
        @test m.objective_value == reference.objective_value
    end

    # BasisCache reuses cached bases across simultaneous bound and objective changes.
    let m = load_pair!(JClp.ClpSimplexModel()), cache = JClp.BasisCache()
        solve(warm) = JClp.reoptimize!(m; warm_start=warm, defer_warm_perturbation=true,
                                       basis_cache=cache)
        @test solve(false) == JClp.CLP_STATUS_OPTIMAL
        @test m.objective_value ≈ -4.0
        @test length(cache.history) == 1

        m.row_upper .= (8.0, 6.0)
        m.objective[1] = -3.0
        @test solve(true) == JClp.CLP_STATUS_OPTIMAL
        @test m.objective_value ≈ -18.0
        @test check_kkt_optimal(m).ok
        @test length(cache.history) == 2

        # Switch back to vertex A bounds AND change objective again: vertex A is selected in 0 pivots.
        m.row_upper .= (4.0, 10.0)
        m.objective[1] = -2.0
        @test solve(true) == JClp.CLP_STATUS_OPTIMAL
        @test m.number_iterations == 0
        @test m.objective_value ≈ -8.0
        @test check_kkt_optimal(m).ok
        @test length(cache.history) == 3

        # Switch back to vertex B bounds AND flip objective sign: history is retained, exact opt & KKT.
        m.row_upper .= (8.0, 6.0)
        m.objective[1] = 2.0
        @test solve(true) == JClp.CLP_STATUS_OPTIMAL
        @test iszero(m.objective_value)
        @test check_kkt_optimal(m).ok
        @test length(cache.history) == 4
    end
end

@testset "set_coefficient! (in-place and structural insertion)" begin
    # coefficients.jl reproducer: max x1 + 0.1 x2 s.t. a*x1 + x2 <= 6, x in [0, 10]
    m = JClp.load_problem!(JClp.ClpSimplexModel(), 1, 2, [1, 2, 3], [1, 1], [2.0, 1.0],
        [0.0, 0.0], [10.0, 10.0], [1.0, 0.1], [-Inf], [6.0]; obj_sense = -1.0)
    cache = JClp.BasisCache()
    @test JClp.reoptimize!(m; warm_start = false, basis_cache = cache) == JClp.CLP_STATUS_OPTIMAL
    @test m.objective_value ≈ 3.0
    @test check_kkt_optimal(m).ok

    # Existing entry modification preserves basis & row copy and allocates 0 bytes
    fh_before = m.fact_hash
    bh_before = m.basis_hash
    JClp.set_coefficient!(m, 1, 1, 2.0) # exact no-op
    @test m.fact_hash == fh_before
    @test m.basis_hash == bh_before
    @test !m.drs_weights_stale

    JClp.set_coefficient!(m, 1, 1, 3.0)
    @test m.has_row_copy
    @test m.fact_hash == UInt64(0)
    @test !m.fact_nonbasic_only
    @test m.basis_hash == bh_before
    @test !m.drs_weights_stale
    @test JClp.reoptimize!(m; warm_start = true, basis_cache = cache) == JClp.CLP_STATUS_OPTIMAL
    @test m.objective_value ≈ 2.0
    @test check_kkt_optimal(m).ok

    # 0-byte allocation checks for changed, unchanged, and keepZero updates
    JClp.set_coefficient!(m, 1, 1, 2.5)
    @test (@allocated JClp.set_coefficient!(m, 1, 1, 0.0)) == 0
    @test length(m.mat_elements) == 2 # structural entry retained (keepZero=true)
    @test (@allocated JClp.set_coefficient!(m, 1, 1, 2.0)) == 0
    @test (@allocated JClp.set_coefficient!(m, 1, 1, 2.0)) == 0

    # Scaled LP: in-place update keeps scaling + row copy consistent in 0 bytes; insertion works
    ms = JClp.load_problem!(JClp.ClpSimplexModel(), 2, 2, [1, 2, 3], [1, 2], [10.0, 10.0],
        [0.0, 0.0], [10.0, 10.0], [1.0, 1.0], [-Inf, -Inf], [10.0, 10.0]; obj_sense = -1.0)
    cs = JClp.BasisCache()
    @test JClp.reoptimize!(ms; warm_start = false, basis_cache = cs) == JClp.CLP_STATUS_OPTIMAL
    @test ms.has_scale && ms.has_row_copy
    JClp.set_coefficient!(ms, 1, 1, 5.0)
    @test (@allocated JClp.set_coefficient!(ms, 1, 1, 2.0)) == 0
    @test ms.has_scale && ms.has_row_copy
    @test ms.rc_elements[1] == ms.scaled_elements[1]

    # Zero insert for absent entry is a no-op
    JClp.set_coefficient!(ms, 1, 2, 0.0)
    @test length(ms.mat_elements) == 2

    # Nonzero insert adds sorted CSC entry, updates lengths/starts, invalidates row copy while keeping basis_hash
    ms_bh_before = ms.basis_hash
    JClp.set_coefficient!(ms, 2, 1, 2.0)
    @test ms.mat_starts == Int32[1, 3, 4]
    @test ms.mat_lengths == Int32[2, 1]
    @test ms.mat_indices == Int32[1, 2, 2]
    @test ms.mat_elements == [2.0, 2.0, 10.0]
    @test !ms.has_row_copy
    @test ms.fact_hash == UInt64(0)
    @test ms.basis_hash == ms_bh_before
    @test JClp.reoptimize!(ms; warm_start = true, basis_cache = cs) == JClp.CLP_STATUS_OPTIMAL
    @test ms.objective_value ≈ 5.0
    @test check_kkt_optimal(ms).ok

    # Out-of-bounds indices throw BoundsError
    @test_throws BoundsError JClp.set_coefficient!(ms, 0, 1, 1.0)
    @test_throws BoundsError JClp.set_coefficient!(ms, 3, 1, 1.0)
    @test_throws BoundsError JClp.set_coefficient!(ms, 1, 0, 1.0)
    @test_throws BoundsError JClp.set_coefficient!(ms, 1, 3, 1.0)
end

@testset "Nonbasic LU preservation, batch row updates, scaling transition, cache retention & reopening" begin
    _alloc_set_coeff(mod, r, c, v) = @allocated JClp.set_coefficient!(mod, r, c, v)
    _alloc_set_row_coeffs(mod, r, cols, vals) = @allocated JClp.set_row_coefficients!(mod, r, cols, vals)
    _alloc_dual_ws(mod) = @allocated JClp.dual!(mod; warm_start = true)

    # 1. Nonbasic set_coefficient! skips LU refactorization (0 bytes, preserves cf.lu & drs_weights)
    #    Basic set_coefficient! refactorizes B while preserving drs_weights_stale == false.
    let
        # min -x1 - 0.1 x2 s.t. 10 x1 + 2 x2 <= 40, x1 + 10 x2 <= 100, x >= 0
        # Optimal basis: x1 basic (= 4), slack 2 basic (= 96); x2 nonbasic at lower (= 0), slack 1 nonbasic.
        m = JClp.load_problem!(JClp.ClpSimplexModel(), 2, 2,
            [1, 3, 5], [1, 2, 1, 2], [10.0, 1.0, 2.0, 10.0],
            [0.0, 0.0], [20.0, 20.0], [-1.0, -0.1], [-Inf, -Inf], [40.0, 100.0])
        @test JClp.dual!(m; warm_start = false) == JClp.CLP_STATUS_OPTIMAL
        @test m.has_scale
        @test (m.status[1] & JClp.CLP_STATUS_MASK) == JClp.CLP_STATUS_BASIC
        @test (m.status[2] & JClp.CLP_STATUS_MASK) != JClp.CLP_STATUS_BASIC
        @test check_kkt_optimal(m; tol = 1e-8).ok

        # Set sentinel npivots = 1 (< 35) and distinctive drs_weights to verify LU reuse & weight preservation
        m.cf.lu.npivots = 1
        marker_by_var = Dict{Int,Float64}()
        for i in 1:m.nrows
            wm = 7.5 + 1.25 * i
            m.drs_weights[i] = wm
            marker_by_var[Int(m.pivot_var[i])] = wm
        end
        fh0 = m.fact_hash
        bh0 = m.basis_hash

        # Warm up function barriers
        JClp.set_coefficient!(m, 1, 2, 1.5)
        @test m.fact_hash == fh0
        @test m.fact_nonbasic_only
        @test m.basis_hash == bh0
        @test !m.drs_weights_stale
        @test JClp.dual!(m; warm_start = true) == JClp.CLP_STATUS_OPTIMAL
        @test m.number_iterations == 0
        @test m.cf.lu.npivots == 1 # LU was reused (no refactorization!)
        @test !m.fact_nonbasic_only
        @test !m.drs_weights_stale
        for i in 1:m.nrows
            @test m.drs_weights[i] ≈ marker_by_var[Int(m.pivot_var[i])] atol = 1e-12
        end
        @test check_kkt_optimal(m; tol = 1e-8).ok

        # 0-byte nonbasic update + 0-byte warm-start dual!
        @test _alloc_set_coeff(m, 1, 2, 1.2) == 0
        @test _alloc_dual_ws(m) == 0
        @test m.cf.lu.npivots == 1
        @test check_kkt_optimal(m; tol = 1e-8).ok

        # Basic set_coefficient! clears fact_hash (forces refactorization) but preserves drs_weights_stale == false
        @test _alloc_set_coeff(m, 1, 1, 8.0) == 0
        @test m.fact_hash == UInt64(0)
        @test !m.fact_nonbasic_only
        @test !m.drs_weights_stale
        @test JClp.dual!(m; warm_start = true) == JClp.CLP_STATUS_OPTIMAL
        @test m.cf.lu.npivots == 0 # refactorized B
        @test !m.drs_weights_stale
        for i in 1:m.nrows
            @test m.drs_weights[i] ≈ marker_by_var[Int(m.pivot_var[i])] atol = 1e-12
        end
        @test check_kkt_optimal(m; tol = 1e-8).ok

        # Direct mutation bypassing set_coefficient! still triggers refactorization
        m.cf.lu.npivots = 1
        m.mat_elements[1] = 10.0
        m.scaled_elements[1] = 10.0 * m.row_scale[1] * m.col_scale[1]
        m.has_row_copy = false
        @test !m.fact_nonbasic_only
        @test JClp.dual!(m; warm_start = true) == JClp.CLP_STATUS_OPTIMAL
        @test m.cf.lu.npivots == 0 # forced refactorization via hash mismatch
        @test check_kkt_optimal(m; tol = 1e-8).ok
    end

    # 2. Nonbasic CSC insertion preserves basis_hash, fact_hash, drs_weights_stale, and reuses LU
    let
        # 2x3 LP where col 2 and col 3 are nonbasic and initially omit row 2 entries
        m = JClp.load_problem!(JClp.ClpSimplexModel(), 2, 3,
            [1, 3, 4, 5], [1, 2, 1, 1], [10.0, 2.0, 3.0, 4.0],
            [0.0, 0.0, 0.0], [10.0, 10.0, 10.0], [-10.0, -0.1, -0.1], [-Inf, -Inf], [40.0, 100.0])
        @test JClp.dual!(m; warm_start = false) == JClp.CLP_STATUS_OPTIMAL
        @test (m.status[1] & JClp.CLP_STATUS_MASK) == JClp.CLP_STATUS_BASIC
        @test (m.status[2] & JClp.CLP_STATUS_MASK) != JClp.CLP_STATUS_BASIC
        @test (m.status[3] & JClp.CLP_STATUS_MASK) != JClp.CLP_STATUS_BASIC
        m.cf.lu.npivots = 1
        fh0 = m.fact_hash
        bh0 = m.basis_hash
        JClp.set_coefficient!(m, 2, 2, 5.0)
        @test m.basis_hash == bh0
        @test m.fact_hash == fh0
        @test m.fact_nonbasic_only
        @test !m.drs_weights_stale
        @test !m.has_row_copy
        @test JClp.dual!(m; warm_start = true) == JClp.CLP_STATUS_OPTIMAL
        @test m.cf.lu.npivots == 1 # LU reused even after nonbasic CSC insertion!
        @test check_kkt_optimal(m; tol = 1e-8).ok
    end

    # 3. Batch set_row_coefficients! (0-byte in-place + single-pass multi-insertion + edge cases)
    let
        m = JClp.load_problem!(JClp.ClpSimplexModel(), 3, 4,
            [1, 2, 3, 4, 5], [1, 2, 3, 3], [10.0, 10.0, 10.0, 10.0],
            [0.0, 0.0, 0.0, 0.0], [10.0, 10.0, 10.0, 10.0],
            [-10.0, 1.0, 1.0, 1.0], [-Inf, -Inf, -Inf], [40.0, 40.0, 40.0])
        @test JClp.dual!(m; warm_start = false) == JClp.CLP_STATUS_OPTIMAL
        @test m.has_scale
        @test (m.status[1] & JClp.CLP_STATUS_MASK) == JClp.CLP_STATUS_BASIC
        @test (m.status[2] & JClp.CLP_STATUS_MASK) != JClp.CLP_STATUS_BASIC
        @test (m.status[3] & JClp.CLP_STATUS_MASK) != JClp.CLP_STATUS_BASIC
        @test (m.status[4] & JClp.CLP_STATUS_MASK) != JClp.CLP_STATUS_BASIC

        # Existing entries fast path -> 0 bytes allocated (also ignores absent zeros)
        cols_in = [1, 2]
        vals_in = [10.0, 0.0]
        JClp.set_row_coefficients!(m, 1, cols_in, vals_in)
        vals_in[1] = 8.0
        @test _alloc_set_row_coeffs(m, 1, cols_in, vals_in) == 0
        @test m.has_row_copy
        @test m.fact_hash == UInt64(0) # col 1 is basic
        @test JClp.dual!(m; warm_start = true) == JClp.CLP_STATUS_OPTIMAL
        @test check_kkt_optimal(m; tol = 1e-8).ok

        # Multi-insertion into row 1 on nonbasic cols 2, 3, 4 (with duplicate cancelling to 0 on col 2)
        m.cf.lu.npivots = 1
        fh0 = m.fact_hash
        bh0 = m.basis_hash
        JClp.set_row_coefficients!(m, 1, [2, 3, 4, 2], [2.0, 3.0, 4.0, 0.0])
        @test m.mat_starts == Int32[1, 2, 3, 5, 7]
        @test m.mat_lengths == Int32[1, 1, 2, 2]
        @test m.mat_indices == Int32[1, 2, 1, 3, 1, 3]
        @test m.mat_elements == [8.0, 10.0, 3.0, 10.0, 4.0, 10.0]
        @test m.has_scale
        @test length(m.scaled_elements) == length(m.mat_elements)
        @test !m.has_row_copy
        @test m.basis_hash == bh0
        @test m.fact_hash == fh0
        @test m.fact_nonbasic_only
        @test !m.drs_weights_stale
        @test JClp.dual!(m; warm_start = true) == JClp.CLP_STATUS_OPTIMAL
        @test m.cf.lu.npivots == 1 # LU reused after nonbasic multi-insert!
        @test check_kkt_optimal(m; tol = 1e-8).ok

        # Duplicate nonzero update on a new entry keeps final value; basic insert invalidates LU
        JClp.set_row_coefficients!(m, 2, [1, 3, 4, 3], [1.5, 2.0, 2.5, 5.0])
        @test m.mat_starts == Int32[1, 3, 4, 7, 10]
        @test m.mat_lengths == Int32[2, 1, 3, 3]
        @test m.mat_indices == Int32[1, 2, 2, 1, 2, 3, 1, 2, 3]
        @test m.mat_elements == [8.0, 1.5, 10.0, 3.0, 5.0, 10.0, 4.0, 2.5, 10.0]
        @test m.fact_hash == UInt64(0)
        @test !m.fact_nonbasic_only
        @test m.drs_weights_stale
        @test JClp.dual!(m; warm_start = true) == JClp.CLP_STATUS_OPTIMAL
        @test check_kkt_optimal(m; tol = 1e-8).ok

        # Validation errors
        @test_throws BoundsError JClp.set_row_coefficients!(m, 0, [1], [1.0])
        @test_throws BoundsError JClp.set_row_coefficients!(m, 4, [1], [1.0])
        @test_throws BoundsError JClp.set_row_coefficients!(m, 1, [5], [1.0])
        @test_throws DimensionMismatch JClp.set_row_coefficients!(m, 1, [1, 2], [1.0])
    end

    # 4. Seamless cold_presolve=true -> scaled warm-start transition & BasisCache continuity
    let
        m = JClp.load_problem!(JClp.ClpSimplexModel(), 3, 2,
            [1, 4, 7], [1, 2, 3, 1, 2, 3],
            [10.0, 1.0, 1.0, 1.0, 10.0, 0.0],
            [0.0, 0.0], [20.0, 20.0], [-10.0, -1.0],
            [-Inf, -Inf, -Inf], [40.0, 100.0, 50.0])
        cache = JClp.BasisCache()
        @test JClp.reoptimize!(m; warm_start = false, cold_presolve = true, basis_cache = cache) == JClp.CLP_STATUS_OPTIMAL
        @test m.has_scale
        @test length(cache.history) == 1
        @test check_kkt_optimal(m; tol = 1e-8).ok
        sig1 = cache.signature

        # Next solve is warm-started and stays scaled with matching BasisCache signature
        JClp.set_row_bounds!(m, 1, -Inf, 15.0)
        @test JClp.reoptimize!(m; warm_start = true, cold_presolve = true, basis_cache = cache) == JClp.CLP_STATUS_OPTIMAL
        @test m.has_scale
        @test cache.signature == sig1
        @test length(cache.history) == 2
        @test check_kkt_optimal(m; tol = 1e-8).ok

        # Return to initial RHS -> BasisCache picks snapshot 1 in 0 pivots
        JClp.set_row_bounds!(m, 1, -Inf, 40.0)
        @test JClp.reoptimize!(m; warm_start = true, cold_presolve = true, basis_cache = cache) == JClp.CLP_STATUS_OPTIMAL
        @test m.has_scale
        @test m.number_iterations == 0
        @test check_kkt_optimal(m; tol = 1e-8).ok
    end

    # 5. BasisCache history is retained across CLP_STATUS_PRIMAL_INFEAS warm starts
    let
        m = JClp.load_problem!(JClp.ClpSimplexModel(), 2, 1,
            [1, 3], [1, 2], [1.0, 1.0], [0.0], [20.0], [-1.0], [-Inf, -Inf], [4.0, 10.0])
        cache = JClp.BasisCache()
        @test JClp.reoptimize!(m; warm_start = false, basis_cache = cache) == JClp.CLP_STATUS_OPTIMAL
        @test length(cache.history) == 1
        m.row_upper .= (8.0, 6.0)
        @test JClp.reoptimize!(m; warm_start = true, basis_cache = cache) == JClp.CLP_STATUS_OPTIMAL
        @test length(cache.history) == 2

        # Intermediate infeasible warm start (both dual-proved and trivial bound infeasibility)
        m.row_lower .= (12.0, -Inf)
        @test JClp.reoptimize!(m; warm_start = true, basis_cache = cache) == JClp.CLP_STATUS_PRIMAL_INFEAS
        @test length(cache.history) == 2

        # Subsequent feasible warm start still has history and picks vertex A in 0 pivots
        m.row_lower .= (-Inf, -Inf)
        m.row_upper .= (4.0, 10.0)
        @test JClp.reoptimize!(m; warm_start = true, basis_cache = cache) == JClp.CLP_STATUS_OPTIMAL
        @test m.number_iterations == 0
        @test m.objective_value ≈ -4.0
        @test length(cache.history) == 3
        @test check_kkt_optimal(m; tol = 1e-8).ok

        # Trivial crossed bounds also retain history on warm_start = true
        m.col_lower[1] = 25.0
        @test JClp.reoptimize!(m; warm_start = true, basis_cache = cache) == JClp.CLP_STATUS_PRIMAL_INFEAS
        @test length(cache.history) == 3
        m.col_lower[1] = 0.0
        m.row_upper .= (8.0, 6.0)
        @test JClp.reoptimize!(m; warm_start = true, basis_cache = cache) == JClp.CLP_STATUS_OPTIMAL
        @test m.objective_value ≈ -6.0
        @test check_kkt_optimal(m; tol = 1e-8).ok
    end

    # 6. Activity-preserving bound reopening in create_rim! (cols & rows, scaled & unscaled)
    for use_scale in (false, true)
        a_scale = use_scale ? 10.0 : 1.0
        m = JClp.load_problem!(JClp.ClpSimplexModel(), 2, 2,
            [1, 2, 3], [1, 2], [a_scale, a_scale],
            [0.0, 0.0], [20.0, 20.0], [1.0, 1.0], [-Inf, -Inf], [100.0 * a_scale, 100.0 * a_scale])
        if use_scale
            @test JClp.scale_model!(m; mode = 1)
        end
        # Nonbasic col 1 fixed at 10.0 -> reopen to [0.0, 12.0] (closer to upper) and [8.0, 20.0] (closer to lower)
        m.status[1] = JClp._sb_set_status(UInt8(0), JClp.CLP_STATUS_IS_FIXED)
        m.status[2] = JClp._sb_set_status(UInt8(0), JClp.CLP_STATUS_IS_FREE)
        m.status[3] = JClp._sb_set_status(UInt8(0), JClp.CLP_STATUS_BASIC)
        m.status[4] = JClp._sb_set_status(UInt8(0), JClp.CLP_STATUS_BASIC)
        m.col_activity .= (10.0, 10.0)
        m.col_lower .= (0.0, 0.0)
        m.col_upper .= (12.0, 12.0)
        JClp.create_rim!(m)
        @test JClp._sb_get_status(m.status[1]) == JClp.CLP_STATUS_AT_UPPER
        @test JClp._sb_get_status(m.status[2]) == JClp.CLP_STATUS_AT_UPPER

        # Closer to lower bound -> AT_LOWER
        m.status[1] = JClp._sb_set_status(UInt8(0), JClp.CLP_STATUS_IS_FIXED)
        m.col_activity[1] = 9.0
        m.col_lower[1] = 8.0
        m.col_upper[1] = 20.0
        JClp.create_rim!(m)
        @test JClp._sb_get_status(m.status[1]) == JClp.CLP_STATUS_AT_LOWER

        # Tie / NaN fallback -> abs(lo) <= abs(hi)
        m.status[1] = JClp._sb_set_status(UInt8(0), JClp.CLP_STATUS_IS_FIXED)
        m.col_activity[1] = NaN
        m.col_lower[1] = -2.0
        m.col_upper[1] = 5.0
        JClp.create_rim!(m)
        @test JClp._sb_get_status(m.status[1]) == JClp.CLP_STATUS_AT_LOWER

        # Row slack reopening from FIXED & SUPER_BASIC
        m.status[1] = JClp._sb_set_status(UInt8(0), JClp.CLP_STATUS_BASIC)
        m.status[2] = JClp._sb_set_status(UInt8(0), JClp.CLP_STATUS_BASIC)
        m.status[3] = JClp._sb_set_status(UInt8(0), JClp.CLP_STATUS_IS_FIXED)
        m.status[4] = JClp._sb_set_status(UInt8(0), JClp.CLP_STATUS_SUPER_BASIC)
        m.row_activity .= (10.0 * a_scale, 10.0 * a_scale)
        m.row_lower .= (0.0, 8.0 * a_scale)
        m.row_upper .= (12.0 * a_scale, 20.0 * a_scale)
        JClp.create_rim!(m)
        @test JClp._sb_get_status(m.status[3]) == JClp.CLP_STATUS_AT_UPPER
        @test JClp._sb_get_status(m.status[4]) == JClp.CLP_STATUS_AT_LOWER
    end

    # 7. 300-step random warm-start fuzz test (bounds toggling + coefficient mutations)
    let
        rng = MersenneTwister(20261222)
        nr = 12
        nc = 16
        col_rows = [Int32[] for _ in 1:nc]
        col_vals = [Float64[] for _ in 1:nc]
        for j in 1:nc
            rows = sort!(unique!([rand(rng, 1:nr) for _ in 1:3]))
            for r in rows
                push!(col_rows[j], Int32(r))
                push!(col_vals[j], (rand(rng) < 0.5 ? -1.0 : 1.0) * (0.5 + 9.5 * rand(rng)))
            end
        end
        starts = Int32[1]
        indices = Int32[]
        elems = Float64[]
        for j in 1:nc
            append!(indices, col_rows[j])
            append!(elems, col_vals[j])
            push!(starts, Int32(length(elems) + 1))
        end
        clo = zeros(Float64, nc)
        chi = fill(10.0, nc)
        obj = [rand(rng) * 4.0 - 2.0 for _ in 1:nc]
        rlo = fill(-Inf, nr)
        rhi = fill(20.0, nr)
        m = JClp.load_problem!(JClp.ClpSimplexModel(), nr, nc, starts, indices, elems, clo, chi, obj, rlo, rhi)
        cache = JClp.BasisCache()
        @test JClp.reoptimize!(m; warm_start = false, cold_presolve = true, basis_cache = cache) == JClp.CLP_STATUS_OPTIMAL
        @test check_kkt_optimal(m; tol = 1e-8).ok

        # Track existing entries for fast in-place coefficient edits, plus occasional insertions
        existing = Tuple{Int,Int}[]
        for j in 1:nc
            for r in col_rows[j]
                push!(existing, (Int(r), j))
            end
        end

        n_opt = 0
        for step in 1:300
            if step % 20 == 0
                # Periodically reopen all bounds so the fuzz test exercises mass bound reopening
                # and stays richly feasible across all 300 steps on every Julia version.
                fill!(m.col_lower, 0.0)
                fill!(m.col_upper, 10.0)
                fill!(m.row_lower, -Inf)
                fill!(m.row_upper, 25.0)
            end
            # Toggle a random column bound among fixed, boxed, lower-only, upper-only, free
            jc = rand(rng, 1:nc)
            bmode = rand(rng, 1:5)
            if bmode == 1
                v = round(rand(rng) * 4.0, digits = 2)
                JClp.set_col_bounds!(m, jc, v, v)
            elseif bmode == 2
                lo = round(rand(rng) * 2.0, digits = 2)
                hi = lo + 0.5 + round(rand(rng) * 8.0, digits = 2)
                JClp.set_col_bounds!(m, jc, lo, hi)
            elseif bmode == 3
                JClp.set_col_bounds!(m, jc, round(rand(rng) * 2.0, digits = 2), Inf)
            elseif bmode == 4
                JClp.set_col_bounds!(m, jc, -Inf, 2.0 + round(rand(rng) * 8.0, digits = 2))
            else
                JClp.set_col_bounds!(m, jc, -Inf, Inf)
            end

            # Toggle a random row bound among fixed, boxed, lower-only, upper-only, free
            ir = rand(rng, 1:nr)
            rmode = rand(rng, 1:5)
            if rmode == 1
                v = round((rand(rng) - 0.5) * 6.0, digits = 2)
                JClp.set_row_bounds!(m, ir, v, v)
            elseif rmode == 2
                lo = round(-5.0 + rand(rng) * 5.0, digits = 2)
                hi = lo + 1.0 + round(rand(rng) * 20.0, digits = 2)
                JClp.set_row_bounds!(m, ir, lo, hi)
            elseif rmode == 3
                JClp.set_row_bounds!(m, ir, round(-5.0 + rand(rng) * 5.0, digits = 2), Inf)
            elseif rmode == 4
                JClp.set_row_bounds!(m, ir, -Inf, round(5.0 + rand(rng) * 20.0, digits = 2))
            else
                JClp.set_row_bounds!(m, ir, -Inf, Inf)
            end

            # Perturb objective periodically
            if step % 3 == 0
                JClp.set_obj_coeff!(m, rand(rng, 1:nc), rand(rng) * 6.0 - 3.0)
            end

            # Modify an existing matrix coefficient (and occasionally insert a new entry)
            if step % 2 == 0
                r_e, c_e = existing[rand(rng, 1:length(existing))]
                new_v = (rand(rng) < 0.5 ? -1.0 : 1.0) * (0.25 + 9.75 * rand(rng))
                JClp.set_coefficient!(m, r_e, c_e, new_v)
            elseif step % 25 == 0
                JClp.set_coefficient!(m, rand(rng, 1:nr), rand(rng, 1:nc), (rand(rng) < 0.5 ? -1.0 : 1.0) * (0.5 + 4.5 * rand(rng)))
            end

            st = JClp.reoptimize!(m; warm_start = true, basis_cache = cache)
            @test st in (JClp.CLP_STATUS_OPTIMAL, JClp.CLP_STATUS_PRIMAL_INFEAS, JClp.CLP_STATUS_DUAL_INFEAS)
            if st == JClp.CLP_STATUS_OPTIMAL
                n_opt += 1
                res = check_kkt_optimal(m; tol = 1e-8)
                if !res.ok
                    @info "Fuzz KKT failed" step res.details
                end
                @test res.ok
            end
        end
        @test n_opt > 50
    end
end

@testset "reset_model!, reset_cache!, 0-byte cold reuse & crash parity" begin
    # Scaled 2x2 LP for self-contained 0-byte and pooling tests
    m = JClp.load_problem!(JClp.ClpSimplexModel(), 2, 2, [1, 3, 5], [1, 2, 1, 2],
        [10.0, 1.0, 1.0, 10.0], [0.0, 0.0], [20.0, 20.0],
        [-10.0, -1.0], [-Inf, -Inf], [40.0, 100.0])
    cache = JClp.BasisCache()

    @test JClp.reoptimize!(m; warm_start = false, cold_presolve = false, basis_cache = cache) == JClp.CLP_STATUS_OPTIMAL
    @test m.has_scale
    for k in 1:6
        JClp.set_obj_coeff!(m, 1, -10.0 - 0.1 * k)
        @test JClp.reoptimize!(m; warm_start = true, cold_presolve = false, basis_cache = cache) == JClp.CLP_STATUS_OPTIMAL
    end
    @test length(cache.history) == 4
    # Warm-start ring wrap past 4 snapshots allocates 0 bytes (function barrier for Julia 1.10)
    _alloc_reopt_ws(mod, c) = @allocated JClp.reoptimize!(mod; warm_start = true, cold_presolve = false, basis_cache = c)
    _alloc_reopt_cold(mod, c) = @allocated JClp.reoptimize!(mod; warm_start = false, cold_presolve = false, basis_cache = c)
    _alloc_reset_m(mod) = @allocated JClp.reset_model!(mod)
    _alloc_reset_c(c) = @allocated JClp.reset_cache!(c)
    _alloc_scale(mod) = @allocated JClp.scale_model!(mod)
    _alloc_rc(mod) = @allocated JClp.build_row_copy!(mod)

    JClp.set_obj_coeff!(m, 1, -10.1)
    _alloc_reopt_ws(m, cache)
    JClp.set_obj_coeff!(m, 1, -10.0)
    @test _alloc_reopt_ws(m, cache) == 0

    # Reset and warmup pool once, then verify 0-byte reset_model!, reset_cache!, and full cold solve
    JClp.reset_model!(m)
    JClp.reset_cache!(cache)
    @test isempty(cache.history)
    @test length(cache.pool) == 4
    @test cache.matrix === nothing
    @test cache.signature == UInt64(0)
    @test JClp.reoptimize!(m; warm_start = false, cold_presolve = false, basis_cache = cache) == JClp.CLP_STATUS_OPTIMAL
    @test length(cache.history) == 1
    @test length(cache.pool) == 3

    _alloc_reset_m(m)
    _alloc_reset_c(cache)
    _alloc_reopt_cold(m, cache)
    JClp.scale_model!(m)
    JClp.build_row_copy!(m)

    @test _alloc_reset_m(m) == 0
    @test _alloc_reset_c(cache) == 0
    @test _alloc_reopt_cold(m, cache) == 0
    @test _alloc_scale(m) == 0
    @test _alloc_rc(m) == 0

    # Self-contained bit-for-bit history independence & crash parity check (always runs in CI)
    function _make_ci_lp()
        return JClp.load_problem!(
            JClp.ClpSimplexModel(),
            3, 4,
            [1, 3, 5, 7, 9],
            [1, 2, 2, 3, 1, 3, 1, 2],
            [10.0, 2.0, 1.0, 5.0, 3.0, 1.0, -1.0, 4.0],
            [0.0, 0.0, 0.0, 0.0],
            [15.0, 20.0, 12.0, 10.0],
            [-4.0, -2.5, -3.0, -1.5],
            [5.0, -Inf, -Inf],
            [5.0, 30.0, 25.0],
        )
    end
    for builder in vcat(Function[_make_ci_lp], [() -> JClp.read_mps!(JClp.ClpSimplexModel(), p) for p in begin
        sample_dir = "/Users/laurentplagne/Projects/Clp/parity/data/Sample"
        ps = String[]
        if isdir(sample_dir)
            for f in ("afiro.mps", "adlittle.mps", "brandy.mps", "e226.mps", "finnis.mps", "p0201.mps", "p0548.mps")
                p = joinpath(sample_dir, f)
                isfile(p) && push!(ps, p)
            end
        end
        ps
    end])
        m_def = builder()
        m_d0  = builder()
        m_cr  = builder()
        m_d1  = builder()

        @test JClp.reoptimize!(m_def; warm_start = false, cold_presolve = false) ==
              JClp.dual!(m_d0; warm_start = false, crash = false)
        @test m_def.number_iterations === m_d0.number_iterations
        @test m_def.objective_value === m_d0.objective_value
        @test m_def.dual_row_sol == m_d0.dual_row_sol

        @test JClp.reoptimize!(m_cr; warm_start = false, cold_presolve = false, crash = true) ==
              JClp.dual!(m_d1; warm_start = false, crash = true)
        @test m_cr.number_iterations === m_d1.number_iterations
        @test m_cr.objective_value === m_d1.objective_value
        @test m_cr.dual_row_sol == m_d1.dual_row_sol

        # Strict bit-for-bit history independence after heavy pollution (without calling reset_model!)
        cache_p = JClp.BasisCache()
        JClp.reoptimize!(m_def; warm_start = false, cold_presolve = false, basis_cache = cache_p)
        c1_orig = m_def.objective[1]
        for iter in 1:10
            m_def.objective[1] = c1_orig * (1.0 + 0.05 * sin(iter)) + 0.01 * cos(iter)
            JClp.dual!(m_def; warm_start = true, perturbation = (iter % 2 == 0 ? 102 : 50))
        end
        m_def.objective[1] = c1_orig
        m_def.cf.lu.pivot_tol = 0.9
        m_def.cf.lu.area_factor = 3.0
        m_def.cf.shortest_average = 999.0
        m_def.rng_seed = UInt32(99999)
        m_def.more_special_options = 8
        m_def.special_options = 16
        m_def.largest_primal_err = 1.0e-2
        m_def.largest_dual_err = 1.0e-2
        m_def.drs_infeas_nnz = 1
        m_def.pcs_infeas_nnz = 1
        m_def.nlc_infeas_weight = 1.0e12

        @test JClp.reoptimize!(m_def; warm_start = false, cold_presolve = false, basis_cache = cache_p) === m_d0.problem_status
        @test m_def.number_iterations === m_d0.number_iterations
        @test m_def.objective_value === m_d0.objective_value
        @test m_def.status == m_d0.status
        @test all(i -> m_def.col_activity[i] === m_d0.col_activity[i], 1:m_def.ncols)
        @test all(i -> m_def.row_activity[i] === m_d0.row_activity[i], 1:m_def.nrows)
        @test all(i -> m_def.dual_row_sol[i] === m_d0.dual_row_sol[i], 1:m_def.nrows)
        @test all(i -> m_def.reduced_cost[i] === m_d0.reduced_cost[i], 1:m_def.ncols)
    end
end
