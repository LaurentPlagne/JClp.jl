using JClp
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
    @test m.basis_hash == bh_before
    @test m.drs_weights_stale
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

    # Nonzero insert adds sorted CSC entry, updates lengths/starts, invalidates row copy & basis
    JClp.set_coefficient!(ms, 2, 1, 2.0)
    @test ms.mat_starts == Int32[1, 3, 4]
    @test ms.mat_lengths == Int32[2, 1]
    @test ms.mat_indices == Int32[1, 2, 2]
    @test ms.mat_elements == [2.0, 2.0, 10.0]
    @test !ms.has_row_copy
    @test ms.fact_hash == UInt64(0)
    @test ms.basis_hash == UInt64(0)
    @test JClp.reoptimize!(ms; warm_start = true, basis_cache = cs) == JClp.CLP_STATUS_OPTIMAL
    @test ms.objective_value ≈ 5.0
    @test check_kkt_optimal(ms).ok

    # Out-of-bounds indices throw BoundsError
    @test_throws BoundsError JClp.set_coefficient!(ms, 0, 1, 1.0)
    @test_throws BoundsError JClp.set_coefficient!(ms, 3, 1, 1.0)
    @test_throws BoundsError JClp.set_coefficient!(ms, 1, 0, 1.0)
    @test_throws BoundsError JClp.set_coefficient!(ms, 1, 3, 1.0)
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
