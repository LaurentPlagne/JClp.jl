using JClp
using Test
if !isdefined(@__MODULE__, :check_kkt_optimal)
    include(joinpath(@__DIR__, "kkt_utils.jl"))
end

function _check_kkt(m; tol=1e-7)
    rc_err = 0.0
    for j in 1:m.ncols
        s = m.objective[j]
        for k in m.mat_starts[j]:(m.mat_starts[j + 1] - 1)
            s -= m.mat_elements[k] * m.dual_row_sol[Int(m.mat_indices[k])]
        end
        err = abs(m.reduced_cost[j] - s)
        if err > rc_err
            rc_err = err
        end
    end
    @test rc_err <= tol
    @test all(j -> m.col_lower[j] - tol <= m.col_activity[j] <= m.col_upper[j] + tol, 1:m.ncols)
    @test all(i -> m.row_lower[i] - tol <= m.row_activity[i] <= m.row_upper[i] + tol, 1:m.nrows)
    @test count(s -> (s & JClp.CLP_STATUS_MASK) == JClp.CLP_STATUS_BASIC, m.status) == m.nrows
    @test all(j -> (m.status[j] & JClp.CLP_STATUS_MASK) != JClp.CLP_STATUS_BASIC || abs(m.reduced_cost[j]) <= tol, 1:m.ncols)
    @test all(i -> (m.status[m.ncols + i] & JClp.CLP_STATUS_MASK) != JClp.CLP_STATUS_BASIC || abs(m.dual_row_sol[i]) <= tol, 1:m.nrows)
end

@testset "B13: Pure-Julia Presolve, Postsolve & initial_solve!" begin
    @testset "Presolve reductions (fixed, singletons, forcing, doubleton, free col)" begin
        # min -3x1 - 2x2 + 5x3 + 0*x4
        # s.t. x3 == 2          (row singleton -> fixes x3 = 2)
        #      x1 + x2 + x3 <= 6  (after x3=2: x1 + x2 <= 4)
        #      2x1 + x2 <= 6
        #      x4 - x1 == 0     (doubleton eq -> x4 = x1, x4 free)
        #      x1, x2 >= 0, x3 >= 0, x4 free
        # Optimal: x1=2, x2=2, x3=2, x4=2, obj = -6 - 4 + 10 = 0
        m = JClp.ClpSimplexModel()
        JClp.load_problem!(
            m, 4, 4,
            Int32[1, 4, 6, 8, 9],
            Int32[2, 3, 4, 2, 3, 1, 2, 4],
            Float64[1.0, 2.0, -1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
            Float64[0.0, 0.0, 0.0, -1e30],
            Float64[1e30, 1e30, 1e30, 1e30],
            Float64[-3.0, -2.0, 5.0, 0.0],
            Float64[2.0, -1e30, -1e30, 0.0],
            Float64[2.0, 6.0, 6.0, 0.0],
        )
        ps = JClp.presolve(m)
        @test ps.status == 0
        @test ps.red_nrows == 2
        @test ps.red_ncols == 2

        st = JClp.initial_solve!(m)
        @test st == JClp.CLP_STATUS_OPTIMAL
        @test m.objective_value ≈ 0.0 atol=1e-9
        @test m.col_activity[1] ≈ 2.0 atol=1e-9
        @test m.col_activity[2] ≈ 2.0 atol=1e-9
        @test m.col_activity[3] ≈ 2.0 atol=1e-9
        @test m.col_activity[4] ≈ 2.0 atol=1e-9
        _check_kkt(m; tol=1e-9)
    end

    @testset "Presolve detects infeasibility immediately (0 simplex iterations)" begin
        # x1 + x2 <= 2, x1 >= 3, x2 >= 0 -> infeasible in presolve!
        m = JClp.ClpSimplexModel()
        JClp.load_problem!(
            m, 1, 2,
            Int32[1, 2, 3], Int32[1, 1], Float64[1.0, 1.0],
            Float64[3.0, 0.0], Float64[1e30, 1e30], Float64[1.0, 1.0],
            Float64[-1e30], Float64[2.0],
        )
        st = JClp.initial_solve!(m)
        @test st == JClp.CLP_STATUS_PRIMAL_INFEAS
        @test m.number_iterations == 0
    end

    @testset "initial_solve! on Sample MPS models matches exact Clp objectives" begin
        sample_dir = "/Users/laurentplagne/Projects/Clp/parity/data/Sample"
        if isdir(sample_dir)
            cases = [
                ("afiro.mps",  -464.7531428571429),
                ("brandy.mps", 1518.509896488128),
                ("e226.mps",    -11.6389290663705),
                ("finnis.mps", 172791.0655956116),
                ("p0201.mps",  6875.0),
                ("p0548.mps",   315.2549),
            ]
            for (fname, exp_obj) in cases
                path = joinpath(sample_dir, fname)
                isfile(path) || continue
                m = JClp.ClpSimplexModel()
                JClp.read_mps!(m, path)
                st = JClp.initial_solve!(m)
                @test st == JClp.CLP_STATUS_OPTIMAL
                @test m.objective_value ≈ exp_obj rtol=1e-5 atol=1e-4
                _check_kkt(m; tol=1e-6)
            end
        end
    end

    @testset "Dual KKT postsolve for implied-free substitution, slack singleton & max sense" begin
        # Implied-free length-2 column substitution (_PS_ACT_SUBST):
        # x1 appears in equality row 1 (len 3) and inequality row 2;
        # bounds on x2 in [0, 2], x3 in [0, 3] imply x1 in [1, 6] subset [0, 10].
        for (sense, exp_obj) in ((1.0, -8.5), (-1.0, 10.0))
            m = JClp.ClpSimplexModel()
            JClp.load_problem!(
                m, 4, 4,
                Int32[1, 3, 7, 10, 13],
                Int32[1, 2,  1, 2, 3, 4,  1, 3, 4,  2, 3, 4],
                Float64[1.0, 1.0,  1.0, 2.0, 1.0, 1.0,  1.0, 1.0, -1.0,  1.0, 1.0, 2.0],
                Float64[0.0, 0.0, 0.0, 0.0],
                Float64[10.0, 2.0, 3.0, 5.0],
                Float64[2.0, 1.0, -3.0, -1.0],
                Float64[6.0, -1e30, 2.0, -1e30],
                Float64[6.0, 10.0, 1e30, 6.0];
                obj_sense = sense,
            )
            ps = JClp.presolve(m)
            @test ps.status == 0
            @test ps.red_nrows < m.nrows
            @test any(a -> a.kind == JClp._PS_ACT_SUBST, ps.actions)

            st = JClp.initial_solve!(m)
            @test st == JClp.CLP_STATUS_OPTIMAL
            @test m.objective_value ≈ exp_obj atol=1e-9
            _check_kkt(m; tol=1e-9)
        end

        # Zero-cost inequality column singleton (_PS_ACT_SLACK_SINGLETON):
        for (sense, obj_vec, exp_obj) in (
            (1.0, Float64[-3.0, -2.0, 0.0], -10.0),
            (-1.0, Float64[3.0, 2.0, 0.0], 10.0),
        )
            m = JClp.ClpSimplexModel()
            JClp.load_problem!(
                m, 3, 3,
                Int32[1, 4, 7, 8],
                Int32[1, 2, 3,  1, 2, 3,  1],
                Float64[1.0, 1.0, 2.0,  1.0, 2.0, 1.0,  -1.0],
                Float64[0.0, 0.0, 0.0],
                Float64[4.0, 4.0, 2.0],
                obj_vec,
                Float64[-1e30, 3.0, -1e30],
                Float64[2.0, 1e30, 6.0];
                obj_sense = sense,
            )
            ps = JClp.presolve(m)
            @test ps.status == 0
            @test ps.red_ncols < m.ncols
            @test any(a -> a.kind == JClp._PS_ACT_SLACK_SINGLETON, ps.actions)

            st = JClp.initial_solve!(m)
            @test st == JClp.CLP_STATUS_OPTIMAL
            @test m.objective_value ≈ exp_obj atol=1e-9
            _check_kkt(m; tol=1e-9)
        end
    end

    @testset "P2 reductions: dual fixing, col_len==3 subst, duplicate rows, shadow redundant bounds" begin
        # (a) Sign-definite dual fixing: min and max sense, lower and upper bound fixing
        for (sense, obj_vec, exp_x1, exp_x2, exp_obj) in (
            # min 2x1 - 3x2 + x3
            # r1: x1 - x2 + x3 <= 4   (x1: c>=0, a>0 in <= -> fix x1=1; x2: c<=0, a<0 in <= -> fix x2=3)
            # r2: -x1 + x2 + x3 >= 1  (x1: c>=0, a<0 in >= -> ok; x2: c<=0, a>0 in >= -> ok)
            # x1 in [1, 5], x2 in [0, 3], x3 in [0, 10]
            # After x1=1, x2=3: r1: x3 <= 6, r2: x3 >= -1 -> x3=0
            (1.0, Float64[2.0, -3.0, 1.0], 1.0, 3.0, 2.0 - 9.0),
            (-1.0, Float64[-2.0, 3.0, -1.0], 1.0, 3.0, -2.0 + 9.0),
        )
            m = JClp.ClpSimplexModel()
            JClp.load_problem!(
                m, 2, 3,
                Int32[1, 3, 5, 7],
                Int32[1, 2,  1, 2,  1, 2],
                Float64[1.0, -1.0,  -1.0, 1.0,  1.0, 1.0],
                Float64[1.0, 0.0, 0.0],
                Float64[5.0, 3.0, 10.0],
                obj_vec,
                Float64[-1e30, 1.0],
                Float64[4.0, 1e30];
                obj_sense = sense,
            )
            ps = JClp.presolve(m)
            @test ps.status == 0
            @test ps.red_ncols == 0
            @test ps.red_nrows == 0
            @test count(a -> a.kind == JClp._PS_ACT_FIXED_COL, ps.actions) == 3

            st = JClp.initial_solve!(m)
            @test st == JClp.CLP_STATUS_OPTIMAL
            @test m.col_activity[1] ≈ exp_x1 atol=1e-9
            @test m.col_activity[2] ≈ exp_x2 atol=1e-9
            @test m.objective_value ≈ exp_obj atol=1e-9
            assert_kkt_optimal(m; tol=1e-8)
        end

        # (b) Implied-free col_len == 3 substitution (_PS_ACT_SUBST with col2 == 2)
        for sense in (1.0, -1.0)
            # x1 in eq r1 (x1 + x2 + x3 = 6), r2 (x1 + 2x2 + x4 <= 10), r3 (x1 - x3 + x4 >= 1)
            # Bounds x2 in [0, 2], x3 in [0, 3] imply x1 in [1, 6] subset [0, 10] -> implied free!
            m_ps = JClp.ClpSimplexModel()
            m_ref = JClp.ClpSimplexModel()
            for mm in (m_ps, m_ref)
                JClp.load_problem!(
                    mm, 4, 4,
                    Int32[1, 4, 7, 10, 13],
                    Int32[1, 2, 3,  1, 2, 4,  1, 3, 4,  2, 3, 4],
                    Float64[1.0, 1.0, 1.0,  1.0, 2.0, 1.0,  1.0, -1.0, 1.0,  1.0, 1.0, 2.0],
                    Float64[0.0, 0.0, 0.0, 0.0],
                    Float64[10.0, 2.0, 3.0, 5.0],
                    sense .* Float64[2.0, 1.0, -3.0, -1.0],
                    Float64[6.0, -1e30, 1.0, -1e30],
                    Float64[6.0, 10.0, 1e30, 6.0];
                    obj_sense = sense,
                )
            end
            ps = JClp.presolve(m_ps)
            @test ps.status == 0
            @test any(a -> a.kind == JClp._PS_ACT_SUBST && a.col2 == Int32(2), ps.actions)
            @test JClp.initial_solve!(m_ps) == JClp.CLP_STATUS_OPTIMAL
            @test JClp.initial_solve!(m_ref; do_presolve=false) == JClp.CLP_STATUS_OPTIMAL
            @test m_ps.objective_value ≈ m_ref.objective_value atol=1e-9
            assert_kkt_optimal(m_ps; tol=1e-8)
        end

        # (c) Parallel / duplicate rows (_PS_ACT_DUP_ROW): alpha > 0, alpha < 0, and equality formation
        for (alpha, r1_lo, r1_hi, r2_lo, r2_hi, obj_base, sense) in (
            ( 2.0,   1.0,  10.0, -1e30,  8.0, [-2.0, -1.0],  1.0), # alpha > 0, i2 owns hi
            ( 2.0,   1.0,  10.0, -1e30,  8.0, [ 2.0,  1.0],  1.0), # alpha > 0, i1 owns lo
            (-3.0, -1e30,  10.0, -1e30, -6.0, [ 3.0,  2.0],  1.0), # alpha < 0, i2 owns lo
            (-3.0, -1e30,  10.0, -1e30, -6.0, [-3.0, -2.0], -1.0), # alpha < 0, max sense
            ( 1.0,   5.0,  1e30, -1e30,  5.0, [ 2.0,  1.0],  1.0), # eq formed: i1 owns lo
            ( 1.0,   5.0,  1e30, -1e30,  5.0, [-2.0, -1.0],  1.0), # eq formed: i2 owns hi
            ( 1.0,   5.0,  1e30, -1e30,  5.0, [-2.0, -1.0], -1.0), # eq formed: max sense
        )
            m_ps = JClp.ClpSimplexModel()
            m_ref = JClp.ClpSimplexModel()
            for mm in (m_ps, m_ref)
                JClp.load_problem!(
                    mm, 3, 2,
                    Int32[1, 4, 7],
                    Int32[1, 2, 3,  1, 2, 3],
                    Float64[1.0, alpha, 1.0,  2.0, 2.0 * alpha, 3.0],
                    Float64[0.0, 0.0],
                    Float64[10.0, 10.0],
                    sense .* obj_base,
                    Float64[r1_lo, r2_lo, -1e30],
                    Float64[r1_hi, r2_hi,  9.0];
                    obj_sense = sense,
                )
            end
            ps = JClp.presolve(m_ps)
            @test ps.status == 0
            @test any(a -> a.kind == JClp._PS_ACT_DUP_ROW, ps.actions)
            @test ps.red_nrows <= 2
            @test JClp.initial_solve!(m_ps) == JClp.CLP_STATUS_OPTIMAL
            @test JClp.initial_solve!(m_ref; do_presolve=false) == JClp.CLP_STATUS_OPTIMAL
            @test m_ps.objective_value ≈ m_ref.objective_value atol=1e-9
            assert_kkt_optimal(m_ps; tol=1e-8)
        end

        # (d) Shadow implied bounds relax strictly redundant row side without mutating col_lo/col_hi
        m_sh = JClp.ClpSimplexModel()
        m_sh_ref = JClp.ClpSimplexModel()
        for mm in (m_sh, m_sh_ref)
            # r1: 2x1 + x2 <= 6 (implies imp_hi[x1]=3, imp_hi[x2]=6)
            # r2: 1 <= x1 + 2x2 <= 20 (imp_max_act=15 < 20 -> r2 upper side relaxed; col_upper stays 10)
            JClp.load_problem!(
                mm, 2, 2,
                Int32[1, 3, 5],
                Int32[1, 2,  1, 2],
                Float64[2.0, 1.0,  1.0, 2.0],
                Float64[0.0, 0.0],
                Float64[10.0, 10.0],
                Float64[-1.0, -3.0],
                Float64[-1e30, 1.0],
                Float64[6.0, 20.0],
            )
        end
        ps_sh = JClp.presolve(m_sh)
        @test ps_sh.status == 0
        @test ps_sh.red_nrows == 2
        @test ps_sh.reduced.row_upper[2] > JClp._PS_INF
        @test all(==(10.0), ps_sh.reduced.col_upper)
        @test JClp.initial_solve!(m_sh) == JClp.CLP_STATUS_OPTIMAL
        @test JClp.initial_solve!(m_sh_ref; do_presolve=false) == JClp.CLP_STATUS_OPTIMAL
        @test m_sh.objective_value ≈ m_sh_ref.objective_value atol=1e-9
        assert_kkt_optimal(m_sh; tol=1e-8)

        # (e) Degenerate _PS_ACT_DOUBLETON swap (abs(rc2) <= 1e-12 at doubleton-tightened bound)
        m_deg = JClp.ClpSimplexModel()
        # r1: -x1 + x2 = 0 (x1 in [0, 5], x2 in [0, 100] -> doubleton tightens x2 <= 5)
        # r2: x2 + x3 >= 5, r3: x2 + 2x3 <= 10, x3 in [0, 10]
        # Keeps x2 in reduced LP (2 non-parallel ineq rows, one >= and one <=)
        JClp.load_problem!(
            m_deg, 3, 3,
            Int32[1, 2, 5, 7],
            Int32[1,  1, 2, 3,  2, 3],
            Float64[-1.0,  1.0, 1.0, 1.0,  1.0, 2.0],
            Float64[0.0, 0.0, 0.0],
            Float64[5.0, 100.0, 10.0],
            Float64[0.0, 0.0, 1.0],
            Float64[0.0, 5.0, -1e30],
            Float64[0.0, 1e30, 10.0],
        )
        ps_deg = JClp.presolve(m_deg)
        dbl = findfirst(a -> a.kind == JClp._PS_ACT_DOUBLETON, ps_deg.actions)
        @test dbl !== nothing
        # Manually set reduced solution with x2 at tight_hi2=5.0, AT_UPPER, rc2=0.0
        red = ps_deg.reduced
        @test red.nrows == 2 && red.ncols == 2
        red.problem_status = JClp.CLP_STATUS_OPTIMAL
        red.col_activity .= [5.0, 0.0]
        red.row_activity .= [5.0, 5.0]
        red.dual_row_sol .= [0.0, 0.0]
        red.reduced_cost .= [0.0, 1.0]
        red.status .= [JClp._sb_set_status(UInt8(0), JClp.CLP_STATUS_AT_UPPER),
                       JClp._sb_set_status(UInt8(0), JClp.CLP_STATUS_AT_LOWER),
                       JClp._sb_set_status(UInt8(0), JClp.CLP_STATUS_BASIC),
                       JClp._sb_set_status(UInt8(0), JClp.CLP_STATUS_BASIC)]
        JClp.postsolve!(m_deg, ps_deg)
        @test JClp._sb_get_status(m_deg.status[2]) == JClp.CLP_STATUS_BASIC
        @test JClp._sb_get_status(m_deg.status[1]) == JClp.CLP_STATUS_AT_UPPER
        assert_kkt_optimal(m_deg; tol=1e-8)
    end

    @testset "_PS_ACT_BOUND_TIGHTEN: 1-for-1 postsolve swap & degenerate warm-start KKT polish" begin
        # 1. End-to-end initial_solve! parity with _PS_ACT_BOUND_TIGHTEN (upper & lower, min & max)
        for sense in (1.0, -1.0)
            m_bt = JClp.ClpSimplexModel()
            m_bt_ref = JClp.ClpSimplexModel()
            for mm in (m_bt, m_bt_ref)
                JClp.load_problem!(
                    mm, 3, 2,
                    Int32[1, 4, 7],
                    Int32[1, 2, 3,  1, 2, 3],
                    Float64[1.0, 2.0, 1.0,  1.0, 1.0, 3.0],
                    Float64[0.0, 0.0],
                    Float64[10.0, 1e30],
                    sense .* Float64[10.0, -1.0],
                    Float64[-1e30, -1e30, 3.0],
                    Float64[5.0, 8.0, 1e30];
                    obj_sense = sense,
                )
            end
            ps_bt = JClp.presolve(m_bt)
            @test any(a -> a.kind == JClp._PS_ACT_BOUND_TIGHTEN && a.col1 == Int32(2) && a.row == Int32(1), ps_bt.actions)
            @test JClp.initial_solve!(m_bt) == JClp.CLP_STATUS_OPTIMAL
            @test JClp.initial_solve!(m_bt_ref; do_presolve=false) == JClp.CLP_STATUS_OPTIMAL
            @test m_bt.objective_value ≈ m_bt_ref.objective_value atol=1e-9
            assert_kkt_optimal(m_bt; tol=1e-8)
        end

        # 2. Explicit 1-for-1 postsolve swap when source row i is BASIC
        m_swap = JClp.ClpSimplexModel()
        JClp.load_problem!(
            m_swap, 3, 2,
            Int32[1, 4, 7],
            Int32[1, 2, 3,  1, 2, 3],
            Float64[1.0, 2.0, 1.0,  1.0, 1.0, 3.0],
            Float64[0.0, 0.0],
            Float64[10.0, 1e30],
            Float64[10.0, -1.0],
            Float64[-1e30, -1e30, 3.0],
            Float64[5.0, 8.0, 1e30],
        )
        ps_swap = JClp.presolve(m_swap)
        @test any(a -> a.kind == JClp._PS_ACT_BOUND_TIGHTEN, ps_swap.actions)
        red_s = ps_swap.reduced
        red_s.problem_status = JClp.CLP_STATUS_OPTIMAL
        red_s.col_activity .= [0.0, red_s.col_upper[2]]
        red_s.row_activity .= [red_s.col_upper[2], red_s.col_upper[2], 3.0 * red_s.col_upper[2]]
        red_s.dual_row_sol .= [0.0, 0.0, 0.0]
        red_s.reduced_cost .= [10.0, -1.0]
        red_s.status .= [
            JClp._sb_set_status(UInt8(0), JClp.CLP_STATUS_AT_LOWER),
            JClp._sb_set_status(UInt8(0), JClp.CLP_STATUS_AT_UPPER),
            JClp._sb_set_status(UInt8(0), JClp.CLP_STATUS_BASIC),
            JClp._sb_set_status(UInt8(0), JClp.CLP_STATUS_BASIC),
            JClp._sb_set_status(UInt8(0), JClp.CLP_STATUS_BASIC),
        ]
        JClp.postsolve!(m_swap, ps_swap)
        @test JClp._sb_get_status(m_swap.status[2]) == JClp.CLP_STATUS_BASIC
        @test JClp._sb_get_status(m_swap.status[3]) == JClp.CLP_STATUS_AT_UPPER
        @test m_swap.dual_row_sol[1] ≈ -1.0 atol=1e-9
        @test m_swap.reduced_cost[2] ≈ 0.0 atol=1e-9
        assert_kkt_optimal(m_swap; tol=1e-8)

        # 3. Explicit 1-for-1 postsolve swap when source row i is nonbasic with n_basic_c2 == 1
        m_deg1 = JClp.ClpSimplexModel()
        JClp.load_problem!(
            m_deg1, 3, 2,
            Int32[1, 4, 7],
            Int32[1, 2, 3,  1, 2, 3],
            Float64[1.0, 2.0, 1.0,  1.0, 1.0, 3.0],
            Float64[0.0, 0.0],
            Float64[10.0, 1e30],
            Float64[-0.5, -1.0],
            Float64[-1e30, -1e30, 3.0],
            Float64[5.0, 8.0, 1e30],
        )
        ps_deg1 = JClp.presolve(m_deg1)
        @test any(a -> a.kind == JClp._PS_ACT_BOUND_TIGHTEN && a.col1 == Int32(2), ps_deg1.actions)
        red_d1 = ps_deg1.reduced
        red_d1.problem_status = JClp.CLP_STATUS_OPTIMAL
        red_d1.col_activity .= [0.0, red_d1.col_upper[2]]
        red_d1.row_activity .= [red_d1.col_upper[2], red_d1.col_upper[2], 3.0 * red_d1.col_upper[2]]
        red_d1.dual_row_sol .= [-0.5, 0.0, 0.0]
        red_d1.reduced_cost .= [0.0, -0.5]
        red_d1.status .= [
            JClp._sb_set_status(UInt8(0), JClp.CLP_STATUS_BASIC),
            JClp._sb_set_status(UInt8(0), JClp.CLP_STATUS_AT_UPPER),
            JClp._sb_set_status(UInt8(0), JClp.CLP_STATUS_AT_UPPER),
            JClp._sb_set_status(UInt8(0), JClp.CLP_STATUS_BASIC),
            JClp._sb_set_status(UInt8(0), JClp.CLP_STATUS_BASIC),
        ]
        JClp.postsolve!(m_deg1, ps_deg1)
        @test JClp._sb_get_status(m_deg1.status[2]) == JClp.CLP_STATUS_BASIC
        @test JClp._sb_get_status(m_deg1.status[1]) == JClp.CLP_STATUS_AT_LOWER
        @test m_deg1.dual_row_sol[1] ≈ -1.0 atol=1e-9
        @test m_deg1.reduced_cost[1] ≈ 0.5 atol=1e-9
        assert_kkt_optimal(m_deg1; tol=1e-8)

        # 4. Degenerate n_basic_c2 >= 2 triggers warm-start KKT polish to restore optimality
        m_pol = JClp.ClpSimplexModel()
        JClp.load_problem!(
            m_pol, 2, 3,
            Int32[1, 3, 5, 7],
            Int32[1, 2,  1, 2,  1, 2],
            Float64[1.0, 1.0,  1.0, 2.0,  1.0, 1.0],
            Float64[0.0, 0.0, 0.0],
            Float64[10.0, 10.0, 1e30],
            Float64[-0.5, -0.5, -2.0],
            Float64[-1e30, -1e30],
            Float64[4.0, 4.0],
        )
        ps_pol = JClp.presolve(m_pol)
        @test any(a -> a.kind == JClp._PS_ACT_BOUND_TIGHTEN && a.col1 == Int32(3), ps_pol.actions)
        red_p = ps_pol.reduced
        @test red_p.nrows == 2 && red_p.ncols == 3
        red_p.problem_status = JClp.CLP_STATUS_OPTIMAL
        red_p.col_activity .= [0.0, 0.0, red_p.col_upper[3]]
        red_p.row_activity .= [red_p.col_upper[3], red_p.col_upper[3]]
        red_p.dual_row_sol .= [-0.5, 0.0]
        red_p.reduced_cost .= [0.0, 0.0, -1.5]
        red_p.status .= [
            JClp._sb_set_status(UInt8(0), JClp.CLP_STATUS_BASIC),
            JClp._sb_set_status(UInt8(0), JClp.CLP_STATUS_BASIC),
            JClp._sb_set_status(UInt8(0), JClp.CLP_STATUS_AT_UPPER),
            JClp._sb_set_status(UInt8(0), JClp.CLP_STATUS_AT_UPPER),
            JClp._sb_set_status(UInt8(0), JClp.CLP_STATUS_AT_UPPER),
        ]
        JClp.postsolve!(m_pol, ps_pol)
        @test JClp._ps_kkt_residual(m_pol) > 1.0e-6
        JClp.scale_model!(m_pol; mode = m_pol.scaling_flag)
        m_pol.has_row_copy = false
        m_pol.basis_hash = UInt64(0)
        m_pol.drs_weights_stale = true
        st_pol = JClp.dual!(m_pol; warm_start = true, scaling = m_pol.scaling_flag, crash = false)
        @test st_pol == JClp.CLP_STATUS_OPTIMAL
        @test JClp._ps_kkt_residual(m_pol) <= 1.0e-6
        assert_kkt_optimal(m_pol; tol=1e-8)

        # 5. End-to-end initial_solve! warm-start KKT polish on e226.mps (if available)
        e226_path = "/Users/laurentplagne/Projects/Clp/parity/data/Sample/e226.mps"
        if isfile(e226_path)
            m_e = JClp.ClpSimplexModel()
            JClp.read_mps!(m_e, e226_path)
            ps_e = JClp.presolve(m_e)
            @test JClp.dual!(ps_e.reduced; crash = true) == JClp.CLP_STATUS_OPTIMAL
            JClp.postsolve!(m_e, ps_e)
            @test JClp._ps_kkt_residual(m_e) > 1.0e-6

            m_e2 = JClp.ClpSimplexModel()
            JClp.read_mps!(m_e2, e226_path)
            @test JClp.initial_solve!(m_e2) == JClp.CLP_STATUS_OPTIMAL
            @test JClp._ps_kkt_residual(m_e2) <= 1.0e-6
            assert_kkt_optimal(m_e2; tol=1e-6)
        end
    end
end
