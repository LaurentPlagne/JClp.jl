using JClp
using Test
import MathOptInterface as MOI

@testset "B15: MathOptInterface (JClpMOIExt) LP Compliance & Solver Attributes" begin
    @testset "Direct Optimizer attributes, kwargs, algorithms & edge cases" begin
        opt = JClp.Optimizer()
        @test MOI.is_empty(opt)
        @test MOI.get(opt, MOI.SolverName()) == "JClp"
        @test MOI.get(opt, MOI.SolverVersion()) == string(pkgversion(JClp))
        @test MOI.get(opt, MOI.Silent()) == false
        @test MOI.get(opt, MOI.RawOptimizerAttribute("presolve")) === true
        @test MOI.get(opt, MOI.RawOptimizerAttribute("algorithm")) == "initial"
        @test MOI.get(opt, MOI.RawOptimizerAttribute("max_iterations")) == Int(typemax(Int32))
        @test MOI.get(opt, MOI.RawOptimizerAttribute("perturbation")) == 50
        @test MOI.get(opt, MOI.RawOptimizerAttribute("use_basis_cache")) === true
        @test MOI.get(opt, MOI.RawOptimizerAttribute("defer_warm_perturbation")) === true
        @test MOI.get(opt, MOI.TerminationStatus()) == MOI.OPTIMIZE_NOT_CALLED
        @test MOI.get(opt, MOI.PrimalStatus()) == MOI.NO_SOLUTION
        @test MOI.get(opt, MOI.DualStatus()) == MOI.NO_SOLUTION
        @test MOI.get(opt, MOI.ResultCount()) == 0
        @test MOI.get(opt, MOI.RawStatusString()) == "Optimize not called"

        # Persistent optimizer attributes survive MOI.empty!
        MOI.set(opt, MOI.Silent(), true)
        MOI.set(opt, MOI.RawOptimizerAttribute("presolve"), false)
        MOI.set(opt, MOI.RawOptimizerAttribute("max_iterations"), 1234)
        MOI.set(opt, MOI.RawOptimizerAttribute("algorithm"), "dual")
        MOI.set(opt, MOI.RawOptimizerAttribute("perturbation"), 102)
        MOI.set(opt, MOI.RawOptimizerAttribute("use_basis_cache"), false)
        MOI.set(opt, MOI.RawOptimizerAttribute("defer_warm_perturbation"), false)
        MOI.set(opt, MOI.Name(), "my_lp")
        MOI.empty!(opt)
        @test MOI.is_empty(opt)
        @test MOI.get(opt, MOI.Silent()) == true
        @test MOI.get(opt, MOI.RawOptimizerAttribute("presolve")) === false
        @test MOI.get(opt, MOI.RawOptimizerAttribute("max_iterations")) == 1234
        @test MOI.get(opt, MOI.RawOptimizerAttribute("algorithm")) == "dual"
        @test MOI.get(opt, MOI.RawOptimizerAttribute("perturbation")) == 102
        @test MOI.get(opt, MOI.RawOptimizerAttribute("use_basis_cache")) === false
        @test MOI.get(opt, MOI.RawOptimizerAttribute("defer_warm_perturbation")) === false
        @test MOI.get(opt, MOI.Name()) == ""

        # Invalid RawOptimizerAttribute errors
        @test !MOI.supports(opt, MOI.RawOptimizerAttribute("unknown_param"))
        @test_throws MOI.UnsupportedAttribute MOI.get(opt, MOI.RawOptimizerAttribute("unknown_param"))
        @test_throws MOI.UnsupportedAttribute MOI.set(opt, MOI.RawOptimizerAttribute("unknown_param"), 1)
        @test_throws MOI.SetAttributeNotAllowed MOI.set(opt, MOI.RawOptimizerAttribute("algorithm"), "barrier")
        @test_throws MOI.SetAttributeNotAllowed MOI.set(opt, MOI.RawOptimizerAttribute("presolve"), "yes")
        @test_throws MOI.SetAttributeNotAllowed MOI.set(opt, MOI.RawOptimizerAttribute("max_iterations"), -5)
        @test_throws MOI.SetAttributeNotAllowed MOI.set(opt, MOI.RawOptimizerAttribute("perturbation"), "auto")
        @test_throws MOI.SetAttributeNotAllowed MOI.set(opt, MOI.RawOptimizerAttribute("perturbation"), true)
        @test_throws MOI.SetAttributeNotAllowed MOI.set(opt, MOI.RawOptimizerAttribute("use_basis_cache"), 1)
        @test_throws MOI.SetAttributeNotAllowed MOI.set(opt, MOI.RawOptimizerAttribute("defer_warm_perturbation"), "yes")

        # Keyword constructor, duplicate terms, affine constant, obj constant, & all 3 algorithms
        # min 2*x1 + 3*x2 + 10 s.t. x1 + x2 + 1 >= 5, 0 <= x1 <= 10, x2 >= 0 -> opt x1=4, x2=0, obj=18
        for alg in ("initial", "dual", "primal"), presolve in (true, false)
            src = MOI.Utilities.Model{Float64}()
            x = MOI.add_variables(src, 2)
            MOI.add_constraint(src, x[1], MOI.GreaterThan(0.0))
            MOI.add_constraint(src, x[1], MOI.LessThan(10.0))
            MOI.add_constraint(
                src,
                MOI.ScalarAffineFunction(
                    [MOI.ScalarAffineTerm(0.5, x[1]), MOI.ScalarAffineTerm(0.5, x[1]), MOI.ScalarAffineTerm(1.0, x[2])],
                    1.0,
                ),
                MOI.GreaterThan(5.0),
            )
            MOI.add_constraint(src, x[2], MOI.GreaterThan(0.0))
            MOI.set(src, MOI.ObjectiveSense(), MOI.MIN_SENSE)
            MOI.set(
                src,
                MOI.ObjectiveFunction{MOI.ScalarAffineFunction{Float64}}(),
                MOI.ScalarAffineFunction(
                    [MOI.ScalarAffineTerm(2.0, x[1]), MOI.ScalarAffineTerm(3.0, x[2])],
                    10.0,
                ),
            )
            o = JClp.Optimizer(; presolve = presolve, algorithm = alg, perturbation = 102, silent = true)
            @test MOI.get(o, MOI.RawOptimizerAttribute("perturbation")) == 102
            imap, copied = MOI.optimize!(o, src)
            @test copied
            @test MOI.get(o, MOI.TerminationStatus()) == MOI.OPTIMAL
            @test MOI.get(o, MOI.PrimalStatus()) == MOI.FEASIBLE_POINT
            @test MOI.get(o, MOI.DualStatus()) == MOI.FEASIBLE_POINT
            @test MOI.get(o, MOI.ResultCount()) == 1
            @test MOI.get(o, MOI.ObjectiveValue()) ≈ 18.0 atol=1e-8
            @test MOI.get(o, MOI.DualObjectiveValue()) ≈ 18.0 atol=1e-8
            @test MOI.get(o, MOI.VariablePrimal(), imap[x[1]]) ≈ 4.0 atol=1e-8
            @test MOI.get(o, MOI.VariablePrimal(), imap[x[2]]) ≈ 0.0 atol=1e-8
            @test MOI.get(o, MOI.SimplexIterations()) >= 0
            @test MOI.get(o, MOI.SolveTimeSec()) >= 0.0
            @test MOI.get(o, MOI.RawStatusString()) == "Optimal"
            @test_throws MOI.ResultIndexBoundsError MOI.get(o, MOI.ObjectiveValue(2))
            @test_throws MOI.ResultIndexBoundsError MOI.get(o, MOI.VariablePrimal(2), imap[x[1]])

            # Re-optimizing in place succeeds identically
            MOI.optimize!(o)
            @test MOI.get(o, MOI.TerminationStatus()) == MOI.OPTIMAL
            @test MOI.get(o, MOI.ObjectiveValue()) ≈ 18.0 atol=1e-8
        end

        # Multiple bounds on same variable, MAX_SENSE, objective constant, and basis status
        src2 = MOI.Utilities.Model{Float64}()
        v = MOI.add_variable(src2)
        c_gt = MOI.add_constraint(src2, v, MOI.GreaterThan(1.0))
        c_lt = MOI.add_constraint(src2, v, MOI.LessThan(5.0))
        MOI.set(src2, MOI.ObjectiveSense(), MOI.MAX_SENSE)
        MOI.set(
            src2,
            MOI.ObjectiveFunction{MOI.ScalarAffineFunction{Float64}}(),
            MOI.ScalarAffineFunction([MOI.ScalarAffineTerm(3.0, v)], 2.5),
        )
        o2 = JClp.Optimizer()
        imap2, _ = MOI.optimize!(o2, src2)
        @test MOI.get(o2, MOI.TerminationStatus()) == MOI.OPTIMAL
        @test MOI.get(o2, MOI.ObjectiveValue()) ≈ 17.5 atol=1e-9
        @test MOI.get(o2, MOI.DualObjectiveValue()) ≈ 17.5 atol=1e-9
        @test MOI.get(o2, MOI.ConstraintDual(), imap2[c_gt]) ≈ 0.0 atol=1e-9
        @test MOI.get(o2, MOI.ConstraintDual(), imap2[c_lt]) ≈ -3.0 atol=1e-9
        @test MOI.get(o2, MOI.VariableBasisStatus(), imap2[v]) == MOI.NONBASIC_AT_UPPER

        # Infinite/contradictory bounds edge cases & ITERATION_LIMIT
        src_inf = MOI.Utilities.Model{Float64}()
        vi = MOI.add_variable(src_inf)
        MOI.add_constraint(src_inf, vi, MOI.GreaterThan(Inf))
        oi = JClp.Optimizer()
        MOI.optimize!(oi, src_inf)
        @test MOI.get(oi, MOI.TerminationStatus()) == MOI.INFEASIBLE
        @test MOI.get(oi, MOI.ResultCount()) == 0
        @test_throws MOI.ResultIndexBoundsError MOI.get(oi, MOI.ObjectiveValue())

        # Empty-variable / empty-row models
        src_empty = MOI.Utilities.Model{Float64}()
        MOI.set(src_empty, MOI.ObjectiveSense(), MOI.MIN_SENSE)
        MOI.set(
            src_empty,
            MOI.ObjectiveFunction{MOI.ScalarAffineFunction{Float64}}(),
            MOI.ScalarAffineFunction(MOI.ScalarAffineTerm{Float64}[], 7.0),
        )
        oe = JClp.Optimizer()
        MOI.optimize!(oe, src_empty)
        @test MOI.get(oe, MOI.TerminationStatus()) == MOI.OPTIMAL
        @test MOI.get(oe, MOI.ObjectiveValue()) ≈ 7.0 atol=1e-9
        @test MOI.get(oe, MOI.DualObjectiveValue()) ≈ 7.0 atol=1e-9

        # max_iterations = 0 on a 2x2 LP needing pivots (presolve=false)
        src_lim = MOI.Utilities.Model{Float64}()
        xl = MOI.add_variables(src_lim, 2)
        MOI.add_constraint.(src_lim, xl, MOI.GreaterThan(0.0))
        MOI.add_constraint(src_lim, 1.0 * xl[1] + 1.0 * xl[2], MOI.LessThan(4.0))
        MOI.add_constraint(src_lim, 2.0 * xl[1] + 1.0 * xl[2], MOI.LessThan(6.0))
        MOI.set(src_lim, MOI.ObjectiveSense(), MOI.MIN_SENSE)
        MOI.set(src_lim, MOI.ObjectiveFunction{MOI.ScalarAffineFunction{Float64}}(), -3.0 * xl[1] - 2.0 * xl[2])
        ol = JClp.Optimizer(; presolve = false, max_iterations = 0)
        MOI.optimize!(ol, src_lim)
        @test MOI.get(ol, MOI.TerminationStatus()) == MOI.ITERATION_LIMIT
        @test MOI.get(ol, MOI.RawStatusString()) == "Iteration limit reached"
        @test MOI.get(ol, MOI.ResultCount()) == 0
    end

    @testset "MOI.Test.runtests (core LP compliance)" begin
        model = MOI.Bridges.full_bridge_optimizer(
            MOI.Utilities.CachingOptimizer(
                MOI.Utilities.UniversalFallback(MOI.Utilities.Model{Float64}()),
                JClp.Optimizer(),
            ),
            Float64,
        )
        config = MOI.Test.Config(
            Float64;
            atol = 1e-6,
            rtol = 1e-6,
        )
        excludes = Any[
            # Integer / binary / SOS / indicator / semicontinuous / semiinteger constraints (LP solver only)
            "test_linear_integer_",
            "test_linear_SOS",
            "test_linear_Indicator",
            "test_linear_Semicontinuous",
            "test_linear_Semiinteger",
            "test_variable_solve_Integer_",
            "test_variable_solve_ZeroOne_",
            "test_constraint_ZeroOne_",
            "test_constraint_Indicator_",
            "test_solve_SOS2_",
            "test_solve_ObjectiveBound_",
            # Quadratic / conic / nonlinear / CP-SAT
            "test_objective_qp_",
            "test_objective_ScalarQuadraticFunction_",
            "test_constraint_qcp_",
            "test_constraint_PrimalStart_DualStart_SecondOrderCone",
            "test_variable_delete_SecondOrderCone",
            r"^test_basic_(ScalarQuadraticFunction|VectorQuadraticFunction|ScalarNonlinearFunction|VectorNonlinearFunction)_",
            r"^test_basic_.*_(Integer|ZeroOne|Semicontinuous|Semiinteger|SOS1|SOS2|Indicator_LessThan|Indicator_GreaterThan|SecondOrderCone|RotatedSecondOrderCone|ExponentialCone|DualExponentialCone|GeometricMeanCone|DualGeometricMeanCone|PowerCone|DualPowerCone|RelativeEntropyCone|DualRelativeEntropyCone|NormInfinityCone|NormOneCone|NormCone|NormSpectralCone|NormNuclearCone|PositiveSemidefiniteConeTriangle|PositiveSemidefiniteConeSquare|HermitianPositiveSemidefiniteConeTriangle|ScaledPositiveSemidefiniteConeTriangle|LogDetConeTriangle|LogDetConeSquare|RootDetConeTriangle|RootDetConeSquare|Complements|AllDifferent|CountDistinct|CountBelongs|CountAtLeast|CountGreaterThan|BinPacking|Circuit|Cumulative|Table|Path|VectorNonlinearOracle)$",
            # Warm-start attributes not supported yet
            "test_model_VariablePrimalStart",
            "test_model_ModelFilter_AbstractVariableAttribute",
            "test_model_ModelFilter_AbstractConstraintAttribute",
            "test_constraint_ConstraintPrimalStart",
            "test_constraint_ConstraintDualStart",
            # Infeasibility certificates & IIS conflict finder not implemented
            "test_solve_DualStatus_INFEASIBILITY_CERTIFICATE",
            "test_solve_conflict_",
            # Unsupported optimizer attributes
            "TimeLimitSec",
            "NumberThreads",
            "NumberOfThreads",
        ]
        MOI.Test.runtests(
            model,
            config;
            include = [
                "test_linear_",
                "test_objective_",
                "test_variable_",
                "test_constraint_",
                "test_solve_",
                "test_basic_",
                "test_model_",
            ],
            exclude = excludes,
            warn_unsupported = false,
        )
    end

    @testset "MOI.Test.runtests (attributes, dual objective & modifications)" begin
        model = MOI.Bridges.full_bridge_optimizer(
            MOI.Utilities.CachingOptimizer(
                MOI.Utilities.UniversalFallback(MOI.Utilities.Model{Float64}()),
                JClp.Optimizer(),
            ),
            Float64,
        )
        config = MOI.Test.Config(
            Float64;
            atol = 1e-6,
            rtol = 1e-6,
        )
        MOI.Test.runtests(
            model,
            config;
            include = [
                "test_attribute_",
                "test_DualObjectiveValue_",
                "test_modification_",
            ],
            exclude = Any[
                "TimeLimitSec",
                "NumberThreads",
                "NumberOfThreads",
                "AbsoluteGapTolerance",
                "RelativeGapTolerance",
                "NodeLimit",
                "ObjectiveLimit",
                "SolutionLimit",
                "scalarquadraticcoefficientchange",
            ],
            warn_unsupported = false,
        )
    end

    @testset "In-place modifications, warm-start reoptimize! & BasisCache" begin
        # 1. Through CachingOptimizer + LazyBridgeOptimizer on a scaled LP:
        #    modifications must NOT trigger copy_to (opt.inner stays ===),
        #    and returning to a prior point uses BasisCache in 0 iterations.
        opt = JClp.Optimizer(; presolve = true, silent = true)
        m = MOI.instantiate(() -> opt; with_bridge_type = Float64)
        x = MOI.add_variables(m, 2)
        c_x1_lo = MOI.add_constraint(m, x[1], MOI.GreaterThan(0.0))
        c_x1_hi = MOI.add_constraint(m, x[1], MOI.LessThan(20.0))
        MOI.add_constraint(m, x[2], MOI.GreaterThan(0.0))
        # Coefficients outside [0.5, 2.0] so equilibrium scaling activates
        c1 = MOI.add_constraint(m, 10.0 * x[1] + 1.0 * x[2], MOI.LessThan(40.0))
        c2 = MOI.add_constraint(m, 1.0 * x[1] + 10.0 * x[2], MOI.LessThan(100.0))
        c3 = MOI.add_constraint(m, 1.0 * x[1], MOI.LessThan(50.0))
        MOI.set(m, MOI.ObjectiveSense(), MOI.MAX_SENSE)
        MOI.set(
            m,
            MOI.ObjectiveFunction{MOI.ScalarAffineFunction{Float64}}(),
            10.0 * x[1] + 1.0 * x[2] + 5.0,
        )
        MOI.optimize!(m)
        inner0 = opt.inner
        @test opt.has_basis
        @test opt.inner.has_scale
        @test MOI.get(m, MOI.TerminationStatus()) == MOI.OPTIMAL
        @test MOI.get(m, MOI.ObjectiveValue()) ≈ 45.0 atol=1e-8
        @test MOI.get(m, MOI.DualObjectiveValue()) ≈ 45.0 atol=1e-8

        # RHS change: stays in-place, TerminationStatus resets until re-solve
        MOI.set(m, MOI.ConstraintSet(), c1, MOI.LessThan(10.0))
        @test MOI.get(m, MOI.TerminationStatus()) == MOI.OPTIMIZE_NOT_CALLED
        @test opt.has_basis
        MOI.optimize!(m)
        @test opt.inner === inner0
        @test MOI.get(m, MOI.TerminationStatus()) == MOI.OPTIMAL
        @test MOI.get(m, MOI.ObjectiveValue()) ≈ 15.0 atol=1e-8
        @test MOI.get(m, MOI.DualObjectiveValue()) ≈ 15.0 atol=1e-8
        @test MOI.get(m, MOI.ConstraintDual(), c1) ≈ -1.0 atol=1e-8

        # Return to initial RHS: BasisCache selects point 1 in 0 iterations
        MOI.set(m, MOI.ConstraintSet(), c1, MOI.LessThan(40.0))
        MOI.optimize!(m)
        @test opt.inner === inner0
        @test MOI.get(m, MOI.SimplexIterations()) == 0
        @test MOI.get(m, MOI.ObjectiveValue()) ≈ 45.0 atol=1e-8
        @test MOI.get(m, MOI.DualObjectiveValue()) ≈ 45.0 atol=1e-8

        # Simultaneous variable bound, row constant, existing matrix coeff,
        # objective coeff and objective constant modifications stay in-place
        MOI.set(m, MOI.ConstraintSet(), c_x1_hi, MOI.LessThan(3.0))
        MOI.set(m, MOI.ConstraintSet(), c_x1_lo, MOI.GreaterThan(0.5))
        MOI.modify(m, c1, MOI.ScalarConstantChange(2.0))
        MOI.modify(m, c1, MOI.ScalarCoefficientChange(x[1], 5.0))
        MOI.modify(
            m,
            MOI.ObjectiveFunction{MOI.ScalarAffineFunction{Float64}}(),
            MOI.ScalarCoefficientChange(x[1], 12.0),
        )
        MOI.modify(
            m,
            MOI.ObjectiveFunction{MOI.ScalarAffineFunction{Float64}}(),
            MOI.ScalarConstantChange(1.5),
        )
        MOI.optimize!(m)
        @test opt.inner === inner0
        @test MOI.get(m, MOI.TerminationStatus()) == MOI.OPTIMAL
        # Compare against a fresh cold solve
        cold_opt = JClp.Optimizer(; presolve = true, silent = true)
        cold = MOI.instantiate(() -> cold_opt; with_bridge_type = Float64)
        cx = MOI.add_variables(cold, 2)
        MOI.add_constraint(cold, cx[1], MOI.GreaterThan(0.5))
        MOI.add_constraint(cold, cx[1], MOI.LessThan(3.0))
        MOI.add_constraint(cold, cx[2], MOI.GreaterThan(0.0))
        cc1 = MOI.add_constraint(cold, 5.0 * cx[1] + 1.0 * cx[2] + 2.0, MOI.LessThan(40.0))
        cc2 = MOI.add_constraint(cold, 1.0 * cx[1] + 10.0 * cx[2], MOI.LessThan(100.0))
        MOI.add_constraint(cold, 1.0 * cx[1], MOI.LessThan(50.0))
        MOI.set(cold, MOI.ObjectiveSense(), MOI.MAX_SENSE)
        MOI.set(
            cold,
            MOI.ObjectiveFunction{MOI.ScalarAffineFunction{Float64}}(),
            12.0 * cx[1] + 1.0 * cx[2] + 1.5,
        )
        MOI.optimize!(cold)
        @test MOI.get(m, MOI.ObjectiveValue()) ≈ MOI.get(cold, MOI.ObjectiveValue()) atol=1e-8
        @test MOI.get(m, MOI.DualObjectiveValue()) ≈ MOI.get(cold, MOI.DualObjectiveValue()) atol=1e-8
        @test MOI.get(m, MOI.VariablePrimal(), x[1]) ≈ MOI.get(cold, MOI.VariablePrimal(), cx[1]) atol=1e-8
        @test MOI.get(m, MOI.VariablePrimal(), x[2]) ≈ MOI.get(cold, MOI.VariablePrimal(), cx[2]) atol=1e-8
        @test MOI.get(m, MOI.ConstraintDual(), c1) ≈ MOI.get(cold, MOI.ConstraintDual(), cc1) atol=1e-8
        @test MOI.get(m, MOI.ConstraintDual(), c2) ≈ MOI.get(cold, MOI.ConstraintDual(), cc2) atol=1e-8

        # Switch ObjectiveSense to MIN_SENSE and replace ObjectiveFunction in-place
        MOI.set(m, MOI.ObjectiveSense(), MOI.MIN_SENSE)
        MOI.set(m, MOI.ObjectiveFunction{MOI.VariableIndex}(), x[1])
        MOI.optimize!(m)
        @test opt.inner === inner0
        @test MOI.get(m, MOI.ObjectiveValue()) ≈ 0.5 atol=1e-8
        @test MOI.get(m, MOI.DualObjectiveValue()) ≈ 0.5 atol=1e-8
        @test MOI.get(m, MOI.ConstraintDual(), c_x1_lo) ≈ 1.0 atol=1e-8

        # Absent sparsity entry triggers ModifyConstraintNotAllowed -> CachingOptimizer falls back to copy_to
        MOI.modify(m, c3, MOI.ScalarCoefficientChange(x[2], 1.0))
        MOI.optimize!(m)
        @test opt.inner !== inner0
        @test MOI.get(m, MOI.TerminationStatus()) == MOI.OPTIMAL
        @test MOI.get(m, MOI.ObjectiveValue()) ≈ 0.5 atol=1e-8

        # Direct optimizer: overlapping variable bounds throw SetAttributeNotAllowed
        src_ovl = MOI.Utilities.Model{Float64}()
        vx = MOI.add_variable(src_ovl)
        c_gt = MOI.add_constraint(src_ovl, vx, MOI.GreaterThan(0.0))
        o_ovl = JClp.Optimizer(; silent = true)
        imap_ovl = MOI.copy_to(o_ovl, src_ovl)
        # Simulate overlapping flag on column 1
        o_ovl.col_bound_flags[1] |= UInt8(4) # _BOUND_EQ
        @test_throws MOI.SetAttributeNotAllowed MOI.set(
            o_ovl, MOI.ConstraintSet(), imap_ovl[c_gt], MOI.GreaterThan(1.0),
        )
        @test_throws MOI.SetAttributeNotAllowed MOI.set(
            o_ovl, MOI.ConstraintSet(), MOI.ConstraintIndex{MOI.VariableIndex,MOI.EqualTo{Float64}}(1), MOI.EqualTo(1.0),
        )

        # Warm-start in-place works with algorithm="primal" and algorithm="dual"
        for alg in ("dual", "primal")
            oa = JClp.Optimizer(; algorithm = alg, presolve = false, use_basis_cache = false, silent = true)
            ma = MOI.instantiate(() -> oa; with_bridge_type = Float64)
            xa = MOI.add_variables(ma, 2)
            MOI.add_constraint.(ma, xa, MOI.GreaterThan(0.0))
            ca = MOI.add_constraint(ma, 1.0 * xa[1] + 1.0 * xa[2], MOI.LessThan(4.0))
            MOI.set(ma, MOI.ObjectiveSense(), MOI.MAX_SENSE)
            MOI.set(ma, MOI.ObjectiveFunction{MOI.ScalarAffineFunction{Float64}}(), 2.0 * xa[1] + 1.0 * xa[2])
            MOI.optimize!(ma)
            ia0 = oa.inner
            @test MOI.get(ma, MOI.ObjectiveValue()) ≈ 8.0 atol=1e-8
            MOI.set(ma, MOI.ConstraintSet(), ca, MOI.LessThan(7.0))
            MOI.optimize!(ma)
            @test oa.inner === ia0
            @test MOI.get(ma, MOI.ObjectiveValue()) ≈ 14.0 atol=1e-8
            @test MOI.get(ma, MOI.DualObjectiveValue()) ≈ 14.0 atol=1e-8
        end
    end
end
