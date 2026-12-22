# Pure idiomatic 1-based Julia LP Presolve, Postsolve, and initial_solve! (Phase B — B13).
# Zero Ptr, zero unsafe_load/unsafe_store!, zero PodView, --trim=safe clean.
# Implements reversible LP presolve passes (fixed/empty cols, empty rows, row singletons,
# sign-definite dual fixing, forcing/redundant rows with shadow implied bounds,
# parallel/duplicate rows, free/implied-free col singletons, zero-cost slack singletons,
# doubleton equalities, multi-row implied-free substitution for col_len in (2, 3))
# with flat pool CSC/CSR storage, exact primal/dual postsolve, and standalone ClpSimplexModel integration.

const _PS_INF = 1.0e20
const _PS_ACT_FIXED_COL       = Int8(1)  # col j fixed at val
const _PS_ACT_EMPTY_ROW       = Int8(2)  # row i removed (empty or redundant)
const _PS_ACT_DOUBLETON       = Int8(3)  # eq row i: a1*x1 + a2*x2 = rhs -> x1 = (rhs - a2*x2)/a1
const _PS_ACT_COL_SINGLETON   = Int8(4)  # eq row i, col j singleton: a*x_j + sum(row_i) = rhs
const _PS_ACT_SLACK_SINGLETON = Int8(5)  # ineq row i, zero-cost col j singleton: rlo <= a*x_j + sum(row_i) <= rhi
const _PS_ACT_ROW_SINGLETON   = Int8(6)  # row singleton: rlo <= a*x_j <= rhi
const _PS_ACT_SUBST           = Int8(7)  # multi-row implied-free col j (col_len in (2, 3)): eq r_piv -> n_other rows
const _PS_ACT_FORCING_ROW     = Int8(8)  # forcing row i forces cols to bounds; dual y_i fixes worst dual infeas
const _PS_ACT_DUP_ROW         = Int8(9)  # parallel/duplicate row i2 = alpha * i1 merged into i1
const _PS_ACT_BOUND_TIGHTEN   = Int8(10) # primal implied bound tightening on col j from src_row i

struct _PresolveAction
    kind::Int8
    row::Int32
    col1::Int32
    col2::Int32
    val1::Float64     # fixed_val / rhs / slack a / row_sing a / subst rhs_piv / dup alpha
    val2::Float64     # fixed c_min / a1 / coeff / slack col_lo / row_sing old_lo / subst a_piv / dup lo1
    val3::Float64     # a2 / c_orig / slack col_hi / row_sing old_hi / dup hi1
    val4::Float64     # doubleton c1_min / slack old_rlo / row_sing rlo / subst c_min / dup lo2
    val5::Float64     # doubleton tight_lo2 / slack old_rhi / row_sing rhi / dup hi2
    val6::Float64     # doubleton tight_hi2
    aux_start::Int32  # slice into aux arrays for FIXED_COL / DOUBLETON / COL_SINGLETON / SLACK_SINGLETON / SUBST / FORCING_ROW
    aux_len::Int32
end

struct _PresolvedProblem
    orig_nrows::Int
    orig_ncols::Int
    red_nrows::Int
    red_ncols::Int
    obj_sense::Float64
    obj_offset_delta::Float64
    col_map::Vector{Int32}       # red_col -> orig_col
    row_map::Vector{Int32}       # red_row -> orig_row
    col_active::Vector{Bool}
    row_active::Vector{Bool}
    actions::Vector{_PresolveAction}
    aux_cols::Vector{Int32}
    aux_vals::Vector{Float64}
    status::Int                  # 0 = ok, 1 = primal infeasible, 2 = unbounded
    reduced::ClpSimplexModel
end

# Dynamic flat-pool CSC & CSR incidence lists for fast O(nnz), low-allocation presolve reductions
mutable struct _PresolveWork
    nrows::Int
    ncols::Int
    obj_sense::Float64
    obj_offset_delta::Float64
    col_lo::Vector{Float64}
    col_hi::Vector{Float64}
    cost::Vector{Float64}        # minimization cost = obj_sense * objective
    row_lo::Vector{Float64}
    row_hi::Vector{Float64}
    col_active::Vector{Bool}
    row_active::Vector{Bool}
    # Flat CSC pool with per-col elbow room
    col_starts::Vector{Int32}
    col_len::Vector{Int32}
    col_cap::Vector{Int32}
    col_rows::Vector{Int32}
    col_vals::Vector{Float64}
    col_pool_end::Int32
    # Flat CSR pool with per-row elbow room
    row_starts::Vector{Int32}
    row_len::Vector{Int32}
    row_cap::Vector{Int32}
    row_cols::Vector{Int32}
    row_vals::Vector{Float64}
    row_pool_end::Int32
    # Reusable shadow implied-bound & scratch buffers (zero per-pass alloc)
    imp_lo::Vector{Float64}
    imp_hi::Vector{Float64}
    imp_lo_src::Vector{Int32}
    imp_hi_src::Vector{Int32}
    row_locked::Vector{Bool}
    row_relaxed::Vector{Bool}
    scratch_i1::Vector{Int32}
    scratch_f1::Vector{Float64}
    dup_cand::Vector{Tuple{Int32,UInt64,Float64,Int32}}
    dup_i1::Vector{Int32}
    dup_v1::Vector{Float64}
    dup_i2::Vector{Int32}
    dup_v2::Vector{Float64}
    actions::Vector{_PresolveAction}
    aux_cols::Vector{Int32}
    aux_vals::Vector{Float64}
    tol::Float64
end

function _pw_init(m::ClpSimplexModel)::_PresolveWork
    nrows = m.nrows
    ncols = m.ncols
    starts = m.mat_starts
    indices = m.mat_indices
    elems = m.mat_elements

    row_counts = zeros(Int32, nrows)
    col_counts = zeros(Int32, ncols)
    nnz_total = 0
    @inbounds for j in 1:ncols
        s = Int(starts[j])
        e = Int(starts[j + 1]) - 1
        cnt = Int32(0)
        for k in s:e
            elems[k] == 0.0 && continue
            row_counts[Int(indices[k])] += Int32(1)
            cnt += Int32(1)
        end
        col_counts[j] = cnt
        nnz_total += Int(cnt)
    end

    col_starts = Vector{Int32}(undef, ncols)
    col_len = zeros(Int32, ncols)
    col_cap = Vector{Int32}(undef, ncols)
    cpos = 1
    @inbounds for j in 1:ncols
        cnt = Int(col_counts[j])
        cap = cnt == 0 ? 0 : cnt + max(2, cnt ÷ 2)
        col_starts[j] = Int32(cpos)
        col_cap[j] = Int32(cap)
        cpos += cap
    end
    col_pool_end = Int32(cpos)
    col_rows = Vector{Int32}(undef, cpos - 1)
    col_vals = Vector{Float64}(undef, cpos - 1)

    row_starts = Vector{Int32}(undef, nrows)
    row_len = zeros(Int32, nrows)
    row_cap = Vector{Int32}(undef, nrows)
    rpos = 1
    @inbounds for ir in 1:nrows
        cnt = Int(row_counts[ir])
        cap = cnt == 0 ? 0 : cnt + max(2, cnt ÷ 2)
        row_starts[ir] = Int32(rpos)
        row_cap[ir] = Int32(cap)
        rpos += cap
    end
    row_pool_end = Int32(rpos)
    row_cols = Vector{Int32}(undef, rpos - 1)
    row_vals = Vector{Float64}(undef, rpos - 1)

    @inbounds for j in 1:ncols
        s = Int(starts[j])
        e = Int(starts[j + 1]) - 1
        cs = Int(col_starts[j])
        cl = 0
        j32 = Int32(j)
        for k in s:e
            v = elems[k]
            v == 0.0 && continue
            ir = Int(indices[k])
            col_rows[cs + cl] = Int32(ir)
            col_vals[cs + cl] = v
            cl += 1
            rl = Int(row_len[ir])
            rp = Int(row_starts[ir]) + rl
            row_cols[rp] = j32
            row_vals[rp] = v
            row_len[ir] = Int32(rl + 1)
        end
        col_len[j] = Int32(cl)
    end

    cost = Vector{Float64}(undef, ncols)
    @inbounds for j in 1:ncols
        cost[j] = m.objective[j] * m.obj_sense
    end

    actions = _PresolveAction[]
    sizehint!(actions, max(16, (nrows + ncols) ÷ 4))
    aux_cols = Int32[]
    aux_vals = Float64[]
    aux_hint = max(32, nnz_total ÷ 4)
    sizehint!(aux_cols, aux_hint)
    sizehint!(aux_vals, aux_hint)

    return _PresolveWork(
        nrows, ncols, m.obj_sense, 0.0,
        copy(m.col_lower), copy(m.col_upper), cost,
        copy(m.row_lower), copy(m.row_upper),
        fill(true, ncols), fill(true, nrows),
        col_starts, col_len, col_cap, col_rows, col_vals, col_pool_end,
        row_starts, row_len, row_cap, row_cols, row_vals, row_pool_end,
        Vector{Float64}(undef, ncols), Vector{Float64}(undef, ncols),
        zeros(Int32, ncols), zeros(Int32, ncols),
        fill(false, nrows), fill(false, nrows),
        Int32[], Float64[],
        Tuple{Int32,UInt64,Float64,Int32}[],
        Int32[], Float64[], Int32[], Float64[],
        actions, aux_cols, aux_vals,
        1.0e-7,
    )
end

@inline function _pw_push_col_entry!(pw::_PresolveWork, j::Int, i::Int32, v::Float64)::Nothing
    @inbounds begin
        l = Int(pw.col_len[j])
        cap = Int(pw.col_cap[j])
        if l < cap
            idx = Int(pw.col_starts[j]) + l
            pw.col_rows[idx] = i
            pw.col_vals[idx] = v
            pw.col_len[j] = Int32(l + 1)
            return nothing
        end
        new_cap = max(4, cap * 2)
        s_old = Int(pw.col_starts[j])
        s_new = Int(pw.col_pool_end)
        needed = s_new + new_cap - 1
        cur_sz = length(pw.col_rows)
        if needed > cur_sz
            alloc_sz = max(needed, cur_sz * 2 + 16)
            resize!(pw.col_rows, alloc_sz)
            resize!(pw.col_vals, alloc_sz)
        end
        for p in 0:(l - 1)
            pw.col_rows[s_new + p] = pw.col_rows[s_old + p]
            pw.col_vals[s_new + p] = pw.col_vals[s_old + p]
        end
        pw.col_rows[s_new + l] = i
        pw.col_vals[s_new + l] = v
        pw.col_starts[j] = Int32(s_new)
        pw.col_cap[j] = Int32(new_cap)
        pw.col_len[j] = Int32(l + 1)
        pw.col_pool_end = Int32(s_new + new_cap)
    end
    return nothing
end

@inline function _pw_push_row_entry!(pw::_PresolveWork, i::Int, j::Int32, v::Float64)::Nothing
    @inbounds begin
        l = Int(pw.row_len[i])
        cap = Int(pw.row_cap[i])
        if l < cap
            idx = Int(pw.row_starts[i]) + l
            pw.row_cols[idx] = j
            pw.row_vals[idx] = v
            pw.row_len[i] = Int32(l + 1)
            return nothing
        end
        new_cap = max(4, cap * 2)
        s_old = Int(pw.row_starts[i])
        s_new = Int(pw.row_pool_end)
        needed = s_new + new_cap - 1
        cur_sz = length(pw.row_cols)
        if needed > cur_sz
            alloc_sz = max(needed, cur_sz * 2 + 16)
            resize!(pw.row_cols, alloc_sz)
            resize!(pw.row_vals, alloc_sz)
        end
        for p in 0:(l - 1)
            pw.row_cols[s_new + p] = pw.row_cols[s_old + p]
            pw.row_vals[s_new + p] = pw.row_vals[s_old + p]
        end
        pw.row_cols[s_new + l] = j
        pw.row_vals[s_new + l] = v
        pw.row_starts[i] = Int32(s_new)
        pw.row_cap[i] = Int32(new_cap)
        pw.row_len[i] = Int32(l + 1)
        pw.row_pool_end = Int32(s_new + new_cap)
    end
    return nothing
end

@inline function _pw_remove_from_row!(pw::_PresolveWork, i::Int, j::Int)::Nothing
    @inbounds begin
        l = Int(pw.row_len[i])
        l == 0 && return nothing
        s = Int(pw.row_starts[i])
        e = s + l - 1
        for k in s:e
            if Int(pw.row_cols[k]) == j
                pw.row_cols[k] = pw.row_cols[e]
                pw.row_vals[k] = pw.row_vals[e]
                pw.row_len[i] = Int32(l - 1)
                return nothing
            end
        end
    end
    return nothing
end

@inline function _pw_remove_from_col!(pw::_PresolveWork, j::Int, i::Int)::Nothing
    @inbounds begin
        l = Int(pw.col_len[j])
        l == 0 && return nothing
        s = Int(pw.col_starts[j])
        e = s + l - 1
        for k in s:e
            if Int(pw.col_rows[k]) == i
                pw.col_rows[k] = pw.col_rows[e]
                pw.col_vals[k] = pw.col_vals[e]
                pw.col_len[j] = Int32(l - 1)
                return nothing
            end
        end
    end
    return nothing
end

@inline function _pw_add_entry!(pw::_PresolveWork, i::Int, j::Int, delta::Float64)::Nothing
    delta == 0.0 && return nothing
    @inbounds begin
        rl = Int(pw.row_len[i])
        rs = Int(pw.row_starts[i])
        re = rs + rl - 1
        for k in rs:re
            if Int(pw.row_cols[k]) == j
                nv = pw.row_vals[k] + delta
                if abs(nv) <= 1.0e-13
                    pw.row_cols[k] = pw.row_cols[re]
                    pw.row_vals[k] = pw.row_vals[re]
                    pw.row_len[i] = Int32(rl - 1)
                    _pw_remove_from_col!(pw, j, i)
                else
                    pw.row_vals[k] = nv
                    cs = Int(pw.col_starts[j])
                    ce = cs + Int(pw.col_len[j]) - 1
                    for p in cs:ce
                        if Int(pw.col_rows[p]) == i
                            pw.col_vals[p] = nv
                            break
                        end
                    end
                end
                return nothing
            end
        end
        if abs(delta) > 1.0e-13
            _pw_push_row_entry!(pw, i, Int32(j), delta)
            _pw_push_col_entry!(pw, j, Int32(i), delta)
        end
    end
    return nothing
end

function _pw_fix_col!(pw::_PresolveWork, j::Int, val::Float64)::Nothing
    @inbounds begin
        pw.col_active[j] || return nothing
        pw.col_active[j] = false
        pw.obj_offset_delta += pw.cost[j] * val
        cs = Int(pw.col_starts[j])
        ce = cs + Int(pw.col_len[j]) - 1
        aux_start = length(pw.aux_cols) + 1
        for k in cs:ce
            i = Int(pw.col_rows[k])
            if pw.row_active[i]
                v = pw.col_vals[k]
                push!(pw.aux_cols, Int32(i))
                push!(pw.aux_vals, v)
                shift = v * val
                if pw.row_lo[i] > -_PS_INF
                    pw.row_lo[i] -= shift
                end
                if pw.row_hi[i] < _PS_INF
                    pw.row_hi[i] -= shift
                end
                _pw_remove_from_row!(pw, i, j)
            end
        end
        aux_len = length(pw.aux_cols) - aux_start + 1
        pw.col_len[j] = Int32(0)
        push!(pw.actions, _PresolveAction(
            _PS_ACT_FIXED_COL, Int32(0), Int32(j), Int32(0),
            val, pw.cost[j], 0.0, 0.0, 0.0, 0.0, Int32(aux_start), Int32(aux_len),
        ))
    end
    return nothing
end

function _pw_remove_row!(pw::_PresolveWork, i::Int; record::Bool = true)::Nothing
    @inbounds begin
        pw.row_active[i] || return nothing
        pw.row_active[i] = false
        rs = Int(pw.row_starts[i])
        re = rs + Int(pw.row_len[i]) - 1
        for k in rs:re
            j = Int(pw.row_cols[k])
            if pw.col_active[j]
                _pw_remove_from_col!(pw, j, i)
            end
        end
        pw.row_len[i] = Int32(0)
        if record
            push!(pw.actions, _PresolveAction(
                _PS_ACT_EMPTY_ROW, Int32(i), Int32(0), Int32(0),
                0.0, 0.0, 0.0, 0.0, 0.0, 0.0, Int32(0), Int32(0),
            ))
        end
    end
    return nothing
end

# Pass 1: Fixed & empty columns
function _pw_pass_fixed_and_empty_cols!(pw::_PresolveWork)::Tuple{Int,Int}
    n_red = 0
    tol = pw.tol
    @inbounds for j in 1:pw.ncols
        pw.col_active[j] || continue
        lo = pw.col_lo[j]
        hi = pw.col_hi[j]
        if lo > hi + tol
            return (n_red, CLP_STATUS_PRIMAL_INFEAS)
        end
        if hi - lo <= tol
            _pw_fix_col!(pw, j, 0.5 * (lo + hi))
            n_red += 1
        elseif pw.col_len[j] == 0
            c = pw.cost[j]
            if c > tol
                if lo <= -_PS_INF
                    return (n_red, CLP_STATUS_DUAL_INFEAS)
                end
                _pw_fix_col!(pw, j, lo)
                n_red += 1
            elseif c < -tol
                if hi >= _PS_INF
                    return (n_red, CLP_STATUS_DUAL_INFEAS)
                end
                _pw_fix_col!(pw, j, hi)
                n_red += 1
            else
                v = lo > -_PS_INF ? lo : (hi < _PS_INF ? hi : 0.0)
                _pw_fix_col!(pw, j, v)
                n_red += 1
            end
        end
    end
    return (n_red, 0)
end

# Pass 2: Empty rows & row singletons
function _pw_pass_rows_and_singletons!(pw::_PresolveWork)::Tuple{Int,Int}
    n_red = 0
    tol = pw.tol
    @inbounds for i in 1:pw.nrows
        pw.row_active[i] || continue
        rlo = pw.row_lo[i]
        rhi = pw.row_hi[i]
        if rlo > rhi + tol
            return (n_red, CLP_STATUS_PRIMAL_INFEAS)
        end
        len = Int(pw.row_len[i])
        if len == 0
            if rlo > tol || rhi < -tol
                return (n_red, CLP_STATUS_PRIMAL_INFEAS)
            end
            _pw_remove_row!(pw, i)
            n_red += 1
        elseif len == 1
            rs = Int(pw.row_starts[i])
            j = Int(pw.row_cols[rs])
            a = pw.row_vals[rs]
            if abs(a) <= 1.0e-12
                continue
            end
            old_lo = pw.col_lo[j]
            old_hi = pw.col_hi[j]
            if a > 0.0
                new_lo = rlo > -_PS_INF ? (rlo / a) : -floatmax(Float64)
                new_hi = rhi < _PS_INF ? (rhi / a) : floatmax(Float64)
            else
                new_lo = rhi < _PS_INF ? (rhi / a) : -floatmax(Float64)
                new_hi = rlo > -_PS_INF ? (rlo / a) : floatmax(Float64)
            end
            if new_lo > pw.col_lo[j]
                pw.col_lo[j] = new_lo
            end
            if new_hi < pw.col_hi[j]
                pw.col_hi[j] = new_hi
            end
            if pw.col_lo[j] > pw.col_hi[j] + tol * max(1.0, abs(pw.col_lo[j]))
                return (n_red, CLP_STATUS_PRIMAL_INFEAS)
            end
            _pw_remove_row!(pw, i; record = false)
            push!(pw.actions, _PresolveAction(
                _PS_ACT_ROW_SINGLETON, Int32(i), Int32(j), Int32(0),
                a, old_lo, old_hi, rlo, rhi, 0.0, Int32(0), Int32(0),
            ))
            n_red += 1
            if pw.col_hi[j] - pw.col_lo[j] <= tol
                _pw_fix_col!(pw, j, 0.5 * (pw.col_lo[j] + pw.col_hi[j]))
                n_red += 1
            end
        end
    end
    return (n_red, 0)
end

# Pass 2b: Sign-definite dual fixing (100% KKT-exact)
function _pw_pass_dual_fixing!(pw::_PresolveWork)::Tuple{Int,Int}
    n_red = 0
    @inbounds for j in 1:pw.ncols
        pw.col_active[j] || continue
        cl = Int(pw.col_len[j])
        cl > 0 || continue
        c = pw.cost[j]
        lo = pw.col_lo[j]
        hi = pw.col_hi[j]
        cs = Int(pw.col_starts[j])
        ce = cs + cl - 1
        if c >= 0.0 && lo > -_PS_INF
            can_fix_lo = true
            for k in cs:ce
                i = Int(pw.col_rows[k])
                pw.row_active[i] || continue
                a = pw.col_vals[k]
                a == 0.0 && continue
                if !((pw.row_lo[i] <= -_PS_INF && a > 0.0) || (pw.row_hi[i] >= _PS_INF && a < 0.0))
                    can_fix_lo = false
                    break
                end
            end
            if can_fix_lo
                _pw_fix_col!(pw, j, lo)
                n_red += 1
                continue
            end
        end
        if c <= 0.0 && hi < _PS_INF
            can_fix_hi = true
            for k in cs:ce
                i = Int(pw.col_rows[k])
                pw.row_active[i] || continue
                a = pw.col_vals[k]
                a == 0.0 && continue
                if !((pw.row_lo[i] <= -_PS_INF && a < 0.0) || (pw.row_hi[i] >= _PS_INF && a > 0.0))
                    can_fix_hi = false
                    break
                end
            end
            if can_fix_hi
                _pw_fix_col!(pw, j, hi)
                n_red += 1
            end
        end
    end
    return (n_red, 0)
end

# Compute single-level shadow implied bounds [imp_lo, imp_hi] without mutating col_lo/col_hi
function _pw_compute_shadow_bounds!(pw::_PresolveWork)::Int
    @inbounds for j in 1:pw.ncols
        pw.imp_lo[j] = pw.col_lo[j]
        pw.imp_hi[j] = pw.col_hi[j]
        pw.imp_lo_src[j] = Int32(0)
        pw.imp_hi_src[j] = Int32(0)
    end
    tol_inf = 1.0e-6
    @inbounds for i in 1:pw.nrows
        pw.row_active[i] || continue
        l = Int(pw.row_len[i])
        l == 0 && continue
        rlo = pw.row_lo[i]
        rhi = pw.row_hi[i]
        (rlo <= -_PS_INF && rhi >= _PS_INF) && continue
        s = Int(pw.row_starts[i])
        e = s + l - 1

        min_act = 0.0
        max_act = 0.0
        abs_min_sum = 0.0
        abs_max_sum = 0.0
        n_inf_min = 0
        n_inf_max = 0
        inf_min_k = 0
        inf_max_k = 0
        for k in s:e
            j = Int(pw.row_cols[k])
            a = pw.row_vals[k]
            lo = pw.col_lo[j]
            hi = pw.col_hi[j]
            if a > 0.0
                if lo <= -_PS_INF
                    n_inf_min += 1
                    inf_min_k = k
                else
                    t = a * lo
                    min_act += t
                    abs_min_sum += abs(t)
                end
                if hi >= _PS_INF
                    n_inf_max += 1
                    inf_max_k = k
                else
                    t = a * hi
                    max_act += t
                    abs_max_sum += abs(t)
                end
            elseif a < 0.0
                if hi >= _PS_INF
                    n_inf_min += 1
                    inf_min_k = k
                else
                    t = a * hi
                    min_act += t
                    abs_min_sum += abs(t)
                end
                if lo <= -_PS_INF
                    n_inf_max += 1
                    inf_max_k = k
                else
                    t = a * lo
                    max_act += t
                    abs_max_sum += abs(t)
                end
            end
        end

        do_hi = (rhi < _PS_INF) && (n_inf_min <= 1)
        do_lo = (rlo > -_PS_INF) && (n_inf_max <= 1)
        (!do_hi && !do_lo) && continue

        i32 = Int32(i)
        for k in s:e
            j = Int(pw.row_cols[k])
            a = pw.row_vals[k]
            abs(a) >= 1.0e-6 || continue
            lo = pw.col_lo[j]
            hi = pw.col_hi[j]

            if do_hi && (n_inf_min == 0 || k == inf_min_k)
                rest_min = n_inf_min == 0 ? (min_act - (a > 0.0 ? a * lo : a * hi)) : min_act
                new_b = (rhi - rest_min) / a
                if abs(new_b) < 1.0e12
                    eps_c = 1.0e-12 * (abs(rhi) + abs_min_sum) / abs(a)
                    if a > 0.0
                        nh = new_b + eps_c
                        if nh < pw.imp_hi[j] - max(1.0e-9, 1.0e-9 * abs(nh))
                            pw.imp_hi[j] = nh
                            pw.imp_hi_src[j] = i32
                        end
                    else
                        nl = new_b - eps_c
                        if nl > pw.imp_lo[j] + max(1.0e-9, 1.0e-9 * abs(nl))
                            pw.imp_lo[j] = nl
                            pw.imp_lo_src[j] = i32
                        end
                    end
                end
            end

            if do_lo && (n_inf_max == 0 || k == inf_max_k)
                rest_max = n_inf_max == 0 ? (max_act - (a > 0.0 ? a * hi : a * lo)) : max_act
                new_b = (rlo - rest_max) / a
                if abs(new_b) < 1.0e12
                    eps_c = 1.0e-12 * (abs(rlo) + abs_max_sum) / abs(a)
                    if a > 0.0
                        nl = new_b - eps_c
                        if nl > pw.imp_lo[j] + max(1.0e-9, 1.0e-9 * abs(nl))
                            pw.imp_lo[j] = nl
                            pw.imp_lo_src[j] = i32
                        end
                    else
                        nh = new_b + eps_c
                        if nh < pw.imp_hi[j] - max(1.0e-9, 1.0e-9 * abs(nh))
                            pw.imp_hi[j] = nh
                            pw.imp_hi_src[j] = i32
                        end
                    end
                end
            end

            if pw.imp_lo[j] > pw.imp_hi[j] + tol_inf * max(1.0, abs(pw.imp_lo[j]), abs(pw.imp_hi[j]))
                return CLP_STATUS_PRIMAL_INFEAS
            end
        end
    end
    return 0
end

# Pass 3a: Primal bound tightening from shadow implied bounds (reversible 1-for-1 dual swap).
# Default policy tightens infinite bounds (<= 1e8 in magnitude) and gap-closing bounds from
# sparse rows (row_len <= 64) so dual! gets finite bound-flipping limits without adding
# excess degeneracy or dense aux-pool overhead.
function _pw_pass_bound_tightening!(
    pw::_PresolveWork;
    recompute::Bool = true,
    max_row_len::Int = 64,
    inf_only::Bool = true,
    abs_cap::Float64 = 1.0e8,
)::Tuple{Int,Int}
    n_red = 0
    tol = pw.tol
    if recompute
        st_sb = _pw_compute_shadow_bounds!(pw)
        st_sb != 0 && return (n_red, st_sb)
    end

    @inbounds for j in 1:pw.ncols
        pw.col_active[j] || continue
        lo_src = Int(pw.imp_lo_src[j])
        hi_src = Int(pw.imp_hi_src[j])
        (lo_src == 0 && hi_src == 0) && continue

        # Lower bound tightening
        if lo_src > 0 && pw.row_active[lo_src] && !pw.row_relaxed[lo_src]
            rl = Int(pw.row_len[lo_src])
            if 2 <= rl <= max_row_len
                old_lo = pw.col_lo[j]
                new_lo = pw.imp_lo[j]
                hi_cur = pw.col_hi[j]
                closes_gap = (hi_cur < _PS_INF && hi_cur - new_lo <= max(1.0e-9, tol))
                meaningful_lo = if old_lo <= -_PS_INF
                    abs(new_lo) <= abs_cap
                elseif inf_only
                    closes_gap
                else
                    (new_lo > old_lo + max(1.0e-5, 0.05 * abs(old_lo))) || closes_gap
                end
                if meaningful_lo && new_lo > old_lo
                    if hi_cur < _PS_INF && new_lo > hi_cur + tol * max(1.0, abs(hi_cur))
                        return (n_red, CLP_STATUS_PRIMAL_INFEAS)
                    end
                    if hi_cur < _PS_INF && new_lo > hi_cur
                        new_lo = hi_cur
                    end
                    rs = Int(pw.row_starts[lo_src])
                    re = rs + rl - 1
                    a_ij = 0.0
                    for k in rs:re
                        if Int(pw.row_cols[k]) == j
                            a_ij = pw.row_vals[k]
                            break
                        end
                    end
                    if abs(a_ij) > 1.0e-12
                        aux_start = length(pw.aux_cols) + 1
                        for k in rs:re
                            push!(pw.aux_cols, pw.row_cols[k])
                            push!(pw.aux_vals, pw.row_vals[k])
                        end
                        aux_len = length(pw.aux_cols) - aux_start + 1
                        push!(pw.actions, _PresolveAction(
                            _PS_ACT_BOUND_TIGHTEN, Int32(lo_src), Int32(j), Int32(0),
                            old_lo, new_lo, pw.row_lo[lo_src], pw.row_hi[lo_src], a_ij, 0.0,
                            Int32(aux_start), Int32(aux_len),
                        ))
                        pw.col_lo[j] = new_lo
                        n_red += 1
                        if pw.col_hi[j] - pw.col_lo[j] <= tol
                            _pw_fix_col!(pw, j, 0.5 * (pw.col_lo[j] + pw.col_hi[j]))
                            n_red += 1
                            continue
                        end
                    end
                end
            end
        end

        # Upper bound tightening
        if hi_src > 0 && pw.row_active[hi_src] && !pw.row_relaxed[hi_src]
            rl = Int(pw.row_len[hi_src])
            if 2 <= rl <= max_row_len
                old_hi = pw.col_hi[j]
                new_hi = pw.imp_hi[j]
                lo_cur = pw.col_lo[j]
                closes_gap = (lo_cur > -_PS_INF && new_hi - lo_cur <= max(1.0e-9, tol))
                meaningful_hi = if old_hi >= _PS_INF
                    abs(new_hi) <= abs_cap
                elseif inf_only
                    closes_gap
                else
                    (new_hi < old_hi - max(1.0e-5, 0.05 * abs(old_hi))) || closes_gap
                end
                if meaningful_hi && new_hi < old_hi
                    if lo_cur > -_PS_INF && new_hi < lo_cur - tol * max(1.0, abs(lo_cur))
                        return (n_red, CLP_STATUS_PRIMAL_INFEAS)
                    end
                    if lo_cur > -_PS_INF && new_hi < lo_cur
                        new_hi = lo_cur
                    end
                    rs = Int(pw.row_starts[hi_src])
                    re = rs + rl - 1
                    a_ij = 0.0
                    for k in rs:re
                        if Int(pw.row_cols[k]) == j
                            a_ij = pw.row_vals[k]
                            break
                        end
                    end
                    if abs(a_ij) > 1.0e-12
                        aux_start = length(pw.aux_cols) + 1
                        for k in rs:re
                            push!(pw.aux_cols, pw.row_cols[k])
                            push!(pw.aux_vals, pw.row_vals[k])
                        end
                        aux_len = length(pw.aux_cols) - aux_start + 1
                        push!(pw.actions, _PresolveAction(
                            _PS_ACT_BOUND_TIGHTEN, Int32(hi_src), Int32(j), Int32(1),
                            old_hi, new_hi, pw.row_lo[hi_src], pw.row_hi[hi_src], a_ij, 0.0,
                            Int32(aux_start), Int32(aux_len),
                        ))
                        pw.col_hi[j] = new_hi
                        n_red += 1
                        if pw.col_hi[j] - pw.col_lo[j] <= tol
                            _pw_fix_col!(pw, j, 0.5 * (pw.col_lo[j] + pw.col_hi[j]))
                            n_red += 1
                        end
                    end
                end
            end
        end
    end
    return (n_red, 0)
end

# Pass 3: Forcing & redundant rows (plus shadow-bound redundant row-side relaxation)
function _pw_pass_forcing_and_redundant!(pw::_PresolveWork)::Tuple{Int,Int}
    n_red = 0
    tol = pw.tol
    fill!(pw.row_locked, false)
    fill!(pw.row_relaxed, false)
    st_sb = _pw_compute_shadow_bounds!(pw)
    st_sb != 0 && return (n_red, st_sb)

    @inbounds for i in 1:pw.nrows
        pw.row_active[i] || continue
        l = Int(pw.row_len[i])
        l == 0 && continue
        rlo = pw.row_lo[i]
        rhi = pw.row_hi[i]
        if rlo <= -_PS_INF && rhi >= _PS_INF
            _pw_remove_row!(pw, i)
            n_red += 1
            continue
        end
        s = Int(pw.row_starts[i])
        e = s + l - 1

        min_act = 0.0
        max_act = 0.0
        n_inf_min = 0
        n_inf_max = 0
        for k in s:e
            j = Int(pw.row_cols[k])
            a = pw.row_vals[k]
            lo = pw.col_lo[j]
            hi = pw.col_hi[j]
            if a > 0.0
                if lo <= -_PS_INF; n_inf_min += 1; else; min_act += a * lo; end
                if hi >= _PS_INF;  n_inf_max += 1; else; max_act += a * hi; end
            elseif a < 0.0
                if hi >= _PS_INF;  n_inf_min += 1; else; min_act += a * hi; end
                if lo <= -_PS_INF; n_inf_max += 1; else; max_act += a * lo; end
            end
        end

        # Infeasibility check (original/recorded bounds)
        if n_inf_min == 0 && rhi < _PS_INF && min_act > rhi + tol * (1.0 + abs(rhi))
            return (n_red, CLP_STATUS_PRIMAL_INFEAS)
        end
        if n_inf_max == 0 && rlo > -_PS_INF && max_act < rlo - tol * (1.0 + abs(rlo))
            return (n_red, CLP_STATUS_PRIMAL_INFEAS)
        end

        # Redundant row check (original/recorded bounds)
        lo_ok = (rlo <= -_PS_INF) || (n_inf_min == 0 && min_act >= rlo - tol)
        hi_ok = (rhi >= _PS_INF)  || (n_inf_max == 0 && max_act <= rhi + tol)
        if lo_ok && hi_ok
            _pw_remove_row!(pw, i)
            n_red += 1
            continue
        end

        # Forcing row at upper bound (min_act == rhi) or lower bound (max_act == rlo)
        # Uses pw.col_lo/pw.col_hi strictly so postsolve statuses match original bounds
        tight_at_rhi = (n_inf_min == 0 && rhi < _PS_INF && abs(min_act - rhi) <= 1.0e-10 * (1.0 + abs(rhi)))
        tight_at_rlo = !tight_at_rhi && (n_inf_max == 0 && rlo > -_PS_INF && abs(max_act - rlo) <= 1.0e-10 * (1.0 + abs(rlo)))
        if tight_at_rhi || tight_at_rlo
            aux_start = length(pw.aux_cols) + 1
            for k in s:e
                j = Int(pw.row_cols[k])
                pw.col_active[j] || continue
                push!(pw.aux_cols, Int32(j))
                push!(pw.aux_vals, pw.row_vals[k])
            end
            aux_len = length(pw.aux_cols) - aux_start + 1
            _pw_remove_row!(pw, i; record = false)
            push!(pw.actions, _PresolveAction(
                _PS_ACT_FORCING_ROW, Int32(i), Int32(0), Int32(0),
                tight_at_rlo ? 1.0 : -1.0, rlo, rhi, 0.0, 0.0, 0.0,
                Int32(aux_start), Int32(aux_len),
            ))
            n_red += 1
            # Read directly from aux_cols/aux_vals (safe even if _pw_fix_col! appends at tail)
            for p in aux_start:(aux_start + aux_len - 1)
                j = Int(pw.aux_cols[p])
                pw.col_active[j] || continue
                fval = (tight_at_rlo == (pw.aux_vals[p] > 0.0)) ? pw.col_hi[j] : pw.col_lo[j]
                _pw_fix_col!(pw, j, fval)
                n_red += 1
            end
            continue
        end

        # Shadow implied-bound redundant row-side relaxation (inequality rows only, cycle-free via row_locked)
        if rhi - rlo > tol && !pw.row_locked[i]
            imp_min_act = 0.0
            imp_max_act = 0.0
            imp_abs_min = 0.0
            imp_abs_max = 0.0
            n_inf_imin = 0
            n_inf_imax = 0
            need_imin = rlo > -_PS_INF
            need_imax = rhi < _PS_INF
            for k in s:e
                j = Int(pw.row_cols[k])
                a = pw.row_vals[k]
                a == 0.0 && continue
                sl = Int(pw.imp_lo_src[j])
                sh = Int(pw.imp_hi_src[j])
                use_imp_lo = sl > 0 && sl != i && pw.row_active[sl] && !pw.row_relaxed[sl]
                use_imp_hi = sh > 0 && sh != i && pw.row_active[sh] && !pw.row_relaxed[sh]
                lo = use_imp_lo ? pw.imp_lo[j] : pw.col_lo[j]
                hi = use_imp_hi ? pw.imp_hi[j] : pw.col_hi[j]
                if a > 0.0
                    if need_imin
                        if lo <= -_PS_INF; n_inf_imin += 1; else; t = a * lo; imp_min_act += t; imp_abs_min += abs(t); end
                    end
                    if need_imax
                        if hi >= _PS_INF; n_inf_imax += 1; else; t = a * hi; imp_max_act += t; imp_abs_max += abs(t); end
                    end
                else
                    if need_imin
                        if hi >= _PS_INF; n_inf_imin += 1; else; t = a * hi; imp_min_act += t; imp_abs_min += abs(t); end
                    end
                    if need_imax
                        if lo <= -_PS_INF; n_inf_imax += 1; else; t = a * lo; imp_max_act += t; imp_abs_max += abs(t); end
                    end
                end
            end
            relaxed_lo = false
            relaxed_hi = false
            if need_imin && n_inf_imin == 0
                margin_lo = tol * (1.0 + abs(rlo)) + 1.0e-12 * imp_abs_min
                if imp_min_act > rlo + margin_lo
                    for k in s:e
                        j = Int(pw.row_cols[k])
                        a = pw.row_vals[k]
                        a == 0.0 && continue
                        src = a > 0.0 ? Int(pw.imp_lo_src[j]) : Int(pw.imp_hi_src[j])
                        if src > 0 && src != i && pw.row_active[src]
                            pw.row_locked[src] = true
                        end
                    end
                    pw.row_lo[i] = -floatmax(Float64)
                    pw.row_relaxed[i] = true
                    relaxed_lo = true
                    n_red += 1
                end
            end
            if need_imax && n_inf_imax == 0
                margin_hi = tol * (1.0 + abs(rhi)) + 1.0e-12 * imp_abs_max
                if imp_max_act < rhi - margin_hi
                    for k in s:e
                        j = Int(pw.row_cols[k])
                        a = pw.row_vals[k]
                        a == 0.0 && continue
                        src = a > 0.0 ? Int(pw.imp_hi_src[j]) : Int(pw.imp_lo_src[j])
                        if src > 0 && src != i && pw.row_active[src]
                            pw.row_locked[src] = true
                        end
                    end
                    pw.row_hi[i] = floatmax(Float64)
                    pw.row_relaxed[i] = true
                    relaxed_hi = true
                    n_red += 1
                end
            end
            if (relaxed_lo || relaxed_hi) && pw.row_lo[i] <= -_PS_INF && pw.row_hi[i] >= _PS_INF
                _pw_remove_row!(pw, i)
                n_red += 1
            end
        end
    end
    return (n_red, 0)
end

@inline function _ps_mix64(x::UInt64)::UInt64
    z = x + 0x9e3779b97f4a7c15
    z = (z ⊻ (z >> 30)) * 0xbf58476d1ce4e5b9
    z = (z ⊻ (z >> 27)) * 0x94d049bb133111eb
    return z ⊻ (z >> 31)
end

function _pw_sort_pairs!(cols::Vector{Int32}, vals::Vector{Float64}, n::Int)::Nothing
    @inbounds if n <= 20
        for i in 2:n
            kc = cols[i]
            kv = vals[i]
            j = i - 1
            while j >= 1 && cols[j] > kc
                cols[j + 1] = cols[j]
                vals[j + 1] = vals[j]
                j -= 1
            end
            cols[j + 1] = kc
            vals[j + 1] = kv
        end
    else
        gap = n ÷ 2
        while gap > 0
            for i in (gap + 1):n
                kc = cols[i]
                kv = vals[i]
                j = i
                while j > gap && cols[j - gap] > kc
                    cols[j] = cols[j - gap]
                    vals[j] = vals[j - gap]
                    j -= gap
                end
                cols[j] = kc
                vals[j] = kv
            end
            gap ÷= 2
        end
    end
    return nothing
end

# Pass 3b: Parallel / duplicate row merging (zero Dict, exact bound ownership postsolve)
function _pw_pass_duplicate_rows!(pw::_PresolveWork)::Tuple{Int,Int}
    n_red = 0
    tol = pw.tol
    cand = pw.dup_cand
    Base.empty!(cand)
    if pw.nrows > 1
        sizehint!(cand, pw.nrows)
    end
    @inbounds for i in 1:pw.nrows
        pw.row_active[i] || continue
        l = Int(pw.row_len[i])
        l >= 2 || continue
        s = Int(pw.row_starts[i])
        e = s + l - 1
        c1 = Int32(typemax(Int32))
        c2 = Int32(typemax(Int32))
        v1 = 0.0
        v2 = 0.0
        max_abs = 0.0
        h = UInt64(0)
        for k in s:e
            c = pw.row_cols[k]
            v = pw.row_vals[k]
            av = abs(v)
            if av > max_abs
                max_abs = av
            end
            h += _ps_mix64(UInt64(c))
            if c < c1
                c2 = c1
                v2 = v1
                c1 = c
                v1 = v
            elseif c < c2
                c2 = c
                v2 = v
            end
        end
        (abs(v1) <= 1.0e-9 || max_abs > 1.0e8 * abs(v1)) && continue
        push!(cand, (Int32(l), h, v2 / v1, Int32(i)))
    end
    nc = length(cand)
    nc < 2 && return (0, 0)
    sort!(cand)

    d1c = pw.dup_i1; d1v = pw.dup_v1
    d2c = pw.dup_i2; d2v = pw.dup_v2
    @inbounds for p in 1:(nc - 1)
        len1, h1, r1, i1_32 = cand[p]
        i1 = Int(i1_32)
        pw.row_active[i1] || continue
        l = Int(len1)
        Int(pw.row_len[i1]) == l || continue
        win = 1.0e-10 * max(1.0, abs(r1))
        loaded_i1 = false
        max_q = min(nc, p + 64)
        for q in (p + 1):max_q
            len2, h2, r2, i2_32 = cand[q]
            (len2 == len1 && h2 == h1 && r2 - r1 <= win) || break
            i2 = Int(i2_32)
            pw.row_active[i2] || continue
            Int(pw.row_len[i2]) == l || continue

            if !loaded_i1
                resize!(d1c, l); resize!(d1v, l)
                s1 = Int(pw.row_starts[i1])
                for t in 1:l
                    d1c[t] = pw.row_cols[s1 + t - 1]
                    d1v[t] = pw.row_vals[s1 + t - 1]
                end
                _pw_sort_pairs!(d1c, d1v, l)
                loaded_i1 = true
            end

            resize!(d2c, l); resize!(d2v, l)
            s2 = Int(pw.row_starts[i2])
            for t in 1:l
                d2c[t] = pw.row_cols[s2 + t - 1]
                d2v[t] = pw.row_vals[s2 + t - 1]
            end
            _pw_sort_pairs!(d2c, d2v, l)

            same = true
            for t in 1:l
                if d1c[t] != d2c[t]
                    same = false
                    break
                end
            end
            same || continue

            alpha = d2v[1] / d1v[1]
            (isfinite(alpha) && abs(alpha) > 1.0e-9 && abs(alpha) < 1.0e9) || continue
            parallel = true
            for t in 2:l
                av_exp = alpha * d1v[t]
                if abs(d2v[t] - av_exp) > 1.0e-12 * max(abs(d2v[t]), abs(av_exp), 1.0e-15)
                    parallel = false
                    break
                end
            end
            parallel || continue

            lo1 = pw.row_lo[i1]
            hi1 = pw.row_hi[i1]
            lo2 = pw.row_lo[i2]
            hi2 = pw.row_hi[i2]
            if alpha > 0.0
                s_lo2 = lo2 > -_PS_INF ? (lo2 / alpha) : -floatmax(Float64)
                s_hi2 = hi2 < _PS_INF  ? (hi2 / alpha) : floatmax(Float64)
            else
                s_lo2 = hi2 < _PS_INF  ? (hi2 / alpha) : -floatmax(Float64)
                s_hi2 = lo2 > -_PS_INF ? (lo2 / alpha) : floatmax(Float64)
            end
            if (lo2 > -_PS_INF && alpha > 0.0 || hi2 < _PS_INF && alpha < 0.0) && s_lo2 <= -_PS_INF
                continue
            end
            if (hi2 < _PS_INF && alpha > 0.0 || lo2 > -_PS_INF && alpha < 0.0) && s_hi2 >= _PS_INF
                continue
            end
            lo_from_i2 = (s_lo2 > -_PS_INF) && (lo1 <= -_PS_INF || s_lo2 > lo1)
            new_lo = lo_from_i2 ? s_lo2 : lo1
            hi_from_i2 = (s_hi2 < _PS_INF) && (hi1 >= _PS_INF || s_hi2 < hi1)
            new_hi = hi_from_i2 ? s_hi2 : hi1

            if new_lo > new_hi + tol * max(1.0, abs(new_lo), abs(new_hi))
                return (n_red, CLP_STATUS_PRIMAL_INFEAS)
            end
            if new_lo > new_hi
                continue
            end

            pw.row_lo[i1] = new_lo
            pw.row_hi[i1] = new_hi
            _pw_remove_row!(pw, i2; record = false)
            owner_mask = Int32((lo_from_i2 ? 1 : 0) | (hi_from_i2 ? 2 : 0))
            push!(pw.actions, _PresolveAction(
                _PS_ACT_DUP_ROW, Int32(i2), Int32(i1), owner_mask,
                alpha, lo1, hi1, lo2, hi2, 0.0, Int32(0), Int32(0),
            ))
            n_red += 1
        end
    end
    return (n_red, 0)
end

@inline function _pw_is_implied_free(
    pw::_PresolveWork,
    i::Int,
    j::Int,
    a::Float64,
    rhs::Float64,
)::Bool
    tol = pw.tol
    lo_j = pw.col_lo[j]
    hi_j = pw.col_hi[j]
    (lo_j <= -_PS_INF && hi_j >= _PS_INF) && return true

    # Track lower and upper implied bounds independently (one-sided bounds suffice)
    rs = Int(pw.row_starts[i])
    re = rs + Int(pw.row_len[i]) - 1
    sum_min = 0.0
    sum_max = 0.0
    min_valid = true
    max_valid = true
    need_min = a > 0.0 ? (hi_j < _PS_INF) : (lo_j > -_PS_INF)
    need_max = a > 0.0 ? (lo_j > -_PS_INF) : (hi_j < _PS_INF)
    @inbounds for k in rs:re
        c2 = Int(pw.row_cols[k])
        c2 == j && continue
        v2 = pw.row_vals[k]
        v2 == 0.0 && continue
        l2 = pw.col_lo[c2]
        u2 = pw.col_hi[c2]
        if v2 > 0.0
            if l2 <= -_PS_INF
                min_valid = false
            elseif min_valid
                sum_min += v2 * l2
            end
            if u2 >= _PS_INF
                max_valid = false
            elseif max_valid
                sum_max += v2 * u2
            end
        else
            if u2 >= _PS_INF
                min_valid = false
            elseif min_valid
                sum_min += v2 * u2
            end
            if l2 <= -_PS_INF
                max_valid = false
            elseif max_valid
                sum_max += v2 * l2
            end
        end
        ((need_min && !min_valid) || (need_max && !max_valid)) && break
    end
    if a > 0.0
        lo_valid = max_valid
        hi_valid = min_valid
        imp_lo = lo_valid ? (rhs - sum_max) / a : -_PS_INF
        imp_hi = hi_valid ? (rhs - sum_min) / a : _PS_INF
    else
        lo_valid = min_valid
        hi_valid = max_valid
        imp_lo = lo_valid ? (rhs - sum_min) / a : -_PS_INF
        imp_hi = hi_valid ? (rhs - sum_max) / a : _PS_INF
    end
    lo_ok = (lo_j <= -_PS_INF) || (lo_valid && imp_lo >= lo_j - tol)
    hi_ok = (hi_j >= _PS_INF)  || (hi_valid && imp_hi <= hi_j + tol)
    return lo_ok && hi_ok
end

# Pass 4: Free / implied-free column singletons in equality rows
function _pw_pass_col_singletons!(pw::_PresolveWork)::Tuple{Int,Int}
    n_red = 0
    tol = pw.tol
    @inbounds for j in 1:pw.ncols
        pw.col_active[j] || continue
        pw.col_len[j] == 1 || continue
        cs = Int(pw.col_starts[j])
        i = Int(pw.col_rows[cs])
        pw.row_active[i] || continue
        rlo = pw.row_lo[i]
        rhi = pw.row_hi[i]
        # Only equality rows for exact substitution
        (rlo > -_PS_INF && rhi < _PS_INF && abs(rhi - rlo) <= tol) || continue
        a = pw.col_vals[cs]
        abs(a) >= 1.0e-5 || continue

        rhs = 0.5 * (rlo + rhi)
        _pw_is_implied_free(pw, i, j, a, rhs) || continue

        # Eliminate col j and row i: x_j = (rhs - sum_{k!=j} a_ik x_k) / a
        cj = pw.cost[j]
        ratio_c = cj / a
        pw.obj_offset_delta += ratio_c * rhs

        aux_start = length(pw.aux_cols) + 1
        rs = Int(pw.row_starts[i])
        re = rs + Int(pw.row_len[i]) - 1
        for k in rs:re
            c2 = Int(pw.row_cols[k])
            c2 == j && continue
            v2 = pw.row_vals[k]
            pw.cost[c2] -= ratio_c * v2
            push!(pw.aux_cols, Int32(c2))
            push!(pw.aux_vals, v2)
            _pw_remove_from_col!(pw, c2, i)
        end
        aux_len = length(pw.aux_cols) - aux_start + 1

        pw.col_active[j] = false
        pw.row_active[i] = false
        pw.col_len[j] = Int32(0)
        pw.row_len[i] = Int32(0)

        push!(pw.actions, _PresolveAction(
            _PS_ACT_COL_SINGLETON, Int32(i), Int32(j), Int32(0),
            rhs, a, cj, 0.0, 0.0, 0.0, Int32(aux_start), Int32(aux_len),
        ))
        n_red += 1
    end
    return (n_red, 0)
end

# Pass 4b: Zero-cost column singletons in inequality rows (bounded/free slacks)
function _pw_pass_slack_singletons!(pw::_PresolveWork)::Tuple{Int,Int}
    n_red = 0
    tol = pw.tol
    @inbounds for j in 1:pw.ncols
        pw.col_active[j] || continue
        pw.col_len[j] == 1 || continue
        cs = Int(pw.col_starts[j])
        i = Int(pw.col_rows[cs])
        pw.row_active[i] || continue
        rlo = pw.row_lo[i]
        rhi = pw.row_hi[i]
        rlo < rhi - tol || continue
        (rlo <= -_PS_INF && rhi >= _PS_INF) && continue
        a = pw.col_vals[cs]
        abs(a) >= 1.0e-6 || continue
        abs(pw.cost[j]) <= 1.0e-12 || continue

        lo = pw.col_lo[j]
        hi = pw.col_hi[j]
        lo > hi + tol && return (n_red, CLP_STATUS_PRIMAL_INFEAS)

        # Project row bounds over x_j in [lo, hi]: a*x_j in [la, ua]
        if a > 0.0
            la_fin = lo > -_PS_INF
            ua_fin = hi < _PS_INF
            la = la_fin ? a * lo : 0.0
            ua = ua_fin ? a * hi : 0.0
        else
            la_fin = hi < _PS_INF
            ua_fin = lo > -_PS_INF
            la = la_fin ? a * hi : 0.0
            ua = ua_fin ? a * lo : 0.0
        end

        if rlo <= -_PS_INF || !ua_fin
            new_rlo = -_PS_INF
        else
            if rlo != 0.0 && ua != 0.0 && 1.0e-13 * (abs(rlo) + abs(ua)) > 1.0e-6 * abs(a)
                continue
            end
            new_rlo = rlo - ua
            new_rlo <= -_PS_INF && continue
        end

        if rhi >= _PS_INF || !la_fin
            new_rhi = _PS_INF
        else
            if rhi != 0.0 && la != 0.0 && 1.0e-13 * (abs(rhi) + abs(la)) > 1.0e-6 * abs(a)
                continue
            end
            new_rhi = rhi - la
            new_rhi >= _PS_INF && continue
        end

        # Save remaining row terms before removing j (guaranteed final at postsolve time)
        aux_start = length(pw.aux_cols) + 1
        rs = Int(pw.row_starts[i])
        re = rs + Int(pw.row_len[i]) - 1
        for k in rs:re
            c2 = Int(pw.row_cols[k])
            c2 == j && continue
            push!(pw.aux_cols, Int32(c2))
            push!(pw.aux_vals, pw.row_vals[k])
        end
        aux_len = length(pw.aux_cols) - aux_start + 1

        _pw_remove_from_row!(pw, i, j)
        pw.row_lo[i] = new_rlo
        pw.row_hi[i] = new_rhi
        pw.col_active[j] = false
        pw.col_len[j] = Int32(0)

        push!(pw.actions, _PresolveAction(
            _PS_ACT_SLACK_SINGLETON, Int32(i), Int32(j), Int32(0),
            a, lo, hi, rlo, rhi, 0.0, Int32(aux_start), Int32(aux_len),
        ))
        n_red += 1

        if new_rlo <= -_PS_INF && new_rhi >= _PS_INF
            _pw_remove_row!(pw, i)
            n_red += 1
        elseif pw.row_len[i] == 0
            if new_rlo > tol || new_rhi < -tol
                return (n_red, CLP_STATUS_PRIMAL_INFEAS)
            end
            _pw_remove_row!(pw, i)
            n_red += 1
        end
    end
    return (n_red, 0)
end

# Pass 5: Doubleton equality rows (a1*x1 + a2*x2 = rhs)
function _pw_pass_doubletons!(pw::_PresolveWork)::Tuple{Int,Int}
    n_red = 0
    tol = pw.tol
    sc_rows = pw.scratch_i1
    sc_vals = pw.scratch_f1
    @inbounds for i in 1:pw.nrows
        pw.row_active[i] || continue
        pw.row_len[i] == 2 || continue
        rlo = pw.row_lo[i]
        rhi = pw.row_hi[i]
        abs(rhi - rlo) <= tol || continue

        rs = Int(pw.row_starts[i])
        j1 = Int(pw.row_cols[rs])
        j2 = Int(pw.row_cols[rs + 1])
        a1 = pw.row_vals[rs]
        a2 = pw.row_vals[rs + 1]
        if abs(a1) < 1.0e-6 || abs(a2) < 1.0e-6
            continue
        end
        # Prefer eliminating the sparser column (and keep pivot well-conditioned)
        if pw.col_len[j1] > pw.col_len[j2]
            j1, j2 = j2, j1
            a1, a2 = a2, a1
        end
        # Avoid fill-in and ill-conditioned pivots
        if pw.col_len[j1] > 5 || abs(a2 / a1) > 1.0e4 || abs(a1 / a2) > 1.0e4
            continue
        end

        rhs = 0.5 * (rlo + rhi)
        lo1 = pw.col_lo[j1]
        hi1 = pw.col_hi[j1]
        old_lo2 = pw.col_lo[j2]
        old_hi2 = pw.col_hi[j2]
        ratio = a2 / a1
        s_a1 = a1 / a2
        if s_a1 > 0.0
            nlo2 = hi1 < _PS_INF ? (rhs / a2 - s_a1 * hi1) : -floatmax(Float64)
            nhi2 = lo1 > -_PS_INF ? (rhs / a2 - s_a1 * lo1) : floatmax(Float64)
        else
            nlo2 = lo1 > -_PS_INF ? (rhs / a2 - s_a1 * lo1) : -floatmax(Float64)
            nhi2 = hi1 < _PS_INF ? (rhs / a2 - s_a1 * hi1) : floatmax(Float64)
        end
        tight_lo2 = (nlo2 > -_PS_INF && (old_lo2 <= -_PS_INF || nlo2 > old_lo2 + 1.0e-9 * max(1.0, abs(old_lo2)))) ? nlo2 : NaN
        tight_hi2 = (nhi2 < _PS_INF && (old_hi2 >= _PS_INF || nhi2 < old_hi2 - 1.0e-9 * max(1.0, abs(old_hi2)))) ? nhi2 : NaN
        if nlo2 > pw.col_lo[j2]; pw.col_lo[j2] = nlo2; end
        if nhi2 < pw.col_hi[j2]; pw.col_hi[j2] = nhi2; end
        if pw.col_lo[j2] > pw.col_hi[j2] + tol * max(1.0, abs(pw.col_lo[j2]))
            return (n_red, CLP_STATUS_PRIMAL_INFEAS)
        end

        # Substitute x1 = (rhs - a2 * x2) / a1 into objective and all other rows containing j1
        c1 = pw.cost[j1]
        pw.obj_offset_delta += c1 * (rhs / a1)
        pw.cost[j2] -= c1 * ratio

        # Remove row i first
        pw.row_active[i] = false
        _pw_remove_from_col!(pw, j1, i)
        _pw_remove_from_col!(pw, j2, i)
        pw.row_len[i] = Int32(0)

        # Copy remaining entries of col j1 into reusable scratch buffers (zero alloc)
        nj1 = Int(pw.col_len[j1])
        resize!(sc_rows, nj1)
        resize!(sc_vals, nj1)
        cs1 = Int(pw.col_starts[j1])
        for k in 1:nj1
            sc_rows[k] = pw.col_rows[cs1 + k - 1]
            sc_vals[k] = pw.col_vals[cs1 + k - 1]
        end
        pw.col_active[j1] = false
        pw.col_len[j1] = Int32(0)

        aux_start = length(pw.aux_cols) + 1
        rhs_div_a1 = rhs / a1
        for k in 1:nj1
            ir = Int(sc_rows[k])
            pw.row_active[ir] || continue
            v = sc_vals[k]
            push!(pw.aux_cols, Int32(ir))
            push!(pw.aux_vals, v)
            _pw_remove_from_row!(pw, ir, j1)
            shift = v * rhs_div_a1
            if pw.row_lo[ir] > -_PS_INF; pw.row_lo[ir] -= shift; end
            if pw.row_hi[ir] < _PS_INF;  pw.row_hi[ir] -= shift; end
            _pw_add_entry!(pw, ir, j2, -v * ratio)
        end
        aux_len = length(pw.aux_cols) - aux_start + 1

        push!(pw.actions, _PresolveAction(
            _PS_ACT_DOUBLETON, Int32(i), Int32(j1), Int32(j2),
            rhs, a1, a2, c1, tight_lo2, tight_hi2, Int32(aux_start), Int32(aux_len),
        ))
        n_red += 1
    end
    return (n_red, 0)
end

function _pw_try_subst!(
    pw::_PresolveWork,
    j::Int,
    r_piv::Int,
    a_piv::Float64,
    n_other::Int,
    r_other1::Int,
    a_other1::Float64,
    r_other2::Int,
    a_other2::Float64,
)::Tuple{Int,Int}
    abs(a_piv) >= 1.0e-4 || return (0, 0)
    rs_piv = Int(pw.row_starts[r_piv])
    re_piv = rs_piv + Int(pw.row_len[r_piv]) - 1
    max_abs_other = 0.0
    @inbounds for k in rs_piv:re_piv
        Int(pw.row_cols[k]) == j && continue
        av = abs(pw.row_vals[k])
        if av > max_abs_other
            max_abs_other = av
        end
    end

    rhs_piv = 0.5 * (pw.row_lo[r_piv] + pw.row_hi[r_piv])
    @inbounds for m in 1:n_other
        rm = m == 1 ? r_other1 : r_other2
        am = m == 1 ? a_other1 : a_other2
        mult_r = am / a_piv
        abs(mult_r) <= 1.0e3 || return (0, 0)
        max_abs_other * abs(mult_r) <= 1.0e8 || return (0, 0)
        rshift = mult_r * rhs_piv
        abs(rshift) < 1.0e12 || return (0, 0)
        if pw.row_lo[rm] > -_PS_INF && (pw.row_lo[rm] - rshift <= -_PS_INF)
            return (0, 0)
        end
        if pw.row_hi[rm] < _PS_INF && (pw.row_hi[rm] - rshift >= _PS_INF)
            return (0, 0)
        end
    end

    _pw_is_implied_free(pw, r_piv, j, a_piv, rhs_piv) || return (0, 0)

    # Save n_other pairs (r_other_m, a_other_m) first, then (c2, v2) for c2 != j in r_piv
    aux_start = length(pw.aux_cols) + 1
    push!(pw.aux_cols, Int32(r_other1))
    push!(pw.aux_vals, a_other1)
    if n_other == 2
        push!(pw.aux_cols, Int32(r_other2))
        push!(pw.aux_vals, a_other2)
    end
    piv_start = length(pw.aux_cols) + 1
    @inbounds for k in rs_piv:re_piv
        c2 = Int(pw.row_cols[k])
        c2 == j && continue
        push!(pw.aux_cols, Int32(c2))
        push!(pw.aux_vals, pw.row_vals[k])
    end
    piv_end = length(pw.aux_cols)
    aux_len = piv_end - aux_start + 1

    cj = pw.cost[j]
    push!(pw.actions, _PresolveAction(
        _PS_ACT_SUBST, Int32(r_piv), Int32(j), Int32(n_other),
        rhs_piv, a_piv, 0.0, cj, 0.0, 0.0, Int32(aux_start), Int32(aux_len),
    ))

    # Substitute x_j = (rhs_piv - sum v2 * x_c2) / a_piv into objective and all n_other rows
    mult_obj = cj / a_piv
    pw.obj_offset_delta += mult_obj * rhs_piv
    @inbounds for p in piv_start:piv_end
        c2 = Int(pw.aux_cols[p])
        v2 = pw.aux_vals[p]
        pw.cost[c2] -= mult_obj * v2
    end

    @inbounds for m in 1:n_other
        rm = m == 1 ? r_other1 : r_other2
        am = m == 1 ? a_other1 : a_other2
        mult_r = am / a_piv
        rshift = mult_r * rhs_piv
        if pw.row_lo[rm] > -_PS_INF
            pw.row_lo[rm] -= rshift
        end
        if pw.row_hi[rm] < _PS_INF
            pw.row_hi[rm] -= rshift
        end
        _pw_remove_from_row!(pw, rm, j)
        for p in piv_start:piv_end
            c2 = Int(pw.aux_cols[p])
            v2 = pw.aux_vals[p]
            _pw_add_entry!(pw, rm, c2, -mult_r * v2)
        end
    end

    # Remove r_piv from all c2 in r_piv and deactivate r_piv & j
    @inbounds for p in piv_start:piv_end
        _pw_remove_from_col!(pw, Int(pw.aux_cols[p]), r_piv)
    end
    pw.row_active[r_piv] = false
    pw.col_active[j] = false
    pw.row_len[r_piv] = Int32(0)
    pw.col_len[j] = Int32(0)

    n_added = 1
    tol = pw.tol
    @inbounds for m in 1:n_other
        rm = m == 1 ? r_other1 : r_other2
        if pw.row_active[rm] && pw.row_len[rm] == 0
            if pw.row_lo[rm] > tol || pw.row_hi[rm] < -tol
                return (n_added, CLP_STATUS_PRIMAL_INFEAS)
            end
            _pw_remove_row!(pw, rm)
            n_added += 1
        end
    end
    return (n_added, 0)
end

# Pass 6: Multi-row implied-free column substitution (col_len in (2, 3), 2 <= row_len <= max_row_len)
function _pw_pass_implied_free_subst!(pw::_PresolveWork; max_row_len::Int = 4)::Tuple{Int,Int}
    n_red = 0
    tol = pw.tol
    @inbounds for j in 1:pw.ncols
        pw.col_active[j] || continue
        cl = Int(pw.col_len[j])
        (cl == 2 || cl == 3) || continue
        cs = Int(pw.col_starts[j])
        r1 = Int(pw.col_rows[cs]);     a1 = pw.col_vals[cs]
        r2 = Int(pw.col_rows[cs + 1]); a2 = pw.col_vals[cs + 1]
        (pw.row_active[r1] && pw.row_active[r2] && r1 != r2) || continue

        len1 = Int(pw.row_len[r1])
        len2 = Int(pw.row_len[r2])
        eq1 = (pw.row_lo[r1] > -_PS_INF && pw.row_hi[r1] < _PS_INF &&
               abs(pw.row_hi[r1] - pw.row_lo[r1]) <= tol &&
               2 <= len1 <= max_row_len)
        eq2 = (pw.row_lo[r2] > -_PS_INF && pw.row_hi[r2] < _PS_INF &&
               abs(pw.row_hi[r2] - pw.row_lo[r2]) <= tol &&
               2 <= len2 <= max_row_len)

        if cl == 2
            (eq1 || eq2) || continue
            first_is_1 = eq1 && eq2 ? ((len1 < len2) || (len1 == len2 && abs(a1) >= abs(a2))) : eq1
            r_piv, a_piv, r_other, a_other = first_is_1 ? (r1, a1, r2, a2) : (r2, a2, r1, a1)
            n_sub, st = _pw_try_subst!(pw, j, r_piv, a_piv, 1, r_other, a_other, 0, 0.0)
            st != 0 && return (n_red + n_sub, st)
            if n_sub > 0
                n_red += n_sub
                continue
            end
            if eq1 && eq2
                r_piv2, a_piv2, r_other2, a_other2 = first_is_1 ? (r2, a2, r1, a1) : (r1, a1, r2, a2)
                n_sub2, st2 = _pw_try_subst!(pw, j, r_piv2, a_piv2, 1, r_other2, a_other2, 0, 0.0)
                st2 != 0 && return (n_red + n_sub2, st2)
                n_red += n_sub2
            end
        else
            r3 = Int(pw.col_rows[cs + 2]); a3 = pw.col_vals[cs + 2]
            (pw.row_active[r3] && r3 != r1 && r3 != r2) || continue
            len3 = Int(pw.row_len[r3])
            eq3 = (pw.row_lo[r3] > -_PS_INF && pw.row_hi[r3] < _PS_INF &&
                   abs(pw.row_hi[r3] - pw.row_lo[r3]) <= tol &&
                   2 <= len3 <= max_row_len)
            (eq1 || eq2 || eq3) || continue

            # Rank candidate pivot rows by (row_len asc, |a| desc)
            # Try up to 3 eligible equality rows
            score1 = eq1 ? (len1 * 1.0e12 - min(abs(a1), 1.0e10)) : Inf
            score2 = eq2 ? (len2 * 1.0e12 - min(abs(a2), 1.0e10)) : Inf
            score3 = eq3 ? (len3 * 1.0e12 - min(abs(a3), 1.0e10)) : Inf
            # Simple 3-element ordering
            ord1, ord2, ord3 = 1, 2, 3
            if score2 < score1; ord1, ord2 = ord2, ord1; score1, score2 = score2, score1; end
            if score3 < score2; ord2, ord3 = ord3, ord2; score2, score3 = score3, score2; end
            if score2 < score1; ord1, ord2 = ord2, ord1; score1, score2 = score2, score1; end

            for t in 1:3
                ord = t == 1 ? ord1 : (t == 2 ? ord2 : ord3)
                sc = t == 1 ? score1 : (t == 2 ? score2 : score3)
                isfinite(sc) || break
                if ord == 1
                    n_sub, st = _pw_try_subst!(pw, j, r1, a1, 2, r2, a2, r3, a3)
                elseif ord == 2
                    n_sub, st = _pw_try_subst!(pw, j, r2, a2, 2, r1, a1, r3, a3)
                else
                    n_sub, st = _pw_try_subst!(pw, j, r3, a3, 2, r1, a1, r2, a2)
                end
                st != 0 && return (n_red + n_sub, st)
                if n_sub > 0
                    n_red += n_sub
                    break
                end
            end
        end
    end
    return (n_red, 0)
end

"""
    presolve(m::ClpSimplexModel; max_passes::Int=15) -> _PresolvedProblem

Run pure-Julia LP presolve on `m` and return a `_PresolvedProblem` containing the
compacted reduced `ClpSimplexModel` and reversible postsolve stack.
"""
function presolve(m::ClpSimplexModel; max_passes::Int = 15, bound_tighten::Bool = true)::_PresolvedProblem
    pw = _pw_init(m)
    status = 0
    for pass in 1:max_passes
        tot = 0
        n1, st = _pw_pass_fixed_and_empty_cols!(pw); tot += n1
        st != 0 && (status = st; break)
        n2, st = _pw_pass_rows_and_singletons!(pw); tot += n2
        st != 0 && (status = st; break)
        n3, st = _pw_pass_forcing_and_redundant!(pw); tot += n3
        st != 0 && (status = st; break)
        if bound_tighten && pass == 1
            n3b, st = _pw_pass_bound_tightening!(pw; recompute = false, max_row_len = 64, inf_only = true, abs_cap = 1.0e8)
            tot += n3b
            st != 0 && (status = st; break)
        end
        n4, st = _pw_pass_duplicate_rows!(pw); tot += n4
        st != 0 && (status = st; break)
        n5, st = _pw_pass_col_singletons!(pw); tot += n5
        st != 0 && (status = st; break)
        n6, st = _pw_pass_slack_singletons!(pw); tot += n6
        st != 0 && (status = st; break)
        n2b, st = _pw_pass_dual_fixing!(pw); tot += n2b
        st != 0 && (status = st; break)
        n7, st = _pw_pass_doubletons!(pw); tot += n7
        st != 0 && (status = st; break)
        n8, st = _pw_pass_implied_free_subst!(pw); tot += n8
        st != 0 && (status = st; break)
        tot == 0 && break
    end

    # Build compacted reduced ClpSimplexModel
    col_map = Int32[]
    sizehint!(col_map, pw.ncols)
    orig_to_red_col = zeros(Int32, pw.ncols)
    @inbounds for j in 1:pw.ncols
        if pw.col_active[j]
            push!(col_map, Int32(j))
            orig_to_red_col[j] = Int32(length(col_map))
        end
    end
    row_map = Int32[]
    sizehint!(row_map, pw.nrows)
    orig_to_red_row = zeros(Int32, pw.nrows)
    @inbounds for i in 1:pw.nrows
        if pw.row_active[i]
            push!(row_map, Int32(i))
            orig_to_red_row[i] = Int32(length(row_map))
        end
    end

    rn = length(row_map)
    cn = length(col_map)
    red_starts = Vector{Int32}(undef, cn + 1)
    nnz_est = 0
    @inbounds for rc_j in 1:cn
        nnz_est += Int(pw.col_len[Int(col_map[rc_j])])
    end
    red_indices = Vector{Int32}(undef, nnz_est)
    red_elements = Vector{Float64}(undef, nnz_est)
    red_clo = Vector{Float64}(undef, cn)
    red_chi = Vector{Float64}(undef, cn)
    red_obj = Vector{Float64}(undef, cn)
    pos = 1
    @inbounds for rc_j in 1:cn
        j = Int(col_map[rc_j])
        red_starts[rc_j] = Int32(pos)
        red_clo[rc_j] = pw.col_lo[j]
        red_chi[rc_j] = pw.col_hi[j]
        red_obj[rc_j] = pw.cost[j]  # minimization cost
        cs = Int(pw.col_starts[j])
        ce = cs + Int(pw.col_len[j]) - 1
        for k in cs:ce
            rr = Int(orig_to_red_row[Int(pw.col_rows[k])])
            v = pw.col_vals[k]
            if rr > 0 && v != 0.0
                red_indices[pos] = Int32(rr)
                red_elements[pos] = v
                pos += 1
            end
        end
    end
    red_starts[cn + 1] = Int32(pos)
    resize!(red_indices, pos - 1)
    resize!(red_elements, pos - 1)

    red_rlo = Vector{Float64}(undef, rn)
    red_rhi = Vector{Float64}(undef, rn)
    @inbounds for rr_i in 1:rn
        i = Int(row_map[rr_i])
        red_rlo[rr_i] = pw.row_lo[i]
        red_rhi[rr_i] = pw.row_hi[i]
    end

    red = ClpSimplexModel()
    red.scaling_flag = m.scaling_flag
    red.primal_tol = m.primal_tol
    red.dual_tol = m.dual_tol
    red.perturbation = m.perturbation
    load_problem!(
        red, rn, cn, red_starts, red_indices, red_elements,
        red_clo, red_chi, red_obj, red_rlo, red_rhi;
        obj_sense = 1.0, obj_offset = 0.0, name = m.name,
    )

    return _PresolvedProblem(
        m.nrows, m.ncols, rn, cn,
        m.obj_sense, pw.obj_offset_delta,
        col_map, row_map, pw.col_active, pw.row_active,
        pw.actions, pw.aux_cols, pw.aux_vals,
        status, red,
    )
end

@inline function _ps_row_nonbasic_status(ax::Float64, rlo::Float64, rhi::Float64)::UInt8
    if rlo > -_PS_INF && rhi < _PS_INF && abs(rhi - rlo) <= 1.0e-9
        return _sb_set_status(UInt8(0), CLP_STATUS_IS_FIXED)
    elseif rlo > -_PS_INF && (rhi >= _PS_INF || abs(ax - rlo) <= abs(rhi - ax))
        return _sb_set_status(UInt8(0), CLP_STATUS_AT_LOWER)
    else
        return _sb_set_status(UInt8(0), CLP_STATUS_AT_UPPER)
    end
end

"""
    postsolve!(m::ClpSimplexModel, ps::_PresolvedProblem)

Recover the full unpresolved primal solution (`col_activity`, `row_activity`),
basis `status`, duals (`dual_row_sol`, `reduced_cost`), and `objective_value`
on `m` from the solved reduced model `ps.reduced`.
"""
function postsolve!(m::ClpSimplexModel, ps::_PresolvedProblem)::Nothing
    nrows = m.nrows
    ncols = m.ncols
    red = ps.reduced
    obj_s = m.obj_sense

    fill!(m.col_activity, 0.0)
    fill!(m.row_activity, 0.0)
    fill!(m.dual_row_sol, 0.0)
    fill!(m.reduced_cost, 0.0)
    was_fixed = fill(false, ncols)

    # Copy reduced primal/dual solution & status back to original indices
    @inbounds for rj in 1:ps.red_ncols
        oj = Int(ps.col_map[rj])
        m.col_activity[oj] = red.col_activity[rj]
        m.status[oj] = red.status[rj]
        m.reduced_cost[oj] = red.reduced_cost[rj] * obj_s
    end
    @inbounds for ri in 1:ps.red_nrows
        oi = Int(ps.row_map[ri])
        m.row_activity[oi] = red.row_activity[ri]
        m.status[ncols + oi] = red.status[ps.red_ncols + ri]
        m.dual_row_sol[oi] = red.dual_row_sol[ri] * obj_s
    end

    # Replay presolve actions in reverse order to recover eliminated primal/dual variables & basis
    @inbounds for k in length(ps.actions):-1:1
        act = ps.actions[k]
        if act.kind == _PS_ACT_FIXED_COL
            j = Int(act.col1)
            val = act.val1
            m.col_activity[j] = val
            lo = m.col_lower[j]
            hi = m.col_upper[j]
            if abs(hi - lo) <= 1.0e-9
                m.status[j] = _sb_set_status(UInt8(0), CLP_STATUS_IS_FIXED)
            elseif lo > -_PS_INF && abs(val - lo) <= 1.0e-7 * max(1.0, abs(lo))
                m.status[j] = _sb_set_status(UInt8(0), CLP_STATUS_AT_LOWER)
            elseif hi < _PS_INF && abs(val - hi) <= 1.0e-7 * max(1.0, abs(hi))
                m.status[j] = _sb_set_status(UInt8(0), CLP_STATUS_AT_UPPER)
            elseif lo <= -_PS_INF && hi >= _PS_INF
                m.status[j] = _sb_set_status(UInt8(0), CLP_STATUS_IS_FREE)
            else
                m.status[j] = _sb_set_status(UInt8(0), CLP_STATUS_IS_FIXED)
            end
            dual_sum = 0.0
            a0 = Int(act.aux_start)
            al = Int(act.aux_len)
            for p in a0:(a0 + al - 1)
                dual_sum += ps.aux_vals[p] * m.dual_row_sol[Int(ps.aux_cols[p])]
            end
            m.reduced_cost[j] = act.val2 * obj_s - dual_sum
            was_fixed[j] = true
        elseif act.kind == _PS_ACT_EMPTY_ROW
            i = Int(act.row)
            m.status[ncols + i] = _sb_set_status(UInt8(0), CLP_STATUS_BASIC)
            m.dual_row_sol[i] = 0.0
        elseif act.kind == _PS_ACT_DUP_ROW
            i2 = Int(act.row)
            i1 = Int(act.col1)
            owner_mask = act.col2
            lo_from_i2 = (owner_mask & Int32(1)) != 0
            hi_from_i2 = (owner_mask & Int32(2)) != 0
            alpha = act.val1
            lo1 = act.val2
            hi1 = act.val3
            lo2 = act.val4
            hi2 = act.val5
            m.row_activity[i2] = alpha * m.row_activity[i1]
            st1 = _sb_get_status(m.status[ncols + i1])
            y = m.dual_row_sol[i1]
            eq1 = lo1 > -_PS_INF && hi1 < _PS_INF && abs(hi1 - lo1) <= 1.0e-9
            eq2 = lo2 > -_PS_INF && hi2 < _PS_INF && abs(hi2 - lo2) <= 1.0e-9
            if st1 == CLP_STATUS_BASIC || st1 == CLP_STATUS_IS_FREE || st1 == CLP_STATUS_SUPER_BASIC
                m.status[ncols + i1] = _sb_set_status(UInt8(0), CLP_STATUS_BASIC)
                m.status[ncols + i2] = _sb_set_status(UInt8(0), CLP_STATUS_BASIC)
                m.dual_row_sol[i1] = 0.0
                m.dual_row_sol[i2] = 0.0
            else
                use_lo = if st1 == CLP_STATUS_AT_LOWER
                    true
                elseif st1 == CLP_STATUS_AT_UPPER
                    false
                else
                    (y * obj_s >= 0.0)
                end
                from_i2 = use_lo ? lo_from_i2 : hi_from_i2
                if from_i2
                    m.dual_row_sol[i2] = y / alpha
                    m.dual_row_sol[i1] = 0.0
                    m.status[ncols + i1] = _sb_set_status(UInt8(0), CLP_STATUS_BASIC)
                    if eq2
                        m.status[ncols + i2] = _sb_set_status(UInt8(0), CLP_STATUS_IS_FIXED)
                    elseif use_lo
                        m.status[ncols + i2] = _sb_set_status(UInt8(0), alpha > 0.0 ? CLP_STATUS_AT_LOWER : CLP_STATUS_AT_UPPER)
                    else
                        m.status[ncols + i2] = _sb_set_status(UInt8(0), alpha > 0.0 ? CLP_STATUS_AT_UPPER : CLP_STATUS_AT_LOWER)
                    end
                else
                    m.dual_row_sol[i2] = 0.0
                    m.status[ncols + i2] = _sb_set_status(UInt8(0), CLP_STATUS_BASIC)
                    if eq1
                        m.status[ncols + i1] = _sb_set_status(UInt8(0), CLP_STATUS_IS_FIXED)
                    elseif use_lo
                        m.status[ncols + i1] = _sb_set_status(UInt8(0), CLP_STATUS_AT_LOWER)
                    else
                        m.status[ncols + i1] = _sb_set_status(UInt8(0), CLP_STATUS_AT_UPPER)
                    end
                end
            end
        elseif act.kind == _PS_ACT_FORCING_ROW
            i = Int(act.row)
            tight_at_rlo = (act.val1 > 0.0)
            rlo = act.val2
            rhi = act.val3
            a0 = Int(act.aux_start)
            al = Int(act.aux_len)

            j_piv = 0
            best_y_min = 0.0
            for p in a0:(a0 + al - 1)
                j = Int(ps.aux_cols[p])
                a = ps.aux_vals[p]
                abs(a) <= 1.0e-13 && continue
                forced_to_hi = (tight_at_rlo == (a > 0.0))
                if abs(m.col_upper[j] - m.col_lower[j]) <= 1.0e-9
                    m.status[j] = _sb_set_status(UInt8(0), CLP_STATUS_IS_FIXED)
                    continue
                end
                m.status[j] = _sb_set_status(UInt8(0), forced_to_hi ? CLP_STATUS_AT_UPPER : CLP_STATUS_AT_LOWER)
                cand_y_min = (obj_s * m.reduced_cost[j]) / a
                if tight_at_rlo
                    if cand_y_min > best_y_min + 1.0e-12
                        best_y_min = cand_y_min
                        j_piv = j
                    end
                else
                    if cand_y_min < best_y_min - 1.0e-12
                        best_y_min = cand_y_min
                        j_piv = j
                    end
                end
            end

            if j_piv != 0
                y_i = obj_s * best_y_min
                m.dual_row_sol[i] = y_i
                for p in a0:(a0 + al - 1)
                    j = Int(ps.aux_cols[p])
                    a = ps.aux_vals[p]
                    m.reduced_cost[j] -= a * y_i
                end
                m.reduced_cost[j_piv] = 0.0
                was_fixed[j_piv] = false
                m.status[j_piv] = _sb_set_status(UInt8(0), CLP_STATUS_BASIC)
                r_act = tight_at_rlo ? rlo : rhi
                m.status[ncols + i] = _ps_row_nonbasic_status(r_act, rlo, rhi)
            else
                m.dual_row_sol[i] = 0.0
                m.status[ncols + i] = _sb_set_status(UInt8(0), CLP_STATUS_BASIC)
            end
        elseif act.kind == _PS_ACT_ROW_SINGLETON
            i = Int(act.row)
            j = Int(act.col1)
            a = act.val1
            cmp_lo = min(act.val2, m.col_lower[j])
            cmp_hi = max(act.val3, m.col_upper[j])
            rlo = act.val4
            rhi = act.val5
            xj = m.col_activity[j]
            st = _sb_get_status(m.status[j])
            rc_j = m.reduced_cost[j]
            ax = a * xj
            at_rlo = rlo > -_PS_INF && abs(ax - rlo) <= 1.0e-6 * max(1.0, abs(rlo))
            at_rhi = rhi < _PS_INF && abs(ax - rhi) <= 1.0e-6 * max(1.0, abs(rhi))
            row_binding = at_rlo || at_rhi

            is_eq_row = rlo > -_PS_INF && rhi < _PS_INF && abs(rhi - rlo) <= 1.0e-9
            y_cand = rc_j / a
            dual_ok = is_eq_row ||
                      (at_rlo && y_cand * obj_s >= -1.0e-12) ||
                      (at_rhi && y_cand * obj_s <= 1.0e-12)

            strictly_inside = (cmp_lo <= -_PS_INF || xj > cmp_lo + 1.0e-7 * max(1.0, abs(cmp_lo))) &&
                              (cmp_hi >= _PS_INF  || xj < cmp_hi - 1.0e-7 * max(1.0, abs(cmp_hi)))
            tight_lo = (st == CLP_STATUS_AT_LOWER) &&
                       (cmp_lo <= -_PS_INF || xj > cmp_lo + 1.0e-7 * max(1.0, abs(cmp_lo)))
            tight_hi = (st == CLP_STATUS_AT_UPPER) &&
                       (cmp_hi >= _PS_INF  || xj < cmp_hi - 1.0e-7 * max(1.0, abs(cmp_hi)))

            degen_lo = (st != CLP_STATUS_BASIC) &&
                       (cmp_lo > -_PS_INF && abs(xj - cmp_lo) <= 1.0e-7 * max(1.0, abs(cmp_lo))) &&
                       ((a > 0.0 && at_rhi) || (a < 0.0 && at_rlo)) &&
                       (rc_j * obj_s < -1.0e-12)
            degen_hi = (st != CLP_STATUS_BASIC) &&
                       (cmp_hi < _PS_INF && abs(xj - cmp_hi) <= 1.0e-7 * max(1.0, abs(cmp_hi))) &&
                       ((a > 0.0 && at_rlo) || (a < 0.0 && at_rhi)) &&
                       (rc_j * obj_s > 1.0e-12)

            if row_binding && dual_ok && (
                (strictly_inside && (abs(rc_j) > 1.0e-12 || st == CLP_STATUS_IS_FIXED)) ||
                ((tight_lo || tight_hi) && abs(rc_j) > 1.0e-12) ||
                degen_lo || degen_hi
            )
                m.dual_row_sol[i] = y_cand
                m.reduced_cost[j] = 0.0
                was_fixed[j] = false
                m.status[j] = _sb_set_status(UInt8(0), CLP_STATUS_BASIC)
                m.status[ncols + i] = _ps_row_nonbasic_status(ax, rlo, rhi)
            elseif row_binding && (tight_lo || tight_hi)
                m.dual_row_sol[i] = 0.0
                m.reduced_cost[j] = 0.0
                was_fixed[j] = false
                m.status[j] = _sb_set_status(UInt8(0), CLP_STATUS_BASIC)
                m.status[ncols + i] = _ps_row_nonbasic_status(ax, rlo, rhi)
            else
                m.dual_row_sol[i] = 0.0
                m.status[ncols + i] = _sb_set_status(UInt8(0), CLP_STATUS_BASIC)
            end
        elseif act.kind == _PS_ACT_DOUBLETON
            i = Int(act.row)
            j1 = Int(act.col1)
            j2 = Int(act.col2)
            rhs = act.val1
            a1 = act.val2
            a2 = act.val3
            c1_min = act.val4
            tight_lo2 = act.val5
            tight_hi2 = act.val6
            x2 = m.col_activity[j2]
            m.col_activity[j1] = (rhs - a2 * x2) / a1
            m.status[ncols + i] = _sb_set_status(UInt8(0), CLP_STATUS_IS_FIXED)

            dual_sum = 0.0
            a0 = Int(act.aux_start)
            al = Int(act.aux_len)
            for p in a0:(a0 + al - 1)
                dual_sum += ps.aux_vals[p] * m.dual_row_sol[Int(ps.aux_cols[p])]
            end
            y_i = (c1_min * obj_s - dual_sum) / a1

            st2 = _sb_get_status(m.status[j2])
            rc2 = m.reduced_cost[j2]
            lo2_orig = m.col_lower[j2]
            hi2_orig = m.col_upper[j2]
            at_tight_lo = !isnan(tight_lo2) &&
                          (lo2_orig <= -_PS_INF || tight_lo2 > lo2_orig + 1.0e-9 * max(1.0, abs(lo2_orig))) &&
                          abs(x2 - tight_lo2) <= 1.0e-5 * max(1.0, abs(tight_lo2))
            at_tight_hi = !isnan(tight_hi2) &&
                          (hi2_orig >= _PS_INF || tight_hi2 < hi2_orig - 1.0e-9 * max(1.0, abs(hi2_orig))) &&
                          abs(x2 - tight_hi2) <= 1.0e-5 * max(1.0, abs(tight_hi2))

            # Always swap even when degenerate (abs(rc2) <= 1e-12): j2 cannot stay AT_LOWER/AT_UPPER at a doubleton-tightened bound
            swap_to_lo = (st2 == CLP_STATUS_AT_LOWER && at_tight_lo) ||
                         (st2 == CLP_STATUS_AT_UPPER && at_tight_lo && rc2 * obj_s > 1.0e-12) ||
                         (st2 == CLP_STATUS_IS_FIXED && at_tight_lo && (!at_tight_hi || rc2 * obj_s > 1.0e-12))
            swap_to_hi = !swap_to_lo && (
                         (st2 == CLP_STATUS_AT_UPPER && at_tight_hi) ||
                         (st2 == CLP_STATUS_AT_LOWER && at_tight_hi && rc2 * obj_s < -1.0e-12) ||
                         (st2 == CLP_STATUS_IS_FIXED && at_tight_hi && (!at_tight_lo || rc2 * obj_s < -1.0e-12)))

            if swap_to_lo || swap_to_hi
                y_i += rc2 / a2
                m.dual_row_sol[i] = y_i
                m.reduced_cost[j1] = -(a1 / a2) * rc2
                m.reduced_cost[j2] = 0.0
                was_fixed[j2] = false
                m.status[j2] = _sb_set_status(UInt8(0), CLP_STATUS_BASIC)
                same_sign = (a1 / a2) > 0.0
                j1_st = if swap_to_lo
                    same_sign ? CLP_STATUS_AT_UPPER : CLP_STATUS_AT_LOWER
                else
                    same_sign ? CLP_STATUS_AT_LOWER : CLP_STATUS_AT_UPPER
                end
                m.status[j1] = _sb_set_status(UInt8(0), j1_st)
            else
                m.dual_row_sol[i] = y_i
                m.reduced_cost[j1] = 0.0
                m.status[j1] = _sb_set_status(UInt8(0), CLP_STATUS_BASIC)
            end
        elseif act.kind == _PS_ACT_COL_SINGLETON
            i = Int(act.row)
            j = Int(act.col1)
            rhs = act.val1
            a = act.val2
            s = rhs
            a0 = Int(act.aux_start)
            al = Int(act.aux_len)
            for p in a0:(a0 + al - 1)
                s -= ps.aux_vals[p] * m.col_activity[Int(ps.aux_cols[p])]
            end
            m.col_activity[j] = s / a
            m.status[j] = _sb_set_status(UInt8(0), CLP_STATUS_BASIC)
            m.status[ncols + i] = _sb_set_status(UInt8(0), CLP_STATUS_IS_FIXED)
            m.dual_row_sol[i] = (act.val3 * obj_s) / a
            m.reduced_cost[j] = 0.0
        elseif act.kind == _PS_ACT_SUBST
            r_piv = Int(act.row)
            j = Int(act.col1)
            n_other = Int(act.col2)
            rhs_piv = act.val1
            a_piv = act.val2
            c_min = act.val4
            a0 = Int(act.aux_start)
            al = Int(act.aux_len)
            dual_sum = 0.0
            for p in a0:(a0 + n_other - 1)
                dual_sum += ps.aux_vals[p] * m.dual_row_sol[Int(ps.aux_cols[p])]
            end
            s_val = rhs_piv
            for p in (a0 + n_other):(a0 + al - 1)
                s_val -= ps.aux_vals[p] * m.col_activity[Int(ps.aux_cols[p])]
            end
            m.col_activity[j] = s_val / a_piv
            m.status[j] = _sb_set_status(UInt8(0), CLP_STATUS_BASIC)
            m.status[ncols + r_piv] = _sb_set_status(UInt8(0), CLP_STATUS_IS_FIXED)
            m.dual_row_sol[r_piv] = (c_min * obj_s - dual_sum) / a_piv
            m.reduced_cost[j] = 0.0
        elseif act.kind == _PS_ACT_BOUND_TIGHTEN
            i = Int(act.row)
            j = Int(act.col1)
            is_upper = (act.col2 != Int32(0))
            old_bound = act.val1
            new_bound = act.val2
            rlo = act.val3
            rhi = act.val4
            a_ij = act.val5
            st_j = _sb_get_status(m.status[j])
            xj = m.col_activity[j]
            rc_j = m.reduced_cost[j]
            tol_nb = 1.0e-6 * max(1.0, abs(new_bound))
            at_tight_val = abs(xj - new_bound) <= tol_nb
            looser_lo = !is_upper && (old_bound <= -_PS_INF || old_bound < new_bound - 1.0e-7 * max(1.0, abs(old_bound)))
            looser_hi = is_upper && (old_bound >= _PS_INF || old_bound > new_bound + 1.0e-7 * max(1.0, abs(old_bound)))
            need_swap = if looser_lo
                (st_j == CLP_STATUS_AT_LOWER) ||
                (st_j == CLP_STATUS_IS_FIXED && at_tight_val && rc_j * obj_s >= -1.0e-9) ||
                (st_j == CLP_STATUS_AT_UPPER && at_tight_val && rc_j * obj_s > 1.0e-9)
            elseif looser_hi
                (st_j == CLP_STATUS_AT_UPPER) ||
                (st_j == CLP_STATUS_IS_FIXED && at_tight_val && rc_j * obj_s <= 1.0e-9) ||
                (st_j == CLP_STATUS_AT_LOWER && at_tight_val && rc_j * obj_s < -1.0e-9)
            else
                false
            end
            if need_swap
                st_i = _sb_get_status(m.status[ncols + i])
                row_at_upper = is_upper ? (a_ij > 0.0) : (a_ij < 0.0)
                if st_i == CLP_STATUS_BASIC && abs(a_ij) > 1.0e-12
                    delta_y = rc_j / a_ij
                    m.status[j] = _sb_set_status(UInt8(0), CLP_STATUS_BASIC)
                    m.reduced_cost[j] = 0.0
                    was_fixed[j] = false
                    if rlo > -_PS_INF && rhi < _PS_INF && abs(rhi - rlo) <= 1.0e-9
                        m.status[ncols + i] = _sb_set_status(UInt8(0), CLP_STATUS_IS_FIXED)
                    else
                        m.status[ncols + i] = _sb_set_status(UInt8(0), row_at_upper ? CLP_STATUS_AT_UPPER : CLP_STATUS_AT_LOWER)
                    end
                    m.dual_row_sol[i] += delta_y
                    a0 = Int(act.aux_start)
                    al = Int(act.aux_len)
                    for p in a0:(a0 + al - 1)
                        c2 = Int(ps.aux_cols[p])
                        if c2 != j && !was_fixed[c2]
                            m.reduced_cost[c2] -= ps.aux_vals[p] * delta_y
                        end
                    end
                elseif abs(rc_j) <= 1.0e-9
                    lo_orig = m.col_lower[j]
                    hi_orig = m.col_upper[j]
                    if lo_orig <= -_PS_INF && hi_orig >= _PS_INF
                        m.status[j] = _sb_set_status(UInt8(0), CLP_STATUS_IS_FREE)
                    elseif lo_orig > -_PS_INF && abs(xj - lo_orig) <= 1.0e-7 * max(1.0, abs(lo_orig))
                        m.status[j] = _sb_set_status(UInt8(0), CLP_STATUS_AT_LOWER)
                    elseif hi_orig < _PS_INF && abs(xj - hi_orig) <= 1.0e-7 * max(1.0, abs(hi_orig))
                        m.status[j] = _sb_set_status(UInt8(0), CLP_STATUS_AT_UPPER)
                    else
                        m.status[j] = _sb_set_status(UInt8(0), CLP_STATUS_SUPER_BASIC)
                    end
                elseif abs(a_ij) > 1.0e-12 &&
                       ((st_i == CLP_STATUS_IS_FIXED) ||
                        (row_at_upper && st_i == CLP_STATUS_AT_UPPER && (rc_j * obj_s) / a_ij <= 1.0e-9) ||
                        (!row_at_upper && st_i == CLP_STATUS_AT_LOWER && (rc_j * obj_s) / a_ij >= -1.0e-9))
                    # Source row is already nonbasic at the implying side: fold delta_y into y_i
                    # and swap j with the unique degenerate basic variable in row i (if any).
                    a0 = Int(act.aux_start)
                    al = Int(act.aux_len)
                    n_basic_c2 = 0
                    c_deg = 0
                    a_deg = 0.0
                    for p in a0:(a0 + al - 1)
                        c2 = Int(ps.aux_cols[p])
                        (c2 == j || was_fixed[c2]) && continue
                        if _sb_get_status(m.status[c2]) == CLP_STATUS_BASIC
                            n_basic_c2 += 1
                            c_deg = c2
                            a_deg = ps.aux_vals[p]
                        end
                    end
                    if n_basic_c2 == 0
                        delta_y = rc_j / a_ij
                        m.dual_row_sol[i] += delta_y
                        m.reduced_cost[j] = 0.0
                        for p in a0:(a0 + al - 1)
                            c2 = Int(ps.aux_cols[p])
                            if c2 != j && !was_fixed[c2]
                                m.reduced_cost[c2] -= ps.aux_vals[p] * delta_y
                            end
                        end
                        lo_orig = m.col_lower[j]
                        hi_orig = m.col_upper[j]
                        if lo_orig <= -_PS_INF && hi_orig >= _PS_INF
                            m.status[j] = _sb_set_status(UInt8(0), CLP_STATUS_IS_FREE)
                        elseif lo_orig > -_PS_INF && abs(xj - lo_orig) <= 1.0e-7 * max(1.0, abs(lo_orig))
                            m.status[j] = _sb_set_status(UInt8(0), CLP_STATUS_AT_LOWER)
                        elseif hi_orig < _PS_INF && abs(xj - hi_orig) <= 1.0e-7 * max(1.0, abs(hi_orig))
                            m.status[j] = _sb_set_status(UInt8(0), CLP_STATUS_AT_UPPER)
                        else
                            m.status[j] = _sb_set_status(UInt8(0), CLP_STATUS_SUPER_BASIC)
                        end
                    elseif n_basic_c2 == 1 && abs(a_deg) > 1.0e-12
                        c_deg_at_lo = (row_at_upper == (a_deg > 0.0))
                        lo_d = m.col_lower[c_deg]
                        hi_d = m.col_upper[c_deg]
                        delta_y = rc_j / a_ij
                        m.dual_row_sol[i] += delta_y
                        m.reduced_cost[j] = 0.0
                        was_fixed[j] = false
                        m.status[j] = _sb_set_status(UInt8(0), CLP_STATUS_BASIC)
                        if lo_d > -_PS_INF && hi_d < _PS_INF && abs(hi_d - lo_d) <= 1.0e-9
                            m.status[c_deg] = _sb_set_status(UInt8(0), CLP_STATUS_IS_FIXED)
                        else
                            m.status[c_deg] = _sb_set_status(UInt8(0), c_deg_at_lo ? CLP_STATUS_AT_LOWER : CLP_STATUS_AT_UPPER)
                        end
                        for p in a0:(a0 + al - 1)
                            c2 = Int(ps.aux_cols[p])
                            if c2 != j && !was_fixed[c2]
                                m.reduced_cost[c2] -= ps.aux_vals[p] * delta_y
                            end
                        end
                    end
                end
            end
        elseif act.kind == _PS_ACT_SLACK_SINGLETON
            i = Int(act.row)
            j = Int(act.col1)
            a = act.val1
            lo = act.val2
            hi = act.val3
            old_rlo = act.val4
            old_rhi = act.val5
            other_act = 0.0
            a0 = Int(act.aux_start)
            al = Int(act.aux_len)
            for p in a0:(a0 + al - 1)
                other_act += ps.aux_vals[p] * m.col_activity[Int(ps.aux_cols[p])]
            end

            if a > 0.0
                r_min = old_rlo <= -_PS_INF ? -Inf : (old_rlo - other_act) / a
                r_max = old_rhi >= _PS_INF ? Inf : (old_rhi - other_act) / a
            else
                r_min = old_rhi >= _PS_INF ? -Inf : (old_rhi - other_act) / a
                r_max = old_rlo <= -_PS_INF ? Inf : (old_rlo - other_act) / a
            end

            req_lo = max(lo, r_min)
            req_hi = min(hi, r_max)
            row_st = _sb_get_status(m.status[ncols + i])

            tol_lo = lo > -_PS_INF ? 1.0e-9 * max(1.0, abs(lo)) : 0.0
            tol_hi = hi < _PS_INF ? 1.0e-9 * max(1.0, abs(hi)) : 0.0
            if req_lo > req_hi
                if r_min > hi
                    m.col_activity[j] = hi
                    m.status[j] = _sb_set_status(UInt8(0), CLP_STATUS_AT_UPPER)
                else
                    m.col_activity[j] = lo
                    m.status[j] = _sb_set_status(UInt8(0), CLP_STATUS_AT_LOWER)
                end
            elseif row_st == CLP_STATUS_AT_LOWER && a > 0.0 && hi < _PS_INF && req_lo - tol_hi <= hi && hi <= r_max + tol_hi
                m.col_activity[j] = hi
                m.status[j] = _sb_set_status(UInt8(0), CLP_STATUS_AT_UPPER)
            elseif row_st == CLP_STATUS_AT_LOWER && a < 0.0 && lo > -_PS_INF && r_min - tol_lo <= lo && lo <= req_hi + tol_lo
                m.col_activity[j] = lo
                m.status[j] = _sb_set_status(UInt8(0), CLP_STATUS_AT_LOWER)
            elseif row_st == CLP_STATUS_AT_UPPER && a > 0.0 && lo > -_PS_INF && r_min - tol_lo <= lo && lo <= req_hi + tol_lo
                m.col_activity[j] = lo
                m.status[j] = _sb_set_status(UInt8(0), CLP_STATUS_AT_LOWER)
            elseif row_st == CLP_STATUS_AT_UPPER && a < 0.0 && hi < _PS_INF && req_lo - tol_hi <= hi && hi <= r_max + tol_hi
                m.col_activity[j] = hi
                m.status[j] = _sb_set_status(UInt8(0), CLP_STATUS_AT_UPPER)
            elseif lo > -_PS_INF && req_lo <= lo && lo <= req_hi
                m.col_activity[j] = lo
                m.status[j] = _sb_set_status(UInt8(0), CLP_STATUS_AT_LOWER)
            elseif hi < _PS_INF && req_lo <= hi && hi <= req_hi
                m.col_activity[j] = hi
                m.status[j] = _sb_set_status(UInt8(0), CLP_STATUS_AT_UPPER)
            elseif lo <= -_PS_INF && hi >= _PS_INF && 0.0 >= req_lo && 0.0 <= req_hi
                m.col_activity[j] = 0.0
                m.status[j] = _sb_set_status(UInt8(0), CLP_STATUS_IS_FREE)
            elseif isfinite(r_min)
                m.col_activity[j] = req_lo
                m.status[j] = _sb_set_status(UInt8(0), CLP_STATUS_BASIC)
                m.status[ncols + i] = _sb_set_status(UInt8(0), a > 0.0 ? CLP_STATUS_AT_LOWER : CLP_STATUS_AT_UPPER)
            else
                m.col_activity[j] = req_hi
                m.status[j] = _sb_set_status(UInt8(0), CLP_STATUS_BASIC)
                m.status[ncols + i] = _sb_set_status(UInt8(0), a > 0.0 ? CLP_STATUS_AT_UPPER : CLP_STATUS_AT_LOWER)
            end
            m.reduced_cost[j] = -a * m.dual_row_sol[i]
        end
    end

    # Recompute exact reduced_cost = objective - A' * dual_row_sol for fixed columns
    starts = m.mat_starts
    indices = m.mat_indices
    elems = m.mat_elements
    @inbounds for j in 1:ncols
        was_fixed[j] || continue
        rc = m.objective[j]
        s_idx = Int(starts[j])
        e_idx = Int(starts[j + 1]) - 1
        for k in s_idx:e_idx
            rc -= elems[k] * m.dual_row_sol[Int(indices[k])]
        end
        m.reduced_cost[j] = rc
    end

    # Recompute exact unscaled row activities A * x and objective value
    fill!(m.row_activity, 0.0)
    clp_mat_times_unscaled!(
        m.mat_starts, nothing, false, m.mat_indices, m.mat_elements,
        ncols, 1.0, m.col_activity, m.row_activity,
    )
    obj = -m.obj_offset
    @inbounds for j in 1:ncols
        obj += m.objective[j] * m.col_activity[j]
    end
    m.objective_value = obj
    m.problem_status = red.problem_status
    m.number_iterations = red.number_iterations
    return nothing
end

# Zero-allocation full KKT residual matching test/kkt_utils.jl:check_kkt_optimal
function _ps_kkt_residual(m::ClpSimplexModel; tol::Float64 = 1.0e-6)::Float64
    m.problem_status == CLP_STATUS_OPTIMAL || return Inf
    isfinite(m.objective_value) || return Inf

    nrows = m.nrows
    ncols = m.ncols
    ntotal = ncols + nrows
    x = m.col_activity
    ra = m.row_activity
    y = m.dual_row_sol
    rc = m.reduced_cost
    c = m.objective
    st_arr = m.status

    nbasic = 0
    norm_c = 0.0
    norm_y = 0.0
    @inbounds for seq in 1:ntotal
        if _sb_get_status(st_arr[seq]) == CLP_STATUS_BASIC
            nbasic += 1
        end
    end
    nbasic == nrows || return Inf

    @inbounds for j in 1:ncols
        xj = x[j]; rcj = rc[j]; cj = c[j]
        (isfinite(xj) && isfinite(rcj)) || return Inf
        ac = abs(cj)
        if ac > norm_c
            norm_c = ac
        end
    end
    @inbounds for i in 1:nrows
        yi = y[i]; rai = ra[i]
        (isfinite(yi) && isfinite(rai)) || return Inf
        ay = abs(yi)
        if ay > norm_y
            norm_y = ay
        end
    end

    d_scale = max(1.0, norm_c, norm_y)
    tol_d = tol * d_scale
    s = m.obj_sense

    ax = m.r0_val
    ax_abs = m.r1_val
    @inbounds for i in 1:nrows
        ax[i] = 0.0
        ax_abs[i] = 0.0
    end

    starts = m.mat_starts
    lengths = m.mat_lengths
    indices = m.mat_indices
    elems = m.mat_elements

    primal_viol = 0.0
    dual_stat_err = 0.0
    dual_feas_viol = 0.0
    comp_viol = 0.0
    primal_cx = 0.0
    dual_obj_no_off = 0.0

    @inbounds for j in 1:ncols
        xj = x[j]
        rcj = rc[j]
        cj = c[j]
        primal_cx += cj * xj

        s_aty = 0.0
        k0 = Int(starts[j])
        k1 = k0 + Int(lengths[j]) - 1
        for k in k0:k1
            i = Int(indices[k])
            a = elems[k]
            axj = a * xj
            ax[i] += axj
            ax_abs[i] += abs(axj)
            s_aty += a * y[i]
        end

        err = abs(rcj - (cj - s_aty)) / d_scale
        if err > dual_stat_err
            dual_stat_err = err
        end

        lo = m.col_lower[j]
        hi = m.col_upper[j]
        if lo > -_PS_INF && xj < lo
            v = (lo - xj) / max(1.0, abs(lo))
            if v > primal_viol
                primal_viol = v
            end
        end
        if hi < _PS_INF && xj > hi
            v = (xj - hi) / max(1.0, abs(hi))
            if v > primal_viol
                primal_viol = v
            end
        end

        st = _sb_get_status(st_arr[j])
        rc_min = s * rcj
        dv = 0.0
        if st == CLP_STATUS_BASIC || st == CLP_STATUS_IS_FREE || st == CLP_STATUS_SUPER_BASIC
            dv = abs(rc_min) / d_scale
        elseif st == CLP_STATUS_AT_LOWER
            if lo <= -_PS_INF
                dv = Inf
            else
                if lo != hi
                    dv = max(0.0, -rc_min) / d_scale
                end
                dual_obj_no_off += rcj * lo
            end
        elseif st == CLP_STATUS_AT_UPPER
            if hi >= _PS_INF
                dv = Inf
            else
                if lo != hi
                    dv = max(0.0, rc_min) / d_scale
                end
                dual_obj_no_off += rcj * hi
            end
        elseif st == CLP_STATUS_IS_FIXED
            if lo <= -_PS_INF || hi >= _PS_INF || abs(hi - lo) > tol * max(1.0, abs(lo))
                dv = Inf
            else
                dual_obj_no_off += rcj * lo
            end
        else
            dv = Inf
        end
        if dv > dual_feas_viol
            dual_feas_viol = dv
        end

        if lo > -_PS_INF && rc_min > tol_d
            cv = max(0.0, xj - lo) / max(1.0, abs(lo))
            if cv > comp_viol
                comp_viol = cv
            end
        end
        if hi < _PS_INF && rc_min < -tol_d
            cv = max(0.0, hi - xj) / max(1.0, abs(hi))
            if cv > comp_viol
                comp_viol = cv
            end
        end
    end

    @inbounds for i in 1:nrows
        axi = ax[i]
        axi_abs = ax_abs[i]
        ax[i] = 0.0
        ax_abs[i] = 0.0

        rlo = m.row_lower[i]
        rhi = m.row_upper[i]
        if rlo > -_PS_INF && axi < rlo
            v = (rlo - axi) / max(1.0, abs(rlo))
            if v > primal_viol
                primal_viol = v
            end
        end
        if rhi < _PS_INF && axi > rhi
            v = (axi - rhi) / max(1.0, abs(rhi))
            if v > primal_viol
                primal_viol = v
            end
        end
        ra_err = abs(ra[i] - axi) / max(1.0, abs(axi), axi_abs)
        if ra_err > primal_viol
            primal_viol = ra_err
        end

        yi = y[i]
        st = _sb_get_status(st_arr[ncols + i])
        y_min = s * yi
        dv = 0.0
        if st == CLP_STATUS_BASIC || st == CLP_STATUS_IS_FREE || st == CLP_STATUS_SUPER_BASIC
            dv = abs(y_min) / d_scale
        elseif st == CLP_STATUS_AT_LOWER
            if rlo <= -_PS_INF
                dv = Inf
            else
                if rlo != rhi
                    dv = max(0.0, -y_min) / d_scale
                end
                dual_obj_no_off += yi * rlo
            end
        elseif st == CLP_STATUS_AT_UPPER
            if rhi >= _PS_INF
                dv = Inf
            else
                if rlo != rhi
                    dv = max(0.0, y_min) / d_scale
                end
                dual_obj_no_off += yi * rhi
            end
        elseif st == CLP_STATUS_IS_FIXED
            if rlo <= -_PS_INF || rhi >= _PS_INF || abs(rhi - rlo) > tol * max(1.0, abs(rlo))
                dv = Inf
            else
                dual_obj_no_off += yi * rlo
            end
        else
            dv = Inf
        end
        if dv > dual_feas_viol
            dual_feas_viol = dv
        end

        if rlo > -_PS_INF && y_min > tol_d
            cv = max(0.0, axi - rlo) / max(1.0, abs(rlo))
            if cv > comp_viol
                comp_viol = cv
            end
        end
        if rhi < _PS_INF && y_min < -tol_d
            cv = max(0.0, rhi - axi) / max(1.0, abs(rhi))
            if cv > comp_viol
                comp_viol = cv
            end
        end
    end

    gap_dual = abs(primal_cx - dual_obj_no_off) / max(1.0, abs(primal_cx), abs(dual_obj_no_off))
    obj_err = abs((primal_cx - m.obj_offset) - m.objective_value) /
              max(1.0, abs(m.objective_value), abs(primal_cx), abs(m.obj_offset))
    return max(primal_viol, dual_stat_err, dual_feas_viol, comp_viol, gap_dual, obj_err)
end

"""
    initial_solve!(m::ClpSimplexModel; do_presolve::Bool=true, max_iterations::Int=m.max_iterations,
                   scaling::Int=m.scaling_flag, perturbation::Int=m.perturbation, polish::Bool=false) -> Int

Full standalone pure-Julia LP solver equivalent to `ClpSimplex::initialSolve()`:
runs pure-Julia presolve -> solves reduced LP with `dual!` -> postsolves back to
original space (with warm-start KKT polish on the original problem only if needed).
"""
function initial_solve!(
    m::ClpSimplexModel;
    do_presolve::Bool = true,
    max_iterations::Int = m.max_iterations,
    scaling::Int = m.scaling_flag,
    perturbation::Int = m.perturbation,
    polish::Bool = false,
    bound_tighten::Bool = true,
    crash::Bool = true,
)::Int
    if !do_presolve || m.nrows == 0 || m.ncols == 0
        return dual!(m; max_iterations = max_iterations, scaling = scaling, perturbation = perturbation)
    end

    ps = presolve(m; bound_tighten = bound_tighten)
    if ps.status != 0
        m.problem_status = ps.status
        m.number_iterations = 0
        return m.problem_status
    end

    st = dual!(ps.reduced; max_iterations = max_iterations, scaling = scaling, perturbation = perturbation, crash = crash)
    postsolve!(m, ps)

    # Verify full KKT residual of postsolved solution; warm-start polish only if needed
    if st == CLP_STATUS_OPTIMAL
        kkt_res = _ps_kkt_residual(m)
        if polish || kkt_res > 1.0e-6
            prev_iters = m.number_iterations
            scale_model!(m; mode = scaling)
            m.has_row_copy = false
            m.basis_hash = UInt64(0)
            m.drs_weights_stale = true
            st = dual!(m; max_iterations = max_iterations, warm_start = true, scaling = scaling, perturbation = perturbation, crash = false)
            m.number_iterations += prev_iters
            if st == CLP_STATUS_OPTIMAL && scaling != 0 && _ps_kkt_residual(m) > 1.0e-6
                prev2 = m.number_iterations
                scale_model!(m; mode = 0)
                m.has_row_copy = false
                m.fact_hash = UInt64(0)
                m.basis_hash = UInt64(0)
                m.drs_weights_stale = true
                m.fact_nonbasic_only = false
                st = dual!(m; max_iterations = max_iterations, warm_start = true, scaling = 0, perturbation = 100, crash = false)
                m.number_iterations += prev2
            end
            return st
        end
    end

    return m.problem_status
end
