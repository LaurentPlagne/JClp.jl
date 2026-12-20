# Pure idiomatic 1-based Julia data structures for Markowitz Sparse LU factorization
# with Forrest-Tomlin updates and hypersparse BTRAN/FTRAN (equivalent to CoinFactorization).
#
# Design principles:
#   - 100% 1-based Julia indexing (`1:nrows`, `1:nnz`), zero Ptr / unsafe_load / unsafe_store!.
#   - All buffers are concrete `Vector{T}` owned by `SparseLU` and pre-allocated/reused across
#     factorizations for zero-allocation hot paths (`@allocated == 0` on BTRAN/FTRAN/replace).
#   - Compatible with `JuliaC --trim=safe` (all fields concrete, no Union/Any dispatch).

const LU_TINY_ELEMENT = 1.0e-50
const LU_NO_LINK      = Int32(0)
const LU_REMOVED      = Int32(-1)

# Hardware FMA matching Apple arm64 clang++ -O3 contraction of `c += a * b` / `c -= a * b`
@inline _lu_fmadd(a::Float64, b::Float64, c::Float64)::Float64 = fma(a, b, c)
@inline _lu_fmsub(a::Float64, b::Float64, c::Float64)::Float64 = fma(-a, b, c)

# 8-row bitmask helpers (1-based row `r` -> byte `((r-1) >> 3) + 1`, bit `1 << ((r-1) & 7)`)
@inline _mark_byte(r::Int)::Int = ((r - 1) >> 3) + 1
@inline _mark_bit(r::Int)::UInt8 = UInt8(1) << ((r - 1) & 7)

@inline function _set_mark!(mark::Vector{UInt8}, r::Int)::Nothing
    @inbounds mark[_mark_byte(r)] |= _mark_bit(r)
    return nothing
end

@inline function _is_marked(mark::Vector{UInt8}, r::Int)::Bool
    @inbounds return (mark[_mark_byte(r)] & _mark_bit(r)) != UInt8(0)
end

@inline function _clear_mark!(mark::Vector{UInt8}, r::Int)::Nothing
    @inbounds mark[_mark_byte(r)] = UInt8(0)
    return nothing
end

"""
    IndexedVector{VT, VI}

Hypersparse accumulator vector pairing a dense value array `values` with a list of
active 1-based non-zero indices `indices[1:nnz]`. Supports O(nnz) scatter/gather/clear.
"""
mutable struct IndexedVector{VT<:AbstractVector{Float64}, VI<:AbstractVector{Int32}}
    values::VT
    indices::VI
    nnz::Int
    packed::Bool
end

function IndexedVector(n::Int)
    return IndexedVector(zeros(Float64, n), Vector{Int32}(undef, n), 0, false)
end

@inline function clear!(v::IndexedVector)::Nothing
    vals = v.values
    idx = v.indices
    if v.packed
        @inbounds for i in 1:v.nnz
            vals[i] = 0.0
        end
    else
        @inbounds for i in 1:v.nnz
            vals[Int(idx[i])] = 0.0
        end
    end
    v.nnz = 0
    v.packed = false
    return nothing
end

"""
    SparseLU

Pure 1-based Julia Markowitz sparse LU factorization with:
- Markowitz pivot selection + dense LAPACK Accelerate fallback (`dgetrf_`/`dgetrs_`)
- Forrest-Tomlin rank-1 eta updates (`R` stored by column and optionally by row)
- PFI fallback updates when `do_forrest_tomlin == false`
- Hypersparse DFS / bitmask / dense adaptive BTRAN & FTRAN
"""
mutable struct SparseLU
    # --- Dimensions & counters ---
    nrows::Int
    ncols::Int
    bigger_dim::Int
    nrows_extra::Int
    max_rows_extra::Int
    ncols_extra::Int
    max_cols_extra::Int
    ngood_u::Int
    ngood_l::Int
    nu::Int
    nl::Int
    base_l::Int
    nr::Int
    len_u::Int
    len_l::Int
    len_r::Int
    len_area_u::Int
    len_area_l::Int
    len_area_r::Int
    max_u::Int
    total_elements::Int
    factor_elements::Int
    ndense::Int
    nslacks::Int
    npivots::Int
    max_pivots::Int
    ncompressions::Int
    status::Int

    # --- Control parameters ---
    zero_tol::Float64
    pivot_tol::Float64
    relax_check::Float64
    slack_value::Float64
    area_factor::Float64
    sparse_threshold::Int
    sparse_threshold2::Int
    dense_threshold::Int
    bias_lu::Int
    num_trials::Int
    time_limit::Float64
    do_forrest_tomlin::Bool
    collect_statistics::Bool
    has_row_l::Bool
    has_row_r::Bool
    has_sparse::Bool
    got_rcopy::Bool
    got_ucopy::Bool
    got_lcopy::Bool

    # --- Adaptive hypersparse statistics ---
    nbtran_counts::Int
    btran_count_input::Float64
    btran_count_after_u::Float64
    btran_count_after_r::Float64
    btran_count_after_l::Float64
    btran_avg_after_u::Float64
    btran_avg_after_r::Float64
    btran_avg_after_l::Float64

    nftran_counts::Int
    ftran_count_input::Float64
    ftran_count_after_l::Float64
    ftran_count_after_r::Float64
    ftran_count_after_u::Float64
    ftran_avg_after_l::Float64
    ftran_avg_after_r::Float64
    ftran_avg_after_u::Float64

    # --- U factor (1-based column-wise & row-wise linked storage) ---
    element_u::Vector{Float64}
    index_row_u::Vector{Int32}
    start_col_u::Vector{Int32}       # length >= max_cols_extra + 2 (sentinel at max_cols_extra + 1)
    len_col_u::Vector{Int32}         # length >= max_cols_extra
    len_col_plus::Vector{Int32}      # extra entries below start_col_u[j] during factor/cleanup
    start_row_u::Vector{Int32}       # length >= max_rows_extra + 2
    len_row_u::Vector{Int32}         # length >= max_rows_extra
    index_col_u::Vector{Int32}       # length >= len_area_u
    row_to_col_u::Vector{Int32}      # 1-based offset into element_u

    # --- L factor (1-based column-wise & row-wise for BTRAN) ---
    element_l::Vector{Float64}
    index_row_l::Vector{Int32}
    start_col_l::Vector{Int32}       # length >= nrows + 2
    element_row_l::Vector{Float64}
    index_col_l::Vector{Int32}
    start_row_l::Vector{Int32}       # length >= nrows + 2

    # --- R factor (Forrest-Tomlin etas: column-wise + optional row-wise) ---
    element_r::Vector{Float64}
    index_row_r::Vector{Int32}
    start_col_r::Vector{Int32}       # length >= max_pivots + 2
    element_row_r::Vector{Float64}
    index_col_r::Vector{Int32}
    start_row_r::Vector{Int32}       # length >= max_rows_extra + 2
    len_row_r::Vector{Int32}         # length >= max_rows_extra

    # --- Pivot & permutation arrays (1-based!) ---
    pivot_region::Vector{Float64}    # length >= max_rows_extra + 2
    pivot_col::Vector{Int32}         # length >= max_cols_extra + 2
    pivot_col_back::Vector{Int32}    # length >= max_rows_extra + 2
    permute::Vector{Int32}           # length >= max_rows_extra + 2
    permute_back::Vector{Int32}      # length >= max_rows_extra + 2

    # --- Doubly-linked physical layout & Markowitz count lists (1-based!) ---
    next_col::Vector{Int32}          # length >= max_cols_extra + 2
    last_col::Vector{Int32}          # length >= max_cols_extra + 2
    next_row::Vector{Int32}          # length >= max_rows_extra + 2
    last_row::Vector{Int32}          # length >= max_rows_extra + 2
    first_count::Vector{Int32}       # 1:(nrows+1) row heads, (nrows+2):(2*nrows+2) col heads
    next_count::Vector{Int32}        # 1:nrows rows, (nrows+1):(nrows+ncols) cols
    last_count::Vector{Int32}        # 1:nrows rows, (nrows+1):(nrows+ncols) cols
    save_col::Vector{Int32}
    mark_row::Vector{Int32}
    mark_row16::Vector{UInt16}

    # --- Pre-allocated workspaces (zeroed at rest) ---
    work_area::Vector{Float64}
    work_flags::Vector{UInt32}
    sparse_list::Vector{Int32}
    sparse_stack::Vector{Int32}
    sparse_aux::Vector{Int32}
    sparse_mark::Vector{UInt8}
    dense_area::Vector{Float64}
    dense_permute::Vector{Int32}
    pivot_linked_back::Vector{Int32}
    pivot_linked_forw::Vector{Int32}
    pivot_l_order::Vector{Int32}
    last_slack::Int
end

function SparseLU()
    return SparseLU(
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 200, 0, 0,
        1.0e-13, 0.1, 1.0, -1.0, 0.0, 0, 0, 71, 2, 4, -1.0, true, true, false, false, false, false, false, false,
        0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
        0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
        Float64[], Int32[], Int32[], Int32[], Int32[], Int32[], Int32[], Int32[], Int32[],
        Float64[], Int32[], Int32[], Float64[], Int32[], Int32[],
        Float64[], Int32[], Int32[], Float64[], Int32[], Int32[], Int32[],
        Float64[], Int32[], Int32[], Int32[], Int32[],
        Int32[], Int32[], Int32[], Int32[], Int32[], Int32[], Int32[], Int32[], Int32[], UInt16[],
        Float64[], UInt32[], Int32[], Int32[], Int32[], UInt8[], Float64[], Int32[],
        Int32[], Int32[], Int32[], 0,
    )
end

@inline function _ensure_len!(v::Vector{T}, n::Int)::Nothing where {T}
    old_n = length(v)
    if old_n < n
        resize!(v, n)
        @inbounds for i in (old_n + 1):n
            v[i] = zero(T)
        end
    end
    return nothing
end

@inline function _ensure_zero!(v::Vector{T}, n::Int)::Nothing where {T}
    if length(v) < n
        resize!(v, n)
    end
    @inbounds for i in 1:n
        v[i] = zero(T)
    end
    return nothing
end

"""
    allocate_areas!(lu::SparseLU, nrows, ncols, max_l, max_u)

Ensure all internal buffers of `lu` are large enough for a `(nrows, ncols)` basis
with `max_l` L-entries and `max_u` U-entries. Reuses existing allocations when possible.
Matches `CoinFactorization::getAreas`.
"""
function allocate_areas!(
    lu::SparseLU,
    nrows::Int,
    ncols::Int,
    max_l_in::Int,
    max_u_in::Int;
    already_scaled::Bool = false,
)::Nothing
    lu.nrows = nrows
    lu.ncols = ncols
    lu.bigger_dim = max(nrows, ncols)
    lu.nrows_extra = nrows
    lu.ncols_extra = ncols
    lu.max_rows_extra = nrows + lu.max_pivots
    lu.max_cols_extra = ncols + lu.max_pivots

    mre = lu.max_rows_extra
    mce = lu.max_cols_extra

    # Scale areas by area_factor (matching CoinFactorization::getAreas)
    len_area_u = max_u_in
    len_area_l = max_l_in
    if !already_scaled
        if lu.area_factor == 0.0
            lu.area_factor = 1.0
        end
        if lu.area_factor != 1.0
            len_area_u = unsafe_trunc(Int, min(lu.area_factor * len_area_u, Float64(typemax(Int32))))
            len_area_l = unsafe_trunc(Int, min(lu.area_factor * len_area_l, Float64(typemax(Int32))))
        end
    end

    lu.len_area_u = len_area_u
    lu.len_area_l = len_area_l
    lu.max_u = len_area_u

    u_alloc = len_area_u + 16
    _ensure_len!(lu.element_u, u_alloc)
    _ensure_len!(lu.index_row_u, u_alloc)
    _ensure_len!(lu.index_col_u, u_alloc)
    _ensure_len!(lu.row_to_col_u, u_alloc)
    _ensure_len!(lu.start_col_u, mce + 2)
    _ensure_len!(lu.len_col_u, mce + 2)
    _ensure_len!(lu.len_col_plus, mce + 2)
    _ensure_len!(lu.start_row_u, mre + 2)
    _ensure_len!(lu.len_row_u, mre + 2)

    _ensure_len!(lu.element_l, len_area_l + 4)
    _ensure_len!(lu.index_row_l, len_area_l + 4)
    _ensure_len!(lu.start_col_l, nrows + 2)
    if nrows > 300
        _ensure_len!(lu.start_row_l, nrows + 1)
        row_l_alloc = max(lu.len_area_l, max_l_in) + 2
        _ensure_len!(lu.element_row_l, row_l_alloc)
        _ensure_len!(lu.index_col_l, row_l_alloc)
    end

    _ensure_len!(lu.start_col_r, lu.max_pivots + 2)

    _ensure_len!(lu.pivot_region, mre + 2)
    _ensure_len!(lu.pivot_col, mce + 2)
    _ensure_len!(lu.pivot_col_back, mre + 2)
    _ensure_len!(lu.permute, mre + 2)
    _ensure_len!(lu.permute_back, mre + 2)

    _ensure_len!(lu.next_col, mce + 2)
    _ensure_len!(lu.last_col, mce + 2)
    _ensure_len!(lu.next_row, mre + 2)
    _ensure_len!(lu.last_row, mre + 2)
    _ensure_len!(lu.first_count, max(lu.bigger_dim + 2, mre + 1) + 2)
    _ensure_len!(lu.next_count, nrows + ncols + 2)
    _ensure_len!(lu.last_count, nrows + ncols + 2)
    _ensure_len!(lu.save_col, max(nrows, ncols) + 2)
    _ensure_len!(lu.mark_row, nrows + 2)
    _ensure_len!(lu.mark_row16, nrows + 2)

    _ensure_zero!(lu.work_area, nrows + 2)
    _ensure_len!(lu.work_flags, max(length(lu.work_flags), nrows + 2))

    _ensure_len!(lu.sparse_list, mre + 2)
    _ensure_len!(lu.sparse_stack, mre + 2)
    _ensure_len!(lu.sparse_aux, mre + 2)
    _ensure_zero!(lu.sparse_mark, mre + 16)

    _ensure_len!(lu.pivot_linked_back, mre + 2)
    _ensure_len!(lu.pivot_linked_forw, mre + 2)
    _ensure_len!(lu.pivot_l_order, nrows + 2)

    lu.ngood_u = 0
    lu.ngood_l = 0
    lu.nu = 0
    lu.nl = 0
    lu.base_l = 0
    lu.nr = 0
    lu.len_l = 0
    lu.len_r = 0
    lu.npivots = 0
    lu.ncompressions = 0
    lu.ndense = 0
    lu.nslacks = 0
    lu.has_row_l = false
    lu.has_row_r = false
    lu.has_sparse = false
    lu.status = 0

    @inbounds begin
        lu.start_col_l[1] = Int32(1)
        lu.start_col_r[1] = Int32(1)
        lu.start_row_u[mre + 1] = Int32(1)
    end
    return nothing
end

function copy_lu(src::SparseLU)::SparseLU
    return SparseLU(
        src.nrows, src.ncols, src.bigger_dim, src.nrows_extra, src.max_rows_extra,
        src.ncols_extra, src.max_cols_extra, src.ngood_u, src.ngood_l,
        src.nu, src.nl, src.base_l, src.nr, src.len_u, src.len_l, src.len_r,
        src.len_area_u, src.len_area_l, src.len_area_r, src.max_u,
        src.total_elements, src.factor_elements, src.ndense, src.nslacks,
        src.npivots, src.max_pivots, src.ncompressions, src.status,
        src.zero_tol, src.pivot_tol, src.relax_check, src.slack_value,
        src.area_factor, src.sparse_threshold, src.sparse_threshold2,
        src.dense_threshold, src.bias_lu, src.num_trials, src.time_limit, src.do_forrest_tomlin,
        src.collect_statistics, src.has_row_l, src.has_row_r, src.has_sparse,
        src.got_rcopy, src.got_ucopy, src.got_lcopy,
        src.nbtran_counts, src.btran_count_input, src.btran_count_after_u,
        src.btran_count_after_r, src.btran_count_after_l,
        src.btran_avg_after_u, src.btran_avg_after_r, src.btran_avg_after_l,
        src.nftran_counts, src.ftran_count_input, src.ftran_count_after_l,
        src.ftran_count_after_r, src.ftran_count_after_u,
        src.ftran_avg_after_l, src.ftran_avg_after_r, src.ftran_avg_after_u,
        copy(src.element_u), copy(src.index_row_u), copy(src.start_col_u),
        copy(src.len_col_u), copy(src.len_col_plus), copy(src.start_row_u),
        copy(src.len_row_u), copy(src.index_col_u), copy(src.row_to_col_u),
        copy(src.element_l), copy(src.index_row_l), copy(src.start_col_l),
        copy(src.element_row_l), copy(src.index_col_l), copy(src.start_row_l),
        copy(src.element_r), copy(src.index_row_r), copy(src.start_col_r),
        copy(src.element_row_r), copy(src.index_col_r), copy(src.start_row_r),
        copy(src.len_row_r),
        copy(src.pivot_region), copy(src.pivot_col), copy(src.pivot_col_back),
        copy(src.permute), copy(src.permute_back),
        copy(src.next_col), copy(src.last_col), copy(src.next_row), copy(src.last_row),
        copy(src.first_count), copy(src.next_count), copy(src.last_count),
        copy(src.save_col), copy(src.mark_row), copy(src.mark_row16),
        copy(src.work_area), copy(src.work_flags),
        copy(src.sparse_list), copy(src.sparse_stack), copy(src.sparse_aux),
        copy(src.sparse_mark), copy(src.dense_area), copy(src.dense_permute),
        copy(src.pivot_linked_back), copy(src.pivot_linked_forw), copy(src.pivot_l_order),
        src.last_slack,
    )
end

# --- Zero-allocation portable pure-Julia LU (LAPACK dgetrf/dgetrs layout) for dense trailing block ---
# Stores L (unit diagonal) and U in-place in column-major `a` (n x n) with 1-based pivot indices `ipiv`.
# 100% portable (macOS/Linux/Windows), zero external library dependency, thread-safe under 48+ threads,
# and zero heap allocations.
const _LU_DGETRF_BLOCK_CROSSOVER = 40
const _LU_DGETRF_NB = 32
const _LU_DGETRF_MC = 128
const _LU_DGETRF_NC = 64

# Apply sequential row interchanges j in j1:j2 (from ipiv) to column range c1:c2,
# processed in 4-column strips so active columns stay hot in L1 cache.
@inline function _lu_dlaswp!(
    a::Vector{Float64},
    n::Int,
    c1::Int,
    c2::Int,
    j1::Int,
    j2::Int,
    ipiv::Vector{Int32},
)::Nothing
    c1 > c2 && return nothing
    c0 = c1
    @inbounds while c0 + 3 <= c2
        k0 = (c0 - 1) * n
        k1 = k0 + n
        k2 = k1 + n
        k3 = k2 + n
        for j in j1:j2
            p = Int(ipiv[j])
            if p != j
                t0 = a[k0 + j]; a[k0 + j] = a[k0 + p]; a[k0 + p] = t0
                t1 = a[k1 + j]; a[k1 + j] = a[k1 + p]; a[k1 + p] = t1
                t2 = a[k2 + j]; a[k2 + j] = a[k2 + p]; a[k2 + p] = t2
                t3 = a[k3 + j]; a[k3 + j] = a[k3 + p]; a[k3 + p] = t3
            end
        end
        c0 += 4
    end
    @inbounds while c0 <= c2
        k0 = (c0 - 1) * n
        for j in j1:j2
            p = Int(ipiv[j])
            if p != j
                t0 = a[k0 + j]; a[k0 + j] = a[k0 + p]; a[k0 + p] = t0
            end
        end
        c0 += 1
    end
    return nothing
end

# 4-way column-unrolled unit lower triangular solve: L11 * U12 = B12
# where L11 = A[jb:jend, jb:jend] (unit diagonal) and U12 = A[jb:jend, c1:n].
@inline function _lu_dtrsm_unit_lower!(
    a::Vector{Float64},
    n::Int,
    jb::Int,
    jend::Int,
    c1::Int,
)::Nothing
    c1 > n && return nothing
    c0 = c1
    @inbounds while c0 + 3 <= n
        k0 = (c0 - 1) * n
        k1 = k0 + n
        k2 = k1 + n
        k3 = k2 + n
        for i in jb:(jend - 1)
            u0 = a[k0 + i]
            u1 = a[k1 + i]
            u2 = a[k2 + i]
            u3 = a[k3 + i]
            if u0 != 0.0 || u1 != 0.0 || u2 != 0.0 || u3 != 0.0
                col_i = (i - 1) * n
                @simd for r in (i + 1):jend
                    lir = a[col_i + r]
                    a[k0 + r] = _lu_fmsub(lir, u0, a[k0 + r])
                    a[k1 + r] = _lu_fmsub(lir, u1, a[k1 + r])
                    a[k2 + r] = _lu_fmsub(lir, u2, a[k2 + r])
                    a[k3 + r] = _lu_fmsub(lir, u3, a[k3 + r])
                end
            end
        end
        c0 += 4
    end
    @inbounds while c0 <= n
        k0 = (c0 - 1) * n
        for i in jb:(jend - 1)
            u0 = a[k0 + i]
            if u0 != 0.0
                col_i = (i - 1) * n
                @simd for r in (i + 1):jend
                    a[k0 + r] = _lu_fmsub(a[col_i + r], u0, a[k0 + r])
                end
            end
        end
        c0 += 1
    end
    return nothing
end

# Cache-blocked, 8x4 register-tiled update (with 4x4 and 1..3 remainders): A22 -= L21 * U12
# where L21 = A[jend+1:n, jb:jend], U12 = A[jb:jend, jend+1:n], A22 = A[jend+1:n, jend+1:n].
# 8x4 uses 32 Float64 accumulators (16 NEON v2f64 regs on arm64) and unrolls p by 2 for ILP.
@inline function _lu_dgemm_sub!(
    a::Vector{Float64},
    n::Int,
    jb::Int,
    jend::Int,
)::Nothing
    kstart = jend + 1
    kstart > n && return nothing
    @inbounds for jc in kstart:_LU_DGETRF_NC:n
        jc_end = min(jc + _LU_DGETRF_NC - 1, n)
        for ic in kstart:_LU_DGETRF_MC:n
            ic_end = min(ic + _LU_DGETRF_MC - 1, n)
            c0 = jc
            while c0 + 3 <= jc_end
                kc0 = (c0 - 1) * n
                kc1 = kc0 + n
                kc2 = kc1 + n
                kc3 = kc2 + n
                i0 = ic
                # Main 8x4 register-tiled kernel
                while i0 + 7 <= ic_end
                    c00 = 0.0; c10 = 0.0; c20 = 0.0; c30 = 0.0; c40 = 0.0; c50 = 0.0; c60 = 0.0; c70 = 0.0
                    c01 = 0.0; c11 = 0.0; c21 = 0.0; c31 = 0.0; c41 = 0.0; c51 = 0.0; c61 = 0.0; c71 = 0.0
                    c02 = 0.0; c12 = 0.0; c22 = 0.0; c32 = 0.0; c42 = 0.0; c52 = 0.0; c62 = 0.0; c72 = 0.0
                    c03 = 0.0; c13 = 0.0; c23 = 0.0; c33 = 0.0; c43 = 0.0; c53 = 0.0; c63 = 0.0; c73 = 0.0
                    p = jb
                    while p + 1 <= jend
                        cp = (p - 1) * n
                        l0 = a[cp + i0];     l1 = a[cp + i0 + 1]; l2 = a[cp + i0 + 2]; l3 = a[cp + i0 + 3]
                        l4 = a[cp + i0 + 4]; l5 = a[cp + i0 + 5]; l6 = a[cp + i0 + 6]; l7 = a[cp + i0 + 7]
                        u0 = a[kc0 + p]; u1 = a[kc1 + p]; u2 = a[kc2 + p]; u3 = a[kc3 + p]
                        c00 = muladd(l0, u0, c00); c10 = muladd(l1, u0, c10); c20 = muladd(l2, u0, c20); c30 = muladd(l3, u0, c30)
                        c40 = muladd(l4, u0, c40); c50 = muladd(l5, u0, c50); c60 = muladd(l6, u0, c60); c70 = muladd(l7, u0, c70)
                        c01 = muladd(l0, u1, c01); c11 = muladd(l1, u1, c11); c21 = muladd(l2, u1, c21); c31 = muladd(l3, u1, c31)
                        c41 = muladd(l4, u1, c41); c51 = muladd(l5, u1, c51); c61 = muladd(l6, u1, c61); c71 = muladd(l7, u1, c71)
                        c02 = muladd(l0, u2, c02); c12 = muladd(l1, u2, c12); c22 = muladd(l2, u2, c22); c32 = muladd(l3, u2, c32)
                        c42 = muladd(l4, u2, c42); c52 = muladd(l5, u2, c52); c62 = muladd(l6, u2, c62); c72 = muladd(l7, u2, c72)
                        c03 = muladd(l0, u3, c03); c13 = muladd(l1, u3, c13); c23 = muladd(l2, u3, c23); c33 = muladd(l3, u3, c33)
                        c43 = muladd(l4, u3, c43); c53 = muladd(l5, u3, c53); c63 = muladd(l6, u3, c63); c73 = muladd(l7, u3, c73)
                        cp += n
                        l0 = a[cp + i0];     l1 = a[cp + i0 + 1]; l2 = a[cp + i0 + 2]; l3 = a[cp + i0 + 3]
                        l4 = a[cp + i0 + 4]; l5 = a[cp + i0 + 5]; l6 = a[cp + i0 + 6]; l7 = a[cp + i0 + 7]
                        u0 = a[kc0 + p + 1]; u1 = a[kc1 + p + 1]; u2 = a[kc2 + p + 1]; u3 = a[kc3 + p + 1]
                        c00 = muladd(l0, u0, c00); c10 = muladd(l1, u0, c10); c20 = muladd(l2, u0, c20); c30 = muladd(l3, u0, c30)
                        c40 = muladd(l4, u0, c40); c50 = muladd(l5, u0, c50); c60 = muladd(l6, u0, c60); c70 = muladd(l7, u0, c70)
                        c01 = muladd(l0, u1, c01); c11 = muladd(l1, u1, c11); c21 = muladd(l2, u1, c21); c31 = muladd(l3, u1, c31)
                        c41 = muladd(l4, u1, c41); c51 = muladd(l5, u1, c51); c61 = muladd(l6, u1, c61); c71 = muladd(l7, u1, c71)
                        c02 = muladd(l0, u2, c02); c12 = muladd(l1, u2, c12); c22 = muladd(l2, u2, c22); c32 = muladd(l3, u2, c32)
                        c42 = muladd(l4, u2, c42); c52 = muladd(l5, u2, c52); c62 = muladd(l6, u2, c62); c72 = muladd(l7, u2, c72)
                        c03 = muladd(l0, u3, c03); c13 = muladd(l1, u3, c13); c23 = muladd(l2, u3, c23); c33 = muladd(l3, u3, c33)
                        c43 = muladd(l4, u3, c43); c53 = muladd(l5, u3, c53); c63 = muladd(l6, u3, c63); c73 = muladd(l7, u3, c73)
                        p += 2
                    end
                    if p <= jend
                        cp = (p - 1) * n
                        l0 = a[cp + i0];     l1 = a[cp + i0 + 1]; l2 = a[cp + i0 + 2]; l3 = a[cp + i0 + 3]
                        l4 = a[cp + i0 + 4]; l5 = a[cp + i0 + 5]; l6 = a[cp + i0 + 6]; l7 = a[cp + i0 + 7]
                        u0 = a[kc0 + p]; u1 = a[kc1 + p]; u2 = a[kc2 + p]; u3 = a[kc3 + p]
                        c00 = muladd(l0, u0, c00); c10 = muladd(l1, u0, c10); c20 = muladd(l2, u0, c20); c30 = muladd(l3, u0, c30)
                        c40 = muladd(l4, u0, c40); c50 = muladd(l5, u0, c50); c60 = muladd(l6, u0, c60); c70 = muladd(l7, u0, c70)
                        c01 = muladd(l0, u1, c01); c11 = muladd(l1, u1, c11); c21 = muladd(l2, u1, c21); c31 = muladd(l3, u1, c31)
                        c41 = muladd(l4, u1, c41); c51 = muladd(l5, u1, c51); c61 = muladd(l6, u1, c61); c71 = muladd(l7, u1, c71)
                        c02 = muladd(l0, u2, c02); c12 = muladd(l1, u2, c12); c22 = muladd(l2, u2, c22); c32 = muladd(l3, u2, c32)
                        c42 = muladd(l4, u2, c42); c52 = muladd(l5, u2, c52); c62 = muladd(l6, u2, c62); c72 = muladd(l7, u2, c72)
                        c03 = muladd(l0, u3, c03); c13 = muladd(l1, u3, c13); c23 = muladd(l2, u3, c23); c33 = muladd(l3, u3, c33)
                        c43 = muladd(l4, u3, c43); c53 = muladd(l5, u3, c53); c63 = muladd(l6, u3, c63); c73 = muladd(l7, u3, c73)
                    end
                    a[kc0 + i0]     -= c00; a[kc0 + i0 + 1] -= c10; a[kc0 + i0 + 2] -= c20; a[kc0 + i0 + 3] -= c30
                    a[kc0 + i0 + 4] -= c40; a[kc0 + i0 + 5] -= c50; a[kc0 + i0 + 6] -= c60; a[kc0 + i0 + 7] -= c70
                    a[kc1 + i0]     -= c01; a[kc1 + i0 + 1] -= c11; a[kc1 + i0 + 2] -= c21; a[kc1 + i0 + 3] -= c31
                    a[kc1 + i0 + 4] -= c41; a[kc1 + i0 + 5] -= c51; a[kc1 + i0 + 6] -= c61; a[kc1 + i0 + 7] -= c71
                    a[kc2 + i0]     -= c02; a[kc2 + i0 + 1] -= c12; a[kc2 + i0 + 2] -= c22; a[kc2 + i0 + 3] -= c32
                    a[kc2 + i0 + 4] -= c42; a[kc2 + i0 + 5] -= c52; a[kc2 + i0 + 6] -= c62; a[kc2 + i0 + 7] -= c72
                    a[kc3 + i0]     -= c03; a[kc3 + i0 + 1] -= c13; a[kc3 + i0 + 2] -= c23; a[kc3 + i0 + 3] -= c33
                    a[kc3 + i0 + 4] -= c43; a[kc3 + i0 + 5] -= c53; a[kc3 + i0 + 6] -= c63; a[kc3 + i0 + 7] -= c73
                    i0 += 8
                end
                # 4x4 row remainder (4..7 rows)
                if i0 + 3 <= ic_end
                    c00 = 0.0; c10 = 0.0; c20 = 0.0; c30 = 0.0
                    c01 = 0.0; c11 = 0.0; c21 = 0.0; c31 = 0.0
                    c02 = 0.0; c12 = 0.0; c22 = 0.0; c32 = 0.0
                    c03 = 0.0; c13 = 0.0; c23 = 0.0; c33 = 0.0
                    @simd for p in jb:jend
                        col_p = (p - 1) * n
                        l0 = a[col_p + i0]; l1 = a[col_p + i0 + 1]; l2 = a[col_p + i0 + 2]; l3 = a[col_p + i0 + 3]
                        u0 = a[kc0 + p]; u1 = a[kc1 + p]; u2 = a[kc2 + p]; u3 = a[kc3 + p]
                        c00 = muladd(l0, u0, c00); c10 = muladd(l1, u0, c10); c20 = muladd(l2, u0, c20); c30 = muladd(l3, u0, c30)
                        c01 = muladd(l0, u1, c01); c11 = muladd(l1, u1, c11); c21 = muladd(l2, u1, c21); c31 = muladd(l3, u1, c31)
                        c02 = muladd(l0, u2, c02); c12 = muladd(l1, u2, c12); c22 = muladd(l2, u2, c22); c32 = muladd(l3, u2, c32)
                        c03 = muladd(l0, u3, c03); c13 = muladd(l1, u3, c13); c23 = muladd(l2, u3, c23); c33 = muladd(l3, u3, c33)
                    end
                    a[kc0 + i0] -= c00; a[kc0 + i0 + 1] -= c10; a[kc0 + i0 + 2] -= c20; a[kc0 + i0 + 3] -= c30
                    a[kc1 + i0] -= c01; a[kc1 + i0 + 1] -= c11; a[kc1 + i0 + 2] -= c21; a[kc1 + i0 + 3] -= c31
                    a[kc2 + i0] -= c02; a[kc2 + i0 + 1] -= c12; a[kc2 + i0 + 2] -= c22; a[kc2 + i0 + 3] -= c32
                    a[kc3 + i0] -= c03; a[kc3 + i0 + 1] -= c13; a[kc3 + i0 + 2] -= c23; a[kc3 + i0 + 3] -= c33
                    i0 += 4
                end
                # Row remainder (1..3 rows) for 4-column strip
                while i0 <= ic_end
                    s0 = 0.0; s1 = 0.0; s2 = 0.0; s3 = 0.0
                    @simd for p in jb:jend
                        lp = a[(p - 1) * n + i0]
                        s0 = muladd(lp, a[kc0 + p], s0)
                        s1 = muladd(lp, a[kc1 + p], s1)
                        s2 = muladd(lp, a[kc2 + p], s2)
                        s3 = muladd(lp, a[kc3 + p], s3)
                    end
                    a[kc0 + i0] -= s0
                    a[kc1 + i0] -= s1
                    a[kc2 + i0] -= s2
                    a[kc3 + i0] -= s3
                    i0 += 1
                end
                c0 += 4
            end
            # Column remainder (1..3 columns)
            while c0 <= jc_end
                kc0 = (c0 - 1) * n
                i0 = ic
                while i0 + 3 <= ic_end
                    r0 = 0.0; r1 = 0.0; r2 = 0.0; r3 = 0.0
                    @simd for p in jb:jend
                        col_p = (p - 1) * n
                        u0 = a[kc0 + p]
                        r0 = muladd(a[col_p + i0],     u0, r0)
                        r1 = muladd(a[col_p + i0 + 1], u0, r1)
                        r2 = muladd(a[col_p + i0 + 2], u0, r2)
                        r3 = muladd(a[col_p + i0 + 3], u0, r3)
                    end
                    a[kc0 + i0]     -= r0
                    a[kc0 + i0 + 1] -= r1
                    a[kc0 + i0 + 2] -= r2
                    a[kc0 + i0 + 3] -= r3
                    i0 += 4
                end
                while i0 <= ic_end
                    r0 = 0.0
                    @simd for p in jb:jend
                        r0 = muladd(a[(p - 1) * n + i0], a[kc0 + p], r0)
                    end
                    a[kc0 + i0] -= r0
                    i0 += 1
                end
                c0 += 1
            end
        end
    end
    return nothing
end

function lu_lapack_dgetrf!(a::Vector{Float64}, n::Int, ipiv::Vector{Int32})::Int
    info = 0
    if n <= _LU_DGETRF_BLOCK_CROSSOVER
        # Fast unblocked path for small matrices (fits in L1 cache)
        @inbounds for j in 1:n
            col_j = (j - 1) * n
            p = j
            max_v = abs(a[col_j + j])
            for i in (j + 1):n
                v = abs(a[col_j + i])
                if v > max_v
                    max_v = v
                    p = i
                end
            end
            ipiv[j] = Int32(p)
            piv = a[col_j + p]
            if piv == 0.0
                if info == 0
                    info = j
                end
                continue
            end
            if p != j
                for k in 1:n
                    ck = (k - 1) * n
                    tmp = a[ck + j]
                    a[ck + j] = a[ck + p]
                    a[ck + p] = tmp
                end
            end
            inv_piv = 1.0 / piv
            @simd for i in (j + 1):n
                a[col_j + i] *= inv_piv
            end
            for k in (j + 1):n
                col_k = (k - 1) * n
                ajk = a[col_k + j]
                if ajk != 0.0
                    @simd for i in (j + 1):n
                        a[col_k + i] = _lu_fmsub(a[col_j + i], ajk, a[col_k + i])
                    end
                end
            end
        end
        return info
    end

    # Right-looking cache-blocked LU (NB=32, MC=128, NC=64, 4x4 register-tiled dgemm)
    @inbounds for jb in 1:_LU_DGETRF_NB:n
        jend = min(jb + _LU_DGETRF_NB - 1, n)
        # 1. Panel factorization (dgetf2) with row swaps restricted to panel columns jb:jend
        for j in jb:jend
            col_j = (j - 1) * n
            p = j
            max_v = abs(a[col_j + j])
            for i in (j + 1):n
                v = abs(a[col_j + i])
                if v > max_v
                    max_v = v
                    p = i
                end
            end
            ipiv[j] = Int32(p)
            piv = a[col_j + p]
            if piv == 0.0
                if info == 0
                    info = j
                end
                continue
            end
            if p != j
                for k in jb:jend
                    ck = (k - 1) * n
                    tmp = a[ck + j]
                    a[ck + j] = a[ck + p]
                    a[ck + p] = tmp
                end
            end
            inv_piv = 1.0 / piv
            @simd for i in (j + 1):n
                a[col_j + i] *= inv_piv
            end
            for k in (j + 1):jend
                col_k = (k - 1) * n
                ajk = a[col_k + j]
                if ajk != 0.0
                    @simd for i in (j + 1):n
                        a[col_k + i] = _lu_fmsub(a[col_j + i], ajk, a[col_k + i])
                    end
                end
            end
        end
        # 2. Batched dlaswp on off-panel columns 1:(jb-1) and (jend+1):n
        _lu_dlaswp!(a, n, 1, jb - 1, jb, jend, ipiv)
        if jend < n
            _lu_dlaswp!(a, n, jend + 1, n, jb, jend, ipiv)
            # 3. 4-way unrolled unit-lower triangular solve: U12 = L11 \ U12
            _lu_dtrsm_unit_lower!(a, n, jb, jend, jend + 1)
            # 4. Cache-blocked 4x4 register-tiled trailing update: A22 -= L21 * U12
            _lu_dgemm_sub!(a, n, jb, jend)
        end
    end
    return info
end

@inline function lu_lapack_dgetrs!(
    trans::UInt8,
    a::Vector{Float64},
    n::Int,
    ipiv::Vector{Int32},
    rhs::AbstractVector{Float64},
    offset::Int,
)::Nothing
    base = offset - 1
    if trans == UInt8('N') || trans == UInt8('n')
        # Solve P * L * U * x = b
        # 1. Apply row interchanges P' * b
        @inbounds for i in 1:n
            p = Int(ipiv[i])
            if p != i
                tmp = rhs[base + i]
                rhs[base + i] = rhs[base + p]
                rhs[base + p] = tmp
            end
        end
        # 2. Forward substitution: L * y = P' * b (L has unit diagonal, column-oriented)
        @inbounds for j in 1:n
            xj = rhs[base + j]
            if xj != 0.0
                col_j = (j - 1) * n
                @simd for i in (j + 1):n
                    rhs[base + i] = _lu_fmsub(a[col_j + i], xj, rhs[base + i])
                end
            end
        end
        # 3. Back substitution: U * x = y (column-oriented)
        @inbounds for j in n:-1:1
            xj = rhs[base + j]
            if xj != 0.0
                col_j = (j - 1) * n
                xj /= a[col_j + j]
                rhs[base + j] = xj
                @simd for i in 1:(j - 1)
                    rhs[base + i] = _lu_fmsub(a[col_j + i], xj, rhs[base + i])
                end
            end
        end
    else
        # Solve (P * L * U)' * x = b  =>  U' * L' * P' * x = b
        # 1. Forward substitution: U' * y = b (8-way accumulator unrolled dot product to hide FMA latency)
        @inbounds for j in 1:n
            col_j = (j - 1) * n
            s0 = 0.0; s1 = 0.0; s2 = 0.0; s3 = 0.0
            s4 = 0.0; s5 = 0.0; s6 = 0.0; s7 = 0.0
            i = 1
            iend = j - 8
            while i <= iend
                s0 = _lu_fmadd(a[col_j + i],     rhs[base + i],     s0)
                s1 = _lu_fmadd(a[col_j + i + 1], rhs[base + i + 1], s1)
                s2 = _lu_fmadd(a[col_j + i + 2], rhs[base + i + 2], s2)
                s3 = _lu_fmadd(a[col_j + i + 3], rhs[base + i + 3], s3)
                s4 = _lu_fmadd(a[col_j + i + 4], rhs[base + i + 4], s4)
                s5 = _lu_fmadd(a[col_j + i + 5], rhs[base + i + 5], s5)
                s6 = _lu_fmadd(a[col_j + i + 6], rhs[base + i + 6], s6)
                s7 = _lu_fmadd(a[col_j + i + 7], rhs[base + i + 7], s7)
                i += 8
            end
            s_acc = ((s0 + s1) + (s2 + s3)) + ((s4 + s5) + (s6 + s7))
            while i < j
                s_acc = _lu_fmadd(a[col_j + i], rhs[base + i], s_acc)
                i += 1
            end
            rhs[base + j] = (rhs[base + j] - s_acc) / a[col_j + j]
        end
        # 2. Back substitution: L' * z = y (L has unit diagonal, 8-way accumulator unrolled)
        @inbounds for j in n:-1:1
            col_j = (j - 1) * n
            s0 = 0.0; s1 = 0.0; s2 = 0.0; s3 = 0.0
            s4 = 0.0; s5 = 0.0; s6 = 0.0; s7 = 0.0
            i = j + 1
            iend = n - 7
            while i <= iend
                s0 = _lu_fmadd(a[col_j + i],     rhs[base + i],     s0)
                s1 = _lu_fmadd(a[col_j + i + 1], rhs[base + i + 1], s1)
                s2 = _lu_fmadd(a[col_j + i + 2], rhs[base + i + 2], s2)
                s3 = _lu_fmadd(a[col_j + i + 3], rhs[base + i + 3], s3)
                s4 = _lu_fmadd(a[col_j + i + 4], rhs[base + i + 4], s4)
                s5 = _lu_fmadd(a[col_j + i + 5], rhs[base + i + 5], s5)
                s6 = _lu_fmadd(a[col_j + i + 6], rhs[base + i + 6], s6)
                s7 = _lu_fmadd(a[col_j + i + 7], rhs[base + i + 7], s7)
                i += 8
            end
            s_acc = ((s0 + s1) + (s2 + s3)) + ((s4 + s5) + (s6 + s7))
            while i <= n
                s_acc = _lu_fmadd(a[col_j + i], rhs[base + i], s_acc)
                i += 1
            end
            rhs[base + j] -= s_acc
        end
        # 3. Reverse row interchanges: x = P * z
        @inbounds for i in n:-1:1
            p = Int(ipiv[i])
            if p != i
                tmp = rhs[base + i]
                rhs[base + i] = rhs[base + p]
                rhs[base + p] = tmp
            end
        end
    end
    return nothing
end
