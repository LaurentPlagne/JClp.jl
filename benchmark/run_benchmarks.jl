#!/usr/bin/env julia
# Cross-platform JClp.jl vs C++ COIN-OR Clp (Clp_jll) Netlib Benchmark Runner.

using Pkg
const REPO_ROOT = dirname(@__DIR__)
if Base.find_package("JClp") === nothing && !(REPO_ROOT in LOAD_PATH)
    push!(LOAD_PATH, REPO_ROOT)
end

using Clp_jll
using CodecZlib
using Dates
using JClp
using JSON
using LinearAlgebra
using OpenBLAS32_jll
using Printf
using Statistics

LinearAlgebra.BLAS.lbt_forward(OpenBLAS32_jll.libopenblas_path)

const NETLIB_GIT_URL = "https://github.com/coin-or-tools/Data-Netlib.git"
const FAST_MODELS = [
    "czprob", "stocfor2", "perold", "25fv47",
    "degen3", "d2q06c", "fit2p", "pilot",
    "greenbea", "greenbeb", "pilot4", "fit1p",
    "grow15", "maros-r7", "pilot87", "dfl001",
]

# --- C++ Clp_jll C API wrappers ---

@inline clp_new_model()::Ptr{Cvoid} =
    ccall((:Clp_newModel, Clp_jll.libClp), Ptr{Cvoid}, ())

@inline clp_delete_model(ptr::Ptr{Cvoid})::Cvoid =
    ccall((:Clp_deleteModel, Clp_jll.libClp), Cvoid, (Ptr{Cvoid},), ptr)

@inline clp_set_log_level(ptr::Ptr{Cvoid}, level::Int)::Cvoid =
    ccall((:Clp_setLogLevel, Clp_jll.libClp), Cvoid, (Ptr{Cvoid}, Cint), ptr, Cint(level))

@inline clp_read_mps(ptr::Ptr{Cvoid}, path::String)::Int =
    Int(ccall((:Clp_readMps, Clp_jll.libClp), Cint, (Ptr{Cvoid}, Cstring, Cint, Cint), ptr, path, Cint(0), Cint(0)))

@inline clp_initial_solve(ptr::Ptr{Cvoid})::Int =
    Int(ccall((:Clp_initialSolve, Clp_jll.libClp), Cint, (Ptr{Cvoid},), ptr))

@inline clp_dual(ptr::Ptr{Cvoid}, if_values_pass::Int = 0)::Int =
    Int(ccall((:Clp_dual, Clp_jll.libClp), Cint, (Ptr{Cvoid}, Cint), ptr, Cint(if_values_pass)))

@inline clp_status(ptr::Ptr{Cvoid})::Int =
    Int(ccall((:Clp_status, Clp_jll.libClp), Cint, (Ptr{Cvoid},), ptr))

@inline clp_number_iterations(ptr::Ptr{Cvoid})::Int =
    Int(ccall((:Clp_numberIterations, Clp_jll.libClp), Cint, (Ptr{Cvoid},), ptr))

@inline clp_objective_value(ptr::Ptr{Cvoid})::Float64 =
    ccall((:Clp_objectiveValue, Clp_jll.libClp), Cdouble, (Ptr{Cvoid},), ptr)

# --- Metadata & CLI helpers ---

function detect_arch()::Tuple{String,String}
    arch = Sys.ARCH
    is_x64 = (arch === :x86_64)
    is_arm64 = (arch === :aarch64 || arch === :arm64)
    if Sys.islinux()
        is_x64 && return ("linux-x86_64", "Linux x86_64")
        is_arm64 && return ("linux-arm64", "Linux ARM64")
    elseif Sys.isapple()
        is_arm64 && return ("macos-arm64", "macOS Apple Silicon")
        is_x64 && return ("macos-x86_64", "macOS x86_64")
    elseif Sys.iswindows()
        is_x64 && return ("windows-x86_64", "Windows x86_64")
        is_arm64 && return ("windows-arm64", "Windows ARM64")
    end
    return ("$(lowercase(string(Sys.KERNEL)))-$(arch)", "$(Sys.KERNEL) $(arch)")
end

function detect_cpu_model()::String
    try
        infos = Sys.cpu_info()
        isempty(infos) && return "unknown"
        m = strip(String(infos[1].model))
        return isempty(m) ? "unknown" : m
    catch
        return "unknown"
    end
end

function detect_git_metadata()
    sha = get(ENV, "GITHUB_SHA", "unknown")
    short = sha == "unknown" ? "unknown" : sha[1:min(7, length(sha))]
    cdate = Dates.format(Dates.now(Dates.UTC), dateformat"yyyy-mm-ddTHH:MM:SSZ")
    try
        out = strip(readchomp(`git -C $REPO_ROOT log -1 --format=%H\|%h\|%cI`))
        parts = split(out, '|')
        if length(parts) == 3
            sha = String(parts[1])
            short = String(parts[2])
            cdate = String(parts[3])
        end
    catch
    end
    return (sha = sha, short = short, date = cdate)
end

function parse_args(args::Vector{String})
    arch_id, _ = detect_arch()
    data_dir = strip(get(ENV, "JCLP_NETLIB_DIR", ""))
    output = joinpath(@__DIR__, "results", "$(arch_id).json")
    suite = "full"
    reps = 2
    for arg in args
        if startswith(arg, "--data-dir=")
            data_dir = String(split(arg, "=", limit = 2)[2])
        elseif startswith(arg, "--output=")
            output = String(split(arg, "=", limit = 2)[2])
        elseif startswith(arg, "--suite=")
            suite = lowercase(String(split(arg, "=", limit = 2)[2]))
        elseif startswith(arg, "--reps=")
            reps = parse(Int, split(arg, "=", limit = 2)[2])
        else
            error("Unknown argument: $arg")
        end
    end
    suite in ("full", "fast") || error("Invalid --suite=$suite (expected 'full' or 'fast')")
    reps >= 1 || error("Invalid --reps=$reps (expected >= 1)")
    return (data_dir = data_dir, output = output, suite = suite, reps = reps)
end

function ensure_netlib_dir(data_dir::String)::String
    if !isempty(data_dir)
        isdir(data_dir) || error("Specified --data-dir does not exist: $data_dir")
        return abspath(data_dir)
    end
    cache_dir = joinpath(tempdir(), "jclp_data_netlib_cache")
    if !isdir(cache_dir) || isempty(collect_mps_files(cache_dir))
        println("Cloning COIN-OR Data-Netlib into $cache_dir ...")
        isdir(cache_dir) && rm(cache_dir; recursive = true, force = true)
        run(`git clone --depth 1 $NETLIB_GIT_URL $cache_dir`)
    end
    return cache_dir
end

function model_stem(filename::String)::String
    low = lowercase(filename)
    if endswith(low, ".mps.gz")
        return filename[1:end-7]
    elseif endswith(low, ".mps")
        return filename[1:end-4]
    end
    return filename
end

function collect_mps_files(root::String)::Dict{String,String}
    models = Dict{String,String}()
    for (dir, dirs, files) in walkdir(root)
        filter!(d -> d != ".git", dirs)
        for f in files
            low = lowercase(f)
            if endswith(low, ".mps") || endswith(low, ".mps.gz")
                stem = model_stem(f)
                full = joinpath(dir, f)
                # Prefer uncompressed .mps if both .mps and .mps.gz exist
                if !haskey(models, stem) || endswith(low, ".mps")
                    models[stem] = full
                end
            end
        end
    end
    return models
end

function with_uncompressed_mps(f::Function, src_path::String, tmpdir::String, name::String)
    if endswith(lowercase(src_path), ".gz")
        out_path = joinpath(tmpdir, "$(name).mps")
        open(src_path, "r") do raw_io
            gz = GzipDecompressorStream(raw_io)
            try
                open(out_path, "w") do out_io
                    write(out_io, gz)
                end
            finally
                close(gz)
            end
        end
        try
            return f(out_path)
        finally
            rm(out_path; force = true)
        end
    else
        return f(src_path)
    end
end

# --- Benchmarking primitives ---

function bench_jclp_model(mps_path::String, mode::Symbol, reps::Int)
    best_ms = Inf
    nrows = 0
    ncols = 0
    status = -1
    iters = 0
    obj = NaN
    kkt_ok = false

    for _ in 1:reps
        m = JClp.ClpSimplexModel()
        JClp.read_mps!(m, mps_path)
        GC.gc(false)
        t0 = time_ns()
        st = mode === :initial ?
            JClp.initial_solve!(m; max_iterations = 200_000) :
            JClp.dual!(m; max_iterations = 200_000)
        dt_ms = (time_ns() - t0) / 1.0e6
        if dt_ms < best_ms
            best_ms = dt_ms
            nrows = m.nrows
            ncols = m.ncols
            status = st
            iters = m.number_iterations
            obj = m.objective_value
            kkt_ok = (st == JClp.CLP_STATUS_OPTIMAL) ? (JClp._ps_kkt_residual(m) <= 1.0e-6) : true
        end
    end
    return (
        nrows = nrows,
        ncols = ncols,
        status = status,
        iters = iters,
        obj = obj,
        ms = best_ms,
        kkt_ok = kkt_ok,
    )
end

function bench_clp_model(mps_path::String, mode::Symbol, reps::Int)
    best_ms = Inf
    status = -1
    iters = 0
    obj = NaN

    for _ in 1:reps
        ptr = clp_new_model()
        try
            clp_set_log_level(ptr, 0)
            rc = clp_read_mps(ptr, mps_path)
            rc == 0 || error("Clp_readMps failed (rc=$rc) on $mps_path")
            t0 = time_ns()
            if mode === :initial
                clp_initial_solve(ptr)
            else
                clp_dual(ptr, 0)
            end
            dt_ms = (time_ns() - t0) / 1.0e6
            if dt_ms < best_ms
                best_ms = dt_ms
                status = clp_status(ptr)
                iters = clp_number_iterations(ptr)
                obj = clp_objective_value(ptr)
            end
        finally
            clp_delete_model(ptr)
        end
    end
    return (status = status, iters = iters, obj = obj, ms = best_ms)
end

@noinline _alloc_warm_dual!(m::JClp.ClpSimplexModel) =
    @allocated JClp.dual!(m; warm_start = true, max_iterations = 200_000)

function verify_warm_start_alloc(all_models::Dict{String,String}, selected::Vector{Tuple{String,String}}, tmpdir::String)
    candidates = ["e226", "afiro", "czprob", "dfl001"]
    chosen_name = ""
    chosen_path = ""
    for c in candidates
        if haskey(all_models, c)
            chosen_name = c
            chosen_path = all_models[c]
            break
        end
    end
    if isempty(chosen_name) && !isempty(selected)
        chosen_name, chosen_path = selected[1]
    end
    isempty(chosen_path) && return (model = "none", bytes = -1)

    bytes = with_uncompressed_mps(chosen_path, tmpdir, chosen_name) do mps_path
        m = JClp.ClpSimplexModel()
        JClp.read_mps!(m, mps_path)
        JClp.dual!(m; max_iterations = 200_000)
        # Compile warm_start=true code path before measuring allocations
        JClp.dual!(m; warm_start = true, max_iterations = 200_000)
        return Int(_alloc_warm_dual!(m))
    end
    return (model = chosen_name, bytes = bytes)
end

function run_suite_mode(
    selected::Vector{Tuple{String,String}},
    mode::Symbol,
    reps::Int,
    tmpdir::String,
)
    records = Dict{String,Any}[]
    ratios_all = Float64[]
    ratios_5ms = Float64[]
    total_jclp_ms = 0.0
    total_clp_ms = 0.0
    total_jclp_iters = 0
    total_clp_iters = 0
    kkt_pass = 0
    kkt_total = 0

    mode_label = mode === :initial ? "initial_solve! (presolve ON)" : "dual! (presolve OFF)"
    println("\n=== Running $(mode_label) on $(length(selected)) models (best of $(reps) reps) ===")
    @printf("%-12s %6s %6s | %9s %9s %7s | %7s %7s | %s\n",
            "Model", "Rows", "Cols", "JClp(ms)", "Clp(ms)", "Ratio", "ItJClp", "ItClp", "KKT")
    println("-"^84)

    for (name, src_path) in selected
        res = with_uncompressed_mps(src_path, tmpdir, name) do mps_path
            jr = bench_jclp_model(mps_path, mode, reps)
            cr = bench_clp_model(mps_path, mode, reps)
            return (j = jr, c = cr)
        end
        j = res.j
        c = res.c

        ratio = j.ms / max(c.ms, 1.0e-3)
        rel_obj_diff = if j.status == 0 && c.status == 0 && isfinite(j.obj) && isfinite(c.obj)
            abs(j.obj - c.obj) / max(1.0, abs(c.obj))
        elseif j.status == c.status
            0.0
        else
            1.0
        end

        if j.status == 0
            kkt_total += 1
            j.kkt_ok && (kkt_pass += 1)
        end
        kkt_ok = (j.status == 0) ? j.kkt_ok : (j.status == c.status)

        total_jclp_ms += j.ms
        total_clp_ms += c.ms
        total_jclp_iters += j.iters
        total_clp_iters += c.iters
        push!(ratios_all, ratio)
        if c.ms >= 5.0
            push!(ratios_5ms, ratio)
        end

        push!(records, Dict{String,Any}(
            "name" => name,
            "nrows" => j.nrows,
            "ncols" => j.ncols,
            "jclp_status" => j.status,
            "clp_status" => c.status,
            "jclp_iters" => j.iters,
            "clp_iters" => c.iters,
            "jclp_ms" => round(j.ms; digits = 4),
            "clp_ms" => round(c.ms; digits = 4),
            "ratio" => round(ratio; digits = 4),
            "rel_obj_diff" => rel_obj_diff,
            "kkt_ok" => kkt_ok,
        ))

        kkt_str = j.status == 0 ? (kkt_ok ? "OK" : "FAIL") : "ST=$(j.status)/$(c.status)"
        @printf("%-12s %6d %6d | %9.2f %9.2f %6.2fx | %7d %7d | %s\n",
                name, j.nrows, j.ncols, j.ms, c.ms, ratio, j.iters, c.iters, kkt_str)
        flush(stdout)
    end

    total_ratio = total_jclp_ms / max(total_clp_ms, 1.0e-3)
    geomean_all = isempty(ratios_all) ? 1.0 : exp(mean(log.(ratios_all)))
    geomean_5ms = isempty(ratios_5ms) ? geomean_all : exp(mean(log.(ratios_5ms)))

    println("-"^84)
    @printf("TOTAL %-6s %13s | %9.2f %9.2f %6.2fx | %7d %7d | KKT %d/%d | GeoMean(all=%.3fx, >=5ms=%.3fx)\n",
            "($(length(selected)))", "", total_jclp_ms, total_clp_ms, total_ratio,
            total_jclp_iters, total_clp_iters, kkt_pass, kkt_total, geomean_all, geomean_5ms)

    summary = Dict{String,Any}(
        "model_count" => length(selected),
        "total_jclp_ms" => round(total_jclp_ms; digits = 3),
        "total_clp_ms" => round(total_clp_ms; digits = 3),
        "total_ratio" => round(total_ratio; digits = 4),
        "geomean_ratio_all" => round(geomean_all; digits = 4),
        "geomean_ratio_5ms" => round(geomean_5ms; digits = 4),
        "total_jclp_iters" => total_jclp_iters,
        "total_clp_iters" => total_clp_iters,
        "kkt_pass" => kkt_pass,
        "kkt_total" => kkt_total,
    )
    return Dict{String,Any}("summary" => summary, "models" => records)
end

function main()
    opts = parse_args(ARGS)
    data_dir = ensure_netlib_dir(opts.data_dir)
    all_models = collect_mps_files(data_dir)
    isempty(all_models) && error("No .mps or .mps.gz files found in $data_dir")

    selected = Tuple{String,String}[]
    if opts.suite == "fast"
        for name in FAST_MODELS
            if haskey(all_models, name)
                push!(selected, (name, all_models[name]))
            else
                @warn "Fast suite model not found in $data_dir: $name"
            end
        end
    else
        for name in sort(collect(keys(all_models)); by = lowercase)
            push!(selected, (name, all_models[name]))
        end
    end
    isempty(selected) && error("No benchmark models selected from $data_dir")

    arch_id, arch_label = detect_arch()
    cpu_model = detect_cpu_model()
    git_meta = detect_git_metadata()
    ts_utc = Dates.format(Dates.now(Dates.UTC), dateformat"yyyy-mm-ddTHH:MM:SSZ")

    mktempdir() do tmpdir
        # Warm up both JClp solvers & Clp_jll on the smallest available model
        warm_name = haskey(all_models, "afiro") ? "afiro" :
                    (haskey(all_models, "czprob") ? "czprob" : selected[1][1])
        warm_src = get(all_models, warm_name, selected[1][2])
        with_uncompressed_mps(warm_src, tmpdir, warm_name) do mps_path
            bench_jclp_model(mps_path, :initial, 1)
            bench_jclp_model(mps_path, :dual, 1)
            bench_clp_model(mps_path, :initial, 1)
            bench_clp_model(mps_path, :dual, 1)
        end

        ws = verify_warm_start_alloc(all_models, selected, tmpdir)
        println("Warm-start dual!(warm_start=true) alloc on $(ws.model): $(ws.bytes) bytes")

        initial_res = run_suite_mode(selected, :initial, opts.reps, tmpdir)
        dual_res = run_suite_mode(selected, :dual, opts.reps, tmpdir)

        payload = Dict{String,Any}(
            "schema_version" => 1,
            "arch_id" => arch_id,
            "arch_label" => arch_label,
            "os" => string(Sys.KERNEL),
            "arch" => string(Sys.ARCH),
            "cpu_model" => cpu_model,
            "julia_version" => string(VERSION),
            "commit_sha" => git_meta.sha,
            "commit_short" => git_meta.short,
            "commit_date" => git_meta.date,
            "timestamp_utc" => ts_utc,
            "suite" => opts.suite,
            "reps" => opts.reps,
            "warm_start_model" => ws.model,
            "warm_start_alloc_bytes" => ws.bytes,
            "initial_solve" => initial_res,
            "dual" => dual_res,
        )

        mkpath(dirname(abspath(opts.output)))
        open(opts.output, "w") do io
            write(io, JSON.json(payload, 2))
            write(io, "\n")
        end
        println("\nWrote benchmark results to $(opts.output)")
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    main()
end
