#!/usr/bin/env julia
# Merges benchmark/results/*.json into benchmark/history.json and renders:
#   - docs/src/assets/benchmark_evolution_initial.svg
#   - docs/src/assets/benchmark_evolution_dual.svg
#   - docs/src/benchmarks.md
#   - README.md (between <!-- BENCHMARKS:START --> and <!-- BENCHMARKS:END -->)

using JSON
using Printf

const BENCH_DIR = @__DIR__
const REPO_ROOT = dirname(BENCH_DIR)
const RESULTS_DIR = joinpath(BENCH_DIR, "results")
const HISTORY_PATH = joinpath(BENCH_DIR, "history.json")
const DOCS_SRC_DIR = joinpath(REPO_ROOT, "docs", "src")
const ASSETS_DIR = joinpath(DOCS_SRC_DIR, "assets")
const BENCHMARKS_MD_PATH = joinpath(DOCS_SRC_DIR, "benchmarks.md")
const README_PATH = joinpath(REPO_ROOT, "README.md")

const MAX_HISTORY_COMMITS = 100
const MAX_TABLE_COMMITS = 30

const REPRESENTATIVE_MODELS = [
    "czprob", "stocfor2", "perold", "25fv47",
    "degen3", "d2q06c", "fit2p", "pilot",
    "greenbea", "greenbeb", "pilot4", "fit1p",
    "grow15", "maros-r7", "pilot87", "dfl001",
]

const ARCH_ORDER = ["macos-arm64", "linux-x86_64", "linux-arm64", "windows-x86_64", "macos-x86_64", "windows-arm64"]

const ARCH_STYLES = Dict{String,NamedTuple{(:label, :color, :shape),Tuple{String,String,Symbol}}}(
    "linux-x86_64"   => (label = "Linux x86_64",        color = "#2563eb", shape = :circle),
    "linux-arm64"    => (label = "Linux ARM64",         color = "#7c3aed", shape = :diamond),
    "macos-arm64"    => (label = "macOS Apple Silicon", color = "#059669", shape = :square),
    "windows-x86_64" => (label = "Windows x86_64",      color = "#d97706", shape = :triangle),
    "macos-x86_64"   => (label = "macOS x86_64",        color = "#0891b2", shape = :circle),
    "windows-arm64"  => (label = "Windows ARM64",       color = "#dc2626", shape = :diamond),
)

function arch_style(arch_id::String, fallback_label::String = arch_id)
    if haskey(ARCH_STYLES, arch_id)
        return ARCH_STYLES[arch_id]
    end
    return (label = fallback_label, color = "#475569", shape = :circle)
end

function to_plain(x)
    if x isa AbstractDict
        d = Dict{String,Any}()
        for (k, v) in pairs(x)
            d[String(k)] = to_plain(v)
        end
        return d
    elseif x isa AbstractVector
        return Any[to_plain(v) for v in x]
    else
        return x
    end
end

function xml_escape(s::AbstractString)::String
    s = replace(s, "&" => "&amp;")
    s = replace(s, "<" => "&lt;")
    s = replace(s, ">" => "&gt;")
    s = replace(s, "\"" => "&quot;")
    s = replace(s, "'" => "&apos;")
    return s
end

function short_date(commit_date::AbstractString)::String
    return length(commit_date) >= 10 ? String(commit_date[1:10]) : String(commit_date)
end

function fmt_ms(x::Real)::String
    v = Float64(x)
    if v >= 1000.0
        # Format with comma separator for readability
        s = @sprintf("%.1f", v)
        dot_idx = findfirst('.', s)
        int_part = s[1:dot_idx-1]
        frac_part = s[dot_idx:end]
        chars = collect(int_part)
        out = Char[]
        n = length(chars)
        for (idx, ch) in enumerate(chars)
            push!(out, ch)
            rem = n - idx
            if rem > 0 && rem % 3 == 0
                push!(out, ',')
            end
        end
        return String(out) * frac_part
    else
        return @sprintf("%.1f", v)
    end
end

function fmt_int(x::Integer)::String
    s = string(x)
    neg = startswith(s, "-")
    digits_s = neg ? s[2:end] : s
    out = Char[]
    n = length(digits_s)
    for (idx, ch) in enumerate(digits_s)
        push!(out, ch)
        rem = n - idx
        if rem > 0 && rem % 3 == 0
            push!(out, ',')
        end
    end
    return (neg ? "-" : "") * String(out)
end

function fmt_ratio(r::Real)::String
    return @sprintf("%.2f×", Float64(r))
end

function fmt_speedup(r::Real)::String
    v = Float64(r)
    if v > 0 && v < 1.0
        return @sprintf("%.2f× (%.2f× faster)", v, 1.0 / v)
    else
        return @sprintf("%.2f×", v)
    end
end

# --- History loading & merging ---

function load_history()::Vector{Dict{String,Any}}
    isfile(HISTORY_PATH) || return Dict{String,Any}[]
    raw = to_plain(JSON.parsefile(HISTORY_PATH))
    if raw isa AbstractVector
        return Dict{String,Any}[Dict{String,Any}(r) for r in raw]
    elseif raw isa AbstractDict && haskey(raw, "commits")
        return Dict{String,Any}[Dict{String,Any}(r) for r in raw["commits"]]
    end
    return Dict{String,Any}[]
end

function merge_results!(commits::Vector{Dict{String,Any}})
    isdir(RESULTS_DIR) || return commits
    files = sort(filter(f -> endswith(lowercase(f), ".json"), readdir(RESULTS_DIR; join = true)))
    for fp in files
        run_data = to_plain(JSON.parsefile(fp))::Dict{String,Any}
        sha = String(get(run_data, "commit_sha", "unknown"))
        short = String(get(run_data, "commit_short", sha[1:min(7, length(sha))]))
        cdate = String(get(run_data, "commit_date", get(run_data, "timestamp_utc", "")))
        arch_id = String(get(run_data, "arch_id", basename(fp)[1:end-5]))

        idx = findfirst(c -> get(c, "commit_sha", "") == sha, commits)
        if idx === nothing
            rec = Dict{String,Any}(
                "commit_sha" => sha,
                "commit_short" => short,
                "commit_date" => cdate,
                "architectures" => Dict{String,Any}(arch_id => run_data),
            )
            push!(commits, rec)
        else
            rec = commits[idx]
            rec["commit_short"] = short
            if !isempty(cdate)
                rec["commit_date"] = cdate
            end
            archs = get!(rec, "architectures", Dict{String,Any}())::Dict{String,Any}
            archs[arch_id] = run_data
        end
    end

    # Sort chronologically (oldest -> newest) and cap at MAX_HISTORY_COMMITS
    sort!(commits; by = c -> (String(get(c, "commit_date", "")), String(get(c, "commit_sha", ""))))
    if length(commits) > MAX_HISTORY_COMMITS
        deleteat!(commits, 1:(length(commits) - MAX_HISTORY_COMMITS))
    end
    return commits
end

function save_history(commits::Vector{Dict{String,Any}})
    open(HISTORY_PATH, "w") do io
        write(io, JSON.json(commits, 2))
        write(io, "\n")
    end
end

function ordered_archs(arch_ids::AbstractVector{String})::Vector{String}
    known = [a for a in ARCH_ORDER if a in arch_ids]
    extra = sort([a for a in arch_ids if !(a in ARCH_ORDER)])
    return vcat(known, extra)
end

function collect_all_archs(commits::Vector{Dict{String,Any}})::Vector{String}
    s = Set{String}()
    for c in commits
        for k in keys(get(c, "architectures", Dict{String,Any}()))
            push!(s, String(k))
        end
    end
    return ordered_archs(collect(s))
end

# --- SVG Chart Generation ---

function svg_marker(shape::Symbol, cx::Float64, cy::Float64, color::String, tooltip::String)::String
    tip = "<title>$(xml_escape(tooltip))</title>"
    r = 5.0
    if shape === :square
        s = r * 1.75
        return """<rect x="$(round(cx - s/2; digits=2))" y="$(round(cy - s/2; digits=2))" width="$(round(s; digits=2))" height="$(round(s; digits=2))" rx="1.5" fill="$color" stroke="#ffffff" stroke-width="1.5">$tip</rect>"""
    elseif shape === :diamond
        pts = @sprintf("%.2f,%.2f %.2f,%.2f %.2f,%.2f %.2f,%.2f",
                       cx, cy - r * 1.25, cx + r * 1.25, cy, cx, cy + r * 1.25, cx - r * 1.25, cy)
        return """<polygon points="$pts" fill="$color" stroke="#ffffff" stroke-width="1.5">$tip</polygon>"""
    elseif shape === :triangle
        pts = @sprintf("%.2f,%.2f %.2f,%.2f %.2f,%.2f",
                       cx, cy - r * 1.2, cx + r * 1.15, cy + r * 0.95, cx - r * 1.15, cy + r * 0.95)
        return """<polygon points="$pts" fill="$color" stroke="#ffffff" stroke-width="1.5">$tip</polygon>"""
    else
        return """<circle cx="$(round(cx; digits=2))" cy="$(round(cy; digits=2))" r="$r" fill="$color" stroke="#ffffff" stroke-width="1.5">$tip</circle>"""
    end
end

function render_evolution_svg(
    commits::Vector{Dict{String,Any}},
    mode_key::String,
    title::String,
    subtitle::String,
    out_path::String,
)
    W = 880.0
    H = 390.0
    pad_l = 70.0
    pad_r = 36.0
    pad_t = 78.0
    pad_b = 88.0
    plot_w = W - pad_l - pad_r
    plot_h = H - pad_t - pad_b

    archs = collect_all_archs(commits)
    n = length(commits)

    # Determine y-axis max
    max_ratio = 1.2
    for c in commits
        arch_map = get(c, "architectures", Dict{String,Any}())
        for (_, rdata) in arch_map
            if haskey(rdata, mode_key) && haskey(rdata[mode_key], "summary")
                val = Float64(rdata[mode_key]["summary"]["total_ratio"])
                if isfinite(val) && val > max_ratio
                    max_ratio = val
                end
            end
        end
    end
    y_max = max(1.2, ceil(max_ratio * 5.0) / 5.0 + 0.1)
    y_min = 0.0

    y_to_px(y::Float64) = pad_t + plot_h * (1.0 - (y - y_min) / (y_max - y_min))
    x_to_px(i::Int) = n <= 1 ? (pad_l + plot_w / 2.0) : (pad_l + 32.0 + (plot_w - 64.0) * (i - 1) / (n - 1))

    io = IOBuffer()
    println(io, """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 $(Int(W)) $(Int(H))" width="$(Int(W))" height="$(Int(H))" role="img" aria-label="$(xml_escape(title))">""")
    println(io, """  <style>""")
    println(io, """    text { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif; }""")
    println(io, """    .title { font-size: 16px; font-weight: 700; fill: #0f172a; }""")
    println(io, """    .subtitle { font-size: 12px; fill: #475569; }""")
    println(io, """    .axis-label { font-size: 11px; fill: #475569; }""")
    println(io, """    .tick-label { font-size: 11px; fill: #64748b; }""")
    println(io, """    .tick-sha { font-size: 10.5px; font-weight: 600; fill: #334155; font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; }""")
    println(io, """    .tick-date { font-size: 9.5px; fill: #64748b; }""")
    println(io, """    .parity-label { font-size: 10.5px; font-weight: 600; fill: #dc2626; }""")
    println(io, """    .faster-label { font-size: 10.5px; font-weight: 600; fill: #047857; }""")
    println(io, """    .val-label { font-size: 10.5px; font-weight: 700; }""")
    println(io, """    .legend-text { font-size: 11.5px; fill: #1e293b; font-weight: 500; }""")
    println(io, """  </style>""")

    # Background card
    println(io, """  <rect x="0.5" y="0.5" width="$(Int(W)-1)" height="$(Int(H)-1)" rx="10" fill="#ffffff" stroke="#e2e8f0"/>""")
    println(io, """  <text x="$(pad_l)" y="28" class="title">$(xml_escape(title))</text>""")
    println(io, """  <text x="$(pad_l)" y="47" class="subtitle">$(xml_escape(subtitle))</text>""")

    if n == 0
        println(io, """  <text x="$(W/2)" y="$(H/2)" text-anchor="middle" class="subtitle">No benchmark history recorded yet.</text>""")
        println(io, """</svg>""")
        mkpath(dirname(out_path))
        write(out_path, String(take!(io)))
        return
    end

    # Plot background & "< 1.0x JClp faster" shaded zone
    y1_px = y_to_px(1.0)
    y0_px = y_to_px(0.0)
    println(io, """  <rect x="$pad_l" y="$pad_t" width="$plot_w" height="$plot_h" fill="#f8fafc" stroke="#e2e8f0"/>""")
    if y1_px < y0_px
        println(io, """  <rect x="$pad_l" y="$(round(y1_px; digits=2))" width="$plot_w" height="$(round(y0_px - y1_px; digits=2))" fill="#10b981" fill-opacity="0.08"/>""")
        println(io, """  <text x="$(pad_l + 8)" y="$(round(y0_px - 8; digits=2))" class="faster-label">JClp faster (&lt; 1.00×)</text>""")
    end

    # Horizontal gridlines
    step = y_max <= 1.6 ? 0.2 : (y_max <= 2.5 ? 0.4 : 0.5)
    y_tick = 0.0
    while y_tick <= y_max + 1.0e-9
        yp = y_to_px(y_tick)
        if abs(y_tick - 1.0) > 1.0e-6
            println(io, """  <line x1="$pad_l" y1="$(round(yp; digits=2))" x2="$(pad_l + plot_w)" y2="$(round(yp; digits=2))" stroke="#e2e8f0" stroke-width="1"/>""")
        end
        println(io, """  <text x="$(pad_l - 8)" y="$(round(yp + 4; digits=2))" text-anchor="end" class="tick-label">$(@sprintf("%.1f×", y_tick))</text>""")
        y_tick += step
    end

    # 1.0x Parity line
    println(io, """  <line x1="$pad_l" y1="$(round(y1_px; digits=2))" x2="$(pad_l + plot_w)" y2="$(round(y1_px; digits=2))" stroke="#ef4444" stroke-width="1.8" stroke-dasharray="6,4"/>""")
    println(io, """  <text x="$(pad_l + plot_w - 6)" y="$(round(y1_px - 6; digits=2))" text-anchor="end" class="parity-label">1.00× C++ Clp parity</text>""")

    # Y-axis title
    println(io, """  <text x="18" y="$(pad_t + plot_h/2)" text-anchor="middle" transform="rotate(-90 18 $(pad_t + plot_h/2))" class="axis-label">Total Solve Time Ratio (JClp / Clp)</text>""")

    # X-axis ticks (commits)
    label_stride = max(1, ceil(Int, n / 10))
    for i in 1:n
        xp = x_to_px(i)
        println(io, """  <line x1="$(round(xp; digits=2))" y1="$(pad_t + plot_h)" x2="$(round(xp; digits=2))" y2="$(pad_t + plot_h + 5)" stroke="#94a3b8" stroke-width="1"/>""")
        if i == 1 || i == n || (i - 1) % label_stride == 0
            c = commits[i]
            sha = String(get(c, "commit_short", "?"))
            dt = short_date(String(get(c, "commit_date", "")))
            println(io, """  <text x="$(round(xp; digits=2))" y="$(pad_t + plot_h + 18)" text-anchor="middle" class="tick-sha">$(xml_escape(sha))</text>""")
            println(io, """  <text x="$(round(xp; digits=2))" y="$(pad_t + plot_h + 31)" text-anchor="middle" class="tick-date">$(xml_escape(dt))</text>""")
        end
    end

    # Plot each architecture series
    last_label_ys = Float64[]
    for arch_id in archs
        st = arch_style(arch_id)
        pts = Tuple{Float64,Float64,String,Float64}[]
        seg = Tuple{Float64,Float64}[]
        segments = Vector{Tuple{Float64,Float64}}[]

        for i in 1:n
            c = commits[i]
            arch_map = get(c, "architectures", Dict{String,Any}())
            if haskey(arch_map, arch_id) && haskey(arch_map[arch_id], mode_key)
                rdata = arch_map[arch_id]
                ratio = Float64(rdata[mode_key]["summary"]["total_ratio"])
                xp = x_to_px(i)
                yp = y_to_px(clamp(ratio, y_min, y_max))
                sha = String(get(c, "commit_short", "?"))
                dt = short_date(String(get(c, "commit_date", "")))
                tip = "$(st.label) | $sha ($dt): $(@sprintf("%.2f×", ratio))"
                push!(pts, (xp, yp, tip, ratio))
                push!(seg, (xp, yp))
            else
                if !isempty(seg)
                    push!(segments, copy(seg))
                    empty!(seg)
                end
            end
        end
        !isempty(seg) && push!(segments, seg)

        for s in segments
            if length(s) >= 2
                pt_str = join([@sprintf("%.2f,%.2f", p[1], p[2]) for p in s], " ")
                println(io, """  <polyline fill="none" stroke="$(st.color)" stroke-width="2.4" stroke-linejoin="round" stroke-linecap="round" points="$pt_str"/>""")
            end
        end

        for (k, (xp, yp, tip, ratio)) in enumerate(pts)
            println(io, "  " * svg_marker(st.shape, xp, yp, st.color, tip))
            if k == length(pts)
                # Annotate latest value cleanly without colliding with nearby series labels
                ly = yp - 10.0
                for prev_y in last_label_ys
                    if abs(ly - prev_y) < 12.0
                        ly = prev_y - 13.0
                    end
                end
                ly = max(pad_t + 14.0, ly)
                push!(last_label_ys, ly)
                dx = n == 1 ? 12.0 : -6.0
                anchor = n == 1 ? "start" : "end"
                ly_text = n == 1 ? (yp + 4.0) : ly
                println(io, """  <text x="$(round(xp + dx; digits=2))" y="$(round(ly_text; digits=2))" text-anchor="$anchor" fill="$(st.color)" class="val-label">$(@sprintf("%.2f×", ratio))</text>""")
            end
        end
    end

    # Legend at bottom
    lx = pad_l
    ly_leg = H - 22.0
    for arch_id in archs
        st = arch_style(arch_id)
        println(io, """  <line x1="$(round(lx; digits=2))" y1="$(round(ly_leg - 4; digits=2))" x2="$(round(lx + 18; digits=2))" y2="$(round(ly_leg - 4; digits=2))" stroke="$(st.color)" stroke-width="2.4"/>""")
        println(io, "  " * svg_marker(st.shape, lx + 9.0, ly_leg - 4.0, st.color, st.label))
        println(io, """  <text x="$(round(lx + 24; digits=2))" y="$(round(ly_leg; digits=2))" class="legend-text">$(xml_escape(st.label))</text>""")
        lx += 24.0 + 7.2 * length(st.label) + 20.0
    end

    println(io, """</svg>""")
    mkpath(dirname(out_path))
    write(out_path, String(take!(io)))
end

# --- Markdown & README Rendering ---

function latest_per_arch(commits::Vector{Dict{String,Any}})
    latest = Dict{String,Dict{String,Any}}()
    for c in commits
        arch_map = get(c, "architectures", Dict{String,Any}())
        for (arch_id, rdata) in arch_map
            latest[String(arch_id)] = rdata
        end
    end
    return latest
end

function render_summary_table(latest::Dict{String,Dict{String,Any}}, archs::Vector{String})::String
    io = IOBuffer()
    println(io, "| Architecture | Mode | Suite | JClp (ms) | C++ Clp (ms) | Ratio (`JClp / Clp`) | GeoMean (`>=5ms`) | KKT Pass | Warm-Start Alloc | CPU / Julia |")
    println(io, "|---|---|---|---:|---:|---:|---:|---:|---:|---|")
    for arch_id in archs
        r = latest[arch_id]
        label = String(get(r, "arch_label", arch_style(arch_id).label))
        suite = String(get(r, "suite", "full"))
        cpu = String(get(r, "cpu_model", "unknown"))
        jver = String(get(r, "julia_version", "?"))
        ws_bytes = Int(get(r, "warm_start_alloc_bytes", -1))
        ws_str = ws_bytes >= 0 ? "$(ws_bytes) B" : "—"
        for (mode_key, mode_label) in (("initial_solve", "`initial_solve!` (presolve)"), ("dual", "`dual!` (no presolve)"))
            haskey(r, mode_key) || continue
            s = r[mode_key]["summary"]
            n_mod = Int(s["model_count"])
            suite_str = "$(suite) ($(n_mod))"
            j_ms = fmt_ms(s["total_jclp_ms"])
            c_ms = fmt_ms(s["total_clp_ms"])
            ratio_str = "**$(fmt_speedup(s["total_ratio"]))**"
            gm5 = fmt_ratio(s["geomean_ratio_5ms"])
            kkt_str = "$(s["kkt_pass"]) / $(s["kkt_total"])"
            env_str = mode_key == "initial_solve" ? "$(cpu) / Julia $(jver)" : "—"
            println(io, "| **$(label)** | $(mode_label) | $(suite_str) | **$(j_ms)** | $(c_ms) | $(ratio_str) | $(gm5) | $(kkt_str) | $(ws_str) | $(env_str) |")
        end
    end
    return String(take!(io))
end

function build_model_lookup(run_data::Dict{String,Any}, mode_key::String)
    d = Dict{String,Dict{String,Any}}()
    haskey(run_data, mode_key) || return d
    for m in run_data[mode_key]["models"]
        d[String(m["name"])] = m
    end
    return d
end

function render_per_instance_tables(latest::Dict{String,Dict{String,Any}}, archs::Vector{String})::String
    io = IOBuffer()
    for (mode_key, mode_title) in (("initial_solve", "`initial_solve!` (Presolve ON)"), ("dual", "`dual!` (Presolve OFF)"))
        println(io, "### Representative Netlib Instances — $(mode_title)\n")
        # Header
        print(io, "| Instance | Size (`m × n`) |")
        for arch_id in archs
            lbl = arch_style(arch_id).label
            print(io, " $(lbl) JClp (ms) | $(lbl) Clp (ms) | $(lbl) Ratio | $(lbl) Iters |")
        end
        println(io)
        print(io, "|---|---:|")
        for _ in archs
            print(io, "---:|---:|---:|---:|")
        end
        println(io)

        lookups = Dict(a => build_model_lookup(latest[a], mode_key) for a in archs)
        # Keep representative order, or fallback to all models present if subset differs
        rep_names = [name for name in REPRESENTATIVE_MODELS if any(a -> haskey(lookups[a], name), archs)]
        if isempty(rep_names) && !isempty(archs)
            first_models = latest[archs[1]][mode_key]["models"]
            rep_names = [String(m["name"]) for m in first_models[1:min(16, length(first_models))]]
        end

        for name in rep_names
            nrows, ncols = 0, 0
            for a in archs
                if haskey(lookups[a], name)
                    nrows = Int(lookups[a][name]["nrows"])
                    ncols = Int(lookups[a][name]["ncols"])
                    break
                end
            end
            print(io, "| `$(name)` | $(fmt_int(nrows)) × $(fmt_int(ncols)) |")
            for a in archs
                if haskey(lookups[a], name)
                    m = lookups[a][name]
                    print(io, " **$(fmt_ms(m["jclp_ms"]))** | $(fmt_ms(m["clp_ms"])) | **$(fmt_ratio(m["ratio"]))** | $(fmt_int(Int(m["jclp_iters"]))) |")
                else
                    print(io, " — | — | — | — |")
                end
            end
            println(io)
        end
        println(io)
    end
    return String(take!(io))
end

function render_history_table(commits::Vector{Dict{String,Any}})::String
    io = IOBuffer()
    println(io, "| Commit | Date | Architecture | Suite | `initial_solve!` Ratio (JClp / Clp ms) | `dual!` Ratio (JClp / Clp ms) | KKT | Warm-Start Alloc |")
    println(io, "|---|---|---|---|---|---|---|---|")
    recent = reverse(commits)
    shown = 0
    for c in recent
        shown >= MAX_TABLE_COMMITS && break
        shown += 1
        sha = String(get(c, "commit_short", "?"))
        dt = short_date(String(get(c, "commit_date", "")))
        arch_map = get(c, "architectures", Dict{String,Any}())
        for arch_id in ordered_archs(collect(keys(arch_map)))
            r = arch_map[arch_id]
            lbl = String(get(r, "arch_label", arch_style(arch_id).label))
            suite = String(get(r, "suite", "full"))
            s_init = r["initial_solve"]["summary"]
            s_dual = r["dual"]["summary"]
            init_str = "**$(fmt_ratio(s_init["total_ratio"]))** ($(fmt_ms(s_init["total_jclp_ms"])) / $(fmt_ms(s_init["total_clp_ms"])))"
            dual_str = "**$(fmt_ratio(s_dual["total_ratio"]))** ($(fmt_ms(s_dual["total_jclp_ms"])) / $(fmt_ms(s_dual["total_clp_ms"])))"
            kkt_str = "$(s_init["kkt_pass"])/$(s_init["kkt_total"])"
            ws_bytes = Int(get(r, "warm_start_alloc_bytes", -1))
            ws_str = ws_bytes >= 0 ? "$(ws_bytes) B" : "—"
            println(io, "| `$(sha)` | $(dt) | $(lbl) | $(suite) ($(s_init["model_count"])) | $(init_str) | $(dual_str) | $(kkt_str) | $(ws_str) |")
        end
    end
    return String(take!(io))
end

function render_benchmarks_md(commits::Vector{Dict{String,Any}})
    latest = latest_per_arch(commits)
    archs = ordered_archs(collect(keys(latest)))

    io = IOBuffer()
    println(io, "# Benchmarks (vs C++ COIN-OR Clp)")
    println(io)
    println(io, "Automated head-to-head benchmarks comparing pure-Julia **JClp.jl** against C++ **COIN-OR Clp** (`Clp_jll`), excluding MPS file I/O and taking the best warmed-up solve time per instance.")
    println(io)
    println(io, "## Latest Multi-Architecture Summary")
    println(io)
    if isempty(archs)
        println(io, "_No benchmark results recorded yet._")
    else
        print(io, render_summary_table(latest, archs))
    end
    println(io)
    println(io, "## Historical Ratio Evolution")
    println(io)
    println(io, "![Initial Solve Evolution](assets/benchmark_evolution_initial.svg)")
    println(io)
    println(io, "![Dual Simplex Evolution](assets/benchmark_evolution_dual.svg)")
    println(io)
    if !isempty(archs)
        println(io, "## Representative Netlib Instance Breakdown")
        println(io)
        print(io, render_per_instance_tables(latest, archs))
    end
    println(io, "## Commit History (Latest $(MAX_TABLE_COMMITS) Commits)")
    println(io)
    if isempty(commits)
        println(io, "_No commit history recorded yet._")
    else
        print(io, render_history_table(commits))
    end

    mkpath(DOCS_SRC_DIR)
    write(BENCHMARKS_MD_PATH, String(take!(io)))
end

function render_readme_section(commits::Vector{Dict{String,Any}})::String
    latest = latest_per_arch(commits)
    archs = ordered_archs(collect(keys(latest)))
    isempty(archs) && return ""

    # Prefer Apple Silicon (macos-arm64) if present, else first available arch
    primary_arch = ("macos-arm64" in archs) ? "macos-arm64" : archs[1]
    pr = latest[primary_arch]
    pr_lbl = String(get(pr, "arch_label", arch_style(primary_arch).label))
    pr_cpu = String(get(pr, "cpu_model", "unknown"))
    pr_jver = String(get(pr, "julia_version", "?"))
    pr_suite = String(get(pr, "suite", "full"))

    io = IOBuffer()
    println(io, "## Representative Benchmarks (vs C++ Clp)")
    println(io)
    println(io, "Measured head-to-head against C++ COIN-OR Clp (`Clp_jll`, warmed up, excluding MPS I/O; see [full historical charts & multi-architecture report](docs/src/benchmarks.md)):")
    println(io)
    println(io, "### Multi-Architecture Summary")
    println(io)
    println(io, "| Architecture | Mode | Suite | `JClp.jl` (ms) | C++ Clp (ms) | Ratio (`JClp / Clp`) | KKT Pass | Warm-Start Alloc |")
    println(io, "|---|---|---|---:|---:|---:|---:|---:|")
    for arch_id in archs
        r = latest[arch_id]
        lbl = String(get(r, "arch_label", arch_style(arch_id).label))
        suite = String(get(r, "suite", "full"))
        ws_bytes = Int(get(r, "warm_start_alloc_bytes", -1))
        ws_str = ws_bytes >= 0 ? "$(ws_bytes) B" : "—"
        for (mode_key, mode_lbl) in (("initial_solve", "`initial_solve!` (presolve)"), ("dual", "`dual!` (no presolve)"))
            haskey(r, mode_key) || continue
            s = r[mode_key]["summary"]
            println(io, "| **$(lbl)** | $(mode_lbl) | $(suite) ($(s["model_count"])) | **$(fmt_ms(s["total_jclp_ms"]))** | $(fmt_ms(s["total_clp_ms"])) | **$(fmt_speedup(s["total_ratio"]))** | $(s["kkt_pass"]) / $(s["kkt_total"]) | $(ws_str) |")
        end
    end
    println(io)
    println(io, "### Representative Instances ($(pr_lbl), $(pr_cpu), Julia $(pr_jver), `initial_solve!`)")
    println(io)
    println(io, "| Instance | Size (`m × n`) | `JClp.jl` (ms) | C++ Clp (ms) | Ratio (`JClp / Clp`) | `JClp` Iters |")
    println(io, "|---|---:|---:|---:|---:|---:|")
    lookup = build_model_lookup(pr, "initial_solve")
    rep_names = [name for name in REPRESENTATIVE_MODELS if haskey(lookup, name)]
    if isempty(rep_names)
        rep_names = [String(m["name"]) for m in pr["initial_solve"]["models"][1:min(16, length(pr["initial_solve"]["models"]))]]
    end
    for name in rep_names
        m = lookup[name]
        println(io, "| `$(name)` | $(fmt_int(Int(m["nrows"]))) × $(fmt_int(Int(m["ncols"]))) | **$(fmt_ms(m["jclp_ms"]))** | $(fmt_ms(m["clp_ms"])) | **$(fmt_ratio(m["ratio"]))** | $(fmt_int(Int(m["jclp_iters"]))) |")
    end
    s_init = pr["initial_solve"]["summary"]
    s_dual = pr["dual"]["summary"]
    println(io, "| **Suite ($(pr_suite), $(s_init["model_count"]) models, `initial_solve!`)** | — | **$(fmt_ms(s_init["total_jclp_ms"]))** | $(fmt_ms(s_init["total_clp_ms"])) | **$(fmt_speedup(s_init["total_ratio"]))** | **$(fmt_int(Int(s_init["total_jclp_iters"])))** |")
    println(io, "| **Suite ($(pr_suite), $(s_dual["model_count"]) models, `dual!` no presolve)** | — | **$(fmt_ms(s_dual["total_jclp_ms"]))** | $(fmt_ms(s_dual["total_clp_ms"])) | **$(fmt_speedup(s_dual["total_ratio"]))** | **$(fmt_int(Int(s_dual["total_jclp_iters"])))** |")
    println(io)
    println(io, "See [docs/src/benchmarks.md](docs/src/benchmarks.md) for full Netlib breakdowns, multi-architecture details, and commit-by-commit SVG evolution charts.")
    return chomp(String(take!(io)))
end

function update_readme!(commits::Vector{Dict{String,Any}})
    isfile(README_PATH) || return
    content = read(README_PATH, String)
    start_marker = "<!-- BENCHMARKS:START -->"
    end_marker = "<!-- BENCHMARKS:END -->"
    s_idx = findfirst(start_marker, content)
    e_idx = findfirst(end_marker, content)
    if s_idx === nothing || e_idx === nothing
        @warn "README.md does not contain $start_marker / $end_marker markers; skipping README update."
        return
    end
    section = render_readme_section(commits)
    isempty(section) && return
    before = content[1:last(s_idx)]
    after = content[first(e_idx):end]
    updated = before * "\n" * section * "\n" * after
    write(README_PATH, updated)
end

function main()
    commits = load_history()
    merge_results!(commits)
    save_history(commits)

    render_evolution_svg(
        commits,
        "initial_solve",
        "JClp.jl vs C++ COIN-OR Clp — initial_solve! (Presolve ON)",
        "Total Solve Time Ratio (JClp / Clp) across Commits — Lower is Faster",
        joinpath(ASSETS_DIR, "benchmark_evolution_initial.svg"),
    )
    render_evolution_svg(
        commits,
        "dual",
        "JClp.jl vs C++ COIN-OR Clp — dual! (Presolve OFF)",
        "Total Solve Time Ratio (JClp / Clp) across Commits — Lower is Faster",
        joinpath(ASSETS_DIR, "benchmark_evolution_dual.svg"),
    )

    render_benchmarks_md(commits)
    update_readme!(commits)

    println("Rendered reports from $(length(commits)) commit(s) in $(HISTORY_PATH)")
    println("  - $(joinpath(ASSETS_DIR, "benchmark_evolution_initial.svg"))")
    println("  - $(joinpath(ASSETS_DIR, "benchmark_evolution_dual.svg"))")
    println("  - $(BENCHMARKS_MD_PATH)")
    println("  - $(README_PATH)")
end

if abspath(PROGRAM_FILE) == @__FILE__
    main()
end
