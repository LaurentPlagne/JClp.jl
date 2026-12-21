if Base.find_package("JClp") === nothing
    push!(LOAD_PATH, joinpath(@__DIR__, ".."))
end

using Documenter
using JClp

makedocs(
    modules = [JClp],
    sitename = "JClp.jl",
    authors = "Laurent Plagne",
    format = Documenter.HTML(;
        prettyurls = get(ENV, "CI", nothing) == "true",
        canonical = "https://LaurentPlagne.github.io/JClp.jl",
    ),
    pages = [
        "Home" => "index.md",
        "Benchmarks" => "benchmarks.md",
        "API Reference" => "api.md",
    ],
    checkdocs = :none,
)

deploydocs(
    repo = "github.com/LaurentPlagne/JClp.jl.git",
    devbranch = "master",
    push_preview = true,
)
