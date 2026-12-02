using Documenter
using NavierStokesGPU

makedocs(
    sitename = "NavierStokesGPU.jl",
    modules  = [NavierStokesGPU],
    pages    = ["Home" => "index.md", "API" => "api.md"],
)

deploydocs(repo = "github.com/pdes-on-gpus-julia-course/NavierStokesGPU.git")
