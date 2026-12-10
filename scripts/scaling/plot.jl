# Plot the weak/strong scaling results written by scaling.jl.
#
# usage: julia --project scripts/scaling/plot.jl [resultsdir]
#   reads <resultsdir>/weak.csv and <resultsdir>/strong.csv (default: scripts/scaling/results),
#   and weak_nohide.csv / strong_nohide.csv if present
#   writes <resultsdir>/scaling.png and <resultsdir>/scaling.pdf

# Disclaimer: This plotting script was created with the help of an LLM
using CairoMakie, Printf

function read_results(file)
    lines = readlines(file)
    header = split(lines[1], ',')
    rows = [split(l, ',') for l in lines[2:end] if !isempty(strip(l))]
    col(name) = [r[findfirst(==(name), header)] for r in rows]
    np = parse.(Int, col("np"))
    t  = parse.(Float64, col("t_step"))
    p  = sortperm(np)
    return np[p], t[p]
end

const BLUE = colorant"#2a78d6"   # data
const GRAY = colorant"#8a8a85"   # ideal reference
const ORANGE = colorant"#e07b39" # without communication hiding

function scaling_axis(pos, title, ylabel, np; kwargs...)
    Axis(pos; title, ylabel, xlabel="number of GPUs", xscale=log2, xticks=(np, string.(np)),
         xgridvisible=false, ygridcolor=(:black, 0.08), titlealign=:left, kwargs...)
end

function plot_series!(ax, np, y, fmt; color=BLUE, label="hide communication", align=(:right, :bottom), offset=(-4, 8))
    lines!(ax, np, y; color, linewidth=2, label)
    scatter!(ax, np, y; color, markersize=10, strokecolor=:white, strokewidth=2)
    # label only the last point
    text!(ax, np[end], y[end]; text=fmt(y[end]), align, offset, fontsize=13, color)
end

# same series without communication hiding, if measured
function plot_nohide!(ax, file, f, fmt; kwargs...)
    isfile(file) || return
    np, t = read_results(file)
    plot_series!(ax, np, f(np, t), fmt; color=ORANGE, label="no hiding", align=(:right, :top), offset=(-4, -8), kwargs...)
end

function main(dir = length(ARGS) > 0 ? ARGS[1] : joinpath(@__DIR__, "results"))
    np_w, t_w = read_results(joinpath(dir, "weak.csv"))
    np_s, t_s = read_results(joinpath(dir, "strong.csv"))
    @assert np_w[1] == 1 && np_s[1] == 1 "efficiency is relative to the 1-GPU run"

    eff_w   = t_w[1] ./ t_w
    speedup = t_s[1] ./ t_s
    eff_s   = speedup ./ np_s

    fig = Figure(size=(1300, 400), fontsize=14)
    pct(x) = @sprintf("%.0f%%", 100x)

    ax1 = scaling_axis(fig[1, 1], "Weak scaling (8192² cells / GPU)", "parallel efficiency", np_w;
                       yticks=(0:0.2:1, pct.(0:0.2:1)))
    hlines!(ax1, 1.0; color=GRAY, linestyle=:dash, linewidth=1.5)
    plot_nohide!(ax1, joinpath(dir, "weak_nohide.csv"), (np, t) -> t[1] ./ t, pct)
    plot_series!(ax1, np_w, eff_w, pct)
    axislegend(ax1; position=:lb, framevisible=false)
    ylims!(ax1, 0, 1.08)

    ax2 = scaling_axis(fig[1, 2], "Strong scaling (16384² cells total)", "speedup", np_s;
                       yscale=log2, yticks=(np_s, string.(np_s)))
    lines!(ax2, np_s, Float64.(np_s); color=GRAY, linestyle=:dash, linewidth=1.5)
    text!(ax2, np_s[end-2], np_s[end-2]; text="ideal", align=(:right, :bottom), offset=(-6, 2),
          fontsize=13, color=GRAY)
    # labels right of the last points, clear of the lines
    right = (align=(:left, :center), offset=(8, 0))
    plot_nohide!(ax2, joinpath(dir, "strong_nohide.csv"), (np, t) -> t[1] ./ t, x -> @sprintf("%.1f×", x); right...)
    plot_series!(ax2, np_s, speedup, x -> @sprintf("%.1f×", x); right...)
    xlims!(ax2, 0.85, 2.0 * np_s[end])

    ax3 = scaling_axis(fig[1, 3], "Strong scaling (16384² cells total)", "parallel efficiency", np_s;
                       yticks=(0:0.2:1, pct.(0:0.2:1)))
    hlines!(ax3, 1.0; color=GRAY, linestyle=:dash, linewidth=1.5)
    plot_nohide!(ax3, joinpath(dir, "strong_nohide.csv"), (np, t) -> t[1] ./ t ./ np, pct)
    plot_series!(ax3, np_s, eff_s, pct)
    ylims!(ax3, 0, 1.08)

    for ext in ("png", "pdf")
        out = joinpath(dir, "scaling.$ext")
        save(out, fig; px_per_unit=2)
        println("saved $out")
    end
    return fig
end

main()
