# scripts/run.jl: flow around a slightly off-centre cylinder (Kármán vortex street)
# usage: julia --project scripts/run.jl [nx ny nt nvis]
using NavierStokesGPU

nx, ny, nt, nvis = length(ARGS) == 4 ? parse.(Int, ARGS) : (1024, 512, 18000, 25)
NavierStokesGPU.D2.navier_stokes_2d(; nx, ny, nt, nvis, do_save=false, visu_file="out/cylinder.mp4")
