# scripts/run_composite.jl: a tilted ellipse and a tilted rectangle combined into one obstacle
# usage: julia --project scripts/run_composite.jl [nx ny nt nvis]
using NavierStokesGPU

ell  = NavierStokesGPU.D2.Ellipse((2.0, 0.8), 15.0, (-4.0, 1.0))
rect = NavierStokesGPU.D2.Rectangle(1.5, 3.0, -10.0, (-2.0, -2.0))
scene = NavierStokesGPU.D2.CompoundShape([ell, rect])

nx, ny, nt, nvis = length(ARGS) == 4 ? parse.(Int, ARGS) : (1024, 512, 18000, 25)
NavierStokesGPU.D2.navier_stokes_2d(; nx, ny, nt, nvis, do_save=false, geometry=scene, visu_file="out/composite.mp4")
