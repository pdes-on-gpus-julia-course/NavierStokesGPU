# scripts/run_composite.jl: a tilted ellipse and a tilted rectangle combined into one obstacle
# usage: USE_GPU=true julia --project scripts/run_composite.jl [nx ny nt nvis]
using NavierStokesGPU

ell  = NavierStokesGPU.Ellipse((2.0, 0.8), 15.0, (-4.0, 1.0))
rect = NavierStokesGPU.Rectangle(1.5, 3.0, -10.0, (-2.0, -2.0))
scene = NavierStokesGPU.CompoundShape([ell, rect])

nx, ny, nt, nvis = length(ARGS) == 4 ? parse.(Int, ARGS) : (1024, 512, 18000, 25)
NavierStokesGPU.navier_stokes_2d(; nx, ny, nt, nvis, do_save=false, geometry=scene, visu_file="out/composite.mp4")
