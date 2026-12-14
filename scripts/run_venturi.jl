# scripts/run_venturi.jl: Venturi tube, the channel narrows to 2/5 of its height to show the Bernoulli effect
# the flow speeds up in the throat and its pressure drops
# usage: julia --project scripts/run_venturi.jl [nx ny nt nvis]
using NavierStokesGPU

upper = NavierStokesGPU.D2.Ellipse((5.0, 3.0), 0.0, (0.0,  5.0))
lower = NavierStokesGPU.D2.Ellipse((5.0, 3.0), 0.0, (0.0, -5.0))
venturi = NavierStokesGPU.D2.CompoundShape([upper, lower])

nx, ny, nt, nvis = length(ARGS) == 4 ? parse.(Int, ARGS) : (1024, 512, 18000, 25)
NavierStokesGPU.D2.navier_stokes_2d(; nx, ny, nt, nvis, η=1e-2, do_save=false, geometry=venturi,
                                    visu_file="out/venturi.mp4")
