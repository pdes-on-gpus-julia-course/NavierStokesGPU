# scripts/run_airfoil.jl: NACA 0012 airfoil, chord 4, leading edge at (-8, 0.001), 5° angle of attack
# (nose up, so the lift points up; the geometry angle is counter-clockwise, hence -5)
# usage: USE_GPU=true julia --project scripts/run_airfoil.jl [nx ny nt nvis]
using NavierStokesGPU

airfoil = NavierStokesGPU.Airfoil(4.0, -5.0, (-8.0, 0.001))

nx, ny, nt, nvis = length(ARGS) == 4 ? parse.(Int, ARGS) : (1024, 512, 18000, 25)
NavierStokesGPU.navier_stokes_2d(; nx, ny, nt, nvis, do_save=false, geometry=airfoil, visu_file="out/airfoil.mp4")
