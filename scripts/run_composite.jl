# scripts/run.jl
using NavierStokesGPU

# Create a tilted ellipse and a rectangle obstacle combined
ell = NavierStokesGPU.Ellipse((2.0, 0.8), 15.0, (-4.0, 1.0))
rect = NavierStokesGPU.Rectangle(1.5, 3.0, -10.0, (-2.0, -2.0))

scene = NavierStokesGPU.CompoundShape([ell, rect])

NavierStokesGPU.navier_stokes_2d(256, 128, true; geometry=scene)
