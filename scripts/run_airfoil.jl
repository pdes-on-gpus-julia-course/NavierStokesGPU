# scripts/run_airfoil.jl
using NavierStokesGPU

# Define a NACA 0012 airfoil:
# - Chord length: 4.0
# - Angle of attack: 5.0 degrees
# - Position/Center: (-8.0, 0.001)
airfoil = NavierStokesGPU.Airfoil(4.0, 5.0, (-8.0, 0.001))

# Run the simulation with the airfoil geometry
NavierStokesGPU.navier_stokes_2d(256, 128, true; geometry=airfoil)
