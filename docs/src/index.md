# NavierStokesGPU.jl

NavierStokesGPU solves the 2D incompressible Navier–Stokes equations on GPUs.
It simulates flow through a channel past an obstacle, like a cylinder or an airfoil.
It uses [ParallelStencil.jl](https://github.com/omlins/ParallelStencil.jl) for the kernels
and [ImplicitGlobalGrid.jl](https://github.com/eth-cscs/ImplicitGlobalGrid.jl) to split the domain across several GPUs.

## Model

- A mean pressure gradient `f` drives the flow. The density is 1.
- Each time step does a combined diffusion and advection step, then a pressure projection (Chorin).
- Face fluid fractions `ωx, ωy ∈ [0, 1]` represent the obstacle. They weight the fluxes and the pressure Poisson equation.
- The walls at `y = ±ly/2` are no-slip. The inlet and outlet have fixed pressures.

## Installation

```julia
using Pkg
Pkg.activate(".")
Pkg.instantiate()
```

## Usage

Run the default cylinder case:

```julia
using NavierStokesGPU
NavierStokesGPU.navier_stokes_2d(nx=256, ny=128, nt=1000)
```

Pick another obstacle with `geometry`:

```julia
airfoil = NavierStokesGPU.Airfoil(4.0, 5.0, (-8.0, 0.0))
NavierStokesGPU.navier_stokes_2d(geometry=airfoil)
```

Or craft an arbitrary geometry composed of multiple basic shapes:

```julia
ell = NavierStokesGPU.Ellipse((2.0, 0.8), 15.0, (-4.0, 1.0))
rect = NavierStokesGPU.Rectangle(1.5, 3.0, -10.0, (-2.0, -2.0))
scene = NavierStokesGPU.CompoundShape([ell, rect])
```

The solver runs on a CUDA GPU by default. To run on the CPU instead, switch the backend once and restart Julia:

```julia
NavierStokesGPU.set_backend_cpu!()   # back to the GPU with NavierStokesGPU.set_backend_gpu!()
```

The choice is stored in `LocalPreferences.toml`, and the package recompiles for the new backend on the next load. Use MPI to run on several GPUs:

```sh
mpiexecjl -n 4 julia --project scripts/run.jl
```

The solver writes its animation and results to `out/`.

## Tests

```julia
Pkg.test()
```
