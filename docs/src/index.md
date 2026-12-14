# NavierStokesGPU.jl

NavierStokesGPU solves the 2D incompressible Navier–Stokes equations on GPUs.
It simulates flow through a channel past an obstacle, like a cylinder or an airfoil.
It uses [ParallelStencil.jl](https://github.com/omlins/ParallelStencil.jl) for the kernels
and [ImplicitGlobalGrid.jl](https://github.com/eth-cscs/ImplicitGlobalGrid.jl) to split the domain across several GPUs.

## Examples

Simulations of different geometries in a wind tunnel:

```@raw html
<table>
  <tr>
    <td><video src="https://github.com/user-attachments/assets/686e8905-9e63-4da8-8788-8a3b9a8594c5" controls muted width="100%"></video></td>
    <td><video src="https://github.com/user-attachments/assets/460ed9f2-68f7-4ff0-b773-b97f4b8d9d61" controls muted width="100%"></video></td>
  </tr>
  <tr>
    <td><video src="https://github.com/user-attachments/assets/73f272d7-7292-43c1-bc6c-171f0c0a83b9" controls muted width="100%"></video></td>
    <td><video src="https://github.com/user-attachments/assets/fb8be053-d620-4a07-86ae-bdc93ea90998" controls muted width="100%"></video></td>
  </tr>
</table>
```

## Model

- **Equations:** Incompressible momentum and mass conservation (density 1), driven by a mean pressure gradient `f` (``P_\text{in} - P_\text{out} = f l_x``).
- **Time stepping:** Chorin's projection: a combined viscous and advection step, then a pressure Poisson projection enforcing ``\nabla \cdot \mathbf{q} = 0``.
- **Obstacles:** Face fluid fractions ``\omega_x, \omega_y \in [0, 1]`` weight the fluxes and the pressure Poisson operator. Fully covered faces (``\omega = 0``) have zero velocity.
- **Boundary conditions:** No-slip walls at ``y = \pm l_y / 2``, fixed pressures at inlet and outlet, and zero normal velocity gradient before the projection.

## Project structure

- `src/`: core module and solver routines.
- `scripts/`: run scripts, benchmarks and scaling runs.
- `test/`: verification tests.
- `docs/`: this documentation.

## Installation

Clone the repository, open Julia in the project root and run:

```julia
using Pkg
Pkg.activate(".")
Pkg.instantiate()
```

## Usage

Run the default cylinder case:

```julia
using NavierStokesGPU, NavierStokesGPU.D2
navier_stokes_2d(nx=256, ny=128, nt=1000)
```

Pick another obstacle with `geometry`:

```julia
airfoil = Airfoil(4.0, 5.0, (-8.0, 0.0))
navier_stokes_2d(geometry=airfoil)
```

Or craft an arbitrary geometry composed of multiple basic shapes:

```julia
ell = Ellipse((2.0, 0.8), 15.0, (-4.0, 1.0))
rect = Rectangle(1.5, 3.0, -10.0, (-2.0, -2.0))
scene = CompoundShape([ell, rect])
```

Run the 3D solver from `NavierStokesGPU.D3`:

```julia
using NavierStokesGPU, NavierStokesGPU.D3
navier_stokes_3d(nx=128, ny=64, nz=64, nt=300)
```

`D2` and `D3` export the same shape names. Load only one of them, or write `D3.Cylinder`.

The solver runs on a CUDA GPU by default. To run on the CPU instead, switch the backend once and restart Julia:

```julia
NavierStokesGPU.set_backend_cpu!()   # back to the GPU with NavierStokesGPU.set_backend_gpu!()
```

The choice is stored in `LocalPreferences.toml`, and the package recompiles for the new backend on the next load. Use MPI to run on several GPUs:

```sh
mpiexecjl -n 4 julia --project scripts/run.jl
```

The solver writes its animation and results to `out/`.

## Experiment: Bernoulli effect
```@raw html
<table>
  <tr>
    <td><video src="https://github.com/user-attachments/assets/56458371-d13c-4412-b96d-5114894486fe" controls muted width="100%"></video></td>
  </tr>
</table>
```

`scripts/run_venturi.jl` introduces a throat that narrows the channel to 2/5 of its height, like a Venturi tube. Conservation of mass requires the flow to speed up there, as the same flux has to pass a smaller cross-section. Bernoulli's equation is $P + \frac{1}{2}|V|^2 = \text{const}$, which can be applied here to predict a lower pressure if the speed is higher. The change in the flow speeds $|V| \approx 5$ to $8$ predicts a pressure drop of $\frac{1}{2}(8^2 - 5^2) \approx 20$, which matches. Behind the throat, the flow separates from the widening walls and leaves as a jet, so the pressure does not recover.


## Tests

```julia
Pkg.test()
```
