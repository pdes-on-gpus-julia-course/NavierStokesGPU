# NavierStokesGPU
This repository provides a solver for the Navier Stokes Equations aimed at running on GPU. It is implemented in [Julia](https://julialang.org/).

## Model & Method

- **Equations:** Incompressible momentum and mass conservation ($\rho = 1$) driven by a mean pressure gradient $f$ ($P_{\text{in}} - P_{\text{out}} = f l_x$).
- **Time stepping:** Chorin's projection split into a viscous step, an advection step, and a face-fraction-weighted pressure Poisson projection enforcing $\nabla \cdot \mathbf{q} = 0$.
- **Immersed cylinder:** Face fluid fractions $\omega_x, \omega_y \in [0, 1]$ weight the flux and pressure Poisson operator, with zero velocity on fully covered faces ($\omega = 0$).
- **Boundary conditions:** No-slip walls at $y = \pm l_y / 2$, Dirichlet pressures at inlet and outlet, and zero normal velocity gradient before projection.

## Project structure
- `src/`: Core module and solver routines.
- `scripts/`: Auxiliary scripts for visualisations, parameter sweeps, etc. 
- `test/`: Verification tests
- `Project.toml`: Julia package environment and dependencies.

## Setup & Usage

1. Clone the repository and open Julia in the project root.
2. Activate and instantiate the environment:
   ```julia
   using Pkg
   Pkg.activate(".")
   Pkg.instantiate()
   ```
3. Run a script form `scripts/` or the test suite with `Pkg.test()`
