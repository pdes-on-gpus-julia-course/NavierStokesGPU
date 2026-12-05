# NavierStokesGPU

[![CI](https://github.com/pdes-on-gpus-julia-course/NavierStokesGPU/actions/workflows/CI.yml/badge.svg?branch=main)](https://github.com/pdes-on-gpus-julia-course/NavierStokesGPU/actions/workflows/CI.yml)
[![Docs build](https://github.com/pdes-on-gpus-julia-course/NavierStokesGPU/actions/workflows/Docs.yml/badge.svg?branch=main)](https://github.com/pdes-on-gpus-julia-course/NavierStokesGPU/actions/workflows/Docs.yml)

This repository provides a solver for the Navier Stokes Equations aimed at running on GPU. It is implemented in [Julia](https://julialang.org/).

The documentation is also deployed to Github Pages and can be acessed here: [![Documentation](https://img.shields.io/badge/docs-dev-blue?logo=julia&logoColor=white)](https://pdes-on-gpus-julia-course.github.io/NavierStokesGPU/dev/)

## Example
Here are a few visualisations created with the module. These are simulations of different geometries in a wind tunnel.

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

The solver runs on a CUDA GPU by default. Without an NVIDIA GPU, switch to the CPU once with `NavierStokesGPU.set_backend_cpu!()` and restart Julia. `set_backend_gpu!()` switches back to GPU. The choice is stored in `LocalPreferences.toml`.

## Performance

### Single GPU
Effective memory throughput $T_\text{eff}$ of each kernel on a 16384x16384 grid on one GH200, measured with `scripts/benchmark/bench_kernels.jl`. $T_\text{eff}$ counts every array that a kernel must read or write once. The reference $T_\text{peak}$ is a plain 2D copy kernel, achieving 3.23 TB/s.

| Kernel | Time [ms] | $T_\text{eff}$ [GB/s] | % of $T_\text{peak}$ |
|---|---:|---:|---:|
| copy ($T_\text{peak}$) | 1.331 | 3228 | 100% |
| `diffuse_velocities!` (baseline) | 2.768 | 3105 | 96% |
| `advect_velocities!` (baseline) | 2.736 | 3140 | 97% |
| `diffuse_and_advect_velocities!` | 2.772 | 3100 | 96% |
| `residual_and_step!` | 9.541 | 2476 | 77% |
| `residual_fast!` | 8.614 | 2244 | 70% |
| `correct_velocities!` | 5.012 | 3000 | 93% |
| `set_boundary_cells!` | 0.022 | 48 | – |

Some optimizations are not visible when looking at the memory throughput alone. We performed kernel fusion to further decrease memory accesses, which was highly successful. Both `diffuse_velocities!` and `advect_velocities!` are by themselves well optimised with a high $T_\text{eff}$, but having both separate reads to unnecessary memory accesses. Both where fused into `diffuse_and_advect_velocities!` which takes as long as either baseline kernel alone, effectively halving the velocity update cost. Note that a slight change in the algorithm was necessary to allow this optimization to be performed.

`set_boundary_cells!` only touches the boundary, so its time is limited by the kernel launch overhead, not by memory bandwidth.

For solving the pressure equation, an iterative process, we improved performance by specialising kernels, as some arrays only have to be known fro updates for the damping factor $\beta$, which is not done every iteration. By omitting these steps in normal iterations, `residual_fast!` manages to have lower runtime than `residual_and_step!` which does this additional updates.

### Multiple GPUs
To extend the performance of the kernels seen above to multiple GPUs, the code uses [ImplicitGlobalGrid.jl](https://github.com/eth-cscs/ImplicitGlobalGrid.jl). The scaling is depicted below, measured on GH200, in reference to the single GPU performance. The weak scaling is good (still 87% of the single GPU efficiency with 16 GPUs), even though it has a slight overhead because of synchronisation.

<img src="scripts/scaling/results/scaling.png" alt="Scaling results" width="600">

The strong scaling is less good, with a 10× speedup and 63% efficiency on 16 GPUs. With 16 GPUs each only works on a 4096x4096 grid, so communication becomes relatively more expensive than computation.

## AI usage
As this is an educational project, we did not use AI for our code in general. However, it was used in the following aspects: 
- Help with finding syntax errors that were not obvious from the error message alone
- Assist in the creation of the `geometry.jl` file
- Assist in the creation of the scaling experiment, consisting of the files `plot.jl` and `scaling.jl`
- Help with setting up the CICD Pipeline for the deployment of the Documentation
