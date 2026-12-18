# NavierStokesGPU

[![CI](https://github.com/pdes-on-gpus-julia-course/NavierStokesGPU/actions/workflows/CI.yml/badge.svg?branch=main)](https://github.com/pdes-on-gpus-julia-course/NavierStokesGPU/actions/workflows/CI.yml)
[![Docs build](https://github.com/pdes-on-gpus-julia-course/NavierStokesGPU/actions/workflows/Docs.yml/badge.svg?branch=main)](https://github.com/pdes-on-gpus-julia-course/NavierStokesGPU/actions/workflows/Docs.yml)

This repository provides a solver for the Navier Stokes Equations as they occur in a wind tunnel. It is aimed at running on GPU, but also supports CPU. Both 2D and 3D problems can be simulated. The code is implemented in [Julia](https://julialang.org/).

The documentation is deployed to GitHub Pages and can be accessed here: [![Documentation](https://img.shields.io/badge/docs-dev-blue?logo=julia&logoColor=white)](https://pdes-on-gpus-julia-course.github.io/NavierStokesGPU/dev/)

The solver is well optimised, with kernels achieving up to 106% of $T_\text{peak}$ effective memory throughput on a single GH200, while retaining 94% weak-scaling efficiency with 16 GPUs (see [Performance Results](#performance)).

## Example
Here are a few visualisations created with the module.

<table>
  <tr>
    <td><video src="https://github.com/user-attachments/assets/686e8905-9e63-4da8-8788-8a3b9a8594c5" controls muted width="100%"></video></td>
    <td><video src="https://github.com/user-attachments/assets/460ed9f2-68f7-4ff0-b773-b97f4b8d9d61" controls muted width="100%"></video></td>
  </tr>
  <tr>
    <td><video src="https://github.com/user-attachments/assets/73f272d7-7292-43c1-bc6c-171f0c0a83b9" controls muted width="100%"></video></td>
    <td><video src="https://github.com/user-attachments/assets/fb8be053-d620-4a07-86ae-bdc93ea90998" controls muted width="100%"></video></td>
  </tr>
  <tr>
    <td colspan="2"><video src="https://github.com/user-attachments/assets/e5d01456-ce1d-4ecf-a1fb-4d6fa420a70a" controls muted width="100%"><\video><\td>
  </tr>
</table>

## Model & Method
In principle, the module simulates the flows around objects of different geometries in a wind tunnel, defined by the following key components:

- **Equations:** Incompressible momentum and mass conservation ($\rho = 1$) driven by a mean pressure gradient $f$ ($P_{\text{in}} - P_{\text{out}} = f l_x$).
- **Time stepping:** Chorin's projection split into a viscous step, an advection step, and a face-fraction-weighted pressure Poisson projection enforcing $\nabla \cdot \mathbf{q} = 0$.
- **Immersed objects:** Face fluid fractions $\omega_x, \omega_y, \omega_z \in [0, 1]$ weight the flux and pressure Poisson operator, with zero velocity on fully covered faces ($\omega = 0$).
- **Boundary conditions:** No-slip walls at $y = \pm l_y / 2, z = \pm l_z / 2$, Dirichlet pressures at inlet and outlet, and zero normal velocity gradient before projection.

## Project structure
- `src/`: Core module and solver routines. `NavierStokesGPU.D2` holds the 2D solver, `NavierStokesGPU.D3` the 3D solver.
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
3. Run a script from `scripts/` or the test suite with `Pkg.test()`

The solver runs on a CUDA GPU by default. Without an NVIDIA GPU, switch to the CPU once with `NavierStokesGPU.set_backend_cpu!()` and restart Julia. `set_backend_gpu!()` switches back to GPU. The choice is stored in `LocalPreferences.toml`.

## Validation and Experiments
We ran the two verification tests of the [task description](docs/TaskDescription.pdf). In addition to the test suite, we performed some experiments to investigate if the simulation reproduces expected behaviour.

**Plane Poiseuille flow.** Without any object immersed in the fluid of the 2D domain, the flow converges to the analytical profile $V_x = \frac{f}{2\eta}\left(\frac{l_y^2}{4} - y^2\right)$. This is part of the test suite (`test/test2D.jl`).

**Square duct flow:**  Analogous to the 2D case, for an empty domain the 3D flow converges to the steady laminar profile of a square duct, given by the series solution of $\eta \Delta V_x = -f$ with no-slip on all four solid walls. The test compares the profile with the series solution on a $16\times16$ cross-section. This is part of the 3D test suite (`test/test3D.jl`).

**Shedding.** `scripts/shedding.jl` runs the cylinder ($\eta = 0.02$, 512x256 grid) for increasing pressure gradients $f$ and records $V_y$ in the wake, behind the cylinder. $Re$ is computed from the mean inlet velocity, and $\sigma$ is the growth rate of the oscillation amplitude $A$ between $t = 150$ and the end of the run.

| $f$ | $Re$ | $A(t=150)$ | $A(\text{end})$ | $\sigma$ | |
|---:|---:|---:|---:|---:|---|
| 0.004 | 35.9 | 4.0e-06 | 1.6e-09 | -4.4e-03 | decays |
| 0.006 | 48.2 | 4.6e-06 | 3.1e-09 | -4.5e-03 | decays |
| 0.008 | 59.1 | 1.5e-05 | 4.5e-09 | -5.5e-03 | decays |
| 0.010 | 69.3 | 3.5e-05 | 1.6e-03 | 2.8e-03 | grows |
| 0.012 | 82.0 | 9.3e-05 | 2.5e-01 | 6.1e-03 | grows |
| 0.014 | 93.2 | 6.3e-04 | 3.8e-01 | 5.3e-03 | grows |

The growth rate changes sign between $Re = 59$ and $69$, which gives $Re_c \approx 66$ by linear interpolation. As our cylinder is confined (its diameter is not negligible in comparison with the tunnel width), this is above $Re_c \approx 47$ mentioned in the task.

**Bernoulli effect.** 

<table>
  <tr>
    <td><video src="https://github.com/user-attachments/assets/56458371-d13c-4412-b96d-5114894486fe" controls muted width="100%"></video></td>
  </tr>
</table>

`scripts/run_venturi.jl` introduces a throat that narrows the channel to 2/5 of its height, like a Venturi tube. Conservation of mass requires the flow to speed up there, as the same flux has to pass a smaller cross-section. Bernoulli's equation is $P + \frac{1}{2}|V|^2 = \text{const}$, which can be applied here to predict a lower pressure if the speed is higher. The change in the flow speeds $|V| \approx 5$ to $8$ predicts a pressure drop of $\frac{1}{2}(8^2 - 5^2) \approx 20$, which matches. Behind the throat, the flow separates from the widening walls and leaves as a jet, so the pressure does not recover.

## Performance

### Single GPU
Effective memory throughput $T_\text{eff}$ of each kernel on one GH200, on a 16384x16384 grid in 2D and a 640x640x640 grid in 3D (similar number of cells), measured with `scripts/benchmark/bench_kernels.jl` and `scripts/benchmark/bench_kernels_3d.jl`. $T_\text{eff}$ counts every array that a kernel must read or write once. The reference $T_\text{peak}$ is a plain copy kernel of the same dimension, achieving 3.22 TB/s in 2D and 3.16 TB/s in 3D.

<table>
  <tr><th rowspan="2">Kernel</th><th colspan="3">2D (16384²)</th><th colspan="3">3D (640³)</th></tr>
  <tr><th>Time [ms]</th><th>T<sub>eff</sub> [GB/s]</th><th>% of T<sub>peak</sub></th><th>Time [ms]</th><th>T<sub>eff</sub> [GB/s]</th><th>% of T<sub>peak</sub></th></tr>
  <tr><td>copy (T<sub>peak</sub>)</td><td align="right">1.335</td><td align="right">3218</td><td align="right">100%</td><td align="right">1.339</td><td align="right">3162</td><td align="right">100%</td></tr>
  <tr><td>read only (2 arrays)</td><td align="right">1.145</td><td align="right">3753</td><td align="right">117%</td><td align="right">1.206</td><td align="right">3511</td><td align="right">111%</td></tr>
  <tr><td>write only (2 arrays)</td><td align="right">1.161</td><td align="right">3700</td><td align="right">115%</td><td align="right">1.169</td><td align="right">3621</td><td align="right">115%</td></tr>
  <tr><td><code>diffuse_velocities!</code> (baseline)</td><td align="right">2.769</td><td align="right">3104</td><td align="right">96%</td><td align="right">–</td><td align="right">–</td><td align="right">–</td></tr>
  <tr><td><code>advect_velocities!</code> (baseline)</td><td align="right">2.737</td><td align="right">3140</td><td align="right">98%</td><td align="right">–</td><td align="right">–</td><td align="right">–</td></tr>
  <tr><td><code>diffuse_and_advect_velocities!</code></td><td align="right">2.767</td><td align="right">3105</td><td align="right">97%</td><td align="right">6.456</td><td align="right">1971</td><td align="right">62%</td></tr>
  <tr><td><code>residual_and_step!</code></td><td align="right">5.648</td><td align="right">3422</td><td align="right">106%</td><td align="right">6.976</td><td align="right">3006</td><td align="right">95%</td></tr>
  <tr><td><code>residual_fast!</code></td><td align="right">4.469</td><td align="right">3364</td><td align="right">105%</td><td align="right">5.945</td><td align="right">2822</td><td align="right">89%</td></tr>
  <tr><td><code>correct_velocities!</code></td><td align="right">4.866</td><td align="right">3090</td><td align="right">96%</td><td align="right">8.066</td><td align="right">2621</td><td align="right">83%</td></tr>
  <tr><td><code>set_boundary_cells!</code></td><td align="right">0.024</td><td align="right">44</td><td align="right">–</td><td align="right">0.208</td><td align="right">284</td><td align="right">–</td></tr>
</table>

#### 2D
Some optimisations are not visible when looking at the memory throughput alone. We performed kernel fusion to further decrease memory accesses, which was highly successful. Both `diffuse_velocities!` and `advect_velocities!` are by themselves well optimised with a high $T_\text{eff}$, but having both separate leads to unnecessary memory accesses. Both were fused into `diffuse_and_advect_velocities!` which takes as long as either baseline kernel alone, effectively halving the velocity update cost. Note that a slight change in the algorithm was necessary to allow this optimisation to be performed.

`set_boundary_cells!` only touches the boundary, so its time is limited by the kernel launch overhead, not by memory bandwidth.

For solving the pressure equation, an iterative process, we improved performance by specialising kernels, as some arrays only have to be known for updates of the damping factor $\beta$, which is not done every iteration. By omitting these steps in normal iterations, `residual_fast!` manages to have lower runtime than `residual_and_step!` which does these additional updates.

Another optimisation is operating on the shifted pressure $\tilde{P} = P - \alpha\,DP$ rather than the pressure itself. This is possible by performing the shift at the end of each iteration. Compared to operating on the normal pressure, this avoids many threads having to perform the *same* local shift on their own cell and their four neighbours. It removes the need for halo updates on $DP$.

The velocity part of the residual, $\nabla \cdot (\omega \mathbf{V})$, does not depend on the pressure and stays constant during the pressure solve. It is computed once per solve (function `divergence!`), meaning each subsequent kernel can then read this one array instead of both $V_x$ and $V_y$.

The preconditioner $Q_P = 1 / \left((\omega_{x,0} + \omega_{x,1})/\Delta x^2 + (\omega_{y,0} + \omega_{y,1})/\Delta y^2\right)$ only depends on the face fractions, which the residual kernels already read, meaning it can easily be locally recomputed. It introduces an expensive floating point division, which means one has to be careful to not become compute bound, but this is no issue here given that we still achieve a high $T_\text{eff}$. In fact, the residual kernels exceed $T_\text{peak}$ because their traffic is read heavy: they read 5 arrays and write only 2 (`residual_fast!`) or 4 (`residual_and_step!`), while the copy reads and writes equally. The read-only (3.75 TB/s) and write-only (3.70 TB/s) kernels show that a less equal mix is faster, which these kernels can benefit from.

#### 3D
From the table it's visible that the 3D kernels are less efficient than the 2D kernels above. This is particularly true for `diffuse_and_advect_velocities!`, which only reaches 62% of $T_\text{peak}$ because each cell has more neighbours in 3D, causing cache thrashing and additional loads of the same data. The less than optimal performance of this kernel is not severe, as each timestep only requires this kernel once, while multiple iterations of the pressure kernels are required, making them dominant. The pressure kernels generalise better to 3D, even though they now only achieve about 90% of $T_\text{peak}$ instead of exceeding it.

### Multiple GPUs
To extend the performance of the kernels seen above to multiple GPUs, the code uses [ImplicitGlobalGrid.jl](https://github.com/eth-cscs/ImplicitGlobalGrid.jl). On more than one GPU, the halo updates are overlapped with the computation of the inner cells using `@hide_communication` from ParallelStencil.jl (disable with `hide_comm=false`). The scaling is depicted below, measured on GH200, in reference to the single GPU performance. The weak scaling is good (still 94% of the single GPU efficiency with 16 GPUs, 92% without hiding communication), even though it has a slight overhead because of synchronisation.

<img src="scripts/scaling/results/scaling.png" alt="Scaling results" width="600">

The strong scaling is less good, with an 11.4× speedup and 71% efficiency on 16 GPUs (10.0× and 62% without hiding communication). With 16 GPUs each only works on a 4096x4096 grid, so communication becomes relatively more expensive than computation, which is where hiding it helps most.

## AI usage
As this is an educational project, we did not use AI for our code in general. However, it was used in the following aspects: 
- Help with finding syntax errors that were not obvious from the error message alone
- Assist in the creation of the `geometry.jl` file
- Assist in the creation of the scaling experiment, consisting of the files `plot.jl` and `scaling.jl`
- Help with setting up the CI/CD pipeline for the deployment of the Documentation
