# Performance

## Single GPU

Effective memory throughput ``T_\text{eff}`` of each kernel on a 16384×16384 grid on one GH200, measured with `scripts/benchmark/bench_kernels.jl`.
``T_\text{eff}`` counts every array a kernel must read or write once.
The reference ``T_\text{peak}`` is a plain 2D copy kernel, which reaches 3.22 TB/s.

| Kernel | Time [ms] | ``T_\text{eff}`` [GB/s] | % of ``T_\text{peak}`` |
|:---|---:|---:|---:|
| copy (``T_\text{peak}``) | 1.335 | 3218 | 100% |
| read only (2 arrays) | 1.145 | 3753 | 117% |
| write only (2 arrays) | 1.161 | 3700 | 115% |
| `diffuse_velocities!` (baseline) | 2.769 | 3104 | 96% |
| `advect_velocities!` (baseline) | 2.737 | 3140 | 98% |
| `diffuse_and_advect_velocities!` | 2.767 | 3105 | 97% |
| `residual_and_step!` | 5.648 | 3422 | 106% |
| `residual_fast!` | 4.469 | 3364 | 105% |
| `correct_velocities!` | 4.866 | 3090 | 96% |
| `set_boundary_cells!` | 0.024 | 44 | – |

- **Kernel fusion:** `diffuse_velocities!` and `advect_velocities!` each reach a high ``T_\text{eff}``, but running them separately reads the same arrays twice. The fused `diffuse_and_advect_velocities!` takes as long as either one alone, which halves the cost of the velocity update. This required a slight change to the algorithm.
- **Pressure solver:** Some arrays are only needed to update the damping factor ``\beta``, which does not happen every iteration. `residual_fast!` skips this work and is faster than `residual_and_step!`, which does it.
- **Shifted pressure:** The solver operates on the shifted pressure ``\tilde{P} = P - \alpha\,DP`` rather than the pressure itself. This is possible by performing the shift at the end of each iteration. Compared to operating on the normal pressure, this avoids many threads having to perform the *same* local shift on their own cell and their four neighbours. It removes the need for halo updates on ``DP``.
- **Velocity divergence:** The velocity part of the residual,  ``\nabla \cdot (\omega \mathbf{V})``, does not depend on the pressure and stays constant during the pressure solve. It is computed once per solve (function `divergence!`), meaning each subsequent kernel can then read this one array instead of both ``V_x`` and ``V_y``.
- **Boundary kernel:** `set_boundary_cells!` only touches the boundary, so kernel launch overhead limits it, not memory bandwidth.
- **Preconditioner:** The preconditioner ``Q_P = 1 / \left((\omega_{x,0} + \omega_{x,1})/\Delta x^2 + (\omega_{y,0} + \omega_{y,1})/\Delta y^2\right)`` only depends on the face fractions, which the residual kernels already read, meaning it can easily be locally recomputed. It introduces an expensive floating point division, which means one has to be careful to not become compute bound, but this is no issue here given that we still achieve a high ``T_\text{eff}``.

The residual kernels exceed ``T_\text{peak}`` because their traffic is read heavy: they read 5 arrays and write only 2 (`residual_fast!`) or 4 (`residual_and_step!`), while the copy reads and writes equally.
The read-only (3.75 TB/s) and write-only (3.70 TB/s) kernels show that a less equal mix is faster, which these kernels can benefit from.

## Multiple GPUs

[ImplicitGlobalGrid.jl](https://github.com/eth-cscs/ImplicitGlobalGrid.jl) splits the domain across GPUs.
On more than one GPU, the halo updates overlap with the computation of the inner cells (`@hide_communication` from ParallelStencil.jl; disable with `hide_comm=false`).
The plot shows scaling on GH200 relative to one GPU.

![Scaling results](assets/scaling.png)

- **Weak scaling** is good: 94% efficiency on 16 GPUs (92% without hiding communication), with a small overhead from synchronisation.
- **Strong scaling** reaches an 11.4× speedup (71% efficiency) on 16 GPUs, against 10.0× (62%) without hiding communication. Each GPU then only works on a 4096×4096 grid, so communication costs more relative to computation, and hiding it helps most.
