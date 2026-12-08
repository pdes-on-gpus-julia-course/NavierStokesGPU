# Performance

## Single GPU

Effective memory throughput ``T_\text{eff}`` of each kernel on a 16384×16384 grid on one GH200, measured with `scripts/benchmark/bench_kernels.jl`.
``T_\text{eff}`` counts every array a kernel must read or write once.
The reference ``T_\text{peak}`` is a plain 2D copy kernel, which reaches 3.22 TB/s.

| Kernel | Time [ms] | ``T_\text{eff}`` [GB/s] | % of ``T_\text{peak}`` |
|:---|---:|---:|---:|
| copy (``T_\text{peak}``) | 1.334 | 3221 | 100% |
| read only (2 arrays) | 1.146 | 3750 | 116% |
| write only (2 arrays) | 1.161 | 3702 | 115% |
| `diffuse_velocities!` (baseline) | 2.770 | 3102 | 96% |
| `advect_velocities!` (baseline) | 2.733 | 3144 | 98% |
| `diffuse_and_advect_velocities!` | 2.765 | 3107 | 96% |
| `residual_and_step!` | 6.757 | 3496 | 109% |
| `residual_fast!` | 5.291 | 3653 | 113% |
| `correct_velocities!` | 4.869 | 3088 | 96% |
| `set_boundary_cells!` | 0.021 | 51 | – |

- **Kernel fusion:** `diffuse_velocities!` and `advect_velocities!` each reach a high ``T_\text{eff}``, but running them separately reads the same arrays twice. The fused `diffuse_and_advect_velocities!` takes as long as either one alone, which halves the cost of the velocity update. This required a slight change to the algorithm.
- **Pressure solver:** Some arrays are only needed to update the damping factor ``\beta``, which does not happen every iteration. `residual_fast!` skips this work and is faster than `residual_and_step!`, which does it.
- **Shifted pressure:** The solver operates on the shifted pressure ``\tilde{P} = P - \alpha\,DP`` rather than the pressure itself. This is possible by performing the shift at the end of each iteration. Compared to operating on the normal pressure, this avoids many threads having to perform the *same* local shift on their own cell and their four neighbours. It removes the need for halo updates on ``DP``.
- **Boundary kernel:** `set_boundary_cells!` only touches the boundary, so kernel launch overhead limits it, not memory bandwidth.

The residual kernels exceed ``T_\text{peak}`` because their traffic is read heavy: they read 7 arrays and write only 2 (`residual_fast!`) or 4 (`residual_and_step!`), while the copy reads and writes equally.
The read-only (3.75 TB/s) and write-only (3.70 TB/s) kernels show that a less equal mix is faster, which these kernels can benefit from.

## Multiple GPUs

[ImplicitGlobalGrid.jl](https://github.com/eth-cscs/ImplicitGlobalGrid.jl) splits the domain across GPUs.
On more than one GPU, the halo updates overlap with the computation of the inner cells (`@hide_communication` from ParallelStencil.jl; disable with `hide_comm=false`).
The plot shows scaling on GH200 relative to one GPU.

![Scaling results](assets/scaling.png)

- **Weak scaling** is good: 93% efficiency on 16 GPUs (88% without hiding communication), with a small overhead from synchronisation.
- **Strong scaling** reaches a 12.7× speedup (80% efficiency) on 16 GPUs, against 10.1× (63%) without hiding communication. Each GPU then only works on a 4096×4096 grid, so communication costs more relative to computation, and hiding it helps most.
