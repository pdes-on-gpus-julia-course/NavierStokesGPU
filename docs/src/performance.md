# Performance

## Single GPU

Effective memory throughput ``T_\text{eff}`` of each kernel on a 16384×16384 grid on one GH200, measured with `scripts/benchmark/bench_kernels.jl`.
``T_\text{eff}`` counts every array a kernel must read or write once.
The reference ``T_\text{peak}`` is a plain 2D copy kernel, which reaches 3.23 TB/s.

| Kernel | Time [ms] | ``T_\text{eff}`` [GB/s] | % of ``T_\text{peak}`` |
|:---|---:|---:|---:|
| copy (``T_\text{peak}``) | 1.331 | 3228 | 100% |
| `diffuse_velocities!` (baseline) | 2.768 | 3105 | 96% |
| `advect_velocities!` (baseline) | 2.736 | 3140 | 97% |
| `diffuse_and_advect_velocities!` | 2.772 | 3100 | 96% |
| `residual_and_step!` | 9.541 | 2476 | 77% |
| `residual_fast!` | 8.614 | 2244 | 70% |
| `correct_velocities!` | 5.012 | 3000 | 93% |
| `set_boundary_cells!` | 0.022 | 48 | – |

- **Kernel fusion:** `diffuse_velocities!` and `advect_velocities!` each reach a high ``T_\text{eff}``, but running them separately reads the same arrays twice. The fused `diffuse_and_advect_velocities!` takes as long as either one alone, which halves the cost of the velocity update. This required a slight change to the algorithm.
- **Pressure solver:** Some arrays are only needed to update the damping factor ``\beta``, which does not happen every iteration. `residual_fast!` skips this work and is faster than `residual_and_step!`, which does it.
- **Boundary kernel:** `set_boundary_cells!` only touches the boundary, so kernel launch overhead limits it, not memory bandwidth.

## Multiple GPUs

[ImplicitGlobalGrid.jl](https://github.com/eth-cscs/ImplicitGlobalGrid.jl) splits the domain across GPUs.
On more than one GPU, the halo updates overlap with the computation of the inner cells (`@hide_communication` from ParallelStencil.jl; disable with `hide_comm=false`).
The plot shows scaling on GH200 relative to one GPU.

![Scaling results](assets/scaling.png)

- **Weak scaling** is good: 93% efficiency on 16 GPUs (88% without hiding communication), with a small overhead from synchronisation.
- **Strong scaling** reaches a 12.7× speedup (80% efficiency) on 16 GPUs, against 10.1× (63%) without hiding communication. Each GPU then only works on a 4096×4096 grid, so communication costs more relative to computation, and hiding it helps most.
