# Performance

## Single GPU

Effective memory throughput ``T_\text{eff}`` of each kernel on one GH200, on a 16384×16384 grid in 2D and a 640×640×640 grid in 3D (similar number of cells), measured with `scripts/benchmark/bench_kernels.jl` and `scripts/benchmark/bench_kernels_3d.jl`.
``T_\text{eff}`` counts every array a kernel must read or write once.
The reference ``T_\text{peak}`` is a plain copy kernel of the same dimension, which reaches 3.22 TB/s in 2D and 3.16 TB/s in 3D.

```@raw html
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
```

### 2D

- **Kernel fusion:** `diffuse_velocities!` and `advect_velocities!` each reach a high ``T_\text{eff}``, but running them separately reads the same arrays twice. The fused `diffuse_and_advect_velocities!` takes as long as either one alone, which halves the cost of the velocity update. This required a slight change to the algorithm.
- **Pressure solver:** Some arrays are only needed to update the damping factor ``\beta``, which does not happen every iteration. `residual_fast!` skips this work and is faster than `residual_and_step!`, which does it.
- **Shifted pressure:** The solver operates on the shifted pressure ``\tilde{P} = P - \alpha\,DP`` rather than the pressure itself. This is possible by performing the shift at the end of each iteration. Compared to operating on the normal pressure, this avoids many threads having to perform the *same* local shift on their own cell and their four neighbours. It removes the need for halo updates on ``DP``.
- **Velocity divergence:** The velocity part of the residual,  ``\nabla \cdot (\omega \mathbf{V})``, does not depend on the pressure and stays constant during the pressure solve. It is computed once per solve (function `divergence!`), meaning each subsequent kernel can then read this one array instead of both ``V_x`` and ``V_y``.
- **Boundary kernel:** `set_boundary_cells!` only touches the boundary, so kernel launch overhead limits it, not memory bandwidth.
- **Preconditioner:** The preconditioner ``Q_P = 1 / \left((\omega_{x,0} + \omega_{x,1})/\Delta x^2 + (\omega_{y,0} + \omega_{y,1})/\Delta y^2\right)`` only depends on the face fractions, which the residual kernels already read, meaning it can easily be locally recomputed. It introduces an expensive floating point division, which means one has to be careful to not become compute bound, but this is no issue here given that we still achieve a high ``T_\text{eff}``.

The residual kernels exceed ``T_\text{peak}`` because their traffic is read heavy: they read 5 arrays and write only 2 (`residual_fast!`) or 4 (`residual_and_step!`), while the copy reads and writes equally.
The read-only (3.75 TB/s) and write-only (3.70 TB/s) kernels show that a less equal mix is faster, which these kernels can benefit from.

### 3D

From the table it's visible that the 3D kernels are less efficient than the 2D kernels discussed above. This is particularly true for `diffuse_and_advect_velocities!`, which only reaches 62% of ``T_\text{peak}`` because each cell has more neighbours in 3D, causing cache thrashing and additional loads of the same data. The less than optimal performance of this kernel is not severe, as each timestep only requires this kernel once, while multiple iterations of the pressure kernels are required, making them dominant. The pressure kernels generalise better to 3D, even though they now only achieve about 90% of ``T_\text{peak}`` instead of exceeding it.

## Multiple GPUs

[ImplicitGlobalGrid.jl](https://github.com/eth-cscs/ImplicitGlobalGrid.jl) splits the domain across GPUs.
On more than one GPU, the halo updates overlap with the computation of the inner cells (`@hide_communication` from ParallelStencil.jl; disable with `hide_comm=false`).
The plot shows scaling on GH200 relative to one GPU.

![Scaling results](assets/scaling.png)

- **Weak scaling** is good: 94% efficiency on 16 GPUs (92% without hiding communication), with a small overhead from synchronisation.
- **Strong scaling** reaches an 11.4× speedup (71% efficiency) on 16 GPUs, against 10.0× (62%) without hiding communication. Each GPU then only works on a 4096×4096 grid, so communication costs more relative to computation, and hiding it helps most.
