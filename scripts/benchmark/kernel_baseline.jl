# kernel_baseline.jl

# Separate advection and diffusion kernels. They are not used by the solver; bench_kernels.jl
# times them as a reference for the fused diffuse_and_advect! kernel.
# Needs @init_parallel_stencil and `NS = NavierStokesGPU` in the including scope.


# velocity diffusion step
# perform 𝑽* = 𝑽_n + Δ𝑡*𝜂*Δ𝑽_𝑛
@parallel_indices (ix, iy) function diffuse_v!(V, V_new, Δt, η, _dx2, _dy2)
    gx = ix + 1
    gy = iy + 1
    d2x = (V[gx + 1, gy] - 2.0 * V[gx, gy] + V[gx - 1, gy]) * _dx2
    d2y = (V[gx, gy + 1] - 2.0 * V[gx, gy] + V[gx, gy - 1]) * _dy2
    V_new[gx, gy] = V[gx, gy] + Δt * η * (d2x + d2y)
    return nothing
end

# explicit Euler step of the viscous term
function diffuse_velocities!(Vx, Vy, Vx_new, Vy_new, Δt, η, dx, dy, nx, ny, bnd)
    NS.set_boundary_cells!(Vx, Vy, nx, ny, bnd)
    _dx2, _dy2 = 1.0 / dx^2, 1.0 / dy^2
    @parallel (1:nx+1, 1:ny) diffuse_v!(Vx, Vx_new, Δt, η, _dx2, _dy2)
    @parallel (1:nx, 1:ny+1) diffuse_v!(Vy, Vy_new, Δt, η, _dx2, _dy2)
    return nothing
end

@parallel_indices (ix, iy) function advect!(Vx, Vy, Vx_new, Vy_new, Δt, _dx, _dy, nx, ny)
    gx = ix + 1
    gy = iy + 1

    if ix <= nx && iy <= ny
        vx_c = Vx[gx, gy]
        vx_w = Vx[gx - 1, gy]
        vx_e = Vx[gx + 1, gy]
        vx_s = Vx[gx, gy - 1]
        vx_n = Vx[gx, gy + 1]

        vy_c = Vy[gx, gy]
        vy_w = Vy[gx - 1, gy]
        vy_e = Vy[gx + 1, gy]
        vy_s = Vy[gx, gy - 1]
        vy_n = Vy[gx, gy + 1]

        # Perform interpolation on the staggered grid
        vyx = 0.25 * (vy_c + vy_e + vy_n + Vy[gx + 1, gy + 1])
        vxy = 0.25 * (vx_c + vx_e + vx_n + Vx[gx + 1, gy + 1])

        # non-conservative form (V⋅∇)V, explicit upwind branch per sign
        dux_x = vx_c > 0.0 ? (vx_c - vx_w) : (vx_e - vx_c)
        dux_y = vyx  > 0.0 ? (vx_c - vx_s) : (vx_n - vx_c)
        adv_x = vx_c * dux_x * _dx + vyx * dux_y * _dy

        duy_x = vxy  > 0.0 ? (vy_c - vy_w) : (vy_e - vy_c)
        duy_y = vy_c > 0.0 ? (vy_c - vy_s) : (vy_n - vy_c)
        adv_y = vxy * duy_x * _dx + vy_c * duy_y * _dy

        Vx_new[gx, gy] = vx_c - Δt * adv_x
        Vy_new[gx, gy] = vy_c - Δt * adv_y

    elseif iy <= ny # last column of Vx (ix == nx + 1)
        vx_c = Vx[gx, gy]
        vx_w = Vx[gx - 1, gy]
        vx_e = Vx[gx + 1, gy]
        vx_s = Vx[gx, gy - 1]
        vx_n = Vx[gx, gy + 1]

        vy_c = Vy[gx, gy]
        vy_n = Vy[gx, gy + 1]

        vyx = 0.5 * (vy_c + vy_n)

        dux_x = vx_c > 0.0 ? (vx_c - vx_w) : (vx_e - vx_c)
        dux_y = vyx  > 0.0 ? (vx_c - vx_s) : (vx_n - vx_c)
        adv_x = vx_c * dux_x * _dx + vyx * dux_y * _dy

        Vx_new[gx, gy] = vx_c - Δt * adv_x

    elseif ix <= nx # last row of Vy (iy == ny + 1)
        vx_c = Vx[gx, gy]
        vx_e = Vx[gx + 1, gy]

        vy_c = Vy[gx, gy]
        vy_w = Vy[gx - 1, gy]
        vy_e = Vy[gx + 1, gy]
        vy_s = Vy[gx, gy - 1]
        vy_n = Vy[gx, gy + 1]

        vxy = 0.5 * (vx_c + vx_e)

        duy_x = vxy  > 0.0 ? (vy_c - vy_w) : (vy_e - vy_c)
        duy_y = vy_c > 0.0 ? (vy_c - vy_s) : (vy_n - vy_c)
        adv_y = vxy * duy_x * _dx + vy_c * duy_y * _dy

        Vy_new[gx, gy] = vy_c - Δt * adv_y
    end

    return nothing
end

# velocity advection, first order upwind
function advect_velocities!(Vx, Vy, Vx_new, Vy_new, Δt, dx, dy, nx, ny, bnd)
    NS.set_boundary_cells!(Vx, Vy, nx, ny, bnd)
    _dx, _dy = 1.0 / dx, 1.0 / dy

    @parallel (1:nx+1, 1:ny+1) advect!(Vx, Vy, Vx_new, Vy_new, Δt, _dx, _dy, nx, ny)
    return nothing
end
