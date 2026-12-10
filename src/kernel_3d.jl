# kernel_3d.jl

@parallel_indices (a, b) function enforce_boundary!(Vx, Vy, Vz, nx, ny, nz, bnd)
    left, right, bot, top, front, back = bnd
    # left and right: Neumann boundary conditions, (a, b) -> (y, z)
    if a <= ny && b <= nz
        left  && (Vx[1, a+1, b+1]   = Vx[2, a+1, b+1])
        right && (Vx[end, a+1, b+1] = Vx[end-1, a+1, b+1])
    end
    if a <= ny + 1 && b <= nz
        left  && (Vy[1, a+1, b+1]   = Vy[2, a+1, b+1])
        right && (Vy[end, a+1, b+1] = Vy[end-1, a+1, b+1])
    end
    if a <= ny && b <= nz + 1
        left  && (Vz[1, a+1, b+1]   = Vz[2, a+1, b+1])
        right && (Vz[end, a+1, b+1] = Vz[end-1, a+1, b+1])
    end
    # bottom and top: no-slip, (a, b) -> (x, z)
    if a <= nx + 1 && b <= nz
        bot && (Vx[a+1, 1, b+1]   = -Vx[a+1, 2, b+1])
        top && (Vx[a+1, end, b+1] = -Vx[a+1, end-1, b+1])
    end
    if a <= nx && b <= nz + 1
        bot && (Vz[a+1, 1, b+1]   = -Vz[a+1, 2, b+1])
        top && (Vz[a+1, end, b+1] = -Vz[a+1, end-1, b+1])
    end
    # front and back: no-slip, (a, b) -> (x, y)
    if a <= nx + 1 && b <= ny
        front && (Vx[a+1, b+1, 1]   = -Vx[a+1, b+1, 2])
        back  && (Vx[a+1, b+1, end] = -Vx[a+1, b+1, end-1])
    end
    if a <= nx && b <= ny + 1
        front && (Vy[a+1, b+1, 1]   = -Vy[a+1, b+1, 2])
        back  && (Vy[a+1, b+1, end] = -Vy[a+1, b+1, end-1])
    end
    return nothing
end

"""
    set_boundary_cells!(Vx, Vy, Vz, nx, ny, nz, bnd)

Set the ghost cells: zero gradient at the inlet and outlet, no-slip at the walls in y and z direction.
`bnd` tells which sides (left, right, bottom, top, front, back) of this rank touch the domain boundary.
"""
function set_boundary_cells!(Vx, Vy, Vz, nx, ny, nz, bnd)
    # zero the wall faces first: the kernel copies them into the ghost cells
    bnd[3] && (Vy[:, 2, :]     .= 0.0)
    bnd[4] && (Vy[:, end-1, :] .= 0.0)
    bnd[5] && (Vz[:, :, 2]     .= 0.0)
    bnd[6] && (Vz[:, :, end-1] .= 0.0)
    @parallel (1:max(nx,ny)+1, 1:max(ny,nz)+1) enforce_boundary!(Vx, Vy, Vz, nx, ny, nz, bnd)
    return nothing
end

"""
    compute_timestep(Vx, Vy, Vz, dx, dy, dz, η, f, comm)

Return the largest stable time step. Advection, diffusion and the driving force `f` each limit it.
Diffusion and advection are done in one explicit step, so their limit uses the sum of both rates.
"""
function compute_timestep(Vx, Vy, Vz, dx, dy, dz, η, f, comm)
    max_vx = MPI.Allreduce(AcceleratedKernels.mapreduce(abs, max, Vx), MPI.MAX, comm)
    max_vy = MPI.Allreduce(AcceleratedKernels.mapreduce(abs, max, Vy), MPI.MAX, comm)
    max_vz = MPI.Allreduce(AcceleratedKernels.mapreduce(abs, max, Vz), MPI.MAX, comm)
    Δtad = 1 / (2η * (1 / dx^2 + 1 / dy^2 + 1 / dz^2) + max_vx / dx + max_vy / dy + max_vz / dz) / 1.05
    Δtf = sqrt(min(dx, dy, dz) / f) / 2.1
    return min(Δtad, Δtf)
end

# diffusion and upwind advection of one velocity component c from its neighbours (w, e, s, n, f, b)
# with the advecting velocities ux, uy, uz at its face, branch free
@inline function step_v(c, w, e, s, n, f, b, ux, uy, uz, Δt, η, _dx, _dy, _dz, _dx2, _dy2, _dz2)
    diff = η * ((e - 2c + w) * _dx2 + (n - 2c + s) * _dy2 + (b - 2c + f) * _dz2)
    d_x  = ifelse(ux > 0.0, c - w, e - c)
    d_y  = ifelse(uy > 0.0, c - s, n - c)
    d_z  = ifelse(uz > 0.0, c - f, b - c)
    return c + Δt * (diff - (ux * d_x * _dx + uy * d_y * _dy + uz * d_z * _dz))
end

# Integrated diffusion + upwind advection step:
# V** = V_n + Δt * (η * ΔV_n - (V_n ⋅ ∇) V_n)
# Note: in original version, advection acted on diffused velocity, while both are simultaneously applied here.
@parallel_indices (ix, iy, iz) function diffuse_and_advect!(
    Vx, Vy, Vz, Vx_new, Vy_new, Vz_new, Δt, η, _dx, _dy, _dz, _dx2, _dy2, _dz2, nx, ny, nz
)
    gx = ix + 1
    gy = iy + 1
    gz = iz + 1
    c = (Δt, η, _dx, _dy, _dz, _dx2, _dy2, _dz2)

    if ix <= nx && iy <= ny && iz <= nz
        # interior: all three faces exist, each value is loaded once and shared between the components
        x_c = Vx[gx, gy, gz]; x_w = Vx[gx-1, gy, gz]; x_e = Vx[gx+1, gy, gz]; x_s = Vx[gx, gy-1, gz]
        x_n = Vx[gx, gy+1, gz]; x_f = Vx[gx, gy, gz-1]; x_b = Vx[gx, gy, gz+1]
        x_es = Vx[gx+1, gy-1, gz]; x_ef = Vx[gx+1, gy, gz-1]
        y_c = Vy[gx, gy, gz]; y_w = Vy[gx-1, gy, gz]; y_e = Vy[gx+1, gy, gz]; y_s = Vy[gx, gy-1, gz]
        y_n = Vy[gx, gy+1, gz]; y_f = Vy[gx, gy, gz-1]; y_b = Vy[gx, gy, gz+1]
        y_wn = Vy[gx-1, gy+1, gz]; y_nf = Vy[gx, gy+1, gz-1]
        z_c = Vz[gx, gy, gz]; z_w = Vz[gx-1, gy, gz]; z_e = Vz[gx+1, gy, gz]; z_s = Vz[gx, gy-1, gz]
        z_n = Vz[gx, gy+1, gz]; z_f = Vz[gx, gy, gz-1]; z_b = Vz[gx, gy, gz+1]
        z_wb = Vz[gx-1, gy, gz+1]; z_sb = Vz[gx, gy-1, gz+1]
        # advecting velocities averaged to the faces
        vyx = 0.25 * (y_w + y_c + y_wn + y_n); vzx = 0.25 * (z_w + z_c + z_wb + z_b)
        vxy = 0.25 * (x_s + x_es + x_c + x_e); vzy = 0.25 * (z_s + z_sb + z_c + z_b)
        vxz = 0.25 * (x_f + x_ef + x_c + x_e); vyz = 0.25 * (y_f + y_nf + y_c + y_n)
        Vx_new[gx, gy, gz] = step_v(x_c, x_w, x_e, x_s, x_n, x_f, x_b, x_c, vyx, vzx, c...)
        Vy_new[gx, gy, gz] = step_v(y_c, y_w, y_e, y_s, y_n, y_f, y_b, vxy, y_c, vzy, c...)
        Vz_new[gx, gy, gz] = step_v(z_c, z_w, z_e, z_s, z_n, z_f, z_b, vxz, vyz, z_c, c...)
    else
        # last layer: only some faces exist (outlet and wall faces)
        # Vx faces: gx = 2..nx+2, gy = 2..ny+1, gz = 2..nz+1 (includes the shared/outlet face)
        if ix <= nx + 1 && iy <= ny && iz <= nz
            vyx = 0.25 * (Vy[gx-1, gy, gz] + Vy[gx, gy, gz] + Vy[gx-1, gy+1, gz] + Vy[gx, gy+1, gz])
            vzx = 0.25 * (Vz[gx-1, gy, gz] + Vz[gx, gy, gz] + Vz[gx-1, gy, gz+1] + Vz[gx, gy, gz+1])
            x_c = Vx[gx, gy, gz]
            Vx_new[gx, gy, gz] = step_v(x_c, Vx[gx-1, gy, gz], Vx[gx+1, gy, gz], Vx[gx, gy-1, gz], Vx[gx, gy+1, gz],
                                        Vx[gx, gy, gz-1], Vx[gx, gy, gz+1], x_c, vyx, vzx, c...)
        end
        # Vy faces: gx = 2..nx+1, gy = 2..ny+2, gz = 2..nz+1 (includes the shared/wall face)
        if ix <= nx && iy <= ny + 1 && iz <= nz
            vxy = 0.25 * (Vx[gx, gy-1, gz] + Vx[gx+1, gy-1, gz] + Vx[gx, gy, gz] + Vx[gx+1, gy, gz])
            vzy = 0.25 * (Vz[gx, gy-1, gz] + Vz[gx, gy-1, gz+1] + Vz[gx, gy, gz] + Vz[gx, gy, gz+1])
            y_c = Vy[gx, gy, gz]
            Vy_new[gx, gy, gz] = step_v(y_c, Vy[gx-1, gy, gz], Vy[gx+1, gy, gz], Vy[gx, gy-1, gz], Vy[gx, gy+1, gz],
                                        Vy[gx, gy, gz-1], Vy[gx, gy, gz+1], vxy, y_c, vzy, c...)
        end
        # Vz faces: gx = 2..nx+1, gy = 2..ny+1, gz = 2..nz+2 (includes the shared/wall face)
        if ix <= nx && iy <= ny && iz <= nz + 1
            vxz = 0.25 * (Vx[gx, gy, gz-1] + Vx[gx+1, gy, gz-1] + Vx[gx, gy, gz] + Vx[gx+1, gy, gz])
            vyz = 0.25 * (Vy[gx, gy, gz-1] + Vy[gx, gy+1, gz-1] + Vy[gx, gy, gz] + Vy[gx, gy+1, gz])
            z_c = Vz[gx, gy, gz]
            Vz_new[gx, gy, gz] = step_v(z_c, Vz[gx-1, gy, gz], Vz[gx+1, gy, gz], Vz[gx, gy-1, gz], Vz[gx, gy+1, gz],
                                        Vz[gx, gy, gz-1], Vz[gx, gy, gz+1], vxz, vyz, z_c, c...)
        end
    end
    return nothing
end

"""
    diffuse_and_advect_velocities!(Vx, Vy, Vz, Vx_new, Vy_new, Vz_new, Δt, η, dx, dy, dz, nx, ny, nz, bnd)

Do one explicit diffusion and upwind advection step and write the result to `Vx_new`, `Vy_new` and `Vz_new`.
"""
function diffuse_and_advect_velocities!(Vx, Vy, Vz, Vx_new, Vy_new, Vz_new, Δt, η, dx, dy, dz, nx, ny, nz, bnd)
    set_boundary_cells!(Vx, Vy, Vz, nx, ny, nz, bnd)
    _dx, _dy, _dz   = 1.0 / dx, 1.0 / dy, 1.0 / dz
    _dx2, _dy2, _dz2 = 1.0 / dx^2, 1.0 / dy^2, 1.0 / dz^2

    @parallel (1:nx+1, 1:ny+1, 1:nz+1) diffuse_and_advect!(
        Vx, Vy, Vz, Vx_new, Vy_new, Vz_new, Δt, η, _dx, _dy, _dz, _dx2, _dy2, _dz2, nx, ny, nz
    )
    bnd[3] && (Vy_new[:,2,:]     .= 0.0)
    bnd[4] && (Vy_new[:,end-1,:] .= 0.0)
    bnd[5] && (Vz_new[:,:,2]     .= 0.0)
    bnd[6] && (Vz_new[:,:,end-1] .= 0.0)
    return nothing
end


# divergence of ωV, the velocity part of the residual, constant during the pressure solve
@parallel_indices (ix, iy, iz) function divergence!(θ, ωx, ωy, ωz, Vx, Vy, Vz, _dx, _dy, _dz)
    gx, gy, gz = ix + 1, iy + 1, iz + 1
    θ[ix, iy, iz] = (ωx[ix+1, iy, iz] * Vx[gx+1, gy, gz] - ωx[ix, iy, iz] * Vx[gx, gy, gz]) * _dx +
                    (ωy[ix, iy+1, iz] * Vy[gx, gy+1, gz] - ωy[ix, iy, iz] * Vy[gx, gy, gz]) * _dy +
                    (ωz[ix, iy, iz+1] * Vz[gx, gy, gz+1] - ωz[ix, iy, iz] * Vz[gx, gy, gz]) * _dz
    return nothing
end

# locally compute the pressure part of the flux
@inline function pflux_1d(ω, P_prev, P_curr, _d)
    return ω * (P_curr - P_prev) * _d
end

# fuses the calculation of fluxes, the residue and the preconditioner, branch free (wall fluxes vanish with ωy = ωz = 0)
@inline function residual(P, θ, ωx, ωy, ωz, Pin, Pout, Δt, _dx, _dy, _dz, _dx_half, bnd, ix, iy, iz)
    nx = size(P, 1) - 2
    gx, gy, gz = ix + 1, iy + 1, iz + 1
    pc = P[gx, gy, gz]
    ωx_0, ωx_1 = ωx[ix, iy, iz], ωx[ix+1, iy, iz]
    ωy_0, ωy_1 = ωy[ix, iy, iz], ωy[ix, iy+1, iz]
    ωz_0, ωz_1 = ωz[ix, iy, iz], ωz[ix, iy, iz+1]
    at_in, at_out = bnd[1] & (ix == 1), bnd[2] & (ix == nx)
    gx_0 = pflux_1d(ωx_0, ifelse(at_in, Pin, P[gx-1, gy, gz]), pc, ifelse(at_in, _dx_half, _dx))
    gx_1 = pflux_1d(ωx_1, pc, ifelse(at_out, Pout, P[gx+1, gy, gz]), ifelse(at_out, _dx_half, _dx))
    gy_0 = pflux_1d(ωy_0, P[gx, gy-1, gz], pc, _dy)
    gy_1 = pflux_1d(ωy_1, pc, P[gx, gy+1, gz], _dy)
    gz_0 = pflux_1d(ωz_0, P[gx, gy, gz-1], pc, _dz)
    gz_1 = pflux_1d(ωz_1, pc, P[gx, gy, gz+1], _dz)
    rp = θ[ix, iy, iz] - Δt * ((gx_1 - gx_0) * _dx + (gy_1 - gy_0) * _dy + (gz_1 - gz_0) * _dz)
    # preconditioner: 2 / Gershgorin row sum of the weighted Poisson operator, zero in covered cells
    s  = (ωx_0 + ωx_1) * _dx * _dx + (ωy_0 + ωy_1) * _dy * _dy + (ωz_0 + ωz_1) * _dz * _dz
    qp = ifelse(s > 0.0, inv(s), 0.0)
    return rp, qp
end

# Damping-update iterations (iter % ndrel == 0): fuses RP, ZP, DP and the pressure step in one pass.
@parallel_indices (ix, iy, iz) function residual_and_step!(
    RP, ZP, DP, DP_new, P, P_new, θ, ωx, ωy, ωz, Pin, Pout, α, Δt, _Δt, _dx, _dy, _dz, _dx_half, β, bnd
    )
    dp_old = DP[ix+1, iy+1, iz+1]   # load before the residual, so the division does not delay it
    rp, qp = residual(P, θ, ωx, ωy, ωz, Pin, Pout, Δt, _dx, _dy, _dz, _dx_half, bnd, ix, iy, iz)
    zp = qp * rp * _Δt
    dp = dp_old * β + zp
    RP[ix, iy, iz] = rp
    ZP[ix, iy, iz] = zp
    DP_new[ix+1, iy+1, iz+1] = dp
    P_new[ix+1, iy+1, iz+1]  = P[ix+1, iy+1, iz+1] - α * dp
    return nothing
end

# Fast regular iterations without convergence check (iter % ndrel != 0): rp and zp stay strictly in registers
@parallel_indices (ix, iy, iz) function residual_fast!(
    DP, DP_new, P, P_new, θ, ωx, ωy, ωz, Pin, Pout, α, Δt, _Δt, _dx, _dy, _dz, _dx_half, β, bnd
)
    dp_old = DP[ix+1, iy+1, iz+1]   # load before the residual, so the division does not delay it
    rp, qp = residual(P, θ, ωx, ωy, ωz, Pin, Pout, Δt, _dx, _dy, _dz, _dx_half, bnd, ix, iy, iz)
    dp = dp_old * β + qp * rp * _Δt
    DP_new[ix+1, iy+1, iz+1] = dp
    P_new[ix+1, iy+1, iz+1]  = P[ix+1, iy+1, iz+1] - α * dp
    return nothing
end

# Damping-update iterations (iter % ndrel == 0): also saves ZP0 = ZP_new - ZP_old in the same pass
@parallel_indices (ix, iy, iz) function residual_update_damping!(
    RP, ZP, ZP0, P, θ, ωx, ωy, ωz, Pin, Pout, Δt, _Δt, _dx, _dy, _dz, _dx_half, bnd
    )
    zp_old = ZP[ix, iy, iz]         # load before the residual, so the division does not delay it
    rp, qp = residual(P, θ, ωx, ωy, ωz, Pin, Pout, Δt, _dx, _dy, _dz, _dx_half, bnd, ix, iy, iz)
    zp_new = qp * rp * _Δt
    RP[ix, iy, iz]  = rp
    ZP[ix, iy, iz]  = zp_new
    ZP0[ix, iy, iz] = zp_new - zp_old
    return nothing
end

# update DP with the new damping and step the pressure
@parallel_indices (ix, iy, iz) function update_dp!(P, DP, ZP, α, β)
    dp = DP[ix+1, iy+1, iz+1] * β + ZP[ix, iy, iz]
    DP[ix+1, iy+1, iz+1] = dp
    P[ix+1, iy+1, iz+1]  = P[ix+1, iy+1, iz+1] - α * dp
    return nothing
end

# shift the pressure along DP
@parallel_indices (ix, iy, iz) function shift_pressure!(P, DP, a)
    P[ix+1, iy+1, iz+1] = P[ix+1, iy+1, iz+1] + a * DP[ix+1, iy+1, iz+1]
    return nothing
end

"""
    solve_pressure!(P, P_new, β, DP, DP_new, RP, ZP, ZP0, ωx, ωy, ωz, Vx, Vy, Vz, θ,
                    Pin, Pout, Δt, dx, dy, dz, nx, ny, nz, niter, nchck, ndrel, εtol, bnd, me, comm;
                    hide_comm=false, b_width=(16, 4, 4))

Solve the weighted pressure Poisson equation `Δt ∇⋅(ω∇P) = ∇⋅(ωV)` (Batty et al., 2007).
It runs a preconditioned, accelerated pseudo-transient iteration until the residual drops below `εtol`.
`θ` (`nx × ny × nz`) is work space for `∇⋅(ωV)`. The wall faces need `ωy = 0` and `ωz = 0`.
"""
function solve_pressure!(P, P_new, β, DP, DP_new, RP, ZP, ZP0, ωx, ωy, ωz, Vx, Vy, Vz, θ,
                         Pin, Pout, Δt, dx, dy, dz, nx, ny, nz, niter, nchck, ndrel, εtol, bnd, me, comm;
                         hide_comm=false, b_width=(16, 4, 4))
    _dx, _dy, _dz, _dx_half, _Δt = 1.0 / dx, 1.0 / dy, 1.0 / dz, 2.0 / dx, 1.0 / Δt
    rng = (1:nx, 1:ny, 1:nz)
    @parallel rng divergence!(θ, ωx, ωy, ωz, Vx, Vy, Vz, _dx, _dy, _dz)
    # iterate on the stepped pressure P - α DP, so only P needs halo updates
    α = 0.99 * (1 + β)
    @parallel rng shift_pressure!(P, DP, -α)
    update_halo!(P)
    converged = false
    for iter in 1:niter
        if iter % ndrel == 0
            @maybe_hide_communication hide_comm b_width begin
                @parallel rng residual_and_step!(RP, ZP, DP, DP_new, P, P_new, θ, ωx, ωy, ωz,
                                                 Pin, Pout, α, Δt, _Δt, _dx, _dy, _dz, _dx_half, β, bnd)
                update_halo!(P_new)
            end
            P, P_new = P_new, P
            DP, DP_new = DP_new, DP

            @parallel rng residual_update_damping!(RP, ZP, ZP0, P, θ, ωx, ωy, ωz,
                                                   Pin, Pout, Δt, _Δt, _dx, _dy, _dz, _dx_half, bnd)

            if iter % nchck == 0
                err = MPI.Allreduce(maximum(abs, RP), MPI.MAX, comm)
                if err < εtol
                    me == 0 && @printf("  converged in %.1f × N iterations\n", iter / nx)
                    converged = true    # P is not stepped yet
                    break
                end
            end

            DPi = @view DP[2:end-1, 2:end-1, 2:end-1]       # physical cells only
            num = abs(MPI.Allreduce(AcceleratedKernels.mapreduce((a, b) -> a * b, +, DPi, ZP0), MPI.SUM, comm))
            den = MPI.Allreduce(AcceleratedKernels.mapreduce(a -> a * a, +, DPi), MPI.SUM, comm)
            γ = den > 0.0 ? (num / den) : 0.0
            β = (1 - sqrt(γ))^2
            α = 0.99 * (1 + β)

            @maybe_hide_communication hide_comm b_width begin
                @parallel rng update_dp!(P, DP, ZP, α, β)
                update_halo!(P)
            end
        else
            @maybe_hide_communication hide_comm b_width begin
                @parallel rng residual_fast!(DP, DP_new, P, P_new, θ, ωx, ωy, ωz,
                                             Pin, Pout, α, Δt, _Δt, _dx, _dy, _dz, _dx_half, β, bnd)
                update_halo!(P_new)
            end
            P, P_new = P_new, P
            DP, DP_new = DP_new, DP
        end
    end
    if !converged   # undo the last pressure step
        @parallel rng shift_pressure!(P, DP, α)
        update_halo!(P)
    end
    # the swaps above are local to this function, so return the current arrays
    return P, P_new, DP, DP_new
end


@inline function correct_vx!(Vx, P, ωx, Pin, Pout, Δt, _dx, _dx_half, bnd, ix, iy, iz)
    nx = size(P, 1) - 2
    gx, gy, gz = ix + 1, iy + 1, iz + 1
    vx_new = if bnd[1] && ix == 1
        Vx[gx, gy, gz] - Δt * (P[2, gy, gz] - Pin) * _dx_half
    elseif bnd[2] && ix == nx + 1
        Vx[gx, gy, gz] - Δt * (Pout - P[nx+1, gy, gz]) * _dx_half
    else
        Vx[gx, gy, gz] - Δt * (P[gx, gy, gz] - P[gx-1, gy, gz]) * _dx
    end
    Vx[gx, gy, gz] = ωx[ix, iy, iz] > 0 ? vx_new : 0.0
    return nothing
end

@inline function correct_vy!(Vy, P, ωy, Δt, _dy, ix, iy, iz)
    gx, gy, gz = ix + 1, iy + 1, iz + 1
    vy_new = Vy[gx, gy, gz] - Δt * (P[gx, gy, gz] - P[gx, gy-1, gz]) * _dy
    Vy[gx, gy, gz] = ωy[ix, iy, iz] > 0 ? vy_new : 0.0
    return nothing
end

@inline function correct_vz!(Vz, P, ωz, Δt, _dz, ix, iy, iz)
    gx, gy, gz = ix + 1, iy + 1, iz + 1
    vz_new = Vz[gx, gy, gz] - Δt * (P[gx, gy, gz] - P[gx, gy, gz-1]) * _dz
    Vz[gx, gy, gz] = ωz[ix, iy, iz] > 0 ? vz_new : 0.0
    return nothing
end

@parallel_indices (ix, iy, iz) function correct_v!(Vx, Vy, Vz, P, ωx, ωy, ωz, Pin, Pout, Δt, _dx, _dy, _dz, _dx_half, bnd)
    nx, ny, nz = size(P, 1) - 2, size(P, 2) - 2, size(P, 3) - 2
    if ix <= nx + 1 && iy <= ny && iz <= nz
        correct_vx!(Vx, P, ωx, Pin, Pout, Δt, _dx, _dx_half, bnd, ix, iy, iz)
    end
    # wall faces stay at 0 only on the global boundary
    if ix <= nx && iz <= nz && !(bnd[3] && iy == 1) && !(bnd[4] && iy == ny + 1)
        correct_vy!(Vy, P, ωy, Δt, _dy, ix, iy, iz)
    end
    if ix <= nx && iy <= ny && !(bnd[5] && iz == 1) && !(bnd[6] && iz == nz + 1)
        correct_vz!(Vz, P, ωz, Δt, _dz, ix, iy, iz)
    end
    return nothing
end

"""
    correct_velocities!(Vx, Vy, Vz, P, ωx, ωy, ωz, Pin, Pout, Δt, dx, dy, dz, nx, ny, nz, bnd;
                        hide_comm=false, b_width=(16, 4, 4))

Subtract `Δt ∇P` from the velocity so the flow is divergence free. Sets the velocity to zero on covered faces.
With `hide_comm`, the halo update overlaps with the computation of the inner faces.
"""
function correct_velocities!(Vx, Vy, Vz, P, ωx, ωy, ωz, Pin, Pout, Δt, dx, dy, dz, nx, ny, nz, bnd;
                             hide_comm=false, b_width=(16, 4, 4))
    _dx, _dy, _dz, _dx_half = 1.0 / dx, 1.0 / dy, 1.0 / dz, 2.0 / dx
    rng = (1:nx+1, 1:ny+1, 1:nz+1)
    @maybe_hide_communication hide_comm b_width begin
        @parallel rng correct_v!(Vx, Vy, Vz, P, ωx, ωy, ωz, Pin, Pout, Δt, _dx, _dy, _dz, _dx_half, bnd)
        update_halo!(Vx, Vy, Vz)
    end
    return nothing
end
