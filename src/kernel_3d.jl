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
    if a <= nx && b <= nz
        bot && (Vy[a+1, 2, b+1]     = 0.0)
        top && (Vy[a+1, end-1, b+1] = 0.0)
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
    if a <= nx && b <= ny
        front && (Vz[a+1, b+1, 2]     = 0.0)
        back  && (Vz[a+1, b+1, end-1] = 0.0)
    end
    return nothing
end

"""
    set_boundary_cells!(Vx, Vy, Vz, nx, ny, nz, bnd)

Set the ghost cells: zero gradient at the inlet and outlet, no-slip at the walls in y and z direction.
`bnd` tells which sides (left, right, bottom, top, front, back) of this rank touch the domain boundary.
"""
function set_boundary_cells!(Vx, Vy, Vz, nx, ny, nz, bnd)
    @parallel (1:max(nx,ny)+1), 1:max(ny, nz)+1 enforce_boundary!(Vx, Vy, Vz, nx, ny, nz, bnd)
    return nothing
end

"""
    compute_timestep(Vx, Vy, Vz, dx, dy, dz, η, f, comm)

Return the largest stable time step. Advection, diffusion and the driving force `f` each limit it.
"""
function compute_timestep(Vx, Vy, Vz, dx, dy, dz, η, f, comm)
    max_vx = MPI.Allreduce(AcceleratedKernels.mapreduce(abs, max, Vx), MPI.MAX, comm)
    max_vy = MPI.Allreduce(AcceleratedKernels.mapreduce(abs, max, Vy), MPI.MAX, comm)
    max_vz = MPI.Allreduce(AcceleratedKernels.mapreduce(abs, max, Vz), MPI.MAX, comm)
    Δta = min(dx / max_vx, dy / max_vy, dz / max_vz) / 2.1
    Δtd = 1 / (2η * (1 / dx^2 + 1 / dy^2 + 1 / dz^2) + max_vx / dx + max_vy / dy + max_vz / dz) / 1.05
    Δtf = sqrt(min(dx, dy, dz) / f) / 2.1
    return min(Δta, Δtd, Δtf)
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

    # Vx faces: gx = 2..nx+2, gy = 2..ny+1, gz = 2..nz+1 (includes the shared/outlet face)
    if ix <= nx + 1 && iy <= ny && iz <= nz
        vx_c = Vx[gx, gy, gz]
        vx_w = Vx[gx-1, gy, gz]; vx_e = Vx[gx+1, gy, gz]
        vx_s = Vx[gx, gy-1, gz]; vx_n = Vx[gx, gy+1, gz]
        vx_f = Vx[gx, gy, gz-1]; vx_b = Vx[gx, gy, gz+1]
        vyx  = 0.25 * (Vy[gx-1, gy, gz] + Vy[gx, gy, gz] + Vy[gx-1, gy+1, gz] + Vy[gx, gy+1, gz])
        vzx  = 0.25 * (Vz[gx-1, gy, gz] + Vz[gx, gy, gz] + Vz[gx-1, gy, gz+1] + Vz[gx, gy, gz+1])

        diff_x = η * ((vx_e - 2vx_c + vx_w) * _dx2 + (vx_n - 2vx_c + vx_s) * _dy2 + (vx_b - 2vx_c + vx_f) * _dz2)
        dux_x  = vx_c > 0.0 ? (vx_c - vx_w) : (vx_e - vx_c)
        dux_y  = vyx  > 0.0 ? (vx_c - vx_s) : (vx_n - vx_c)
        dux_z  = vzx  > 0.0 ? (vx_c - vx_f) : (vx_b - vx_c)
        Vx_new[gx, gy, gz] = vx_c + Δt * (diff_x - (vx_c * dux_x * _dx + vyx * dux_y * _dy + vzx * dux_z * _dz))
    end

    # Vy faces: gx = 2..nx+1, gy = 2..ny+2, gz = 2..nz+1 (includes the shared/wall face)
    if ix <= nx && iy <= ny + 1 && iz <= nz
        vy_c = Vy[gx, gy, gz]; 
        vy_w = Vy[gx-1, gy, gz]; vy_e = Vy[gx+1, gy, gz]
        vy_s = Vy[gx, gy-1, gz]; vy_n = Vy[gx, gy+1, gz]
        vy_f = Vy[gx, gy, gz-1]; vy_b = Vy[gx, gy, gz+1]
        vxy  = 0.25 * (Vx[gx, gy-1, gz] + Vx[gx+1, gy-1, gz] + Vx[gx, gy, gz] + Vx[gx+1, gy, gz])
        vzy  = 0.25 * (Vz[gx, gy-1, gz] + Vz[gx, gy-1, gz+1] + Vz[gx, gy, gz] + Vz[gx, gy, gz+1])

        diff_y = η * ((vy_e - 2vy_c + vy_w) * _dx2 + (vy_n - 2vy_c + vy_s) * _dy2 + (vy_b - 2vy_c + vy_f) * _dz2)
        duy_x  = vxy  > 0.0 ? (vy_c - vy_w) : (vy_e - vy_c)
        duy_y  = vy_c > 0.0 ? (vy_c - vy_s) : (vy_n - vy_c)
        duy_z  = vzy  > 0.0 ? (vy_c - vy_f) : (vy_b - vy_c)
        Vy_new[gx, gy, gz] = vy_c + Δt * (diff_y - (vxy * duy_x * _dx + vy_c * duy_y * _dy + vzy * duy_z * _dz))
    end

    # Vz faces: gx = 2..nx+1, gy = 2..ny+1, gz = 2..nz+2 (includes the shared/wall face)
    if ix <= nx && iy <= ny && iz <= nz + 1
        vz_c = Vz[gx, gy, gz]; 
        vz_w = Vz[gx-1, gy, gz]; vz_e = Vz[gx+1, gy, gz]
        vz_s = Vz[gx, gy-1, gz]; vz_n = Vz[gx, gy+1, gz]
        vz_f = Vz[gx, gy, gz-1]; vz_b = Vz[gx, gy, gz+1]
        vxz  = 0.25 * (Vx[gx, gy, gz-1] + Vx[gx+1, gy, gz-1] + Vx[gx, gy, gz] + Vx[gx+1, gy, gz])
        vyz  = 0.25 * (Vy[gx, gy, gz-1] + Vy[gx, gy+1, gz-1] + Vy[gx, gy, gz] + Vy[gx, gy+1, gz])

        diff_z = η * ((vz_e - 2vz_c + vz_w) * _dx2 + (vz_n - 2vz_c + vz_s) * _dy2 + (vz_b - 2vz_c + vz_f) * _dz2)
        duz_x  = vxz  > 0.0  ? (vz_c - vz_w) : (vz_e - vz_c)
        duz_y  = vyz > 0.0   ? (vz_c - vz_s) : (vz_n - vz_c)
        duz_z  = vz_c  > 0.0 ? (vz_c - vz_f) : (vz_b - vz_c)
        Vz_new[gx, gy, gz] = vz_c + Δt * (diff_z - (vxz * duz_x * _dx + vyz * duz_y * _dy + vz_c * duz_z * _dz))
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


# locally compute the flux
@inline function flux_1d(ω, V, P_prev, P_curr, Δt, _d)
    return ω * (V - Δt * (P_curr - P_prev) * _d)
end

# locally compute the new pressure
@inline p_new(P, α, DP, ix, iy, iz) = P[ix+1, iy+1, iz+1] - α * DP[ix+1, iy+1, iz+1]

# fuses the calculated of pressure, fluxes and the residue
@inline function fused_residue(P, P_new, DP, ωx, ωy, ωz, Vx, Vy, Vz, Pin, Pout, α, Δt, _dx, _dy, _dz, _dx_half, bnd, ix, iy, iz)
    left, right, bot, top, front, back = bnd
    nx, ny, nz = size(P, 1) - 2, size(P, 2) - 2, size(P, 3) - 2 
    gx, gy, gz = ix + 1, iy + 1, iz + 1
    p_center = p_new(P, α, DP, ix, iy, iz)
    P_new[gx, gy, gz] = p_center

    qx_0 = if left && ix == 1
        flux_1d(ωx[1, iy, iz], Vx[2, gy, gz], Pin, p_center, Δt, _dx_half)
    else
        flux_1d(ωx[ix, iy, iz], Vx[gx, gy, gz], p_new(P, α, DP, ix-1, iy, iz), p_center, Δt, _dx)
    end
    qx_1 = if right && ix == nx
        flux_1d(ωx[nx+1, iy, iz], Vx[nx+2, gy, gz], p_center, Pout, Δt, _dx_half)
    else
        flux_1d(ωx[ix+1, iy, iz], Vx[gx+1, gy, gz], p_center, p_new(P, α, DP, ix+1, iy, iz), Δt, _dx)
    end
    qy_0 = (bot && iy == 1) ? 0.0 :
        flux_1d(ωy[ix, iy, iz], Vy[gx, gy, gz], p_new(P, α, DP, ix, iy-1, iz), p_center, Δt, _dy)
    qy_1 = (top && iy == ny) ? 0.0 :
        flux_1d(ωy[ix, iy+1, iz], Vy[gx, gy+1, gz], p_center, p_new(P, α, DP, ix, iy+1, iz), Δt, _dy)
    qz0 = (front && iz == 1) ? 0.0 :
        flux_1d(ωz[ix, iy, iz], Vz[gx, gy, gz], p_new(P, α, DP, ix, iy, iz-1), p_center, Δt, _dz)
    qz1 = (back && iz == nz) ? 0.0 :
        flux_1d(ωz[ix, iy, iz+1], Vz[gx, gy, gz+1], p_center, p_new(P, α, DP, ix, iy, iz+1), Δt, _dz)
    return (qx_1 - qx_0) * _dx + (qy_1 - qy_0) * _dy + (qz1 - qz0) * _dz
end

# Regular iterations (iter % ndrel == 0): fuses RP, ZP, and DP in one pass. 
@parallel_indices (ix, iy, iz) function residual_and_step!(
    RP, ZP, DP, DP_new, QP, P, P_new, ωx, ωy, ωz, Vx, Vy, Vz, Pin, Pout, α, Δt, _dx, _dy, _dz, _dx_half, β, bnd
    )
    rp = fused_residue(P, P_new, DP, ωx, ωy, ωz, Vx, Vy, Vz, Pin, Pout, α, Δt, _dx, _dy, _dz, _dx_half, bnd, ix, iy, iz)
    zp = QP[ix, iy, iz] * rp / Δt

    RP[ix, iy, iz] = rp
    ZP[ix, iy, iz] = zp
    DP_new[ix+1, iy+1, iz+1] = DP[ix+1, iy+1, iz+1] * β + zp
    return nothing
end

# Fast regular iterations without convergence check (iter % ndrel != 0): rp and zp stay strictly in registers
@parallel_indices (ix, iy, iz) function residual_fast!(
    DP, DP_new, QP, P, P_new, ωx, ωy, ωz, Vx, Vy, Vz, Pin, Pout, α, Δt, _dx, _dy, _dz, _dx_half, β, bnd
)
    rp = fused_residue(P, P_new, DP, ωx, ωy, ωz, Vx, Vy, Vz, Pin, Pout, α, Δt, _dx, _dy, _dz, _dx_half, bnd, ix, iy, iz)
    zp = QP[ix, iy, iz] * rp / Δt
    DP_new[ix+1, iy+1, iz+1] = DP[ix+1, iy+1, iz+1] * β + zp
    return nothing
end

# Damping-update iterations (iter % ndrel == 0): also saves ZP0 = ZP_new - ZP_old in the same pass
@parallel_indices (ix, iy, iz) function residual_update_damping!(
    RP, ZP, ZP0, DP, QP, P, P_new, ωx, ωy, ωz, Vx, Vy, Vz, Pin, Pout, α, Δt, _dx, _dy, _dz, _dx_half, β, bnd
    )
    rp = fused_residue(P, P_new, DP, ωx, ωy, ωz, Vx, Vy, Vz, Pin, Pout, α, Δt, _dx, _dy, _dz, _dx_half, bnd, ix, iy, iz)
    zp_old = ZP[ix, iy, iz]
    zp_new = QP[ix, iy, iz] * rp / Δt

    RP[ix, iy, iz]  = rp
    ZP[ix, iy, iz]  = zp_new
    ZP0[ix, iy, iz] = zp_new - zp_old
    return nothing
end

@parallel_indices (ix, iy, iz) function update_dp!(DP, ZP, β)
    DP[ix+1, iy+1, iz+1] = DP[ix+1, iy+1, iz+1] * β + ZP[ix, iy, iz]
    return nothing
end

"""
    solve_pressure!(P, P_new, β, DP, DP_new, RP, ZP, ZP0, QP, ωx, ωy, ωz, Vx, Vy, Vz,
                    Pin, Pout, Δt, dx, dy, dz, nx, ny, nz, niter, nchck, ndrel, εtol, bnd, me, comm)

Solve the weighted pressure Poisson equation `Δt ∇⋅(ω∇P) = ∇⋅(ωV)` (Batty et al., 2007).
It runs a preconditioned, accelerated pseudo-transient iteration until the residual drops below `εtol`.
"""
function solve_pressure!(P, P_new, β, DP, DP_new, RP, ZP, ZP0, QP, ωx, ωy, ωz, Vx, Vy, Vz,
                         Pin, Pout, Δt, dx, dy, dz, nx, ny, nz, niter, nchck, ndrel, εtol, bnd, me, comm)
    _dx, _dy, _dz, _dx_half = 1.0 / dx, 1.0 / dy, 1.0  / dz, 2.0 / dx
    for iter in 1:niter
        α = 0.99 * (1 + β)
        if iter % ndrel == 0
            @parallel (1:nx, 1:ny, 1:nz) residual_and_step!(RP, ZP, DP, DP_new, QP, P, P_new, ωx, ωy, ωz ,Vx, Vy, Vz,
                                                            Pin, Pout, α, Δt, _dx, _dy, _dz, _dx_half, β, bnd)
            P, P_new = P_new, P
            DP, DP_new = DP_new, DP
            update_halo!(P, DP)

            @parallel (1:nx, 1:ny, 1:nz) residual_update_damping!(RP, ZP, ZP0, DP, QP, P, P_new, ωx, ωy, ωz, Vx, Vy, Vz,
                                                            Pin, Pout, α, Δt, _dx, _dy, _dz, _dx_half, β, bnd)
            P, P_new = P_new, P
            update_halo!(P)

            if iter % nchck == 0
                err = MPI.Allreduce(maximum(abs, RP), MPI.MAX, comm)
                if err < εtol
                    me == 0 && @printf("  converged in %.1f × N iterations\n", iter / nx)
                    break
                end
            end

            DPi = @view DP[2:end-1, 2:end-1, 2:end-1]       # physical cells only
            num = abs(MPI.Allreduce(AcceleratedKernels.mapreduce((a, b) -> a * b, +, DPi, ZP0), MPI.SUM, comm))
            den = MPI.Allreduce(AcceleratedKernels.mapreduce(a -> a * a, +, DPi), MPI.SUM, comm)
            γ = den > 0.0 ? (num / den) : 0.0
            β = (1 - sqrt(γ))^2

            @parallel (1:nx, 1:ny, 1:nz) update_dp!(DP, ZP, β)
            update_halo!(DP)
        else
            @parallel (1:nx, 1:ny, 1:nz) residual_fast!(DP, DP_new, QP, P, P_new, ωx, ωy, ωz, Vx, Vy, Vz,
                                                        Pin, Pout, α, Δt, _dx, _dy, _dz, _dx_half, β, bnd)
            P, P_new = P_new, P
            DP, DP_new = DP_new, DP
            update_halo!(P, DP)
        end
    end
    # the swaps above are local to this function, so return the current arrays
    return P, P_new, DP, DP_new
end


@parallel_indices (ix, iy, iz) function correct_vx!(Vx, P, ωx, Pin, Pout, Δt, _dx, _dx_half, bnd)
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

@parallel_indices (ix, iy, iz) function correct_vy!(Vy, P, ωy, Δt, _dy)
    gx, gy, gz = ix + 1, iy + 1, iz + 1
    vy_new = Vy[gx, gy, gz] - Δt * (P[gx, gy, gz] - P[gx, gy-1, gz]) * _dy
    Vy[gx, gy, gz] = ωy[ix, iy, iz] > 0 ? vy_new : 0.0
    return nothing
end

@parallel_indices (ix, iy, iz) function correct_vz!(Vz, P, ωz, Δt, _dz)
    gx, gy, gz = ix + 1, iy + 1, iz + 1
    vz_new = Vz[gx, gy, gz] - Δt * (P[gx, gy, gz] - P[gx, gy, gz-1]) * _dz
    Vz[gx, gy, gz] = ωz[ix, iy, iz] > 0 ? vz_new : 0.0
    return nothing
end

"""
    correct_velocities!(Vx, Vy, Vz, P, ωx, ωy, ωz, Pin, Pout, Δt, dx, dy, dz, nx, ny, nz, bnd)

Subtract `Δt ∇P` from the velocity so the flow is divergence free. Sets the velocity to zero on covered faces.
"""
function correct_velocities!(Vx, Vy, Vz, P, ωx, ωy, ωz, Pin, Pout, Δt, dx, dy, dz, nx, ny, nz, bnd)
    _dx, _dy, _dz, _dx_half = 1.0 / dx, 1.0 / dy, 1.0 / dz, 2.0 / dx
    @parallel (1:nx+1, 1:ny, 1:nz) correct_vx!(Vx, P, ωx, Pin, Pout, Δt, _dx, _dx_half, bnd)
    iy_lo = bnd[3] ? 2 : 1          # wall faces stay at 0 only on the global boundary
    iy_hi = bnd[4] ? ny : ny + 1
    iz_lo = bnd[5] ? 2 : 1
    iz_hi = bnd[6] ? nz : nz + 1
    @parallel (1:nx, iy_lo:iy_hi, 1:nz) correct_vy!(Vy, P, ωy, Δt, _dy)
    @parallel (1:nx, 1:ny, iz_lo:iz_hi) correct_vz!(Vz, P, ωz, Δt, _dz)
    update_halo!(Vx, Vy, Vz)
    return nothing
end
