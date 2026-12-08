# kernel_2d.jl

@parallel_indices (i) function enforce_boundary!(V, V2, nx, ny, bnd)
    left, right, bot, top = bnd
    if i <= ny # left and right: Neumann boundary conditions
        if left
            V[1, i+1]   = V[2, i+1]     
            V2[1, i+1]   = V2[2, i+1]      
        end
        if right
            V[end, i+1] = V[end-1, i+1] 
            V2[end, i+1] = V2[end-1, i+1]
        end
    end
    if i <= nx
        if bot   
            V[i+1, 1]   = -V[i+1, 2]
            V2[i+1, 2] = 0.0
        end
        if top
            V[i+1, end] = -V[i+1, end-1]
            V2[i+1, end-1] = 0.0
        end
    end
    return nothing
end

"""
    set_boundary_cells!(Vx, Vy, nx, ny, bnd)

Set the ghost cells: zero gradient at the inlet and outlet, no-slip at the walls.
`bnd` tells which sides (left, right, bottom, top) of this rank touch the domain boundary.
"""
function set_boundary_cells!(Vx, Vy, nx, ny, bnd)
    @parallel (1:max(nx,ny)+1) enforce_boundary!(Vx, Vy, nx+1, ny+1, bnd)
    bnd[3] && (Vy[:, 2]     .= 0.0)
    bnd[4] && (Vy[:, end-1] .= 0.0)
    return nothing
end

"""
    compute_timestep(Vx, Vy, dx, dy, η, f, comm)

Return the largest stable time step. Advection, diffusion and the driving force `f` each limit it.
Diffusion and advection are done in one explicit step, so their limit uses the sum of both rates.
"""
function compute_timestep(Vx, Vy, dx, dy, η, f, comm)
    max_vx = MPI.Allreduce(AcceleratedKernels.mapreduce(abs, max, Vx), MPI.MAX, comm)
    max_vy = MPI.Allreduce(AcceleratedKernels.mapreduce(abs, max, Vy), MPI.MAX, comm)
    Δta = min(dx / max_vx, dy / max_vy) / 2.1
    Δtd = 1 / (2η * (1 / dx^2 + 1 / dy^2) + max_vx / dx + max_vy / dy) / 1.05
    Δtf = sqrt(min(dx, dy) / f) / 2.1
    return min(Δta, Δtd, Δtf)
end

# Integrated diffusion + upwind advection step:
# V** = V_n + Δt * (η * ΔV_n - (V_n ⋅ ∇) V_n)
# Note: in original version, advection acted on diffused velocity, while both are simultaneously applied here.
@parallel_indices (ix, iy) function diffuse_and_advect!(
    Vx, Vy, Vx_new, Vy_new, Δt, η, _dx, _dy, _dx2, _dy2, nx, ny
)
    gx = ix + 1
    gy = iy + 1

    # Vx faces: gx = 2..nx+2, gy = 2..ny+1 (includes the shared/outlet face)
    if ix <= nx + 1 && iy <= ny
        vx_c = Vx[gx, gy]; vx_w = Vx[gx-1, gy]; vx_e = Vx[gx+1, gy]
        vx_s = Vx[gx, gy-1]; vx_n = Vx[gx, gy+1]
        vyx  = 0.25 * (Vy[gx-1, gy] + Vy[gx, gy] + Vy[gx-1, gy+1] + Vy[gx, gy+1])

        diff_x = η * ((vx_e - 2vx_c + vx_w) * _dx2 + (vx_n - 2vx_c + vx_s) * _dy2)
        dux_x  = vx_c > 0.0 ? (vx_c - vx_w) : (vx_e - vx_c)
        dux_y  = vyx  > 0.0 ? (vx_c - vx_s) : (vx_n - vx_c)
        Vx_new[gx, gy] = vx_c + Δt * (diff_x - (vx_c * dux_x * _dx + vyx * dux_y * _dy))
    end

    # Vy faces: gx = 2..nx+1, gy = 2..ny+2 (includes the shared/wall face)
    if ix <= nx && iy <= ny + 1
        vy_c = Vy[gx, gy]; vy_w = Vy[gx-1, gy]; vy_e = Vy[gx+1, gy]
        vy_s = Vy[gx, gy-1]; vy_n = Vy[gx, gy+1]
        vxy  = 0.25 * (Vx[gx, gy-1] + Vx[gx+1, gy-1] + Vx[gx, gy] + Vx[gx+1, gy])

        diff_y = η * ((vy_e - 2vy_c + vy_w) * _dx2 + (vy_n - 2vy_c + vy_s) * _dy2)
        duy_x  = vxy  > 0.0 ? (vy_c - vy_w) : (vy_e - vy_c)
        duy_y  = vy_c > 0.0 ? (vy_c - vy_s) : (vy_n - vy_c)
        Vy_new[gx, gy] = vy_c + Δt * (diff_y - (vxy * duy_x * _dx + vy_c * duy_y * _dy))
    end
    return nothing
end

"""
    diffuse_and_advect_velocities!(Vx, Vy, Vx_new, Vy_new, Δt, η, dx, dy, nx, ny, bnd)

Do one explicit diffusion and upwind advection step and write the result to `Vx_new` and `Vy_new`.
"""
function diffuse_and_advect_velocities!(Vx, Vy, Vx_new, Vy_new, Δt, η, dx, dy, nx, ny, bnd)
    set_boundary_cells!(Vx, Vy, nx, ny, bnd)
    _dx, _dy   = 1.0 / dx, 1.0 / dy
    _dx2, _dy2 = 1.0 / dx^2, 1.0 / dy^2

    @parallel (1:nx+1, 1:ny+1) diffuse_and_advect!(
        Vx, Vy, Vx_new, Vy_new, Δt, η, _dx, _dy, _dx2, _dy2, nx, ny
    )
    bnd[3] && (Vy_new[:,2] .= 0.0)
    bnd[4] && (Vy_new[:,end-1] .= 0.0)
    return nothing
end

# divergence of ωV, the velocity part of the residual, constant during the pressure solve
@parallel_indices (ix, iy) function divergence!(θ, ωx, ωy, Vx, Vy, _dx, _dy)
    gx, gy = ix + 1, iy + 1
    θ[ix, iy] = (ωx[ix+1, iy] * Vx[gx+1, gy] - ωx[ix, iy] * Vx[gx, gy]) * _dx +
                (ωy[ix, iy+1] * Vy[gx, gy+1] - ωy[ix, iy] * Vy[gx, gy]) * _dy
    return nothing
end

# locally compute the pressure part of the flux
@inline function pflux_1d(ω, P_prev, P_curr, _d)
    return ω * (P_curr - P_prev) * _d
end

# fuses the calculation of fluxes, the residue and the preconditioner, branch free (wall fluxes vanish with ωy = 0)
@inline function residual(P, θ, ωx, ωy, Pin, Pout, Δt, _dx, _dy, _dx_half, bnd, ix, iy)
    nx = size(P, 1) - 2
    gx, gy = ix + 1, iy + 1
    pc = P[gx, gy]
    ωx_0, ωx_1, ωy_0, ωy_1 = ωx[ix, iy], ωx[ix+1, iy], ωy[ix, iy], ωy[ix, iy+1]
    at_in, at_out = bnd[1] & (ix == 1), bnd[2] & (ix == nx)
    gx_0 = pflux_1d(ωx_0, ifelse(at_in, Pin, P[gx-1, gy]), pc, ifelse(at_in, _dx_half, _dx))
    gx_1 = pflux_1d(ωx_1, pc, ifelse(at_out, Pout, P[gx+1, gy]), ifelse(at_out, _dx_half, _dx))
    gy_0 = pflux_1d(ωy_0, P[gx, gy-1], pc, _dy)
    gy_1 = pflux_1d(ωy_1, pc, P[gx, gy+1], _dy)
    rp = θ[ix, iy] - Δt * ((gx_1 - gx_0) * _dx + (gy_1 - gy_0) * _dy)
    # preconditioner: 2 / Gershgorin row sum of the weighted Poisson operator, zero in covered cells
    s  = (ωx_0 + ωx_1) * _dx * _dx + (ωy_0 + ωy_1) * _dy * _dy
    qp = ifelse(s > 0.0, inv(s), 0.0)
    return rp, qp
end

# Damping-update iterations (iter % ndrel == 0): fuses RP, ZP, DP and the pressure step in one pass.
@parallel_indices (ix, iy) function residual_and_step!(
    RP, ZP, DP, DP_new, P, P_new, θ, ωx, ωy, Pin, Pout, α, Δt, _Δt, _dx, _dy, _dx_half, β, bnd
    )
    dp_old = DP[ix+1, iy+1]     # load before the residual, so the division does not delay it
    rp, qp = residual(P, θ, ωx, ωy, Pin, Pout, Δt, _dx, _dy, _dx_half, bnd, ix, iy)
    zp = qp * rp * _Δt
    dp = dp_old * β + zp
    RP[ix, iy] = rp
    ZP[ix, iy] = zp
    DP_new[ix+1, iy+1] = dp
    P_new[ix+1, iy+1]  = P[ix+1, iy+1] - α * dp
    return nothing
end

# Fast regular iterations without convergence check (iter % ndrel != 0): rp and zp stay strictly in registers
@parallel_indices (ix, iy) function residual_fast!(
    DP, DP_new, P, P_new, θ, ωx, ωy, Pin, Pout, α, Δt, _Δt, _dx, _dy, _dx_half, β, bnd
)
    dp_old = DP[ix+1, iy+1]     # load before the residual, so the division does not delay it
    rp, qp = residual(P, θ, ωx, ωy, Pin, Pout, Δt, _dx, _dy, _dx_half, bnd, ix, iy)
    dp = dp_old * β + qp * rp * _Δt
    DP_new[ix+1, iy+1] = dp
    P_new[ix+1, iy+1]  = P[ix+1, iy+1] - α * dp
    return nothing
end

# Damping-update iterations (iter % ndrel == 0): also saves ZP0 = ZP_new - ZP_old in the same pass
@parallel_indices (ix, iy) function residual_update_damping!(
    RP, ZP, ZP0, P, θ, ωx, ωy, Pin, Pout, Δt, _Δt, _dx, _dy, _dx_half, bnd
    )
    zp_old = ZP[ix, iy]         # load before the residual, so the division does not delay it
    rp, qp = residual(P, θ, ωx, ωy, Pin, Pout, Δt, _dx, _dy, _dx_half, bnd, ix, iy)
    zp_new = qp * rp * _Δt
    RP[ix, iy]  = rp
    ZP[ix, iy]  = zp_new
    ZP0[ix, iy] = zp_new - zp_old
    return nothing
end

# update DP with the new damping and step the pressure
@parallel_indices (ix, iy) function update_dp!(P, DP, ZP, α, β)
    dp = DP[ix+1, iy+1] * β + ZP[ix, iy]
    DP[ix+1, iy+1] = dp
    P[ix+1, iy+1]  = P[ix+1, iy+1] - α * dp
    return nothing
end

# shift the pressure along DP
@parallel_indices (ix, iy) function shift_pressure!(P, DP, a)
    P[ix+1, iy+1] = P[ix+1, iy+1] + a * DP[ix+1, iy+1]
    return nothing
end

# Helper macro, hide communication by preprocessing a piece of width block if hide is true,
# or don't hide if it's false
macro maybe_hide_communication(hide, bw, block)
    esc(:($hide ? (@hide_communication $bw $block) : $block))
end

"""
    solve_pressure!(P, P_new, β, DP, DP_new, RP, ZP, ZP0, ωx, ωy, Vx, Vy, θ,
                    Pin, Pout, Δt, dx, dy, nx, ny, niter, nchck, ndrel, εtol, bnd, me, comm;
                    hide_comm=false, b_width=(16, 4))

Solve the weighted pressure Poisson equation `Δt ∇⋅(ω∇P) = ∇⋅(ωV)` (Batty et al., 2007).
It runs a preconditioned, accelerated pseudo-transient iteration until the residual drops below `εtol`.
`θ` (`nx × ny`) is work space for `∇⋅(ωV)`.
"""
function solve_pressure!(P, P_new, β, DP, DP_new, RP, ZP, ZP0, ωx, ωy, Vx, Vy, θ,
                         Pin, Pout, Δt, dx, dy, nx, ny, niter, nchck, ndrel, εtol, bnd, me, comm;
                         hide_comm=false, b_width=(16, 4))
    _dx, _dy, _dx_half, _Δt = 1.0 / dx, 1.0 / dy, 2.0 / dx, 1.0 / Δt
    rng = (1:nx, 1:ny, 1:1)   # 3D ranges, as required by @hide_communication
    @parallel (1:nx, 1:ny) divergence!(θ, ωx, ωy, Vx, Vy, _dx, _dy)
    # iterate on the stepped pressure P - α DP, so only P needs halo updates
    α = 0.99 * (1 + β)
    @parallel (1:nx, 1:ny) shift_pressure!(P, DP, -α)
    update_halo!(P)
    converged = false
    for iter in 1:niter
        if iter % ndrel == 0
            @maybe_hide_communication hide_comm b_width begin
                @parallel rng residual_and_step!(RP, ZP, DP, DP_new, P, P_new, θ, ωx, ωy,
                                                 Pin, Pout, α, Δt, _Δt, _dx, _dy, _dx_half, β, bnd)
                update_halo!(P_new)
            end
            P, P_new = P_new, P
            DP, DP_new = DP_new, DP

            @parallel (1:nx, 1:ny) residual_update_damping!(RP, ZP, ZP0, P, θ, ωx, ωy,
                                                            Pin, Pout, Δt, _Δt, _dx, _dy, _dx_half, bnd)

            if iter % nchck == 0
                err = MPI.Allreduce(maximum(abs, RP), MPI.MAX, comm)
                if err < εtol
                    me == 0 && @printf("  converged in %.1f × N iterations\n", iter / nx)
                    converged = true    # P is not stepped yet
                    break
                end
            end

            DPi = @view DP[2:end-1, 2:end-1]       # physical cells only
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
                @parallel rng residual_fast!(DP, DP_new, P, P_new, θ, ωx, ωy,
                                             Pin, Pout, α, Δt, _Δt, _dx, _dy, _dx_half, β, bnd)
                update_halo!(P_new)
            end
            P, P_new = P_new, P
            DP, DP_new = DP_new, DP
        end
    end
    if !converged   # undo the last pressure step
        @parallel (1:nx, 1:ny) shift_pressure!(P, DP, α)
        update_halo!(P)
    end
    # the swaps above are local to this function, so return the current arrays
    return P, P_new, DP, DP_new
end


@inline function correct_vx!(Vx, P, ωx, Pin, Pout, Δt, _dx, _dx_half, bnd, ix, iy)
    nx = size(P, 1) - 2
    gx, gy = ix + 1, iy + 1
    vx_new = if bnd[1] && ix == 1
        Vx[gx, gy] - Δt * (P[2, gy] - Pin) * _dx_half
    elseif bnd[2] && ix == nx + 1
        Vx[gx, gy] - Δt * (Pout - P[nx+1, gy]) * _dx_half
    else
        Vx[gx, gy] - Δt * (P[gx, gy] - P[gx-1, gy]) * _dx
    end
    Vx[gx, gy] = ωx[ix, iy] > 0 ? vx_new : 0.0
    return nothing
end

@inline function correct_vy!(Vy, P, ωy, Δt, _dy, ix, iy)
    gx, gy = ix + 1, iy + 1
    vy_new = Vy[gx, gy] - Δt * (P[gx, gy] - P[gx, gy-1]) * _dy
    Vy[gx, gy] = ωy[ix, iy] > 0 ? vy_new : 0.0
    return nothing
end

@parallel_indices (ix, iy) function correct_v!(Vx, Vy, P, ωx, ωy, Pin, Pout, Δt, _dx, _dy, _dx_half, bnd)
    nx, ny = size(P, 1) - 2, size(P, 2) - 2
    if ix <= nx + 1 && iy <= ny
        correct_vx!(Vx, P, ωx, Pin, Pout, Δt, _dx, _dx_half, bnd, ix, iy)
    end
    # wall faces stay at 0 only on the global boundary
    if ix <= nx && !(bnd[3] && iy == 1) && !(bnd[4] && iy == ny + 1)
        correct_vy!(Vy, P, ωy, Δt, _dy, ix, iy)
    end
    return nothing
end

"""
    correct_velocities!(Vx, Vy, P, ωx, ωy, Pin, Pout, Δt, dx, dy, nx, ny, bnd; hide_comm=false, b_width=(16, 4))

Subtract `Δt ∇P` from the velocity so the flow is divergence free. Sets the velocity to zero on covered faces.
With `hide_comm`, the halo update overlaps with the computation of the inner faces.
"""
function correct_velocities!(Vx, Vy, P, ωx, ωy, Pin, Pout, Δt, dx, dy, nx, ny, bnd; hide_comm=false, b_width=(16, 4))
    _dx, _dy, _dx_half = 1.0 / dx, 1.0 / dy, 2.0 / dx
    rng = (1:nx+1, 1:ny+1, 1:1)
    @maybe_hide_communication hide_comm b_width begin
        @parallel rng correct_v!(Vx, Vy, P, ωx, ωy, Pin, Pout, Δt, _dx, _dy, _dx_half, bnd)
        update_halo!(Vx, Vy)
    end
    return nothing
end
