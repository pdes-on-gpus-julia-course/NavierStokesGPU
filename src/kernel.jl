# kernel.jl

@parallel_indices (ix, iy) function copy_to_ext!(V_ext, V)
    V_ext[ix + 1, iy + 1] = V[ix, iy]
    return nothing
end

# left and right: Neumann boundary conditions
@parallel_indices (iy) function ghost_lr_ext!(V_ext, V)
    nx_ext = size(V_ext, 1)
    V_ext[1, iy + 1]      = V[1, iy]
    V_ext[nx_ext, iy + 1] = V[end, iy]
    return nothing
end

# top and bot Walls: No slip
@parallel_indices (ix) function ghost_tb_noslip!(V_ext, V)
    ny_ext = size(V_ext, 2)
    V_ext[ix + 1, 1]      = -V[ix, 1]
    V_ext[ix + 1, ny_ext] = -V[ix, end]
    return nothing
end

# copy the velocities into the extended arrays and set the ghost values
function set_ghost_cells!(Vxe, Vye, Vx, Vy)
    nx_vx, ny_vx = size(Vx)
    nx_vy, ny_vy = size(Vy)

    @parallel (1:nx_vx, 1:ny_vx) copy_to_ext!(Vxe, Vx)
    @parallel (1:ny_vx)          ghost_lr_ext!(Vxe, Vx)
    @parallel (1:nx_vx)          ghost_tb_noslip!(Vxe, Vx)

    @parallel (1:nx_vy, 1:ny_vy) copy_to_ext!(Vye, Vy)
    @parallel (1:ny_vy)          ghost_lr_ext!(Vye, Vy)
    @parallel (1:nx_vy)          ghost_tb_noslip!(Vye, Vy)
    return nothing
end

# time step: limited by advection, diffusion, and acceleration limits
function compute_timestep(Vx, Vy, dx, dy, η, f)
    max_vx = AcceleratedKernels.mapreduce(abs, max, Vx)
    max_vy = AcceleratedKernels.mapreduce(abs, max, Vy)
    Δta = min(dx / max_vx, dy / max_vy) / 2.1
    Δtd = min(dx, dy)^2 / η / 4.1
    Δtf = sqrt(min(dx, dy) / f) / 2.1
    return min(Δta, Δtd, Δtf)
end

# velocity diffusion step
# perform 𝑽* = 𝑽_n + Δ𝑡*𝜂*Δ𝑽_𝑛
@parallel_indices (ix, iy) function diffuse_v!(V, V_ext, Δt, η, _dx2, _dy2)
    gx = ix + 1
    gy = iy + 1
    d2x = (V_ext[gx + 1, gy] - 2.0 * V_ext[gx, gy] + V_ext[gx - 1, gy]) * _dx2
    d2y = (V_ext[gx, gy + 1] - 2.0 * V_ext[gx, gy] + V_ext[gx, gy - 1]) * _dy2
    V[ix, iy] = V[ix, iy] + Δt * η * (d2x + d2y)
    return nothing
end

# explicit Euler step of the viscous term, use the extended arrays Vxe, Vye for the neighbours
function diffuse_velocities!(Vx, Vy, Vxe, Vye, Δt, η, dx, dy)
    set_ghost_cells!(Vxe, Vye, Vx, Vy)
    _dx2, _dy2 = 1.0 / dx^2, 1.0 / dy^2
    @parallel (1:size(Vx, 1), 1:size(Vx, 2)) diffuse_v!(Vx, Vxe, Δt, η, _dx2, _dy2)
    @parallel (1:size(Vy, 1), 1:size(Vy, 2)) diffuse_v!(Vy, Vye, Δt, η, _dx2, _dy2)
    return nothing
end

@parallel_indices (ix, iy) function advect_upwind!(V_target, V_ext, Vx_adv, Vy_adv, Δt, _dx, _dy)
    gx = ix + 1
    gy = iy + 1
    # non-conservative form (V⋅∇)V, select the one-sided difference with max(V, 0) and min(V, 0)
    V_target[ix, iy] = V_ext[gx, gy] - Δt * (
        (max(Vx_adv[ix, iy], 0.0) * (V_ext[gx, gy]     - V_ext[gx - 1, gy]) +
         min(Vx_adv[ix, iy], 0.0) * (V_ext[gx + 1, gy] - V_ext[gx, gy])) * _dx +
        (max(Vy_adv[ix, iy], 0.0) * (V_ext[gx, gy]     - V_ext[gx, gy - 1]) +
         min(Vy_adv[ix, iy], 0.0) * (V_ext[gx, gy + 1] - V_ext[gx, gy])) * _dy
    )
    return nothing
end

# Perform interpolation on the staggered grid
@parallel_indices (ix, iy) function interp_corners!(dst, src)
    dst[ix, iy] = 0.25 * (src[ix, iy] + src[ix + 1, iy] + src[ix, iy + 1] + src[ix + 1, iy + 1])
    return nothing
end

# velocity advection, first order upwind
function advect_velocities!(Vx, Vy, Vxe, Vye, Vyx, Vxy, Δt, dx, dy)
    set_ghost_cells!(Vxe, Vye, Vx, Vy)
    _dx, _dy = 1.0 / dx, 1.0 / dy
    nx_vy, ny_vy = size(Vy)

    @parallel (1:size(Vyx, 1), 1:size(Vyx, 2)) interp_corners!(Vyx, Vye)
    @parallel (1:size(Vxy, 1), 1:size(Vxy, 2)) interp_corners!(Vxy, Vxe)

    # Vx: 
    @parallel (1:size(Vx, 1), 1:size(Vx, 2)) advect_upwind!(Vx, Vxe, Vx, Vyx, Δt, _dx, _dy)

    # Vy:
    @parallel (1:size(Vy, 1), 1:size(Vy, 2)) advect_upwind!(Vy, Vye, Vxy, Vy, Δt, _dx, _dy)
    return nothing
end


# Locally calculate pressure, update fluid fluxes, then update pressure and residual
# Inline functions are used here to match the intuitive flux formulation,
# but fluxes do not have to be physically allocated and do not correspond to
# memory accesses.
@inline function flux_1d(ω, V, P_prev, P_curr, Δt, _d)
    return ω * (V - Δt * (P_curr - P_prev) * _d)
end

# locally compute the new pressure
@inline function p_new(P, α, DP, ix, iy)
    return P[ix, iy] - α * DP[ix, iy]
end

# fuses the calculated of pressure, fluxes and the residue
@inline function fused_residue(
    P, P_new, DP, ωx, ωy, Vx, Vy, Pin, Pout, α, Δt, _dx, _dy, _dx_half, ix, iy
)
    nx, ny = size(P)
    p_center = p_new(P, α, DP, ix, iy)

    # Write update pressure value at the index where centred
    P_new[ix, iy] = p_center

    qx_0 = if ix == 1
        flux_1d(ωx[1, iy], Vx[1, iy], Pin, p_center, Δt, _dx_half) # Pressure forced by boundary condition
    else
        p_left = p_new(P, α, DP, ix - 1, iy)
        flux_1d(ωx[ix, iy], Vx[ix, iy], p_left, p_center, Δt, _dx)
    end

    qx_1 = if ix == nx
        flux_1d(ωx[nx + 1, iy], Vx[nx + 1, iy], p_center, Pout, Δt, _dx_half)  # Pressure forced by boundary condition
    else
        p_right = p_new(P, α, DP, ix + 1, iy)
        flux_1d(ωx[ix + 1, iy], Vx[ix + 1, iy], p_center, p_right, Δt, _dx)
    end

    qy_0 = if iy == 1
        0.0 # no flux through wall
    else
        p_bot = p_new(P, α, DP, ix, iy - 1)
        flux_1d(ωy[ix, iy], Vy[ix, iy], p_bot, p_center, Δt, _dy)
    end

    qy_1 = if iy == ny
        0.0 # no flux through wall
    else
        p_top = p_new(P, α, DP, ix, iy + 1)
        flux_1d(ωy[ix, iy + 1], Vy[ix, iy + 1], p_center, p_top, Δt, _dy)
    end

    #residue
    rp = (qx_1 - qx_0) * _dx + (qy_1 - qy_0) * _dy
    return rp
end

# Regular iterations (iter % ndrel != 0): fuses RP, ZP, and DP in one pass
@parallel_indices (ix, iy) function residual_and_step!(
    RP, ZP, DP, DP_new, QP, P, P_new, ωx, ωy, Vx, Vy, Pin, Pout, α, Δt, _dx, _dy, _dx_half, β
    )
    rp = fused_residue(P, P_new, DP, ωx, ωy, Vx, Vy, Pin, Pout, α, Δt, _dx, _dy, _dx_half, ix, iy)
    zp = QP[ix, iy] * rp / Δt

    RP[ix, iy] = rp
    ZP[ix, iy] = zp
    DP_new[ix, iy] = DP[ix, iy] * β + zp
    return nothing
end

# Damping-update iterations (iter % ndrel == 0): also saves ZP0 = ZP_new - ZP_old in the same pass
@parallel_indices (ix, iy) function residual_update_damping!(
    RP, ZP, ZP0, DP, QP, P, P_new, ωx, ωy, Vx, Vy, Pin, Pout, α, Δt, _dx, _dy, _dx_half, β
    )
    rp = fused_residue(P, P_new, DP, ωx, ωy, Vx, Vy, Pin, Pout, α, Δt, _dx, _dy, _dx_half, ix, iy)
    zp_old = ZP[ix, iy]
    zp_new = QP[ix, iy] * rp / Δt

    RP[ix, iy]  = rp
    ZP[ix, iy]  = zp_new
    ZP0[ix, iy] = zp_new - zp_old
    return nothing
end

@parallel_indices (ix, iy) function update_dp!(DP, ZP, β)
    DP[ix, iy] = DP[ix, iy] * β + ZP[ix, iy]
    return nothing
end

# pressure Poisson equation, variational immersed boundary (Batty et al., 2007)
# Δ𝑡*Δ𝑃_{𝑛+1} = ∇⋅𝑽**
# solved iteratively
function solve_pressure!(P, P_new, β, DP, DP_new, RP, ZP, ZP0, QP, ωx, ωy, Vx, Vy, Pin, Pout, Δt, dx, dy, nx, ny, niter, nchck, ndrel, εtol)
    _dx      = 1.0 / dx
    _dy      = 1.0 / dy
    _dx_half = 2.0 / dx
    
    for iter in 1:niter
        # update solution
        α = 0.99 * (1 + β)
        # fluid fluxes of the corrected velocity, Dirichlet pressure at the inlet and outlet

        # call different functions depending if the damping factor β is updated or not
        if iter % ndrel == 0
            @parallel (1:nx, 1:ny) residual_update_damping!(
                RP, ZP, ZP0, DP, QP, P, P_new, ωx, ωy, Vx, Vy, Pin, Pout, α, Δt, _dx, _dy, _dx_half, β
            )
            # Swap old and new pressure
            P, P_new = P_new, P

            if iter % nchck == 0
                err = maximum(abs, RP)
                if err < εtol
                    @printf("  converged in %.1f × N iterations\n", iter / nx)
                    break
                end
            end

            num = abs(AcceleratedKernels.mapreduce((a, b) -> a * b, +, DP, ZP0))
            den = AcceleratedKernels.mapreduce(a -> a * a, +, DP)
            γ   = den > 0.0 ? (num / den) : 0.0
            β   = (1 - sqrt(γ))^2

            @parallel (1:nx, 1:ny) update_dp!(DP, ZP, β)
        else
            @parallel (1:nx, 1:ny) residual_and_step!(
                RP, ZP, DP, DP_new, QP, P, P_new, ωx, ωy, Vx, Vy, Pin, Pout, α, Δt, _dx, _dy, _dx_half, β
            )
            # Swap old and new pressure and DP
            P, P_new = P_new, P
            DP, DP_new = DP_new, DP
            
            if iter % nchck == 0
                err = maximum(abs, RP)
                if err < εtol
                    @printf("  converged in %.1f × N iterations\n", iter / nx)
                    break
                end
            end
        end
    end
end

@parallel_indices (ix, iy) function correct_vx!(Vx, P, ωx, Pin, Pout, Δt, _dx, _dx_half)
    nx_p  = size(P, 1)  # nx
    nx_vx = size(Vx, 1) # nx + 1

    vx_new = if ix == 1  # boundary
        Vx[1, iy] - Δt * (P[1, iy] - Pin) * _dx_half
    elseif ix == nx_vx # boundary
        Vx[nx_vx, iy] - Δt * (Pout - P[nx_p, iy]) * _dx_half
    else
        Vx[ix, iy] - Δt * (P[ix, iy] - P[ix - 1, iy]) * _dx
    end

    #zero velocity inside the cylinder
    Vx[ix, iy] = ωx[ix, iy] > 0 ? vx_new : 0.0;
    return nothing
end

@parallel_indices (ix, iy) function correct_vy!(Vy, P, ωy, Δt, _dy)
    ny_p  = size(P, 2)  # ny
    ny_vy = size(Vy, 2) # ny + 1

    vy_new = Vy[ix, iy] - Δt * (P[ix, iy] - P[ix, iy - 1]) * _dy

    #zero velocity inside the cylinder
    Vy[ix, iy] = ωy[ix, iy] > 0 ? vy_new : 0.0;
    return nothing
end

# velocity correction step
# 𝑽_{𝑛+1} = 𝑽** − Δ𝑡 * ∇𝑃_{𝑛+1}
function correct_velocities!(Vx, Vy, P, ωx, ωy, Pin, Pout, Δt, dx, dy)
    _dx      = 1.0 / dx
    _dy      = 1.0 / dy
    _dx_half = 2.0 / dx

    nx_vx, ny_vx = size(Vx)
    nx_vy, ny_vy = size(Vy)

    @parallel (1:nx_vx, 1:ny_vx) correct_vx!(Vx, P, ωx, Pin, Pout, Δt, _dx, _dx_half)
    @parallel (1:nx_vy, 2:ny_vy-1) correct_vy!(Vy, P, ωy, Δt, _dy)
    return nothing
end
        
