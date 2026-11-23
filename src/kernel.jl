# kernel.jl

# TODO: Parallelise
# copy the velocities into the extended arrays and set the ghost values
function set_ghost_cells!(Vxe, Vye, Vx, Vy)
    # top and bot Walls: No slip
    # Vxe: size (nx + 3, ny + 2), interior Vx is (nx + 1, ny)
    @. Vxe[2:end-1, 2:end-1] = Vx
    @. Vxe[1, 2:end-1]       = Vxe[2, 2:end-1]
    @. Vxe[end, 2:end-1]     = Vxe[end-1, 2:end-1]
    @. Vxe[2:end-1, 1]       = -Vxe[2:end-1, 2]
    @. Vxe[2:end-1, end]     = -Vxe[2:end-1, end-1]

    # Vye: size (nx + 2, ny + 3), interior Vy is (nx, ny + 1)
    @. Vye[2:end-1, 2:end-1] = Vy
    @. Vye[1, 2:end-1]       = Vye[2, 2:end-1]
    @. Vye[end, 2:end-1]     = Vye[end-1, 2:end-1]
    @. Vye[2:end-1, 1]       = -Vye[2:end-1, 2]
    @. Vye[2:end-1, end]     = -Vye[2:end-1, end-1]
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



# @parallel function diffuse_v!(V, V_ext, Δt, η, _dx2, _dy2)
#     @all(V) = @all(V) + Δt * η * (@inn_y(@d2_xi(V_ext)) * _dx2 + @inn_x(@d2_yi(V_ext)) * _dy2)
#     return nothing
# end

# # explicit Euler step of the viscous term, use the extended arrays Vxe, Vye for the neighbours
# function diffuse_velocities!(Vx, Vy, Vxe, Vye, Δt, η, dx, dy)
#     set_ghost_cells!(Vxe, Vye, Vx, Vy)
#     _dx2, _dy2 = 1.0 / dx^2, 1.0 / dy^2
#     @parallel diffuse_v!(Vx, Vxe, Δt, η, _dx2, _dy2)
#     @parallel diffuse_v!(Vy, Vye, Δt, η, _dx2, _dy2)
#     return nothing
# end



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


# Locally calculate pressure, update fluid fluxes, then update pressure
@inline function flux_1d(ω, V, P_prev, P_curr, Δt, _d)
    return ω * (V - Δt * (P_curr - P_prev) * _d)
end

@parallel_indices (ix, iy) function step_interior!(
    P_new, P, DP, qx, qy, ωx, ωy, Vx, Vy, α, Δt, _dx, _dy
)
    p_curr = P[ix, iy] - α * DP[ix, iy]
    p_left = P[ix - 1, iy] - α * DP[ix - 1, iy]
    p_bot = P[ix, iy - 1] - α * DP[ix, iy - 1]

    P_new[ix, iy] = p_curr
    qx[ix, iy]    = flux_1d(ωx[ix, iy], Vx[ix, iy], p_left, p_curr, Δt, _dx)
    qy[ix, iy]    = flux_1d(ωy[ix, iy], Vy[ix, iy], p_bot, p_curr, Δt, _dy)
    return nothing
end

@parallel_indices (ix) function step_bottom_row!(
    P_new, P, DP, qx, qy, ωx, ωy, Vx, Vy, α, Δt, _dx, _dy
)
    p_curr = P[ix, 1] - α * DP[ix, 1]
    p_left = P[ix - 1, 1] - α * DP[ix - 1, 1]

    P_new[ix, 1] = p_curr
    qx[ix, 1]    = flux_1d(ωx[ix, 1], Vx[ix, 1], p_left, p_curr, Δt, _dx)
    return nothing
end

@parallel_indices (iy) function step_left_row!(
    P_new, P, DP, qx, qy, ωx, ωy, Vx, Vy, α, Δt, _dx, _dy
)
    p_curr = P[1, iy] - α * DP[1, iy]
    p_bot = P[1, iy - 1] - α * DP[1, iy - 1]

    P_new[1, iy] = p_curr
    qy[1, iy]    = flux_1d(ωy[1, iy], Vy[1, iy], p_bot, p_curr, Δt, _dy)
    return nothing
end

# Add the pressure from the boundary conditions
@parallel_indices (iy) function flux_inlet!(qx, ωx, Vx, P_upd, Pin, Δt, _dx_half)
    qx[1, iy] = flux_1d(ωx[1, iy], Vx[1, iy], Pin, P_upd[1, iy], Δt, _dx_half)
    return nothing
end

@parallel_indices (iy) function flux_outlet!(qx, ωx, Vx, P_upd, Pout, Δt, _dx_half)
    nx_p  = size(P_upd, 1) # nx
    nx_qx = size(qx, 1)    # nx + 1
    qx[nx_qx, iy] = flux_1d(ωx[nx_qx, iy], Vx[nx_qx, iy], P_upd[nx_p, iy], Pout, Δt, _dx_half)
    return nothing
end


# Regular iterations (iter % ndrel != 0): fuses RP, ZP, and DP in one pass
@parallel_indices (ix, iy) function residual_and_step!(
    RP, ZP, DP, QP, qx, qy, _dx, _dy, Δt, β
)
    rp = (qx[ix + 1, iy] - qx[ix, iy]) * _dx + (qy[ix, iy + 1] - qy[ix, iy]) * _dy
    zp = QP[ix, iy] * rp / Δt

    RP[ix, iy] = rp
    ZP[ix, iy] = zp
    DP[ix, iy] = DP[ix, iy] * β + zp
    return nothing
end

# Damping-update iterations (iter % ndrel == 0): also saves ZP0 = ZP_new - ZP_old in the same pass
@parallel_indices (ix, iy) function residual_update_damping!(
    RP, ZP, ZP0, QP, qx, qy, _dx, _dy, Δt
)
    rp     = (qx[ix + 1, iy] - qx[ix, iy]) * _dx + (qy[ix, iy + 1] - qy[ix, iy]) * _dy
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
function solve_pressure!(P, P_new, DP, RP, ZP, ZP0, QP, qx, qy, ωx, ωy, Vx, Vy, Pin, Pout, Δt, dx, dy, nx, niter, nchck, ndrel, εtol, β)
    _dx      = 1.0 / dx
    _dy      = 1.0 / dy
    _dx_half = 2.0 / dx
    _, ny    = size(P)
    
    for iter in 1:niter
        # update solution
        α = 0.99 * (1 + β)
        # fluid fluxes of the corrected velocity, Dirichlet pressure at the inlet and outlet

        # TODO: integrate all below up until residual into singe kernel, cutting q out entierly
        # Calculate interior fluxes and Pressure
        @parallel (2:nx, 2:ny) step_interior!( P_new, P, DP, qx, qy, ωx, ωy, Vx, Vy, α, Δt, _dx, _dy)

        # The bottom and left rows are not updated yet (as starting index from 2 above)
        # update them manually
        @parallel (2:nx) step_bottom_row!( P_new, P, DP, qx, qy, ωx, ωy, Vx, Vy, α, Δt, _dx, _dy )
        @parallel (2:ny) step_left_row!( P_new, P, DP, qx, qy, ωx, ωy, Vx, Vy, α, Δt, _dx, _dy )

        # update bottom left corner
        P_new[1,1] = P[1,1] - α * DP[1,1]
        
        # Swap old and new pressure
        P, P_new = P_new, P

        # Inlet and outlet fluxes across all y rows 1:ny
        @parallel (1:ny) flux_inlet!(qx, ωx, Vx, P, Pin, Δt, _dx_half)
        @parallel (1:ny) flux_outlet!(qx, ωx, Vx, P, Pout, Δt, _dx_half)
            
        if iter % ndrel == 0
            @parallel (1:nx, 1:ny) residual_update_damping!(
                RP, ZP, ZP0, QP, qx, qy, _dx, _dy, Δt
            )

            if iter % nchck == 0
                err = maximum(abs, RP) # or AK.mapreduce(abs, max, RP; init=0.0)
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
                RP, ZP, DP, QP, qx, qy, _dx, _dy, Δt, β
            )
            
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
        
