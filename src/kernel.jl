# kernel.jl

@parallel_indices (i) function enforce_boundary!(V, V2, nx, ny)
    if(i<=ny)
        # left and right: Neumann boundary conditions
        V[1, i+1]   = V[2, i+1]
        V[end, i+1] = V[end-1, i+1]
        V2[1, i+1]   = V2[2, i+1]
        V2[end, i+1] = V2[end-1, i+1]
    end
    if(i<=nx)
        # top and bot Walls: No slip
        V[i+1, 1]   = -V[i+1, 2]
        V[i+1, end] = -V[i+1, end-1]
        
        V2[i+1, 1]   = -V2[i+1, 2]
        V2[i+1, end] = -V2[i+1, end-1]
    end
    return nothing
end

# enforce boundary conditions on the grid
function set_boundary_cells!(Vx, Vy, nx, ny)
    @parallel (1:max(nx,ny)+1)        enforce_boundary!(Vx, Vy, nx+1, ny+1)   
    Vy[:,2] .= 0.0
    Vy[:,end-1] .= 0.0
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

# Integrated diffusion + upwind advection step:
# V** = V_n + Δt * (η * ΔV_n - (V_n ⋅ ∇) V_n)
# Note: in original version, advection acted on diffused velocity, while both are simultaneously applied here.
@parallel_indices (ix, iy) function diffuse_and_advect!(
    Vx, Vy, Vx_new, Vy_new, Δt, η, _dx, _dy, _dx2, _dy2, nx, ny
)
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

        # Diffusion using the 5-point stencil already in registers
        diff_x = η * ((vx_e - 2.0 * vx_c + vx_w) * _dx2 + (vx_n - 2.0 * vx_c + vx_s) * _dy2)
        diff_y = η * ((vy_e - 2.0 * vy_c + vy_w) * _dx2 + (vy_n - 2.0 * vy_c + vy_s) * _dy2)

        # Staggered velocity interpolation
        vyx = 0.25 * (vy_c + vy_e + vy_n + Vy[gx + 1, gy + 1])
        vxy = 0.25 * (vx_c + vx_e + vx_n + Vx[gx + 1, gy + 1])

        # First-order upwind advection: (V ⋅ ∇)V
        dux_x = vx_c > 0.0 ? (vx_c - vx_w) : (vx_e - vx_c)
        dux_y = vyx  > 0.0 ? (vx_c - vx_s) : (vx_n - vx_c)
        adv_x = vx_c * dux_x * _dx + vyx * dux_y * _dy

        duy_x = vxy  > 0.0 ? (vy_c - vy_w) : (vy_e - vy_c)
        duy_y = vy_c > 0.0 ? (vy_c - vy_s) : (vy_n - vy_c)
        adv_y = vxy * duy_x * _dx + vy_c * duy_y * _dy

        Vx_new[gx, gy] = vx_c + Δt * (diff_x - adv_x)
        Vy_new[gx, gy] = vy_c + Δt * (diff_y - adv_y)

    elseif iy <= ny # last column of Vx (ix == nx + 1)
        vx_c = Vx[gx, gy]
        vx_w = Vx[gx - 1, gy]
        vx_e = Vx[gx + 1, gy]
        vx_s = Vx[gx, gy - 1]
        vx_n = Vx[gx, gy + 1]

        vy_c = Vy[gx, gy]
        vy_n = Vy[gx, gy + 1]

        diff_x = η * ((vx_e - 2.0 * vx_c + vx_w) * _dx2 + (vx_n - 2.0 * vx_c + vx_s) * _dy2)

        vyx   = 0.5 * (vy_c + vy_n)
        dux_x = vx_c > 0.0 ? (vx_c - vx_w) : (vx_e - vx_c)
        dux_y = vyx  > 0.0 ? (vx_c - vx_s) : (vx_n - vx_c)
        adv_x = vx_c * dux_x * _dx + vyx * dux_y * _dy

        Vx_new[gx, gy] = vx_c + Δt * (diff_x - adv_x)

    elseif ix <= nx # last row of Vy (iy == ny + 1)
        vx_c = Vx[gx, gy]
        vx_e = Vx[gx + 1, gy]

        vy_c = Vy[gx, gy]
        vy_w = Vy[gx - 1, gy]
        vy_e = Vy[gx + 1, gy]
        vy_s = Vy[gx, gy - 1]
        vy_n = Vy[gx, gy + 1]

        diff_y = η * ((vy_e - 2.0 * vy_c + vy_w) * _dx2 + (vy_n - 2.0 * vy_c + vy_s) * _dy2)

        vxy   = 0.5 * (vx_c + vx_e)
        duy_x = vxy  > 0.0 ? (vy_c - vy_w) : (vy_e - vy_c)
        duy_y = vy_c > 0.0 ? (vy_c - vy_s) : (vy_n - vy_c)
        adv_y = vxy * duy_x * _dx + vy_c * duy_y * _dy

        Vy_new[gx, gy] = vy_c + Δt * (diff_y - adv_y)
    end

    return nothing
end

function diffuse_and_advect_velocities!(Vx, Vy, Vx_new, Vy_new, Δt, η, dx, dy, nx, ny)
    set_boundary_cells!(Vx, Vy, nx, ny)
    _dx, _dy   = 1.0 / dx, 1.0 / dy
    _dx2, _dy2 = 1.0 / dx^2, 1.0 / dy^2

    @parallel (1:nx+1, 1:ny+1) diffuse_and_advect!(
        Vx, Vy, Vx_new, Vy_new, Δt, η, _dx, _dy, _dx2, _dy2, nx, ny
    )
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
    gx = ix + 1
    gy = iy + 1
    p_center = p_new(P, α, DP, ix, iy)

    # Write update pressure value at the index where centred
    P_new[ix, iy] = p_center

    qx_0 = if ix == 1
        flux_1d(ωx[1, iy], Vx[2, gy], Pin, p_center, Δt, _dx_half) # Pressure forced by boundary condition
    else
        p_left = p_new(P, α, DP, ix - 1, iy)
        flux_1d(ωx[ix, iy], Vx[gx, gy], p_left, p_center, Δt, _dx)
    end

    qx_1 = if ix == nx
        flux_1d(ωx[nx + 1, iy], Vx[nx + 2, gy], p_center, Pout, Δt, _dx_half)  # Pressure forced by boundary condition
    else
        p_right = p_new(P, α, DP, ix + 1, iy)
        flux_1d(ωx[ix + 1, iy], Vx[gx + 1, gy], p_center, p_right, Δt, _dx)
    end

    qy_0 = if iy == 1
        0.0 # no flux through wall
    else
        p_bot = p_new(P, α, DP, ix, iy - 1)
        flux_1d(ωy[ix, iy], Vy[gx, gy], p_bot, p_center, Δt, _dy)
    end

    qy_1 = if iy == ny
        0.0 # no flux through wall
    else
        p_top = p_new(P, α, DP, ix, iy + 1)
        flux_1d(ωy[ix, iy + 1], Vy[gx, gy + 1], p_center, p_top, Δt, _dy)
    end

    #residue
    rp = (qx_1 - qx_0) * _dx + (qy_1 - qy_0) * _dy
    return rp
end

# Regular iterations (iter % ndrel != 0): fuses RP, ZP, and DP in one pass. 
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

# Fast regular iterations without convergence check (iter % ndrel != 0): rp and zp stay strictly in registers
@parallel_indices (ix, iy) function residual_fast!(
    DP, DP_new, QP, P, P_new, ωx, ωy, Vx, Vy, Pin, Pout, α, Δt, _dx, _dy, _dx_half, β
)
    rp = fused_residue(P, P_new, DP, ωx, ωy, Vx, Vy, Pin, Pout, α, Δt, _dx, _dy, _dx_half, ix, iy)
    zp = QP[ix, iy] * rp / Δt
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
            # as ZP_old was never calculated, a double iteration is necessary here, first update ZP
            @parallel (1:nx, 1:ny) residual_and_step!(
                RP, ZP, DP, DP_new, QP, P, P_new, ωx, ωy, Vx, Vy, Pin, Pout, α, Δt, _dx, _dy, _dx_half, β
            )
            # Swap old and new pressure and DP
            P, P_new = P_new, P
            DP, DP_new = DP_new, DP

            # Now run the second iteration, and prepare for update of damping factor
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
            @parallel (1:nx, 1:ny) residual_fast!(DP, DP_new, QP, P, P_new, ωx, ωy, Vx, Vy, Pin, Pout, α, Δt, _dx, _dy, _dx_half, β)
            # Swap old and new pressure and DP
            P, P_new = P_new, P
            DP, DP_new = DP_new, DP

            # No check for convergence in normal iteration
        end
    end
end

@parallel_indices (ix, iy) function correct_vx!(Vx, P, ωx, Pin, Pout, Δt, _dx, _dx_half)
    nx_p  = size(P, 1)  # nx
    nx_vx = size(Vx, 1) # nx + 1

    gx = ix + 1
    gy = iy + 1
        
    vx_new = if gx == 2  # boundary
        Vx[2, gy] - Δt * (P[1, iy] - Pin) * _dx_half
    elseif gx == nx_vx-1 # boundary
        Vx[nx_vx-1, gy] - Δt * (Pout - P[nx_p, iy]) * _dx_half
    else
        Vx[gx, gy] - Δt * (P[ix, iy] - P[ix - 1, iy]) * _dx
    end

    #zero velocity inside the cylinder
    Vx[gx, gy] = ωx[ix, iy] > 0 ? vx_new : 0.0;
    return nothing
end

@parallel_indices (ix, iy) function correct_vy!(Vy, P, ωy, Δt, _dy)
    gx = ix + 1
    gy = iy + 1

    vy_new = Vy[gx, gy] - Δt * (P[ix, iy] - P[ix, iy - 1]) * _dy

    #zero velocity inside the cylinder
    Vy[gx, gy] = ωy[ix, iy] > 0 ? vy_new : 0.0;
    return nothing
end

# velocity correction step
# 𝑽_{𝑛+1} = 𝑽** − Δ𝑡 * ∇𝑃_{𝑛+1}
function correct_velocities!(Vx, Vy, P, ωx, ωy, Pin, Pout, Δt, dx, dy, nx, ny)
    _dx      = 1.0 / dx
    _dy      = 1.0 / dy
    _dx_half = 2.0 / dx

    nx_vx, ny_vx = size(Vx)
    nx_vy, ny_vy = size(Vy)

    @parallel (1:nx_vx-3, 1:ny_vx-2) correct_vx!(Vx, P, ωx, Pin, Pout, Δt, _dx, _dx_half)
    @parallel (1:nx_vy-2, 2:ny_vy-3) correct_vy!(Vy, P, ωy, Δt, _dy)
    return nothing
end
        
