# kernel.jl

# copy the velocities into the extended arrays and set the ghost values
function set_ghost_cells!(Vxe, Vye, Vx, Vy)
    @. Vxe[2:end-1, 2:end-1] = Vx
    @. Vxe[1, 2:end-1]       = Vx[1, :]
    @. Vxe[end, 2:end-1]     = Vx[end, :]
    @. Vxe[:, 1]             = -Vxe[:, 2]
    @. Vxe[:, end]           = -Vxe[:, end-1]
    @. Vye[2:end-1, :]       = Vy
    @. Vye[1, :]             = Vy[1, :]
    @. Vye[end, :]           = Vy[end, :]
    return
end

# time step: limited by advection, diffusion, and acceleration limits
function compute_timestep(Vx, Vy, dx, dy, η, f)
    Δta = min(dx / maximum(abs, Vx), dy / maximum(abs, Vy)) / 2.1
    Δtd = min(dx, dy)^2 / η / 4.1
    Δtf = sqrt(min(dx, dy) / f) / 2.1
    return min(Δta, Δtd, Δtf)
end

# velocity diffusion step
# perform 𝑽* = 𝑽_n + Δ𝑡*𝜂*Δ𝑽_𝑛
function diffuse_velocities!(Vx, Vy, Vxe, Vye, Δt, η, dx, dy)
    set_ghost_cells!(Vxe, Vye, Vx, Vy)

    # explicit Euler step of the viscous term, use the extended arrays Vxe, Vye for the neighbours
    @. Vx += Δt * η * (
        (Vxe[3:end, 2:end-1] - 2 * Vxe[2:end-1, 2:end-1] + Vxe[1:end-2, 2:end-1]) / dx^2 +
        (Vxe[2:end-1, 3:end] - 2 * Vxe[2:end-1, 2:end-1] + Vxe[2:end-1, 1:end-2]) / dy^2
    )

    @. Vy[:, 2:end-1] += Δt * η * (
        (Vye[3:end, 2:end-1] - 2 * Vye[2:end-1, 2:end-1] + Vye[1:end-2, 2:end-1]) / dx^2 +
        (Vye[2:end-1, 3:end] - 2 * Vye[2:end-1, 2:end-1] + Vye[2:end-1, 1:end-2]) / dy^2
    )
    return nothing
end

# velocity advection, first order upwind
function advect_velocities!(Vx, Vy, Vxe, Vye, Vyx, Vxy, Δt, dx, dy)
    set_ghost_cells!(Vxe, Vye, Vx, Vy)
    @. Vyx = 0.25 * (Vye[1:end-1, 1:end-1] + Vye[2:end, 1:end-1] + Vye[1:end-1, 2:end] + Vye[2:end, 2:end])
    @. Vxy = 0.25 * (Vx[1:end-1, 1:end-1] + Vx[2:end, 1:end-1] + Vx[1:end-1, 2:end] + Vx[2:end, 2:end])
    
    # hint: non-conservative form (V⋅∇)V, select the one-sided difference with max(V, 0) and min(V, 0)
    @. Vx -= Δt * (
        max(Vx, 0.0)  * (Vxe[2:end-1, 2:end-1] - Vxe[1:end-2, 2:end-1]) / dx +
            min(Vx, 0.0)  * (Vxe[3:end,   2:end-1] - Vxe[2:end-1, 2:end-1]) / dx +
            max(Vyx, 0.0) * (Vxe[2:end-1, 2:end-1] - Vxe[2:end-1, 1:end-2]) / dy +
            min(Vyx, 0.0) * (Vxe[2:end-1, 3:end]   - Vxe[2:end-1, 2:end-1]) / dy
    )

    @. Vy[:, 2:end-1] -= Δt * (
        max(Vxy, 0.0) * (Vye[2:end-1, 2:end-1] - Vye[1:end-2, 2:end-1]) / dx +
            min(Vxy, 0.0) * (Vye[3:end,   2:end-1] - Vye[2:end-1, 2:end-1]) / dx +
            max(Vy[:, 2:end-1], 0.0) * (Vye[2:end-1, 2:end-1] - Vye[2:end-1, 1:end-2]) / dy +
            min(Vy[:, 2:end-1], 0.0) * (Vye[2:end-1, 3:end]   - Vye[2:end-1, 2:end-1]) / dy
    )
    return nothing
end

# pressure Poisson equation, variational immersed boundary (Batty et al., 2007)
# Δ𝑡*Δ𝑃_{𝑛+1} = ∇⋅𝑽**
# solved iteratively
function solve_pressure!(P, DP, RP, ZP, ZP0, QP, qx, qy, ωx, ωy, Vx, Vy, Pin, Pout, Δt, dx, dy, nx, niter, nchck, ndrel, εtol, β)
    for iter in 1:niter
        # update solution
        α = 0.99 * (1 + β)
        @. P -= α * DP
        # fluid fluxes of the corrected velocity, Dirichlet pressure at the inlet and outlet
        # hint: Pin and Pout are prescribed on the boundary faces, half a cell away from the first and last cell centres
        @. qx[2:end-1, :] = ωx[2:end-1, :] * (Vx[2:end-1, :] - Δt * (P[2:end, :] - P[1:end-1, :]) / dx)
        @. qx[1, :]       = ωx[1, :]       * (Vx[1, :]       - Δt * (P[1, :] - Pin) / (dx / 2))
        @. qx[end, :]     = ωx[end, :]     * (Vx[end, :]     - Δt * (Pout - P[end, :]) / (dx / 2))
        @. qy[:, 2:end-1] = ωy[:, 2:end-1] * (Vy[:, 2:end-1] - Δt * (P[:, 2:end] - P[:, 1:end-1]) / dy)
        # compute residual
        @. RP = (qx[2:end, :] - qx[1:end-1, :]) / dx + (qy[:, 2:end] - qy[:, 1:end-1]) / dy
        # check convergence
        if iter % nchck == 0
            err = maximum(abs, RP)
            if err < εtol
                @printf("  converged in %.1f × N iterations\n", iter / nx)
                break
            end
        end
        # save old residual
        if iter % ndrel == 0
            @. ZP0 = ZP
        end
        # preconditioned residual
        @. ZP = QP * RP / Δt
        # update β
        if iter % ndrel == 0
            @. ZP0 = ZP - ZP0
            γ = abs(dot(DP, ZP0)) / dot(DP, DP)
            β = (1 - sqrt(γ))^2
        end
        # update search vector
        @. DP = DP * β + ZP
    end
end

# velocity correction step
# 𝑽_{𝑛+1} = 𝑽** − Δ𝑡 * ∇𝑃_{𝑛+1}
function correct_velocities!(Vx, Vy, P, ωx, ωy, Pin, Pout, Δt, dx, dy)
    @. Vx[2:end-1, :] -= Δt * (P[2:end, :] - P[1:end-1, :]) / dx
    @. Vx[1, :]       -= Δt * (P[1, :] - Pin) / (dx / 2)
    @. Vx[end, :]     -= Δt * (Pout - P[end, :]) / (dx / 2)
    @. Vy[:, 2:end-1] -= Δt * (P[:, 2:end] - P[:, 1:end-1]) / dy
    #zero velocity inside the cylinder
    @. Vx = ifelse(ωx > 0, Vx, 0.0)
    @. Vy = ifelse(ωy > 0, Vy, 0.0)
    return nothing
end
