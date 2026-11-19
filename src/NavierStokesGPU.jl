module NavierStokesGPU

using CairoMakie
using Printf
using LinearAlgebra

include("visualization.jl")

@views function navier_stokes_2d()
    # physics
    lx   = 20.0     # domain length
    ly   = 10.0     # domain height
    ri   = 1.0      # cylinder radius
    xi   = -lx / 4  # cylinder centre x
    yi   = 0.05     # cylinder centre y, slightly off the centreline to trigger vortex shedding
    η    = 1e-3     # fluid viscosity, density ρ = 1
    f    = 1.0      # pressure gradient in the x direction
    Pin  = f * lx   # inlet pressure
    Pout = 0.0      # outlet pressure
    # numerics
    nx    = 256
    ny    = 128
    nt    = 5000
    nvis  = 20
    εtol  = 1e-6
    niter = 50nx
    nchck = 1nx
    ndrel = 10
    β     = 0.8
    # preprocessing
    dx = lx / nx
    dy = ly / ny
    xc = LinRange(-lx/2+dx/2, lx/2-dx/2, nx)
    yc = LinRange(-ly/2+dy/2, ly/2-dy/2, ny)
    xv = LinRange(-lx/2, lx/2, nx+1)
    yv = LinRange(-ly/2, ly/2, ny+1)
    # initialisation
    P    = zeros(nx, ny)     # pressure
    Vx   = zeros(nx+1, ny)   # x-velocity, boundary faces included: inflow and outflow
    Vy   = zeros(nx, ny+1)   # y-velocity, zero on the walls
    DP   = zeros(nx, ny)     # pressure search vector
    RP   = zeros(nx, ny)     # continuity residual
    ZP   = zeros(nx, ny)     # preconditioned residual
    ZP0  = zeros(nx, ny)     # preconditioned residual history
    QP   = zeros(nx, ny)     # preconditioner
    θ̇    = zeros(nx, ny)     # velocity divergence
    # velocities extended with ghost cells: zero gradient at the inlet and outlet, no slip at the walls
    Vxe  = zeros(nx+3, ny+2)
    Vye  = zeros(nx+2, ny+1)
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
    # velocities interpolated to the faces of the other component
    Vyx  = zeros(nx+1, ny)   # y-velocity on the x-faces
    Vxy  = zeros(nx, ny-1)   # x-velocity on the interior y-faces
    # fluid fluxes through the faces
    qx   = zeros(nx+1, ny)
    qy   = zeros(nx, ny+1)
    # water volume fractions of the faces, zero on the walls
    ωx   = zeros(nx+1, ny)
    ωy   = zeros(nx, ny+1)
    # vorticity in the interior vertices and velocity magnitude in cell centres
    Ωz   = zeros(nx-1, ny-1)
    Vc   = zeros(nx, ny)
    # face fractions outside of the cylinder, from the half-chords of the cylinder along the faces
    hx = @. sqrt(max(ri^2 - (xv - xi)^2, 0))
    hy = @. sqrt(max(ri^2 - (yv - yi)^2, 0))
    @. ωx = 1 - max(min(yc' + dy / 2, yi + hx) - max(yc' - dy / 2, yi - hx), 0) / dy
    @. ωy = 1 - max(min(xc + dx / 2, xi + hy') - max(xc - dx / 2, xi - hy'), 0) / dx
    @. ωy[:, 1]   = 0
    @. ωy[:, end] = 0
    # preconditioner: 2 / Gershgorin row sum of the weighted Poisson operator, scaled by Δt in the iterations
    # zero in the cells completely covered by the cylinder
    @. QP = (ωx[1:end-1, :] + ωx[2:end, :]) / dx^2 + (ωy[:, 1:end-1] + ωy[:, 2:end]) / dy^2
    @. QP = ifelse(QP > 0, inv(QP), 0.0)
    # initial guess: linear pressure profile
    @. P = Pin + (Pout - Pin) * (xc + lx / 2) / lx + 0 * yc'
    # initialise figure and visualisation
    fig, plt, anim = init_viz(xc, yc, xv, yv, Vc, Ωz, P, xi, yi, ri)
    # time loop
    t = 0.0
    for it in 1:nt
        # time step: advection, diffusion, and acceleration limits
        Δta = min(dx / maximum(abs, Vx), dy / maximum(abs, Vy)) / 2.1
        Δtd = min(dx, dy)^2 / η / 4.1
        Δtf = sqrt(min(dx, dy) / f) / 2.1
        Δt  = min(Δta, Δtd, Δtf)
        # velocity diffusion step
        # perform 𝑽* = 𝑽_n + Δ𝑡*𝜂*Δ𝑽_𝑛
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
        
        # velocity advection, first order upwind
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
        # pressure Poisson equation, variational immersed boundary (Batty et al., 2007)
        # Δ𝑡*Δ𝑃_{𝑛+1} = ∇⋅𝑽**
        # solved iteratively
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
        # velocity correction step, zero velocity inside the cylinder
        # 𝑽_{𝑛+1} = 𝑽** − Δ𝑡 * ∇𝑃_{𝑛+1}
        @. Vx[2:end-1, :] -= Δt * (P[2:end, :] - P[1:end-1, :]) / dx
        @. Vx[1, :]       -= Δt * (P[1, :] - Pin) / (dx / 2)
        @. Vx[end, :]     -= Δt * (Pout - P[end, :]) / (dx / 2)
        @. Vy[:, 2:end-1] -= Δt * (P[:, 2:end] - P[:, 1:end-1]) / dy
        @. Vx = ifelse(ωx > 0, Vx, 0.0)
        @. Vy = ifelse(ωy > 0, Vy, 0.0)
        t += Δt
        # divergence of the fluid flux
        @. θ̇ = (ωx[2:end, :] * Vx[2:end, :] - ωx[1:end-1, :] * Vx[1:end-1, :]) / dx +
               (ωy[:, 2:end] * Vy[:, 2:end] - ωy[:, 1:end-1] * Vy[:, 1:end-1]) / dy
        
        @printf("it = %d, t = %1.3f, Δt = %1.3e, max|V| = %1.3f, max|∇⋅(ωV)| = %1.3e\n",
                it, t, Δt, max(maximum(abs, Vx), maximum(abs, Vy)), maximum(abs, θ̇))
        # update figures
        if it % nvis == 0 || it == nt
            update_viz!(plt, anim, Vc, Ωz, P, Vx, Vy, dx, dy)
        end
    end
    save_viz(anim, filename="navier_stokes_2d.mp4")
    return
end

end # module NavierStokesGPU
