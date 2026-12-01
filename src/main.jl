function navier_stokes_2d(;nx=129, ny=65, nt=300, do_visu=true, geometry=Cylinder(1.0, (-5., 0.05)))
    lx, ly, η, f = 20.0, 10.0, 1e-3, 1.0
    Pin, Pout = f * lx, 0.0
    nvis, εtol, ndrel, nlog, β = 20, 1e-6, 10, 10, 0.8
    nchck = 2ndrel

    me, dims, nprocs, coords, comm = init_global_grid(nx+2, ny+2, 1; select_device=false)
    nxg, nyg = nx_g() - 2, ny_g() - 2           # global physical cells
    dx, dy   = lx / nxg, ly / nyg
    niter    = 50nxg
    # (left, right, bottom, top): is this rank at a physical boundary?
    bnd = (coords[1] == 0, coords[1] == dims[1]-1, coords[2] == 0, coords[2] == dims[2]-1)

    # local coordinates in global frame
    x0 = -lx/2 + coords[1]*nx*dx
    y0 = -ly/2 + coords[2]*ny*dy
    xc = LinRange(x0 + dx/2, x0 + nx*dx - dx/2, nx);  xv = LinRange(x0, x0 + nx*dx, nx+1)
    yc = LinRange(y0 + dy/2, y0 + ny*dy - dy/2, ny);  yv = LinRange(y0, y0 + ny*dy, ny+1)

    P  = @zeros(nx+2, ny+2);  P_new  = @zeros(nx+2, ny+2)
    DP = @zeros(nx+2, ny+2);  DP_new = @zeros(nx+2, ny+2)
    RP = @zeros(nx, ny); ZP = @zeros(nx, ny); ZP0 = @zeros(nx, ny); QP = @zeros(nx, ny)
    θ̇  = @zeros(nx, ny); Vc = @zeros(nx, ny); Ωz = @zeros(nx, ny)
    Vx = @zeros(nx+3, ny+2); Vx_new = @zeros(nx+3, ny+2)
    Vy = @zeros(nx+2, ny+3); Vy_new = @zeros(nx+2, ny+3)
    ωx = @zeros(nx+1, ny);   ωy = @zeros(nx, ny+1)

    compute_fractions!(ωx, ωy, geometry, xc, yc, xv, yv, dx, dy)
    bnd[3] && (ωy[:, 1]   .= 0.0)     # walls only at the global boundary
    bnd[4] && (ωy[:, end] .= 0.0)

    @. QP = (ωx[1:end-1, :] + ωx[2:end, :]) / dx^2 + (ωy[:, 1:end-1] + ωy[:, 2:end]) / dy^2
    @. QP = ifelse(QP > 0, inv(QP), 0.0)

    @. P[2:end-1, 2:end-1] = Pin + (Pout - Pin) * (xc + lx/2) / lx + 0 * yc'
    update_halo!(P)

    # visualisation: gather to rank 0 (physical cells only, no halos)
    if do_visu
        Vc_g = me == 0 ? zeros(nxg, nyg) : nothing
        Ωz_g = me == 0 ? zeros(nxg, nyg) : nothing
        P_g  = me == 0 ? zeros(nxg, nyg) : nothing
        if me == 0
            xc_g = LinRange(-lx/2 + dx/2, lx/2 - dx/2, nxg)
            yc_g = LinRange(-ly/2 + dy/2, ly/2 - dy/2, nyg)
            fig, plt, anim = init_viz(xc_g, yc_g, zeros(nxg,nyg), zeros(nxg,nyg), zeros(nxg,nyg), geometry)
        end
    end

    t = 0.0
    for it in 1:nt
        Δt = compute_timestep(Vx, Vy, dx, dy, η, f, comm)
        diffuse_and_advect_velocities!(Vx, Vy, Vx_new, Vy_new, Δt, η, dx, dy, nx, ny, bnd)
        Vx, Vx_new = Vx_new, Vx
        Vy, Vy_new = Vy_new, Vy

        solve_pressure!(P, P_new, β, DP, DP_new, RP, ZP, ZP0, QP, ωx, ωy, Vx, Vy,
                        Pin, Pout, Δt, dx, dy, nx, ny, niter, nchck, ndrel, εtol, bnd, me, comm)
        correct_velocities!(Vx, Vy, P, ωx, ωy, Pin, Pout, Δt, dx, dy, nx, ny, bnd)  # ends with update_halo!(Vx, Vy)
        t += Δt

        if it % nlog == 0
            @. θ̇ = (ωx[2:end, :] * Vx[3:end-1, 2:end-1] - ωx[1:end-1, :] * Vx[2:end-2, 2:end-1]) / dx +
                   (ωy[:, 2:end] * Vy[2:end-1, 3:end-1] - ωy[:, 1:end-1] * Vy[2:end-1, 2:end-2]) / dy
            gmax(A) = MPI.Allreduce(AcceleratedKernels.mapreduce(abs, max, A), MPI.MAX, comm)
            max_v, max_θ̇ = max(gmax(Vx), gmax(Vy)), gmax(θ̇)
            me == 0 && @printf("it = %d, t = %1.3f, Δt = %1.3e, max|V| = %1.3f, max|∇⋅(ωV)| = %1.3e\n",
                               it, t, Δt, max_v, max_θ̇)
        end

        if do_visu && (it % nvis == 0 || it == nt)
            compute_viz_fields!(Vc, Ωz, Vx, Vy, dx, dy)
            gather!(Array(Vc), Vc_g); gather!(Array(Ωz), Ωz_g); gather!(Array(P[2:end-1, 2:end-1]), P_g)
            me == 0 && update_viz!(plt, anim, Vc_g, Ωz_g, P_g)
        end
    end
    if do_visu && me == 0; save_viz(anim, filename="out/navier_stokes_2d.mp4"); end
    finalize_global_grid()
    return nothing
end

function compute_timestep(Vx, Vy, dx, dy, η, f, comm)
    max_vx = MPI.Allreduce(AcceleratedKernels.mapreduce(abs, max, Vx), MPI.MAX, comm)
    max_vy = MPI.Allreduce(AcceleratedKernels.mapreduce(abs, max, Vy), MPI.MAX, comm)
    Δta = min(dx / max_vx, dy / max_vy) / 2.1
    Δtd = min(dx, dy)^2 / η / 4.1
    Δtf = sqrt(min(dx, dy) / f) / 2.1
    return min(Δta, Δtd, Δtf)
end

@parallel_indices (i) function enforce_boundary!(V, V2, nx, ny, bnd)
    left, right, bot, top = bnd
    if i <= ny
        if left;  V[1, i+1]   = V[2, i+1];      V2[1, i+1]   = V2[2, i+1];      end
        if right; V[end, i+1] = V[end-1, i+1];  V2[end, i+1] = V2[end-1, i+1];  end
    end
    if i <= nx
        if bot;   V[i+1, 1]   = -V[i+1, 2];     V2[i+1, 1]   = -V2[i+1, 2];     end
        if top;   V[i+1, end] = -V[i+1, end-1]; V2[i+1, end] = -V2[i+1, end-1]; end
    end
    return nothing
end

function set_boundary_cells!(Vx, Vy, nx, ny, bnd)
    @parallel (1:max(nx,ny)+1) enforce_boundary!(Vx, Vy, nx+1, ny+1, bnd)
    bnd[3] && (Vy[:, 2]     .= 0.0)
    bnd[4] && (Vy[:, end-1] .= 0.0)
    return nothing
end
@inline p_new(P, α, DP, ix, iy) = P[ix+1, iy+1] - α * DP[ix+1, iy+1]

@inline function fused_residue(P, P_new, DP, ωx, ωy, Vx, Vy, Pin, Pout, α, Δt, _dx, _dy, _dx_half, bnd, ix, iy)
    left, right, bot, top = bnd
    nx, ny = size(P, 1) - 2, size(P, 2) - 2
    gx, gy = ix + 1, iy + 1
    p_center = p_new(P, α, DP, ix, iy)
    P_new[gx, gy] = p_center

    qx_0 = if left && ix == 1
        flux_1d(ωx[1, iy], Vx[2, gy], Pin, p_center, Δt, _dx_half)
    else
        flux_1d(ωx[ix, iy], Vx[gx, gy], p_new(P, α, DP, ix-1, iy), p_center, Δt, _dx)
    end
    qx_1 = if right && ix == nx
        flux_1d(ωx[nx+1, iy], Vx[nx+2, gy], p_center, Pout, Δt, _dx_half)
    else
        flux_1d(ωx[ix+1, iy], Vx[gx+1, gy], p_center, p_new(P, α, DP, ix+1, iy), Δt, _dx)
    end
    qy_0 = (bot && iy == 1) ? 0.0 :
        flux_1d(ωy[ix, iy], Vy[gx, gy], p_new(P, α, DP, ix, iy-1), p_center, Δt, _dy)
    qy_1 = (top && iy == ny) ? 0.0 :
        flux_1d(ωy[ix, iy+1], Vy[gx, gy+1], p_center, p_new(P, α, DP, ix, iy+1), Δt, _dy)

    return (qx_1 - qx_0) * _dx + (qy_1 - qy_0) * _dy
end

function solve_pressure!(P, P_new, β, DP, DP_new, RP, ZP, ZP0, QP, ωx, ωy, Vx, Vy,
                         Pin, Pout, Δt, dx, dy, nx, ny, niter, nchck, ndrel, εtol, bnd, me, comm)
    _dx, _dy, _dx_half = 1.0 / dx, 1.0 / dy, 2.0 / dx
    for iter in 1:niter
        α = 0.99 * (1 + β)
        if iter % ndrel == 0
            @parallel (1:nx, 1:ny) residual_and_step!(RP, ZP, DP, DP_new, QP, P, P_new, ωx, ωy, Vx, Vy,
                                                      Pin, Pout, α, Δt, _dx, _dy, _dx_half, β, bnd)
            P, P_new = P_new, P
            DP, DP_new = DP_new, DP
            update_halo!(P, DP)

            @parallel (1:nx, 1:ny) residual_update_damping!(RP, ZP, ZP0, DP, QP, P, P_new, ωx, ωy, Vx, Vy,
                                                            Pin, Pout, α, Δt, _dx, _dy, _dx_half, β, bnd)
            P, P_new = P_new, P
            update_halo!(P)

            if iter % nchck == 0
                err = MPI.Allreduce(maximum(abs, RP), MPI.MAX, comm)
                if err < εtol
                    me == 0 && @printf("  converged in %.1f × N iterations\n", iter / nx)
                    break
                end
            end

            DPi = @view DP[2:end-1, 2:end-1]       # physical cells only
            num = abs(MPI.Allreduce(AcceleratedKernels.mapreduce((a, b) -> a * b, +, DPi, ZP0), MPI.SUM, comm))
            den = MPI.Allreduce(AcceleratedKernels.mapreduce(a -> a * a, +, DPi), MPI.SUM, comm)
            γ = den > 0.0 ? (num / den) : 0.0
            β = (1 - sqrt(γ))^2

            @parallel (1:nx, 1:ny) update_dp!(DP, ZP, β)
            update_halo!(DP)
        else
            @parallel (1:nx, 1:ny) residual_fast!(DP, DP_new, QP, P, P_new, ωx, ωy, Vx, Vy,
                                                  Pin, Pout, α, Δt, _dx, _dy, _dx_half, β, bnd)
            P, P_new = P_new, P
            DP, DP_new = DP_new, DP
            update_halo!(P, DP)
        end
    end
end

@parallel_indices (ix, iy) function correct_vx!(Vx, P, ωx, Pin, Pout, Δt, _dx, _dx_half, bnd)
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

@parallel_indices (ix, iy) function correct_vy!(Vy, P, ωy, Δt, _dy)
    gx, gy = ix + 1, iy + 1
    vy_new = Vy[gx, gy] - Δt * (P[gx, gy] - P[gx, gy-1]) * _dy
    Vy[gx, gy] = ωy[ix, iy] > 0 ? vy_new : 0.0
    return nothing
end

function correct_velocities!(Vx, Vy, P, ωx, ωy, Pin, Pout, Δt, dx, dy, nx, ny, bnd)
    _dx, _dy, _dx_half = 1.0 / dx, 1.0 / dy, 2.0 / dx
    @parallel (1:nx+1, 1:ny) correct_vx!(Vx, P, ωx, Pin, Pout, Δt, _dx, _dx_half, bnd)
    iy_lo = bnd[3] ? 2 : 1          # wall faces stay at 0 only on the global boundary
    iy_hi = bnd[4] ? ny : ny + 1
    @parallel (1:nx, iy_lo:iy_hi) correct_vy!(Vy, P, ωy, Δt, _dy)
    update_halo!(Vx, Vy)
    return nothing
end