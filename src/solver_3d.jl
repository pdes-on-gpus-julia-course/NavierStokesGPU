# solver_3d.jl: time loop of the 3D Navier-Stokes solver

"""
    navier_stokes_3d(; nx=128, ny=64, nz=64, nt=300, do_visu=true, do_save=true,
                     geometry=Cylinder(1.0, 5.0, (-5.0, 0.05, 0.0)), init_mpi=true, finalize_mpi=true,
                     nvis=20, visu_file="out/navier_stokes_3d.mp4", η=1e-3, f=1.0, probe=nothing,
                     save_file="out/NSEGPU_Vc_3d.jld2", do_vtk=false, vtk_dir="out/vtk")

Run the 3D channel flow around `geometry` for `nt` time steps.

`nx`, `ny` and `nz` set the local grid size on each MPI rank. With `do_visu`, rank 0
records a frame every `nvis` time steps and writes the animation to `visu_file`. With `do_save`, it writes the
final velocity magnitude `Vc_g` to `save_file`. With `do_vtk`, rank 0 writes the fields every `nvis`
time steps as VTK files to `vtk_dir`, for ParaView.

`η` is the kinematic viscosity and `f` the driving pressure gradient.

With `probe = (ix, iy, iz)` (single rank only), it records the velocities on the six faces of cell
`(ix, iy, iz)` in every time step. With `do_save`, both are written to `save_file` as well.

Returns the global velocity magnitude on rank 0 and `nothing` on other ranks.
The default cylinder sits slightly off the y-centreline to trigger vortex shedding.
"""
@views function navier_stokes_3d(;nx=128, ny=64, nz=64, nt=300, do_visu=true, do_save=true, geometry=Cylinder(1.0, 5.0, (-5., 0.05, 0.0)),
            init_mpi=true, finalize_mpi=true, nvis=20, visu_file="out/navier_stokes_3d.mp4",
            η=1e-3, f=1.0, probe=nothing, save_file="out/NSEGPU_Vc_3d.jld2", do_vtk=false, vtk_dir="out/vtk")
                                  
    # physics
    lx   = 20.0     # domain length
    ly   = 10.0     # domain height
    lz   = 10.0     # domain depth
    # η: fluid viscosity (density ρ = 1), f: pressure gradient in x-direction
    Pin  = f * lx   # inlet pressure
    Pout = 0.0      # outlet pressure
    # numerics
    εtol  = 1e-6
    ndrel = 10
    nchck = 2ndrel
    nlog = 10
    β = 0.8
    # preprocessing
    me, dims, nprocs, coords, comm= init_global_grid(nx+2, ny+2, nz+2; select_device=false, init_MPI=init_mpi)
    nxg, nyg, nzg = nx_g() - 2, ny_g() - 2, nz_g() - 2
    dx = lx / nxg
    dy = ly / nyg
    dz = lz / nzg
    niter = 50nxg
    # array entries = local domain contains pysical boundary, left, right, bottom, top, front, back
    bnd = (coords[1] == 0, coords[1] == dims[1]-1, 
           coords[2] == 0, coords[2] == dims[2]-1,
           coords[3] == 0, coords[3] == dims[3]-1)
    # local coordinates
    x0 = -lx/2 + coords[1]*nx*dx
    y0 = -ly/2 + coords[2]*ny*dy
    z0 = -lz/2 + coords[3]*nz*dz
    xc = LinRange(x0 + dx/2, x0 + nx*dx - dx/2, nx)
    yc = LinRange(y0 + dy/2, y0 + ny*dy - dy/2, ny)
    zc = LinRange(z0 + dz/2, z0 + nz*dz - dz/2, nz)
    xv = LinRange(x0, x0 + nx*dx, nx+1)
    yv = LinRange(y0, y0 + ny*dy, ny+1)
    zv = LinRange(z0, z0 + nz*dz, nz+1)
    # initialisation
    P     = @zeros(nx+2, ny+2, nz+2)   # pressure
    P_new = @zeros(nx+2, ny+2, nz+2)   # temporary pressure storage during computation
    Vx    = @zeros(nx+3, ny+2, nz+2)   # x-velocity, boundary faces included: inflow and outflow
    Vy    = @zeros(nx+2, ny+3, nz+2)   # y-velocity, zero on the walls
    Vz    = @zeros(nx+2, ny+2, nz+3)   # z-velocity, zero on the walls
    Vx_new  = @zeros(nx+3, ny+2, nz+2)   # temporary storage
    Vy_new  = @zeros(nx+2, ny+3, nz+2)   # temporary storage
    Vz_new  = @zeros(nx+2, ny+2, nz+3)
    DP   = @zeros(nx+2, ny+2, nz+2)     # pressure search vector
    DP_new  = @zeros(nx+2, ny+2, nz+2)  # pressure search vector, temporary storage during computation
    RP   = @zeros(nx, ny, nz)     # continuity residual
    ZP   = @zeros(nx, ny, nz)     # preconditioned residual
    ZP0  = @zeros(nx, ny, nz)     # preconditioned residual history
    QP   = @zeros(nx, ny, nz)     # preconditioner
    θ̇    = @zeros(nx, ny, nz)     # velocity divergence

    # water volume fractions of the faces, zero on the walls
    ωx   = @zeros(nx+1, ny, nz)
    ωy   = @zeros(nx, ny+1, nz)
    ωz   = @zeros(nx, ny, nz+1)
    # vorticity in the interior vertices and velocity magnitude in cell centres
    Ωz   = @zeros(nx, ny, nz)
    Vc   = @zeros(nx, ny, nz)
    Uc   = @zeros(nx, ny, nz) # vel components in cell centeres for Paraview out
    Vcy    = @zeros(nx, ny, nz)
    Wc     = @zeros(nx, ny, nz)
    # face fractions outside of the geometry, from the half-chords of the geometry along the faces
    compute_fractions!(ωx, ωy, ωz, geometry, xc, yc, zc, xv, yv, zv, dx, dy, dz)
    bnd[3] && (ωy[:, 1, :]   .= 0.0)
    bnd[4] && (ωy[:, end, :] .= 0.0)
    bnd[5] && (ωz[:, :, 1]   .= 0.0)
    bnd[6] && (ωz[:, :, end] .= 0.0)

    # preconditioner: 2 / Gershgorin row sum of the weighted Poisson operator, scaled by Δt in the iterations
    # zero in the cells completely covered by the cylinder
    @. QP = (ωx[1:end-1, :, :] + ωx[2:end, :, :]) / dx^2 +
            (ωy[:, 1:end-1, :] + ωy[:, 2:end, :]) / dy^2 +
            (ωz[:, :, 1:end-1] + ωz[:, :, 2:end]) / dz^2
    @. QP = ifelse(QP > 0, inv(QP), 0.0)
    # initial guess: linear pressure profile
    @. P[2:end-1, 2:end-1, 2:end-1] = Pin + (Pout - Pin) * (xc + lx / 2) / lx
    update_halo!(P)

    # initialise figure and visualisation
    if me == 0
        Vc_g = zeros(nxg, nyg, nzg)
        Ωz_g = zeros(nxg, nyg, nzg) 
        P_g  = zeros(nxg, nyg, nzg)
        xc_g = LinRange(-lx/2 + dx/2, lx/2 - dx/2, nxg)
        yc_g = LinRange(-ly/2 + dy/2, ly/2 - dy/2, nyg)
        zc_g = LinRange(-lz/2 + dz/2, lz/2 - dz/2, nzg)
        if do_visu
            fig, plt, anim = init_viz(xc_g, yc_g, zc_g, geometry)
        end
        if do_vtk
            Uc_g, Vcy_g, Wc_g = zeros(nxg, nyg, nzg), zeros(nxg, nyg, nzg), zeros(nxg, nyg, nzg)
            xvg = LinRange(-lx/2, lx/2, nxg+1)
            yvg = LinRange(-ly/2, ly/2, nyg+1)
            zvg = LinRange(-lz/2, lz/2, nzg+1)
            vtk = init_vtk(vtk_dir, xvg, yvg, zvg, xc_g, yc_g, zc_g, geometry)
        end
    else
        Vc_g, Ωz_g, P_g = nothing, nothing, nothing
        Uc_g, Vcy_g, Wc_g = nothing, nothing, nothing
    end
    # time loop
    t = 0.0
    for it in 1:nt
        # time step: advection, diffusion, and acceleration limits
        Δt  = compute_timestep(Vx, Vy, Vz, dx, dy, dz, η, f, comm)
        
        # merged velocity diffusion step and advection step
        # V** = V_n + Δt * (η * ΔV_n - (V_n ⋅ ∇) V_n)
        diffuse_and_advect_velocities!(Vx, Vy, Vz, Vx_new, Vy_new, Vz_new, Δt, η, dx, dy, dz, nx, ny, nz, bnd)
        
        # swap old and new velocity
        Vx, Vx_new = Vx_new, Vx
        Vy, Vy_new = Vy_new, Vy
        Vz, Vz_new = Vz_new, Vz
            
        # pressure Poisson equation, variational immersed boundary (Batty et al., 2007)
        # Δ𝑡*Δ𝑃_{𝑛+1} = ∇⋅𝑽**
        # solved iteratively
        P, P_new, DP, DP_new = solve_pressure!(P, P_new, β, DP, DP_new, RP, ZP, ZP0, ωx, ωy, ωz, Vx, Vy, Vz, θ̇,
                        Pin, Pout, Δt, dx, dy, dz, nx, ny, nz, niter, nchck, ndrel, εtol, bnd, me, comm)

        # velocity correction step, zero velocity inside the cylinder
        # 𝑽_{𝑛+1} = 𝑽** − Δ𝑡 * ∇𝑃_{𝑛+1}
        correct_velocities!(Vx, Vy, Vz, P, ωx, ωy, ωz, Pin, Pout, Δt, dx, dy, dz, nx, ny, nz, bnd)
        
        t += Δt
        if probe !== nothing
            ix, iy, iz = probe
            t_probe[it] = t
            V_probe[it, 1:2, 1:2] .= Array(Vx[ix+1:ix+2, iy+1, iz+1])
            V_probe[it, 3:4, 3:4] .= Array(Vy[ix+1, iy+1:iy+2, iz+1])
            V_probe[it, 5:6, 5:6] .= Array(Vz[ix+1, iy+1, iz+1:iz+2])
        end

        if it % nlog == 0
            # divergence of the fluid flux
            @. θ̇ =  (ωx[2:end, :, :] * Vx[3:end-1, 2:end-1, 2:end-1] - ωx[1:end-1, :, :] * Vx[2:end-2, 2:end-1, 2:end-1]) / dx +
                    (ωy[:, 2:end, :] * Vy[2:end-1, 3:end-1, 2:end-1] - ωy[:, 1:end-1, :] * Vy[2:end-1, 2:end-2, 2:end-1]) / dy +
                    (ωz[:, :, 2:end] * Vz[2:end-1, 2:end-1, 3:end-1] - ωz[:, :, 1:end-1] * Vz[2:end-1, 2:end-1, 2:end-2]) / dz
            gmax(A) = MPI.Allreduce(AcceleratedKernels.mapreduce(abs, max, A), MPI.MAX, comm)
            max_v, max_θ̇ = max(gmax(Vx), gmax(Vy), gmax(Vz)), gmax(θ̇)        
            me == 0 && @printf("it = %d, t = %1.3f, Δt = %1.3e, max|V| = %1.3f, max|∇⋅(ωV)| = %1.3e\n",
                                it, t, Δt, max_v, max_θ̇)
        end
        # update figures
        if (do_visu || do_vtk) && (it % nvis == 0 || it == nt)
            compute_viz_fields!(Vc, Ωz, Vx, Vy, Vz, dx, dy)
            gather!(Array(Vc), Vc_g); gather!(Array(Ωz), Ωz_g); gather!(Array(P[2:end-1, 2:end-1, 2:end-1]), P_g)
            do_visu && me == 0 && update_viz!(plt, anim, Vc_g, Ωz_g, P_g)
            if do_vtk
                compute_velocity_centers!(Uc, Vcy, Wc, Vx, Vy, Vz)
                gather!(Array(Uc), Uc_g); gather!(Array(Vcy), Vcy_g); gather!(Array(Wc), Wc_g)
                me == 0 && update_vtk!(vtk, it, t, Vc_g, Ωz_g, P_g, Uc_g, Vcy_g, Wc_g)
            end
        end
    end
    compute_viz_fields!(Vc, Ωz, Vx, Vy, Vz, dx, dy)
    gather!(Array(Vc), Vc_g)
    if do_visu && me === 0; save_viz(anim, filename=visu_file) end
    if do_vtk  && me === 0; vtk_save(vtk.pvd) end
    if do_save && me == 0
        dir = dirname(save_file)
        if !isempty(dir)
            mkpath(dir)
        end
        if probe === nothing
            jldsave(save_file; Vc_g)
        else 
            jldsave(save_file; Vc_g, t_probe, V_probe)
        end
    end
    finalize_global_grid(; finalize_MPI=finalize_mpi)
    return Vc_g
end
