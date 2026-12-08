using Test
using NavierStokesGPU
using ParallelStencil
using ImplicitGlobalGrid
using MPI
using JLD2

@init_parallel_stencil(Threads, Float64, 2, inbounds=true)

const NS = NavierStokesGPU.D2
MPI.Init()

@testset "2D Kernel tests" begin

    lx , ly =20.0, 10.0
    η=1e-2
    f=1.0
    Pin = f * lx
    Pout = 0.0
    nx, ny = 32, 16
    geometry=NS.Cylinder(1.0, (-5., 0.05)) # r, center: (x,y)
    dx, dy = lx / nx, ly / ny

    
    comm = MPI.COMM_WORLD
    bnd = (true, true, true, true)

    xc = LinRange(-lx/2+dx/2, lx/2-dx/2, nx)
    yc = LinRange(-ly/2+dy/2, ly/2-dy/2, ny)
    xv = LinRange(-lx/2, lx/2, nx+1)
    yv = LinRange(-ly/2, ly/2, ny+1)

    P    = @zeros(nx+2, ny+2)     # pressure
    P_new = @zeros(nx+2, ny+2)    # temporary pressure storage during computation
    Vx   = @zeros(nx+3, ny+2)   # x-velocity, boundary faces included: inflow and outflow
    Vy   = @zeros(nx+2, ny+3)   # y-velocity, zero on the walls
    Vx_new   = @zeros(nx+3, ny+2)   # temporary storage
    Vy_new   = @zeros(nx+2, ny+3)   # temporary storage
    DP   = @zeros(nx+2, ny+2)     # pressure search vector
    DP_new  = @zeros(nx+2, ny+2)  # pressure search vector, temporary storage during computation
    RP   = @zeros(nx, ny)     # continuity residual
    ZP   = @zeros(nx, ny)     # preconditioned residual
    ZP0  = @zeros(nx, ny)     # preconditioned residual history
    QP   = @zeros(nx, ny)     # preconditioner
    θ̇    = @zeros(nx, ny)     # velocity divergence

    # water volume fractions of the faces, zero on the walls
    ωx   = @zeros(nx+1, ny)
    ωy   = @zeros(nx, ny+1)
    # vorticity in the interior vertices and velocity magnitude in cell centres
    # Ωz   = @zeros(nx, ny)
    Vc   = @zeros(nx, ny)

    Vx = fill(2.0, nx + 3, ny + 2)
    Vy = fill(4.0, nx + 2, ny + 3)

    Δt = NS.compute_timestep(Vx, Vy, dx, dy, η, f, comm)

    Δta = min(dx / 2.0, dy / 4.0) / 2.1
    Δtd = 1 / (2η * (1 / dx^2 + 1 / dy^2) + 2.0 / dx + 4.0 / dy) / 1.05
    Δtf = sqrt(min(dx, dy) / f) / 2.1

    @test Δt ≈ min(Δta, Δtd, Δtf)
    @test Δt > 0.0

    # Boundary conditions
    Vx = rand(nx + 3, ny + 2)
    Vy = rand(nx + 2, ny + 3)

    NS.set_boundary_cells!(Vx, Vy, nx, ny, bnd)

    # Left and right Neumann conditions for Vx
    @test Vx[1, 2:ny+1] ≈ Vx[2, 2:ny+1]
    @test Vx[end, 2:ny+1] ≈ Vx[end-1, 2:ny+1]

    # Top and bottom no-slip conditions for Vx
    @test Vx[2:nx+2, 1] ≈ -Vx[2:nx+2, 2]
    @test Vx[2:nx+2, end] ≈ -Vx[2:nx+2, end-1]

    # Left and right Neumann conditions for Vy
    @test Vy[1, 2:ny+2] ≈ Vy[2, 2:ny+2]
    @test Vy[end, 2:ny+2] ≈ Vy[end-1, 2:ny+2]

    # Top and bottom wall vy=0
    @test all(≈(0.0), Vy[2:nx+1, 2])
    @test all(≈(0.0), Vy[2:nx+1, end-1])

    # test geometry calculations
    # cylinder with no radius
    NS.compute_fractions!(ωx, ωy, NS.Cylinder(0.0, (-5.0, 0.05)), xc, yc, xv, yv, dx, dy)
    bnd[3] && (ωy[:, 1]   .= 0.0)
    bnd[4] && (ωy[:, end] .= 0.0)
    @test all(==(1.0), ωx)                             # r = 0: nothing is blocked
    @test all(==(1.0), ωy[:, 2:end-1])
    @test all(==(0.0), ωy[:, [1, end]])

    # cylinder r=1.0
    NS.compute_fractions!(ωx, ωy, NS.Cylinder(1.0, (-5.0, 0.05)), xc, yc, xv, yv, dx, dy)
    bnd[3] && (ωy[:, 1]   .= 0.0)
    bnd[4] && (ωy[:, end] .= 0.0)
    @test all(0 .<= ωx .<= 1) && all(0 .<= ωy .<= 1)
    area_x = dx * dy * sum(1 .- ωx)
    area_y = dx * dy * sum(1 .- ωy[:, 2:end-1])
    @test isapprox(area_x, π; rtol=2e-2)
    @test isapprox(area_y, π; rtol=2e-2)

    ωx   = @zeros(nx+1, ny)
    ωy   = @zeros(nx, ny+1)

    #diffuse const velocities
    Vx .= 2.0
    Vy .= 0.0
    
    NS.diffuse_and_advect_velocities!(Vx, Vy, Vx_new, Vy_new, 1e-3,
                                          η, dx, dy, nx, ny, bnd)
    @test all(≈(2.0), Vx_new[2:end-1, 3:end-2])
    @test maximum(abs, Vy_new[2:end-1, 3:end-2]) < 1e-14
    
    # diffuse quadratic profile
    η=0.05
    Δt = 1e-2
    Vx .= 0.0
    a, b, c = 1.0, 0.3, 0.02
    prof = @. a + b * yc + c * yc^2
    for gy in 2:ny+1
        Vx[:, gy] .= prof[gy-1]
    end
    NS.diffuse_and_advect_velocities!(Vx, Vy, Vx_new, Vy_new, Δt, η, dx, dy, nx, ny, bnd)
    got      = Vx_new[2:nx+2, 3:ny]
    expected = prof[2:end-1]' .+ 2c * η * Δt
    @test all(isapprox.(got, expected; rtol=1e-12))

    # check vy == 0 at y-bounds of the physical domain
    Vx .= 0.0
    Vy .= 0.0
    Vy[2:end-1, 3:end-2] .= 0.1
    NS.diffuse_and_advect_velocities!(Vx, Vy, Vx_new, Vy_new, Δt, η, dx, dy, nx, ny, bnd)
    @test maximum(abs, Vy_new[2:end-1, 2])       < 1e-12
    @test maximum(abs, Vy_new[2:end-1, end-1])   < 1e-12

    # check pressure solver
    η=1e-3
    f=1.0
    # check linear profile at rest
    Vx .= 0.0
    Vy .= 0.0
    ωx .= 1.0
    ωy .= 1.0
    bnd[3] && (ωy[:, 1]   .= 0.0)
    bnd[4] && (ωy[:, end] .= 0.0)
    @. QP = (ωx[1:end-1, :] + ωx[2:end, :]) / dx^2 + (ωy[:, 1:end-1] + ωy[:, 2:end]) / dy^2
    @. QP = ifelse(QP > 0, inv(QP), 0.0)

    # empty domain
    P[2:end-1, 2:end-1] = [Pin + (Pout - Pin) * (xc[i] + lx / 2) / lx for i in 1:nx, j in 1:ny]
    P0 = copy(P)
    ndrel = 10
    nchck = 2ndrel
    niter = 20nx
    Δt = 0.05
    β = 0.8
    εtol = 1e-10
    me, dims, nprocs, coords, comm= init_global_grid(nx+2, ny+2, 1; select_device=false, init_MPI=false)
    P, P_new, DP, DP_new = NS.solve_pressure!(P, P_new, β, DP, DP_new, RP, ZP, ZP0, QP, ωx, ωy,
        Vx, Vy, θ̇, Pin, Pout, Δt, dx, dy, nx, ny, niter, nchck, ndrel, εtol, bnd, 0, comm)

    @test P ≈ P0 atol=1e-9
    @test maximum(abs, RP) < 1e-8

    # Test projection
    P    = @zeros(nx+2, ny+2)     # pressure
    P_new = @zeros(nx+2, ny+2)    # temporary pressure storage during computation
    Vx   = @zeros(nx+3, ny+2)   # x-velocity, boundary faces included: inflow and outflow
    Vy   = @zeros(nx+2, ny+3)   # y-velocity, zero on the walls
    DP   = @zeros(nx+2, ny+2)     # pressure search vector
    RP   = @zeros(nx, ny)     # continuity residual
    ZP   = @zeros(nx, ny)     # preconditioned residual
    man_flux_div = @zeros(nx, ny)     # preconditioned residual history

    for iy in 2:ny+1, ix in 2:nx+2
        Vx[ix, iy] = 0.5 * (1 - (2 * yc[iy-1] / ly)^2) + 0.1 * sin(2π * xv[ix-1] / lx)
    end
    for iy in 2:ny+2, ix in 2:nx+1
        Vy[ix, iy] = 0.05 * cos(2π * xc[ix-1] / lx) * cos(π * yv[iy-1] / ly)  # 0 on walls
    end
    P, P_new, DP, DP_new = NS.solve_pressure!(P, P_new, β, DP, DP_new, RP, ZP, ZP0, QP, ωx, ωy,
        Vx, Vy, θ̇, Pin, Pout, Δt, dx, dy, nx, ny, niter, nchck, ndrel, εtol, bnd, 0, comm)
    @test maximum(abs, P .- P0) > 1e-3
    NS.correct_velocities!(Vx, Vy, P, ωx, ωy, Pin, Pout, Δt, dx, dy, nx, ny, bnd)
    @. man_flux_div = 
        (ωx[2:end, :] * Vx[3:end-1, 2:end-1] - ωx[1:end-1, :] * Vx[2:end-2, 2:end-1]) / dx +
        (ωy[:, 2:end] * Vy[2:end-1, 3:end-1] - ωy[:, 1:end-1] * Vy[2:end-1, 2:end-2]) / dy
    @test maximum(abs, man_flux_div) < 1e-6

    finalize_global_grid(; finalize_MPI=false)
end

@testset "Reference tests" begin
    nx, ny = 32, 16
    Vc_test = NS.navier_stokes_2d(; nx=nx, ny=ny, nt=50, do_visu=false, do_save=false, init_mpi=false, finalize_mpi=false)
    Vc_ref = load(joinpath(@__DIR__, "ref_NSEGPU_Vc.jld2"), "Vc_g")
    @test maximum(abs.(Vc_ref .- Vc_test)) < 1e-8
end

# Validation from the end of the task description
@testset "Poiseuille flow" begin
    # no cylinder: steady profile Vx = f/(2η) (ly²/4 - y²), task description verification 1
    η, f, ly, ny = 1.0, 0.1, 10.0, 16
    Vc = NS.navier_stokes_2d(; nx=32, ny, nt=1200, η, f, geometry=NS.Cylinder(0.0, (-5.0, 0.05)),
                             do_visu=false, do_save=false, init_mpi=false, finalize_mpi=false)
    yc = LinRange(-ly/2 + ly/2ny, ly/2 - ly/2ny, ny)
    Vx = @. f / (2η) * (ly^2 / 4 - yc^2)
    @test maximum(abs, Vc .- Vx') / maximum(Vx) < 1e-2
end

MPI.Finalize()
