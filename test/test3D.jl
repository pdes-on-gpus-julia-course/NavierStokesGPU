using Test
using NavierStokesGPU
using ParallelStencil
using ImplicitGlobalGrid
using MPI
using JLD2

@init_parallel_stencil(Threads, Float64, 3, inbounds=true)

const NS = NavierStokesGPU.D3
MPI.Init()

@testset "3D Kernel tests" begin

    lx, ly, lz = 20.0, 10.0, 10.0
    η = 1e-2
    f = 1.0
    Pin = f * lx
    Pout = 0.0
    nx, ny, nz = 32, 16, 16
    dx, dy, dz = lx / nx, ly / ny, lz / nz

    comm = MPI.COMM_WORLD
    bnd = (true, true, true, true, true, true)   # left, right, bottom, top, front, back

    xc = LinRange(-lx/2+dx/2, lx/2-dx/2, nx)
    yc = LinRange(-ly/2+dy/2, ly/2-dy/2, ny)
    zc = LinRange(-lz/2+dz/2, lz/2-dz/2, nz)
    xv = LinRange(-lx/2, lx/2, nx+1)
    yv = LinRange(-ly/2, ly/2, ny+1)
    zv = LinRange(-lz/2, lz/2, nz+1)

    P      = @zeros(nx+2, ny+2, nz+2)   # pressure
    P_new  = @zeros(nx+2, ny+2, nz+2)
    Vx     = @zeros(nx+3, ny+2, nz+2)
    Vy     = @zeros(nx+2, ny+3, nz+2)
    Vz     = @zeros(nx+2, ny+2, nz+3)
    Vx_new = @zeros(nx+3, ny+2, nz+2)
    Vy_new = @zeros(nx+2, ny+3, nz+2)
    Vz_new = @zeros(nx+2, ny+2, nz+3)
    DP     = @zeros(nx+2, ny+2, nz+2)   # pressure search vector
    DP_new = @zeros(nx+2, ny+2, nz+2)
    RP     = @zeros(nx, ny, nz)         # continuity residual
    ZP     = @zeros(nx, ny, nz)         # preconditioned residual
    ZP0    = @zeros(nx, ny, nz)         # preconditioned residual history
    θ̇      = @zeros(nx, ny, nz)         # velocity divergence

    # water volume fractions of the faces, zero on the walls
    ωx = @zeros(nx+1, ny, nz)
    ωy = @zeros(nx, ny+1, nz)
    ωz = @zeros(nx, ny, nz+1)

    # time step
    Vx .= 2.0
    Vy .= 4.0
    Vz .= 3.0
    Δt = NS.compute_timestep(Vx, Vy, Vz, dx, dy, dz, η, f, comm)

    Δtad = 1 / (2η * (1 / dx^2 + 1 / dy^2 + 1 / dz^2) + 2.0 / dx + 4.0 / dy + 3.0 / dz) / 1.05
    Δtf = sqrt(min(dx, dy, dz) / f) / 2.1

    @test Δt ≈ min(Δtad, Δtf)
    @test Δt > 0.0

    # Boundary conditions
    Vx = rand(nx+3, ny+2, nz+2)
    Vy = rand(nx+2, ny+3, nz+2)
    Vz = rand(nx+2, ny+2, nz+3)

    NS.set_boundary_cells!(Vx, Vy, Vz, nx, ny, nz, bnd)

    # inlet and outlet: Neumann
    for (V, jr, kr) in ((Vx, 2:ny+1, 2:nz+1), (Vy, 2:ny+2, 2:nz+1), (Vz, 2:ny+1, 2:nz+2))
        @test V[1, jr, kr] ≈ V[2, jr, kr]
        @test V[end, jr, kr] ≈ V[end-1, jr, kr]
    end

    # no-slip in y: tangential components Vx and Vz
    for (V, ir, kr) in ((Vx, 2:nx+2, 2:nz+1), (Vz, 2:nx+1, 2:nz+2))
        @test V[ir, 1, kr] ≈ -V[ir, 2, kr]
        @test V[ir, end, kr] ≈ -V[ir, end-1, kr]
    end

    # no-slip in z: tangential components Vx and Vy
    for (V, ir, jr) in ((Vx, 2:nx+2, 2:ny+1), (Vy, 2:nx+1, 2:ny+2))
        @test V[ir, jr, 1] ≈ -V[ir, jr, 2]
        @test V[ir, jr, end] ≈ -V[ir, jr, end-1]
    end

    # zero normal velocity on the walls
    @test all(≈(0.0), Vy[2:nx+1, 2, 2:nz+1])
    @test all(≈(0.0), Vy[2:nx+1, end-1, 2:nz+1])
    @test all(≈(0.0), Vz[2:nx+1, 2:ny+1, 2])
    @test all(≈(0.0), Vz[2:nx+1, 2:ny+1, end-1])

    # geometry: cylinder with no radius blocks nothing
    NS.compute_fractions!(ωx, ωy, ωz, NS.Cylinder(0.0, 5.0, (-5.0, 0.05, 0.0)),
                          xc, yc, zc, xv, yv, zv, dx, dy, dz)
    @test all(==(1.0), ωx)
    @test all(==(1.0), ωy)
    @test all(==(1.0), ωz)

    # cylinder r = 1: the covered volume of each face array matches π r² H
    # H is an odd multiple of dz, so the number of covered z-faces is exactly H / dz
    r, H = 1.0, 9dz
    NS.compute_fractions!(ωx, ωy, ωz, NS.Cylinder(r, H, (-5.0, 0.05, 0.0)),
                          xc, yc, zc, xv, yv, zv, dx, dy, dz)
    for ω in (ωx, ωy, ωz)
        @test all(0 .<= ω .<= 1)
        @test isapprox(dx * dy * dz * sum(1 .- ω), π * r^2 * H; rtol=2e-2)
    end

    # diffuse and advect a constant velocity
    Vx .= 2.0
    Vy .= 0.0
    Vz .= 0.0
    NS.diffuse_and_advect_velocities!(Vx, Vy, Vz, Vx_new, Vy_new, Vz_new, 1e-3,
                                      η, dx, dy, dz, nx, ny, nz, bnd)
    @test all(≈(2.0), Vx_new[2:end-1, 3:end-2, 3:end-2])
    @test maximum(abs, Vy_new[2:end-1, 3:end-2, 3:end-2]) < 1e-14
    @test maximum(abs, Vz_new[2:end-1, 3:end-2, 3:end-2]) < 1e-14

    # diffuse a quadratic profile, in y and in z
    η = 0.05
    Δt = 1e-2
    a, b, c = 1.0, 0.3, 0.02
    prof_y = @. a + b * yc + c * yc^2
    prof_z = @. a + b * zc + c * zc^2

    Vx .= 0.0
    for gy in 2:ny+1
        Vx[:, gy, :] .= prof_y[gy-1]
    end
    NS.diffuse_and_advect_velocities!(Vx, Vy, Vz, Vx_new, Vy_new, Vz_new, Δt,
                                      η, dx, dy, dz, nx, ny, nz, bnd)
    got      = Vx_new[2:nx+2, 3:ny, 3:nz]
    expected = reshape(prof_y[2:end-1], 1, :, 1) .+ 2c * η * Δt
    @test all(isapprox.(got, expected; rtol=1e-12))

    Vx .= 0.0
    for gz in 2:nz+1
        Vx[:, :, gz] .= prof_z[gz-1]
    end
    NS.diffuse_and_advect_velocities!(Vx, Vy, Vz, Vx_new, Vy_new, Vz_new, Δt,
                                      η, dx, dy, dz, nx, ny, nz, bnd)
    got      = Vx_new[2:nx+2, 3:ny, 3:nz]
    expected = reshape(prof_z[2:end-1], 1, 1, :) .+ 2c * η * Δt
    @test all(isapprox.(got, expected; rtol=1e-12))

    # normal velocity stays zero on the walls
    Vx .= 0.0
    Vy .= 0.0
    Vz .= 0.0
    Vy[2:end-1, 3:end-2, 2:end-1] .= 0.1
    Vz[2:end-1, 2:end-1, 3:end-2] .= 0.1
    NS.diffuse_and_advect_velocities!(Vx, Vy, Vz, Vx_new, Vy_new, Vz_new, Δt,
                                      η, dx, dy, dz, nx, ny, nz, bnd)
    @test maximum(abs, Vy_new[2:end-1, 2, 2:end-1])     < 1e-12
    @test maximum(abs, Vy_new[2:end-1, end-1, 2:end-1]) < 1e-12
    @test maximum(abs, Vz_new[2:end-1, 2:end-1, 2])     < 1e-12
    @test maximum(abs, Vz_new[2:end-1, 2:end-1, end-1]) < 1e-12

    # pressure solver: linear profile at rest in an empty channel
    Vx .= 0.0
    Vy .= 0.0
    Vz .= 0.0
    ωx .= 1.0
    ωy .= 1.0
    ωz .= 1.0
    ωy[:, [1, end], :] .= 0.0
    ωz[:, :, [1, end]] .= 0.0

    P[2:end-1, 2:end-1, 2:end-1] = [Pin + (Pout - Pin) * (xc[i] + lx / 2) / lx
                                    for i in 1:nx, j in 1:ny, k in 1:nz]
    P0 = copy(P)
    ndrel = 10
    nchck = 2ndrel
    niter = 50nx
    Δt = 0.05
    β = 0.8
    εtol = 1e-10
    me, = init_global_grid(nx+2, ny+2, nz+2; select_device=false, init_MPI=false)
    P, P_new, DP, DP_new = NS.solve_pressure!(P, P_new, β, DP, DP_new, RP, ZP, ZP0, ωx, ωy, ωz,
        Vx, Vy, Vz, θ̇, Pin, Pout, Δt, dx, dy, dz, nx, ny, nz, niter, nchck, ndrel, εtol, bnd, me, comm)

    @test P ≈ P0 atol=1e-9
    @test maximum(abs, RP) < 1e-8

    # projection: the corrected velocity is divergence free
    P     = @zeros(nx+2, ny+2, nz+2)
    P_new = @zeros(nx+2, ny+2, nz+2)
    DP    = @zeros(nx+2, ny+2, nz+2)

    for iz in 2:nz+1, iy in 2:ny+1, ix in 2:nx+2
        Vx[ix, iy, iz] = 0.5 * (1 - (2 * yc[iy-1] / ly)^2) * (1 - (2 * zc[iz-1] / lz)^2) +
                         0.1 * sin(2π * xv[ix-1] / lx)
    end
    for iz in 2:nz+1, iy in 2:ny+2, ix in 2:nx+1
        Vy[ix, iy, iz] = 0.05 * cos(2π * xc[ix-1] / lx) * cos(π * yv[iy-1] / ly)   # 0 on walls
    end
    for iz in 2:nz+2, iy in 2:ny+1, ix in 2:nx+1
        Vz[ix, iy, iz] = 0.05 * cos(2π * xc[ix-1] / lx) * cos(π * zv[iz-1] / lz)   # 0 on walls
    end
    P, P_new, DP, DP_new = NS.solve_pressure!(P, P_new, β, DP, DP_new, RP, ZP, ZP0, ωx, ωy, ωz,
        Vx, Vy, Vz, θ̇, Pin, Pout, Δt, dx, dy, dz, nx, ny, nz, niter, nchck, ndrel, εtol, bnd, me, comm)
    @test maximum(abs, P .- P0) > 1e-3
    NS.correct_velocities!(Vx, Vy, Vz, P, ωx, ωy, ωz, Pin, Pout, Δt, dx, dy, dz, nx, ny, nz, bnd)
    flux_div = @. (ωx[2:end, :, :] * Vx[3:end-1, 2:end-1, 2:end-1] - ωx[1:end-1, :, :] * Vx[2:end-2, 2:end-1, 2:end-1]) / dx +
                  (ωy[:, 2:end, :] * Vy[2:end-1, 3:end-1, 2:end-1] - ωy[:, 1:end-1, :] * Vy[2:end-1, 2:end-2, 2:end-1]) / dy +
                  (ωz[:, :, 2:end] * Vz[2:end-1, 2:end-1, 3:end-1] - ωz[:, :, 1:end-1] * Vz[2:end-1, 2:end-1, 2:end-2]) / dz
    @test maximum(abs, flux_div) < 1e-6

    finalize_global_grid(; finalize_MPI=false)
end

@testset "3D Reference test" begin
    Vc_test = NS.navier_stokes_3d(; nx=32, ny=16, nz=16, nt=50, do_visu=false, do_save=false,
                                  init_mpi=false, finalize_mpi=false)
    Vc_ref = load(joinpath(@__DIR__, "ref_NSEGPU_Vc_3d.jld2"), "Vc_g")
    @test maximum(abs.(Vc_ref .- Vc_test)) < 1e-8
end

@testset "3D duct flow" begin
    # no cylinder: steady laminar flow through a square duct (series solution)
    η, f, L, n = 1.0, 0.1, 10.0, 16
    Vc = NS.navier_stokes_3d(; nx=32, ny=n, nz=n, nt=1200, η, f,
                             geometry=NS.Cylinder(0.0, 0.0, (-5.0, 0.05, 0.0)),
                             do_visu=false, do_save=false, init_mpi=false, finalize_mpi=false)
    s = LinRange(-L/2 + L/2n, L/2 - L/2n, n)   # cell centres in y and z
    a = L / 2
    duct(y, z) = 16a^2 * f / (η * π^3) *
                 sum((-1)^((k - 1) ÷ 2) * (1 - cosh(k*π*z / 2a) / cosh(k*π / 2)) * cos(k*π*y / 2a) / k^3
                     for k in 1:2:99)
    Vx = [duct(y, z) for y in s, z in s]
    @test maximum(abs, Vc .- reshape(Vx, 1, n, n)) / maximum(Vx) < 1e-2
end

MPI.Finalize()
