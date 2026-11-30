using Test
using NavierStokesGPU
using ParallelStencil

@init_parallel_stencil(Threads, Float64, 2, inbounds=true)

const NS = NavierStokesGPU

@testset "2D Kernel tests" begin

    lx , ly =20.0, 10.0
    η=1e-2
    f=1.0
    Pin = f * lx
    Pout = 0.0
    nx, ny = 32, 16
    geometry=NS.Cylinder(1.0, (-5., 0.05)) # r, center: (x,y)
    dx, dy = lx / nx, ly / ny

    xc = LinRange(-lx/2+dx/2, lx/2-dx/2, nx)
    yc = LinRange(-ly/2+dy/2, ly/2-dy/2, ny)
    xv = LinRange(-lx/2, lx/2, nx+1)
    yv = LinRange(-ly/2, ly/2, ny+1)

    P    = @zeros(nx, ny)     # pressure
    P_new = @zeros(nx, ny)    # temporary pressure storage during computation
    Vx   = @zeros(nx+3, ny+2)   # x-velocity, boundary faces included: inflow and outflow
    Vy   = @zeros(nx+2, ny+3)   # y-velocity, zero on the walls
    Vx_new   = @zeros(nx+3, ny+2)   # temporary storage
    Vy_new   = @zeros(nx+2, ny+3)   # temporary storage
    DP   = @zeros(nx, ny)     # pressure search vector
    DP_new  = @zeros(nx, ny)  # pressure search vector, temporary storage during computation
    RP   = @zeros(nx, ny)     # continuity residual
    ZP   = @zeros(nx, ny)     # preconditioned residual
    ZP0  = @zeros(nx, ny)     # preconditioned residual history
    QP   = @zeros(nx, ny)     # preconditioner
    θ̇    = @zeros(nx, ny)     # velocity divergence
    # velocities extended with ghost cells: zero gradient at the inlet and outlet, no slip at the walls
    Vxe  = @zeros(nx+3, ny+2)
    Vye  = @zeros(nx+2, ny+3)

    # water volume fractions of the faces, zero on the walls
    ωx   = @zeros(nx+1, ny)
    ωy   = @zeros(nx, ny+1)
    # vorticity in the interior vertices and velocity magnitude in cell centres
    Ωz   = @zeros(nx-1, ny-1)
    Vc   = @zeros(nx, ny)


    Vx = fill(2.0, nx + 3, ny + 2)
    Vy = fill(4.0, nx + 2, ny + 3)

    Δt = NS.compute_timestep(Vx, Vy, dx, dy, η, f)

    Δta = min(dx / 2.0, dy / 4.0) / 2.1
    Δtd = min(dx, dy)^2 / η / 4.1
    Δtf = sqrt(min(dx, dy) / f) / 2.1

    @test Δt ≈ min(Δta, Δtd, Δtf)
    @test Δt > 0.0

    # Boundary conditions
    Vx = rand(nx + 3, ny + 2)
    Vy = rand(nx + 2, ny + 3)

    NS.set_boundary_cells!(Vx, Vy, nx, ny)

    # Left and right Neumann conditions for Vx
    @test Vx[1, 2:ny+1] ≈ Vx[2, 2:ny+1]
    @test Vx[end, 2:ny+1] ≈ Vx[end-1, 2:ny+1]

    # Top and bottom no-slip conditions for Vx
    @test Vx[2:nx+2, 1] ≈ -Vx[2:nx+2, 2]
    @test Vx[2:nx+2, end] ≈ -Vx[2:nx+2, end-1]

    # Left and right Neumann conditions for Vy
    @test Vy[1, 2:ny+2] ≈ Vy[2, 2:ny+2]
    @test Vy[end, 2:ny+2] ≈ Vy[end-1, 2:ny+2]

    # Top and bottom no-slip conditions for Vy
    # @test Vy[2:nx+1, 1] ≈ -Vy[2:nx+1, 2]
    # @test Vy[2:nx+1, end] ≈ -Vy[2:nx+1, end-1]

    # test geometry calculations
    # cylinder with no radius
    NS.compute_fractions!(ωx, ωy, NS.Cylinder(0.0, (-5.0, 0.05)), xc, yc, xv, yv, dx, dy)
    @test all(==(1.0), ωx)                             # r = 0: nothing is blocked
    @test all(==(1.0), ωy[:, 2:end-1])
    @test all(==(0.0), ωy[:, [1, end]])

    # cylinder r=1.0
    NS.compute_fractions!(ωx, ωy, NS.Cylinder(1.0, (-5.0, 0.05)), xc, yc, xv, yv, dx, dy)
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
                                          η, dx, dy, nx, ny)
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
    NS.diffuse_and_advect_velocities!(Vx, Vy, Vx_new, Vy_new, Δt, η, dx, dy, nx, ny)
    got      = Vx_new[2:nx+2, 3:ny]
    expected = prof[2:end-1]' .+ 2c * η * Δt
    @test all(isapprox.(got, expected; rtol=1e-12))

    # currently fails as zero is imposed at ly/2 + dy
    # check vy == 0 at y-bounds of the physical domain

    # BROKEN TEST
    # Vx .= 0.0
    # Vy .= 0.0

    # Vy[2:end-1, 3:end-2] .= 0.1
    # NS.diffuse_and_advect_velocities!(Vx, Vy, Vx_new, Vy_new, Δt, η, dx, dy, nx, ny)
    # @test maximum(abs, Vy_new[2:end-1, 2])       < 1e-12
    # @test maximum(abs, Vy_new[2:end-1, end-1])   < 1e-12

    # check pressure solver
    η=1e-3
    f=1.0
    # check linear profile at rest
    Vx .= 0.0
    Vy .= 0.0

    # empty domain
    P = [Pin + (Pout - Pin) * (xc[i] + lx / 2) / lx for i in 1:nx, j in 1:ny]
    P0 = copy(P)
    ndrel = 10
    nchck = 2ndrel
    niter = 20nx
    Δt = 0.05
    β = 0.8
    εtol = 1e-10

    NS.solve_pressure!(P, P_new, β, DP, DP_new, RP, ZP, ZP0, QP, ωx, ωy,
        Vx, Vy, Pin, Pout, Δt, dx, dy, nx, ny, niter, nchck, ndrel, εtol)

    @test P ≈ P0 atol=1e-9
    @test maximum(abs, RP) < 1e-8

    # Test projection
    P    = @zeros(nx, ny)     # pressure
    P_new = @zeros(nx, ny)    # temporary pressure storage during computation
    Vx   = @zeros(nx+3, ny+2)   # x-velocity, boundary faces included: inflow and outflow
    Vy   = @zeros(nx+2, ny+3)   # y-velocity, zero on the walls
    DP   = @zeros(nx, ny)     # pressure search vector
    RP   = @zeros(nx, ny)     # continuity residual
    ZP   = @zeros(nx, ny)     # preconditioned residual
    man_flux_div = @zeros(nx, ny)     # preconditioned residual history

    for iy in 2:ny+1, ix in 2:nx+2
        Vx[ix, iy] = 0.5 * (1 - (2 * yc[iy-1] / ly)^2) + 0.1 * sin(2π * xv[ix-1] / lx)
    end
    for iy in 2:ny+2, ix in 2:nx+1
        Vy[ix, iy] = 0.05 * cos(2π * xc[ix-1] / lx) * cos(π * yv[iy-1] / ly)  # 0 on walls
    end
    NS.solve_pressure!(P, P_new, β, DP, DP_new, RP, ZP, ZP0, QP, ωx, ωy,
        Vx, Vy, Pin, Pout, Δt, dx, dy, nx, ny, niter, nchck, ndrel, εtol)
    @test maximum(abs, P .- P0) > 1e-3
    NS.correct_velocities!(Vx, Vy, P, ωx, ωy, Pin, Pout, Δt, dx, dy, nx, ny)
    @. man_flux_div = 
        (ωx[2:end, :] * Vx[3:end-1, 2:end-1] - ωx[1:end-1, :] * Vx[2:end-2, 2:end-1]) / dx +
        (ωy[:, 2:end] * Vy[2:end-1, 3:end-1] - ωy[:, 1:end-1] * Vy[2:end-1, 2:end-2]) / dy
    @test maximum(abs, man_flux_div) < 1e-6
end

@testset "Reference tests" begin
    nx, ny = 32, 16
    Vc_test   = @zeros(nx, ny)
    vc_ref = [3.7343299423987286 4.211752538446372 4.221818762506971 4.168722112525478 4.069592268026407 3.851086578505485 3.4153033919231364 2.0588883362585233; 
              3.6720057811784677 4.144447130569383 4.159185746404551 4.111311259735628 4.020866716143509 3.8226053892525984 3.433080758359052 2.2568525942067925; 
              3.6266454593279316 4.080796169089699 4.099214981730838 4.057622177583816 3.9768789378352176 3.7986351197186368 3.453336041799485 2.4259404348672104]
    Vc_test = NS.navier_stokes_2d(; nx=nx, ny=ny, nt=50, do_visu=false)
    @test Vc_test[15:17, 1:8] ≈ vc_ref atol=1e-9
end