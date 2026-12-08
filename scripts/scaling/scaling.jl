# Weak/strong scaling benchmark.
# Runs a few full time steps with a fixed number of pressure iterations (no early exit),
# so the work per step only depends on the grid size.
#
# usage: julia --project scripts/scaling/scaling.jl <weak|strong> <N> [outfile] [hide]
#   weak:   N x N cells per GPU
#   strong: N x N cells in total
#   hide:   hide the communication (default true; always off on a single GPU)
using NavierStokesGPU, ParallelStencil, ImplicitGlobalGrid, CUDA, Printf
import MPI
const NS = NavierStokesGPU.D2
@init_parallel_stencil(CUDA, Float64, 2, inbounds=true)

function run_steps!(Vx, Vy, Vx_new, Vy_new, P, P_new, DP, DP_new, RP, ZP, ZP0, QP, θ, ωx, ωy,
                    Pin, Pout, η, f, dx, dy, nx, ny, niter, nt, bnd, me, comm, hide_comm)
    for it in 1:nt
        Δt = NS.compute_timestep(Vx, Vy, dx, dy, η, f, comm)
        NS.diffuse_and_advect_velocities!(Vx, Vy, Vx_new, Vy_new, Δt, η, dx, dy, nx, ny, bnd)
        Vx, Vx_new = Vx_new, Vx
        Vy, Vy_new = Vy_new, Vy
        # εtol < 0: never converges, always does niter iterations
        NS.solve_pressure!(P, P_new, 0.8, DP, DP_new, RP, ZP, ZP0, QP, ωx, ωy, Vx, Vy, θ,
                           Pin, Pout, Δt, dx, dy, nx, ny, niter, 20, 10, -1.0, bnd, me, comm; hide_comm)
        NS.correct_velocities!(Vx, Vy, P, ωx, ωy, Pin, Pout, Δt, dx, dy, nx, ny, bnd; hide_comm)
    end
    CUDA.synchronize()
end

function main()
    mode, N = ARGS[1], parse(Int, ARGS[2])
    outfile = length(ARGS) > 2 ? ARGS[3] : "scaling_$mode.csv"
    hide = length(ARGS) > 3 ? parse(Bool, ARGS[4]) : true
    niter, nt = 1000, 5

    MPI.Init()
    np = MPI.Comm_size(MPI.COMM_WORLD)
    d  = MPI.Dims_create(np, [0, 0, 1])
    nx, ny = mode == "weak" ? (N, N) : (N ÷ d[1], N ÷ d[2])
    me, dims, nprocs, coords, comm = init_global_grid(nx+2, ny+2, 1; dimx=d[1], dimy=d[2], dimz=1,
                                                    init_MPI=false, select_device=false)
    nxg, nyg = nx_g() - 2, ny_g() - 2
    hide_comm = hide && nprocs > 1

    lx, ly, η, f = 20.0, 10.0, 1e-3, 1.0
    Pin, Pout = f * lx, 0.0
    dx, dy = lx / nxg, ly / nyg
    bnd = (coords[1] == 0, coords[1] == dims[1]-1, coords[2] == 0, coords[2] == dims[2]-1)
    x0, y0 = -lx/2 + coords[1]*nx*dx, -ly/2 + coords[2]*ny*dy
    xc = LinRange(x0 + dx/2, x0 + nx*dx - dx/2, nx); xv = LinRange(x0, x0 + nx*dx, nx+1)
    yc = LinRange(y0 + dy/2, y0 + ny*dy - dy/2, ny); yv = LinRange(y0, y0 + ny*dy, ny+1)

    P  = @zeros(nx+2, ny+2); P_new  = @zeros(nx+2, ny+2)
    DP = @zeros(nx+2, ny+2); DP_new = @zeros(nx+2, ny+2)
    RP = @zeros(nx, ny); ZP = @zeros(nx, ny); ZP0 = @zeros(nx, ny); QP = @zeros(nx, ny); θ = @zeros(nx, ny)
    Vx = @zeros(nx+3, ny+2); Vx_new = @zeros(nx+3, ny+2)
    Vy = @zeros(nx+2, ny+3); Vy_new = @zeros(nx+2, ny+3)
    ωx = @zeros(nx+1, ny);   ωy = @zeros(nx, ny+1)

    NS.compute_fractions!(ωx, ωy, NS.Cylinder(1.0, (-5.0, 0.05)), xc, yc, xv, yv, dx, dy)
    bnd[3] && (ωy[:, 1]   .= 0.0)
    bnd[4] && (ωy[:, end] .= 0.0)
    @. QP = (ωx[1:end-1, :] + ωx[2:end, :]) / dx^2 + (ωy[:, 1:end-1] + ωy[:, 2:end]) / dy^2
    @. QP = ifelse(QP > 0, inv(QP), 0.0)
    @views @. P[2:end-1, 2:end-1] = Pin + (Pout - Pin) * (xc + lx/2) / lx + 0 * yc'
    update_halo!(P)

    args = (Vx, Vy, Vx_new, Vy_new, P, P_new, DP, DP_new, RP, ZP, ZP0, QP, θ, ωx, ωy,
            Pin, Pout, η, f, dx, dy, nx, ny)
    run_steps!(args..., niter, 1, bnd, me, comm, hide_comm)   # warmup / compilation

    MPI.Barrier(comm)
    t0 = time()
    run_steps!(args..., niter, nt, bnd, me, comm, hide_comm)
    t = MPI.Allreduce(time() - t0, MPI.MAX, comm)

    if me == 0
        t_step = t / nt
        @printf("%s np=%d dims=%dx%d local=%dx%d global=%dx%d  t_step=%.4f s  t_iter=%.4f ms  hide=%s\n",
                mode, nprocs, dims[1], dims[2], nx, ny, nxg, nyg, t_step, 1e3 * t_step / niter, hide_comm)
        isfile(outfile) || write(outfile, "mode,np,dimx,dimy,nx,ny,nxg,nyg,niter,t_step\n")
        open(io -> println(io, join((mode, nprocs, dims[1], dims[2], nx, ny, nxg, nyg, niter, t_step), ",")),
             outfile, "a")
    end
    finalize_global_grid()
end

main()
