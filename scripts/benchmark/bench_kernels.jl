# Single-device kernel benchmark: times each solver kernel on an nx × ny grid and prints its
# effective memory throughput T_eff, next to the throughput of a plain copy kernel (T_peak).
#
# usage: julia --project scripts/benchmark/bench_kernels.jl [nx] [ny]   (default 1024 1024)
using NavierStokesGPU, ParallelStencil, ImplicitGlobalGrid, BenchmarkTools, Printf
import MPI
const NS = NavierStokesGPU.D2
@static if NavierStokesGPU.USE_GPU
    using CUDA
    @init_parallel_stencil(CUDA, Float64, 2, inbounds=true)
    sync() = CUDA.synchronize()
else
    @init_parallel_stencil(Threads, Float64, 2, inbounds=true)
    sync() = nothing
end
include("kernel_baseline.jl")

@parallel_indices (ix, iy) function copy2D!(B, A)
    B[ix, iy] = A[ix, iy]
    return nothing
end

# read only: the store never happens, but keeps the reads from being optimised away
@parallel_indices (ix, iy) function read2D!(C, A, B)
    s = A[ix, iy] + B[ix, iy]
    s == -1.0 && (C[ix, iy] = s)
    return nothing
end

@parallel_indices (ix, iy) function write2D!(A, B, v)
    A[ix, iy] = v
    B[ix, iy] = v
    return nothing
end

"""Time `f()` (followed by a device sync) and return (seconds, T_eff in GB/s) for `nbytes` moved."""
function timeit(f, nbytes)
    f(); sync()                             # warm-up / compilation
    t = @belapsed ($f(); sync())
    return t, nbytes / t / 1e9
end

function bench_kernels(nx, ny)
    lx, ly, η, f = 20.0, 10.0, 1e-3, 1.0
    Pin, Pout = f * lx, 0.0
    β  = 0.8
    α  = 0.99 * (1 + β)
    Δt = 2e-4

    # single rank: every side of the local domain is a physical boundary
    me, dims, nprocs, coords, comm = init_global_grid(nx+2, ny+2, 1; select_device=false, quiet=true)
    bnd = (true, true, true, true)
    dx, dy = lx / nx, ly / ny
    _dx, _dy, _dx_half = 1.0 / dx, 1.0 / dy, 2.0 / dx
    xc = LinRange(-lx/2 + dx/2, lx/2 - dx/2, nx); xv = LinRange(-lx/2, lx/2, nx+1)
    yc = LinRange(-ly/2 + dy/2, ly/2 - dy/2, ny); yv = LinRange(-ly/2, ly/2, ny+1)

    P  = @zeros(nx+2, ny+2); P_new  = @zeros(nx+2, ny+2)
    DP = @zeros(nx+2, ny+2); DP_new = @zeros(nx+2, ny+2)
    RP = @zeros(nx, ny); ZP = @zeros(nx, ny); QP = @zeros(nx, ny); θ = @zeros(nx, ny)
    Vx = @zeros(nx+3, ny+2); Vx_new = @zeros(nx+3, ny+2)
    Vy = @zeros(nx+2, ny+3); Vy_new = @zeros(nx+2, ny+3)
    ωx = @zeros(nx+1, ny);   ωy = @zeros(nx, ny+1)

    NS.compute_fractions!(ωx, ωy, NS.Cylinder(1.0, (-5.0, 0.05)), xc, yc, xv, yv, dx, dy)
    ωy[:, 1] .= 0.0; ωy[:, end] .= 0.0
    @. QP = (ωx[1:end-1, :] + ωx[2:end, :]) / dx^2 + (ωy[:, 1:end-1] + ωy[:, 2:end]) / dy^2
    @. QP = ifelse(QP > 0, inv(QP), 0.0)
    @views @. P[2:end-1, 2:end-1] = Pin + (Pout - Pin) * (xc + lx/2) / lx + 0 * yc'

    B   = sizeof(Float64)
    nV  = length(Vx) + length(Vy)
    nP  = nx * ny                     # physical pressure cells

    results = [
        # name                            kernel call                                                             bytes moved
        "copy (T_peak)"                  => timeit(() -> @parallel((1:nx+2, 1:ny+2), copy2D!(P_new, P)),          2 * length(P) * B),
        "read only (2 arrays)"           => timeit(() -> @parallel((1:nx+2, 1:ny+2), read2D!(DP_new, P, P_new)),  2 * length(P) * B),
        "write only (2 arrays)"          => timeit(() -> @parallel((1:nx+2, 1:ny+2), write2D!(DP_new, P_new, 1.0)), 2 * length(P) * B),
        "diffuse_velocities! (baseline)" => timeit(() -> diffuse_velocities!(Vx, Vy, Vx_new, Vy_new, Δt, η, dx, dy, nx, ny, bnd), 2nV * B),
        "advect_velocities! (baseline)"  => timeit(() -> advect_velocities!(Vx, Vy, Vx_new, Vy_new, Δt, dx, dy, nx, ny, bnd),     2nV * B),
        "diffuse_and_advect_velocities!" => timeit(() -> NS.diffuse_and_advect_velocities!(Vx, Vy, Vx_new, Vy_new, Δt, η, dx, dy, nx, ny, bnd), 2nV * B),
        # 6 reads (P, DP, QP, θ, ωx, ωy) + 4 writes (P_new, RP, ZP, DP_new)
        "residual_and_step!"             => timeit(() -> @parallel((1:nx, 1:ny), NS.residual_and_step!(RP, ZP, DP, DP_new, QP, P, P_new, θ, ωx, ωy,
                                                         Pin, Pout, α, Δt, 1/Δt, _dx, _dy, _dx_half, β, bnd)), 10nP * B),
        # 6 reads + 2 writes (P_new, DP_new)
        "residual_fast!"                 => timeit(() -> @parallel((1:nx, 1:ny), NS.residual_fast!(DP, DP_new, QP, P, P_new, θ, ωx, ωy,
                                                         Pin, Pout, α, Δt, 1/Δt, _dx, _dy, _dx_half, β, bnd)), 8nP * B),
        # read + write Vx, Vy; read P, ωx, ωy once each
        "correct_velocities!"            => timeit(() -> NS.correct_velocities!(Vx, Vy, P, ωx, ωy, Pin, Pout, Δt, dx, dy, nx, ny, bnd),
                                                  (2nV + length(P) + length(ωx) + length(ωy)) * B),
        "set_boundary_cells!"            => timeit(() -> NS.set_boundary_cells!(Vx, Vy, nx, ny, bnd),             (4nx + 4ny) * B),
    ]

    @printf("Benchmark on %d × %d grid (Float64, %s):\n", nx, ny, NavierStokesGPU.USE_GPU ? "CUDA" : "Threads")
    for (name, (t, teff)) in results
        @printf("  %-32s %9.3f ms  |  T_eff: %8.2f GB/s\n", name, 1e3t, teff)
    end
    finalize_global_grid()
end

nx = length(ARGS) > 0 ? parse(Int, ARGS[1]) : 1024
ny = length(ARGS) > 1 ? parse(Int, ARGS[2]) : nx
bench_kernels(nx, ny)
