# Single-device kernel benchmark in 3D: times each solver kernel on an nx × ny × nz grid and prints its
# effective memory throughput T_eff, next to the throughput of a plain copy kernel (T_peak).
#
# usage: julia --project scripts/benchmark/bench_kernels_3d.jl [nx] [ny] [nz]   (default 256 256 256)
using NavierStokesGPU, ParallelStencil, ImplicitGlobalGrid, BenchmarkTools, Printf
import MPI
const NS = NavierStokesGPU.D3

@static if NavierStokesGPU.USE_GPU
    using CUDA
    @init_parallel_stencil(CUDA, Float64, 3, inbounds=true)
    sync() = CUDA.synchronize()
else
    @init_parallel_stencil(Threads, Float64, 3, inbounds=true)
    sync() = nothing
end

@parallel_indices (ix, iy, iz) function copy3D!(B, A)
    B[ix, iy, iz] = A[ix, iy, iz]
    return nothing
end

# read only: the store never happens, but keeps the reads from being optimised away
@parallel_indices (ix, iy, iz) function read3D!(C, A, B)
    s = A[ix, iy, iz] + B[ix, iy, iz]
    s == -1.0 && (C[ix, iy, iz] = s)
    return nothing
end

@parallel_indices (ix, iy, iz) function write3D!(A, B, v)
    A[ix, iy, iz] = v
    B[ix, iy, iz] = v
    return nothing
end

"""Time `f()` (followed by a device sync) and return (seconds, T_eff in GB/s) for `nbytes` moved."""
function timeit(f, nbytes)
    f(); sync()                             # warm-up / compilation
    t = @belapsed ($f(); sync())
    return t, nbytes / t / 1e9
end

function bench_kernels(nx, ny, nz)
    lx, ly, lz, η, f = 20.0, 10.0, 10.0, 1e-3, 1.0
    Pin, Pout = f * lx, 0.0
    β  = 0.8
    α  = 0.99 * (1 + β)
    Δt = 2e-4

    # single rank: every side of the local domain is a physical boundary
    me, dims, nprocs, coords, comm = init_global_grid(nx+2, ny+2, nz+2; select_device=false, quiet=true)
    bnd = (true, true, true, true, true, true)
    dx, dy, dz = lx / nx, ly / ny, lz / nz
    _dx, _dy, _dz, _dx_half = 1.0 / dx, 1.0 / dy, 1.0 / dz, 2.0 / dx
    xc = LinRange(-lx/2 + dx/2, lx/2 - dx/2, nx); xv = LinRange(-lx/2, lx/2, nx+1)
    yc = LinRange(-ly/2 + dy/2, ly/2 - dy/2, ny); yv = LinRange(-ly/2, ly/2, ny+1)
    zc = LinRange(-lz/2 + dz/2, lz/2 - dz/2, nz); zv = LinRange(-lz/2, lz/2, nz+1)

    P  = @zeros(nx+2, ny+2, nz+2); P_new  = @zeros(nx+2, ny+2, nz+2)
    DP = @zeros(nx+2, ny+2, nz+2); DP_new = @zeros(nx+2, ny+2, nz+2)
    RP = @zeros(nx, ny, nz); ZP = @zeros(nx, ny, nz); θ = @zeros(nx, ny, nz)
    Vx = @zeros(nx+3, ny+2, nz+2); Vx_new = @zeros(nx+3, ny+2, nz+2)
    Vy = @zeros(nx+2, ny+3, nz+2); Vy_new = @zeros(nx+2, ny+3, nz+2)
    Vz = @zeros(nx+2, ny+2, nz+3); Vz_new = @zeros(nx+2, ny+2, nz+3)
    ωx = @zeros(nx+1, ny, nz);     ωy = @zeros(nx, ny+1, nz);     ωz = @zeros(nx, ny, nz+1)

    NS.compute_fractions!(ωx, ωy, ωz, NS.Cylinder(1.0, 5.0, (-5.0, 0.05, 0.0)), xc, yc, zc, xv, yv, zv, dx, dy, dz)
    ωy[:, 1, :] .= 0.0; ωy[:, end, :] .= 0.0
    ωz[:, :, 1] .= 0.0; ωz[:, :, end] .= 0.0
    P_cpu = zeros(nx+2, ny+2, nz+2)
    for i in 2:nx+1; P_cpu[i, :, :] .= Pin + (Pout - Pin) * (xc[i-1] + lx/2) / lx; end
    copyto!(P, P_cpu)

    B   = sizeof(Float64)
    nV  = length(Vx) + length(Vy) + length(Vz)
    nP  = nx * ny * nz                # physical pressure cells
    full = (1:nx+2, 1:ny+2, 1:nz+2)
    cells = (1:nx, 1:ny, 1:nz)

    results = [
        # name                            kernel call                                                             bytes moved
        "copy (T_peak)"                  => timeit(() -> @parallel(full, copy3D!(P_new, P)),                     2 * length(P) * B),
        "read only (2 arrays)"           => timeit(() -> @parallel(full, read3D!(DP_new, P, P_new)),             2 * length(P) * B),
        "write only (2 arrays)"          => timeit(() -> @parallel(full, write3D!(DP_new, P_new, 1.0)),          2 * length(P) * B),
        # read Vx, Vy, Vz + write Vx_new, Vy_new, Vz_new
        "diffuse_and_advect_velocities!" => timeit(() -> NS.diffuse_and_advect_velocities!(Vx, Vy, Vz, Vx_new, Vy_new, Vz_new,
                                                         Δt, η, dx, dy, dz, nx, ny, nz, bnd), 2nV * B),
        # 6 reads (P, DP, θ, ωx, ωy, ωz) + 4 writes (P_new, RP, ZP, DP_new)
        "residual_and_step!"             => timeit(() -> @parallel(cells, NS.residual_and_step!(RP, ZP, DP, DP_new, P, P_new, θ, ωx, ωy, ωz,
                                                         Pin, Pout, α, Δt, 1/Δt, _dx, _dy, _dz, _dx_half, β, bnd)), 10nP * B),
        # 6 reads + 2 writes (P_new, DP_new)
        "residual_fast!"                 => timeit(() -> @parallel(cells, NS.residual_fast!(DP, DP_new, P, P_new, θ, ωx, ωy, ωz,
                                                         Pin, Pout, α, Δt, 1/Δt, _dx, _dy, _dz, _dx_half, β, bnd)), 8nP * B),
        # read + write Vx, Vy, Vz; read P, ωx, ωy, ωz once each
        "correct_velocities!"            => timeit(() -> NS.correct_velocities!(Vx, Vy, Vz, P, ωx, ωy, ωz, Pin, Pout, Δt, dx, dy, dz, nx, ny, nz, bnd),
                                                  (2nV + length(P) + length(ωx) + length(ωy) + length(ωz)) * B),
        # writes the ghost faces of Vx, Vy, Vz on all six sides
        "set_boundary_cells!"            => timeit(() -> NS.set_boundary_cells!(Vx, Vy, Vz, nx, ny, nz, bnd),
                                                  6 * (ny * nz + nx * nz + nx * ny) * B),
    ]

    @printf("Benchmark on %d × %d × %d grid (Float64, %s):\n", nx, ny, nz, NavierStokesGPU.USE_GPU ? "CUDA" : "Threads")
    for (name, (t, teff)) in results
        @printf("  %-32s %9.3f ms  |  T_eff: %8.2f GB/s\n", name, 1e3t, teff)
    end
    finalize_global_grid()
end

nx = length(ARGS) > 0 ? parse(Int, ARGS[1]) : 256
ny = length(ARGS) > 1 ? parse(Int, ARGS[2]) : nx
nz = length(ARGS) > 2 ? parse(Int, ARGS[3]) : ny
bench_kernels(nx, ny, nz)
