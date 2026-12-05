module NavierStokesGPU_2d

include("backend.jl")

export navier_stokes_2d
export Cylinder, Airfoil, Ellipse, Rectangle, CompoundShape
export set_backend!, set_backend_gpu!, set_backend_cpu!

@static if USE_GPU
    using CUDA
end
using CairoMakie
using Printf
using LinearAlgebra
using ParallelStencil
using ParallelStencil.FiniteDifferences2D
using ImplicitGlobalGrid
import MPI
using AcceleratedKernels
using JLD2

@static if USE_GPU
    @init_parallel_stencil(CUDA, Float64, 2, inbounds=true)
else
    @init_parallel_stencil(Threads, Float64, 2, inbounds=true)
end

include("geometry_2d.jl")
include("visualization_2d.jl")
include("kernel_2d.jl")
include("solver_2d.jl")

end # module NavierStokesGPU_2d
