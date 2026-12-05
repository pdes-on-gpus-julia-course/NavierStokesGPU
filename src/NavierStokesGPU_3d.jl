module NavierStokesGPU_3d

include("backend.jl")

export navier_stokes_3d
export Cylinder, Airfoil, Ellipse, Rectangle, CompoundShape
export set_backend!, set_backend_gpu!, set_backend_cpu!

@static if USE_GPU
    using CUDA
end
using CairoMakie
using Printf
using LinearAlgebra
using ParallelStencil
using ParallelStencil.FiniteDifferences3D
using ImplicitGlobalGrid
import MPI
using AcceleratedKernels
using JLD2

@static if USE_GPU
    @init_parallel_stencil(CUDA, Float64, 3, inbounds=true)
else
    @init_parallel_stencil(Threads, Float64, 3, inbounds=true)
end

include("geometry_3d.jl")
include("visualization_3d.jl")
include("kernel_3d.jl")
include("solver_3d.jl")

end # module NavierStokesGPU_3d
