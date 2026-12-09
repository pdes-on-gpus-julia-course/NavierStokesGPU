module NavierStokesGPU

include("backend.jl")

export set_backend!, set_backend_gpu!, set_backend_cpu!

module D2
    export navier_stokes_2d
    export Cylinder, Airfoil, Ellipse, Rectangle, CompoundShape
    using ParallelStencil
    using ParallelStencil.FiniteDifferences2D
    using ..NavierStokesGPU: USE_GPU
    include("imports.jl")
    @static if USE_GPU
        using CUDA
        @init_parallel_stencil(CUDA, Float64, 2, inbounds=true)
    else
        @init_parallel_stencil(Threads, Float64, 2, inbounds=true)
    end

    include("communication.jl")
    include("geometry_2d.jl")
    include("visualization_2d.jl")
    include("kernel_2d.jl")
    include("solver_2d.jl")
end # module D2

module D3
    export Cylinder, Airfoil, Ellipsoid, Cuboid, CompoundShape
    using ParallelStencil
    using ParallelStencil.FiniteDifferences3D
    using ..NavierStokesGPU: USE_GPU
    include("imports.jl")
    @static if USE_GPU
        using CUDA
        @init_parallel_stencil(CUDA, Float64, 3, inbounds=true)
    else
        @init_parallel_stencil(Threads, Float64, 3, inbounds=true)
    end

    include("communication.jl")
    include("geometry_3d.jl")
    # include("visualization_3d.jl")   # still the 2D version
    include("kernel_3d.jl")
    # include("solver_3d.jl")          # still the 2D version
end # module D3

end # module NavierStokesGPU
