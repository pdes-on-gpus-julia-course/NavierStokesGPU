using Test


include(joinpath(@__DIR__, "../src", "NavierStokesGPU.jl"))

@testset "3D NSE" begin

    nx, ny, nz = 8, 6, 4
    dx, dy, dz = 1.0, 1.0, 1.0
    λ = 2.0
    dt = 0.01

    ### reference test
end