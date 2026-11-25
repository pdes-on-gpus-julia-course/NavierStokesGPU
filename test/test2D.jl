using Test
using NavierStokesGPU
using ParallelStencil

@init_parallel_stencil(Threads, Float64, 2, inbounds=true)
#include(joinpath(@__DIR__, "../src", "NavierStokesGPU.jl"))

const ns = NavierStokesGPU

@testset "2D Kernel tests" begin

    nx, ny = 8, 6
    dx, dy = 1.0, 1.0
    λ = 2.0
    dt = 0.01

    # @testset "copy to extended grid" begin
    #     V = rand(nx, ny)
    #     V_ext = zeros(nx + 2, ny + 2)

    #     @parallel (1:nx, 1:ny) ns.copy_to_ext!(V_ext, V)

    #     @test V_ext[2:nx+1, 2:ny+1] ≈ V
    # end
end
