using Test

@testset "Navier-Stokes" begin
    #for file in ("test2D.jl")#, "test3D.jl")
        #test = joinpath(@__DIR__, file)
        test = joinpath(@__DIR__, "test2D.jl")
        cmd = `$(Base.julia_cmd()) --threads 2 --project=$(Base.active_project()) $test`
        @test success(pipeline(cmd; stdout, stderr))
    #end
end