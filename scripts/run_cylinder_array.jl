# scripts/run_cylinder_array.jl: flow through a staggered array of 11 small cylinders,
# a simple model of a porous medium. The middle column is shifted slightly to break the symmetry.
# usage: USE_GPU=true julia --project scripts/run_cylinder_array.jl [nx ny nt nvis]
using NavierStokesGPU
const NS = NavierStokesGPU

r = 0.5
cylinders = NS.AbstractGeometry[]
for x in (-7.0, -3.0), y in (-3.0, -1.0, 1.0, 3.0)
    push!(cylinders, NS.Cylinder(r, (x, y)))
end
for y in (-2.0, 0.0, 2.0)
    push!(cylinders, NS.Cylinder(r, (-5.0, y + 0.05)))
end
array = NS.CompoundShape(cylinders)

nx, ny, nt, nvis = length(ARGS) == 4 ? parse.(Int, ARGS) : (1024, 512, 18000, 25)
NS.navier_stokes_2d(; nx, ny, nt, nvis, do_save=false, geometry=array, visu_file="out/cylinder_array.mp4")
