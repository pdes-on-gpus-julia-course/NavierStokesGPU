# scripts/shedding.jl: onset of vortex shedding, second verification test of the task description
# runs the cylinder at increasing Re and prints whether the oscillation of Vy in the wake
# (2.5 D behind the cylinder) grows or decays
# usage: julia --project scripts/shedding.jl
using NavierStokesGPU, JLD2, Printf
using NavierStokesGPU.D2: navier_stokes_2d
import MPI
MPI.Init()   # several runs in one process: initialise MPI once here

η, D = 0.02, 2.0
nx, ny, nt = 512, 256, 150000
# Amplitude defined as half the peak-to-peak oscillation of v in the time window t1 < t < t2
amplitude(t, v, t1, t2) = (maximum(v[t1 .< t .< t2]) - minimum(v[t1 .< t .< t2])) / 2

@printf("%8s %8s %12s %12s %12s\n", "f", "Re", "A(t=150)", "A(end)", "σ")
for f in (0.004, 0.006, 0.008, 0.010, 0.012, 0.014)  # test different forces
    file = "out/shedding_f$f.jld2"
    Vc = navier_stokes_2d(; nx, ny, nt, η, f, probe=(nx ÷ 2 + 1, ny ÷ 2 + 1), do_visu=false,
                          save_file=file, init_mpi=false, finalize_mpi=false)
    t, V = load(file, "t_probe", "V_probe")
    Vy = (V[:, 3] .+ V[:, 4]) ./ 2              # Calculate Vy in the cell centre
    Re = sum(Vc[1, :]) / ny * D / η             # Reynolds number from the mean inlet velocity

    # check amplitude near the start and end,
    # then take the log of their product for growth rate
    A1 = amplitude(t, Vy, 150, 200)
    A2 = amplitude(t, Vy, t[end] - 50, t[end])
    σ  = log(A2 / A1) / (t[end] - 200)
    
    @printf("%8.3f %8.1f %12.3e %12.3e %12.3e  %s\n", f, Re, A1, A2, σ, σ > 0 ? "grows" : "decays")
end
MPI.Finalize()
