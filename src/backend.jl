# backend.jl: selection of the ParallelStencil backend (GPU or CPU)

# The backend is a compile-time preference (stored in LocalPreferences.toml); changing it with
# set_backend! triggers recompilation on the next load. The default is the GPU.
using Preferences
const BACKENDS = ("CUDA", "Threads")
const BACKEND  = @load_preference("backend", "CUDA")
BACKEND in BACKENDS || error("NavierStokesGPU: unknown backend \"$BACKEND\" in LocalPreferences.toml, use one of $BACKENDS")
const USE_GPU  = BACKEND == "CUDA"

"""
    set_backend!(backend)

Select the ParallelStencil backend, `"CUDA"` (GPU) or `"Threads"` (CPU).

The choice is saved as a preference in `LocalPreferences.toml` of the active project.
It takes effect after restarting Julia, when the package is recompiled for the new backend.
See also [`set_backend_gpu!`](@ref) and [`set_backend_cpu!`](@ref).
"""
function set_backend!(backend::AbstractString)
    backend in BACKENDS || throw(ArgumentError("unknown backend \"$backend\", use one of $BACKENDS"))
    set_preferences!(@__MODULE__, "backend" => backend; force=true)
    if backend == BACKEND
        @info "NavierStokesGPU backend is $backend."
    else
        @info "NavierStokesGPU backend set to $backend. Restart Julia to apply it."
    end
    return backend
end

"""
    set_backend_gpu!()

Run on the GPU. Restart Julia to apply. See [`set_backend!`](@ref).
"""
set_backend_gpu!() = set_backend!("CUDA")

"""
    set_backend_cpu!()

Run on the CPU. Restart Julia to apply. See [`set_backend!`](@ref).
"""
set_backend_cpu!() = set_backend!("Threads")
