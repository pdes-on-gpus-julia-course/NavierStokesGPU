#!/bin/bash
# Submit weak and strong scaling runs on daint. Run from scripts/scaling.
#   weak:   8192^2 cells per GPU
#   strong: 16384^2 cells in total
set -e
cd "$(dirname "$0")"
mkdir -p logs results

# NavierStokesGPU picks its ParallelStencil backend from USE_GPU at *precompile* time,
# so make sure the cached image was built for CUDA before the jobs start.
uenv run julia/26.3:v1 --view=juliaup -- env USE_GPU=true julia --project=../.. -e '
    Base.compilecache(Base.identify_package("NavierStokesGPU"))
    using NavierStokesGPU; @assert NavierStokesGPU.USE_GPU'

for np in 1 2 4 8 16 32 64; do
    nodes=$(( (np + 3) / 4 ))
    tpn=$(( np < 4 ? np : 4 ))
    sbatch -N $nodes --ntasks-per-node=$tpn sbatch_scaling.sh weak 8192
    sbatch -N $nodes --ntasks-per-node=$tpn sbatch_scaling.sh strong 16384
done
