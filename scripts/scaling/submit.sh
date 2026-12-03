#!/bin/bash
# Submit weak and strong scaling runs on daint. Run from scripts/scaling.
#   weak:   8192^2 cells per GPU
#   strong: 16384^2 cells in total
set -e
cd "$(dirname "$0")"
mkdir -p logs results

for np in 1 2 4 8 16 32 64; do
    nodes=$(( (np + 3) / 4 ))
    tpn=$(( np < 4 ? np : 4 ))
    sbatch -N $nodes --ntasks-per-node=$tpn sbatch_scaling.sh weak 8192
    sbatch -N $nodes --ntasks-per-node=$tpn sbatch_scaling.sh strong 16384
done
