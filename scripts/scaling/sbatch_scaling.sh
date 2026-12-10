#!/bin/bash -l
#SBATCH --account=pde-on-gpu-2026
#SBATCH --job-name=ns_scaling
#SBATCH --output=logs/%x.%j.o
#SBATCH --error=logs/%x.%j.e
#SBATCH --time=00:15:00
#SBATCH --constraint=gpu
#SBATCH --gpus-per-task=1
# usage (from scripts/scaling): sbatch -N <nodes> --ntasks-per-node=<1-4> sbatch_scaling.sh <weak|strong> <N> [outfile] [hide]
export MPICH_GPU_SUPPORT_ENABLED=1
export IGG_CUDAAWARE_MPI=1

mkdir -p results
srun --uenv julia/26.3:v1 --view=juliaup julia --project=../.. scaling.jl $1 $2 ${3:-results/$1.csv} $4
