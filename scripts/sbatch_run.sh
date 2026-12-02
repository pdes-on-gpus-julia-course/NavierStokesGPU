#!/bin/bash -l
#SBATCH --account=pde-on-gpu-2026
#SBATCH --job-name=ns_run
#SBATCH --output=logs/%x.%j.o
#SBATCH --error=logs/%x.%j.e
#SBATCH --time=02:00:00
#SBATCH --constraint=gpu
#SBATCH --gpus-per-task=1
# usage (from the project root): sbatch [-n <ranks>] scripts/sbatch_run.sh scripts/<run script>.jl [nx ny nt nvis]
# videos are written to out/
export USE_GPU=true
export MPICH_GPU_SUPPORT_ENABLED=1
export IGG_CUDAAWARE_MPI=1

srun --uenv julia/26.3:v1 --view=juliaup julia --project "$@"
