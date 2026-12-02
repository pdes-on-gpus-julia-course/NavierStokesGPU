#!/bin/bash -l
#SBATCH --account=pde-on-gpu-2026
#SBATCH --job-name=ns_bench
#SBATCH --output=logs/%x.%j.o
#SBATCH --error=logs/%x.%j.e
#SBATCH --time=00:20:00
#SBATCH --constraint=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-task=1
# usage (from scripts/benchmark): sbatch sbatch_bench.sh [n ...]   (one n × n run per argument, default 1024)
export USE_GPU=true
for n in ${@:-1024}; do
    srun --uenv julia/26.3:v1 --view=juliaup julia --project=../.. bench_kernels.jl $n $n
done
