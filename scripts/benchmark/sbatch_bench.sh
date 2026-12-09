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
# usage (from scripts/benchmark): sbatch sbatch_bench.sh <2d|3d> [n ...]
#   one n × n (2d, default 1024) or n × n × n (3d, default 256) run per argument
dim=$1; shift
case $dim in
    2d) for n in ${@:-1024}; do srun --uenv julia/26.3:v1 --view=juliaup julia --project=../.. bench_kernels.jl $n $n; done ;;
    3d) for n in ${@:-256};  do srun --uenv julia/26.3:v1 --view=juliaup julia --project=../.. bench_kernels_3d.jl $n $n $n; done ;;
    *)  echo "usage: sbatch sbatch_bench.sh <2d|3d> [n ...]"; exit 1 ;;
esac
