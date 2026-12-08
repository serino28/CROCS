#!/bin/bash
# Example SLURM job: the whole pipeline for one model, on a cluster whose compute nodes are offline.
# Before: bash setup.sh; source .venv/bin/activate; python prefetch.py --models <tag>   (on the login node)
#   sbatch --gres=gpu:1 slurm/run_model.sbatch llama1b        # llama1b, qwen3b, llama8b: one GPU (>= 48 GB)
#   sbatch --gres=gpu:4 slurm/run_model.sbatch qwen72b        # Qwen2.5-72B: four GPUs (64 GB each in the paper)
# Fill in account, partition and time for your cluster. If the job hits its time limit, submit it again:
# finished steps are skipped.
#SBATCH --job-name=crocs
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --time=24:00:00
#SBATCH --output=logs/crocs_%j.out
##SBATCH --account=<account>
##SBATCH --partition=<partition>
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
mkdir -p logs
source .venv/bin/activate
export HF_HOME=${HF_HOME:-$HOME/.cache/huggingface}
python reproduce.py --model "$1" --offline
