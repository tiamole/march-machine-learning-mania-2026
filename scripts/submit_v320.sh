#!/bin/bash
#SBATCH --job-name=v320_s2
#SBATCH --partition=gpu_p
#SBATCH --gres=gpu:H100:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=v320_logs/v320_%a.out
#SBATCH --error=v320_logs/v320_%a.err
#SBATCH --array=0-26

echo "========================================"
echo "v3.20 S2 Men-only GNN Ablation"
echo "Array task: $SLURM_ARRAY_TASK_ID"
echo "Node: $(hostname)"
echo "GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null || echo 'N/A')"
echo "Start: $(date)"
echo "========================================"

cd ~/march-madness-2026
source ~/venvs/prometheus_mmm2026/bin/activate

mkdir -p v320_logs v320_results

python v320_gnn_ablation.py --range "$SLURM_ARRAY_TASK_ID" "$SLURM_ARRAY_TASK_ID"

echo "========================================"
echo "Finished task $SLURM_ARRAY_TASK_ID at $(date)"
echo "========================================"
