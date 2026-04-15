#!/bin/bash
#SBATCH --job-name=v319_tune
#SBATCH --partition=gpu_p
#SBATCH --gres=gpu:H100:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=v319_logs/v319_%a.out
#SBATCH --error=v319_logs/v319_%a.err
#SBATCH --array=0-9

# ═══════════════════════════════════════════════════════════════════════════════
# v3.19 GNN Tuning Sweep — SLURM Array Job
# ═══════════════════════════════════════════════════════════════════════════════
# Each array task runs ONE experiment with K=7 replicates.
#
# Usage:
#   sbatch submit_v319.sh                  # all 10 experiments (array 0-9)
#   sbatch --array=0 submit_v319.sh        # E00 only (baseline)
#   sbatch --array=0,5-8 submit_v319.sh    # E00 + close-game experiments
# ═══════════════════════════════════════════════════════════════════════════════

EXP_IDS=(E00 E01 E02 E03 E04 E05 E06 E07 E08 E09)
EXP=${EXP_IDS[$SLURM_ARRAY_TASK_ID]}

echo "========================================"
echo "v3.19 Experiment: $EXP"
echo "Array task: $SLURM_ARRAY_TASK_ID"
echo "Node: $(hostname)"
echo "GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null || echo 'N/A')"
echo "Start: $(date)"
echo "========================================"

cd ~/march-madness-2026
source ~/venvs/prometheus_mmm2026/bin/activate

# Create output dirs
mkdir -p v319_logs v319_results

python v319_tuning.py --exp "$EXP"

echo "========================================"
echo "Finished: $EXP at $(date)"
echo "========================================"
