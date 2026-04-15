#!/bin/bash
#SBATCH --job-name=v318_eval
#SBATCH --partition=gpu_p
#SBATCH --gres=gpu:A100:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=v318_eval_%j.out
#SBATCH --error=v318_eval_%j.err

# v3.18 4-Criteria Rolling-Origin Evaluation on Sapelo2
# Requires: PyTorch-Geometric module for GNN training

export PYTHONUNBUFFERED=1

echo "=== JOB START: $(date) ==="
echo "Node: $(hostname)"
echo "GPU: $(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null || echo 'N/A')"

# Load modules
module load PyTorch-Geometric/2.1.0-foss-2022a-PyTorch-1.12.0

echo "Python: $(python3 --version)"
python3 -c "import torch; print('torch:', torch.__version__, 'CUDA:', torch.cuda.is_available())"
python3 -c "import torch_geometric; print('pyg:', torch_geometric.__version__)"
python3 -c "import pandas; print('pandas:', pandas.__version__)"
python3 -c "import sklearn; print('sklearn:', sklearn.__version__)"

# Change to project directory
cd $HOME/kaggle_mmm

echo ""
echo "=== Starting v3.18 Rolling-Origin Evaluation ==="
echo ""

python3 -u _rolling_eval.py 2>&1

echo ""
echo "=== JOB END: $(date) ==="
