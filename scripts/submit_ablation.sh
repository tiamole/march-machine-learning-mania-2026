#!/bin/bash
#SBATCH --job-name=prom_ablation             # Job name
#SBATCH --partition=gpu_p                    # GPU partition on Sapelo2
#SBATCH --gres=gpu:H100:1                   # Request 1 H100 GPU
#SBATCH --ntasks=1                           # Single task
#SBATCH --cpus-per-task=8                    # 8 CPU cores for data loading
#SBATCH --mem=64G                            # 64 GB RAM
#SBATCH --time=04:00:00                      # 4 hours per ablation (shorter than full pipeline)
#SBATCH --output=output/ablations/%x_%A_%a.out
#SBATCH --error=output/ablations/%x_%A_%a.err
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=trf83244@uga.edu
#SBATCH --export=NONE

# ═══════════════════════════════════════════════════════════════════════════════
# PROMETHEUS Ablation Study — SLURM Array Job Script
# ═══════════════════════════════════════════════════════════════════════════════
#
# Usage (submit ALL pending Tier 1-3 ablations):
#   sbatch --array=0-19 submit_ablation.sh
#
# Usage (single ablation):
#   sbatch --export=ABLATION_ID=A08 submit_ablation.sh
#
# Usage (specific tier):
#   sbatch --export=TIER=3 --array=0-9 submit_ablation.sh
#
# The array index maps to specific ablation experiments below.
# ═══════════════════════════════════════════════════════════════════════════════

echo "=========================================="
echo "  PROMETHEUS Ablation Study"
echo "=========================================="
echo "Job ID     : $SLURM_JOB_ID"
echo "Array ID   : $SLURM_ARRAY_TASK_ID"
echo "Node       : $(hostname)"
echo "Start Time : $(date)"
echo "=========================================="

# ── Load modules ──
module purge
module load Python/3.10.8-GCCcore-12.2.0
module load CUDA/12.1.1
module load cuDNN/8.9.2.26-CUDA-12.1.1

# ── Activate venv ──
WORK_DIR="$SLURM_SUBMIT_DIR"
VENV_DIR="$HOME/venvs/prometheus_mmm2026"

if [ ! -d "$VENV_DIR" ]; then
    echo "ERROR: Virtual environment not found at $VENV_DIR"
    echo "       Run submit_sapelo2.sh first to create it."
    exit 1
fi

source "$VENV_DIR/bin/activate"
cd "$WORK_DIR"

# ── Ensure ablation output directory ──
mkdir -p output/ablations

# ═══════════════════════════════════════════════════════════════════════════════
# Ablation Array Mapping
# ═══════════════════════════════════════════════════════════════════════════════
# Each array index maps to a specific ablation experiment.
# Priority ordering: Tier 0 sanity → Tier 1 ROI → Tier 2 arch → Tier 3 sweeps

ABLATIONS=(
    # ── Tier 0: Sanity (indices 0-1) ──
    "A02"                     # 0:  Baseline reproducibility
    "A03"                     # 1:  ML-only floor

    # ── Tier 1: Highest ROI (indices 2-3) ──
    "A08"                     # 2:  Drop NN from pipeline
    "A10"                     # 3:  Feature selection

    # ── Tier 2: Architecture (indices 4-8) ──
    "A11"                     # 4:  Drop CatBoost
    "A12"                     # 5:  Remove GNN pipeline
    "A15 --variant A15b"      # 6:  GINE 3 layers
    "A17 --variant A17a"      # 7:  Ridge meta-learner (alpha=1)
    "A17 --variant A17b"      # 8:  Ridge meta-learner (alpha=5)

    # ── Tier 3: Sweeps (indices 9-19) ──
    "A22 --variant A22a"      # 9:  GNN lr=3e-4 drop=0.10
    "A22 --variant A22d"      # 10: GNN lr=4e-4 drop=0.10
    "A22 --variant A22g"      # 11: GNN lr=5e-4 drop=0.10
    "A24 --variant A24a"      # 12: XGB reg light
    "A24 --variant A24c"      # 13: XGB reg heavy
    "A27 --variant A27a"      # 14: ACO correction=0.05
    "A27 --variant A27c"      # 15: ACO correction=0.20
    "A28 --variant A28a"      # 16: Clip [0.01, 0.99]
    "A28 --variant A28c"      # 17: Clip [0.03, 0.97]
    "A28 --variant A28d"      # 18: Clip [0.05, 0.95]
    "A29"                     # 19: No calibration

    # ── Tier 4: Calibration (indices 20-21) ──
    "A30"                     # 20: Isotonic calibration
    "A31"                     # 21: Temperature scaling on meta-learner

    # ── Tier 6: Robustness (indices 22-26) ──
    "A40 --variant A40a"      # 22: Seed 42
    "A40 --variant A40b"      # 23: Seed 123
    "A40 --variant A40c"      # 24: Seed 456
    "A40 --variant A40d"      # 25: Seed 789
    "A40 --variant A40e"      # 26: Seed 1337

    # ══ BATCH 2: B-Series ML-Only (indices 27-37) ══
    # Born from A03 > A02: ML-only is the champion path.
    "A08"                     # 27: Drop NN only (transition reference)
    "A12"                     # 28: Drop GNN only (transition reference)
    "B01"                     # 29: ML-only + drop CatBoost
    "B02"                     # 30: ML-only + no calibration
    "B03"                     # 31: ML-only + swap calibration (Men=Beta, Women=Temp)
    "B04 --variant B04a"      # 32: ML-only + clip [0.02, 0.98]
    "B04 --variant B04b"      # 33: ML-only + clip [0.03, 0.97]
    "B04 --variant B04c"      # 34: ML-only + clip [0.05, 0.95]
    "B05"                     # 35: ML-only lean (trees only, no linear)
    "B06"                     # 36: ML-only + drop CatBoost + no calibration
    "B07"                     # 37: ML-only + Temperature both genders
    "B08"                     # 38: ML-only + Beta both genders
)

TOTAL=${#ABLATIONS[@]}

# ── Determine which ablation to run ──
if [ -n "$ABLATION_ID" ]; then
    # Direct ablation ID specified via --export
    ABL_CMD="--ablation $ABLATION_ID"
    echo "Running explicit ablation: $ABLATION_ID"
elif [ -n "$SLURM_ARRAY_TASK_ID" ]; then
    # Array job — look up by index
    IDX=$SLURM_ARRAY_TASK_ID
    if [ $IDX -ge $TOTAL ]; then
        echo "ERROR: Array index $IDX exceeds ablation count ($TOTAL)"
        exit 1
    fi
    ABL_ENTRY="${ABLATIONS[$IDX]}"
    ABL_CMD="--ablation $ABL_ENTRY"
    echo "Array index $IDX → $ABL_ENTRY"
else
    echo "ERROR: No ABLATION_ID or SLURM_ARRAY_TASK_ID set"
    echo "Usage: sbatch --array=0-$((TOTAL-1)) submit_ablation.sh"
    echo "   or: sbatch --export=ABLATION_ID=A08 submit_ablation.sh"
    exit 1
fi

# ── GPU check ──
echo ""
echo "── GPU Info ──"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null || echo "No GPU detected"
python3 -c "import torch; print(f'PyTorch {torch.__version__} | CUDA: {torch.cuda.is_available()}')" 2>/dev/null || echo "PyTorch not available"
echo ""

# ── Run ablation ──
echo "═══ Running: python3 run_ablation.py $ABL_CMD ═══"
echo ""

python3 run_ablation.py $ABL_CMD

EXIT_CODE=$?

echo ""
echo "=========================================="
echo "  Ablation Complete"
echo "  Exit Code : $EXIT_CODE"
echo "  End Time  : $(date)"
echo "=========================================="

exit $EXIT_CODE
