#!/bin/bash
#SBATCH --job-name=prometheus_mmm2026        # Job name
#SBATCH --partition=gpu_p                    # GPU partition on Sapelo2
#SBATCH --gres=gpu:H100:1                   # Request 1 H100 GPU
#SBATCH --ntasks=1                           # Single task
#SBATCH --cpus-per-task=8                    # 8 CPU cores for data loading
#SBATCH --mem=64G                            # 64 GB RAM
#SBATCH --time=08:00:00                      # Max walltime: 8 hours (Stage 1+2)
#SBATCH --output=%x_%j.out                   # stdout  → prometheus_mmm2026_<jobid>.out
#SBATCH --error=%x_%j.err                    # stderr  → prometheus_mmm2026_<jobid>.err
#SBATCH --mail-type=BEGIN,END,FAIL           # Email notifications
#SBATCH --mail-user=trf83244@uga.edu         # Notification email
#SBATCH --export=NONE                        # Clean environment

# ═══════════════════════════════════════════════════════════════════════════════
# PROMETHEUS Framework — SLURM Job Script for Sapelo2 (GACRC)
# March Machine Learning Mania 2026
# Author: Taiwo Feyijimi
# ═══════════════════════════════════════════════════════════════════════════════

echo "=========================================="
echo "  PROMETHEUS — Sapelo2 GPU Job Started"
echo "=========================================="
echo "Job ID     : $SLURM_JOB_ID"
echo "Job Name   : $SLURM_JOB_NAME"
echo "Node       : $(hostname)"
echo "GPUs       : $CUDA_VISIBLE_DEVICES"
echo "CPUs       : $SLURM_CPUS_PER_TASK"
echo "Start Time : $(date)"
echo "=========================================="

# ── Load modules ──────────────────────────────────────────────────────────────
module purge
module load Python/3.10.8-GCCcore-12.2.0
module load CUDA/12.1.1
module load cuDNN/8.9.2.26-CUDA-12.1.1

# ── Set up virtual environment ────────────────────────────────────────────────
WORK_DIR="$SLURM_SUBMIT_DIR"
VENV_DIR="$HOME/venvs/prometheus_mmm2026"

if [ ! -d "$VENV_DIR" ]; then
    echo "Creating virtual environment at $VENV_DIR ..."
    python3 -m venv "$VENV_DIR"
    source "$VENV_DIR/bin/activate"
    pip install --upgrade pip
    pip install -r "$WORK_DIR/requirements.txt"
    # Install PyTorch with CUDA support (override CPU-only from requirements.txt)
    pip install torch --index-url https://download.pytorch.org/whl/cu121
    # Install PyTorch Geometric for GINE GNN pipeline
    pip install torch-geometric
else
    echo "Using existing virtual environment at $VENV_DIR"
    source "$VENV_DIR/bin/activate"
    # Ensure torch-geometric is installed (added in PROMETHEUS v2.0)
    pip install --quiet torch-geometric 2>/dev/null || true
fi

cd "$WORK_DIR"

# ── Verify GPU access ────────────────────────────────────────────────────────
echo ""
echo "── GPU Info ──"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
python3 -c "import torch; print(f'PyTorch {torch.__version__}  |  CUDA available: {torch.cuda.is_available()}  |  Device: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else \"N/A\"}')"
echo ""

# ── Run PROMETHEUS orchestrator (full pipeline — both stages) ─────────────────
echo "── Launching PROMETHEUS Pipeline (Stage 1 + Stage 2) ──"

# Stage 2: 2026 tournament predictions (full pipeline)
echo ""
echo "═══ Stage 2: 2026 Tournament Predictions ═══"
python3 prometheus_orchestrator.py --stage 2 --output submission_prometheus.csv 2>&1 | tee "$WORK_DIR/output/prometheus_stage2_${SLURM_JOB_ID}.log"
S2_EXIT=$?
echo "Stage 2 exit code: $S2_EXIT"

# Stage 1: 2022-2025 all-pair predictions (full pipeline per season)
echo ""
echo "═══ Stage 1: Historical Predictions (2022-2025) ═══"
python3 generate_stage1_prometheus.py 2>&1 | tee "$WORK_DIR/output/prometheus_stage1_${SLURM_JOB_ID}.log"
S1_EXIT=$?
echo "Stage 1 exit code: $S1_EXIT"

EXIT_CODE=$((S2_EXIT + S1_EXIT))

echo ""
echo "=========================================="
echo "  Job Finished"
echo "  Exit Code : $EXIT_CODE"
echo "  End Time  : $(date)"
echo "=========================================="

exit $EXIT_CODE
