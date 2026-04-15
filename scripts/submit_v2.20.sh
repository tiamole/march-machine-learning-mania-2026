#!/bin/bash
#SBATCH --job-name=prom_v2.20_gated          # Job name
#SBATCH --partition=gpu_p                    # GPU partition on Sapelo2
#SBATCH --gres=gpu:P100:1                   # Request 1 P100 GPU (GNN uses CPU anyway)
#SBATCH --ntasks=1                           # Single task
#SBATCH --cpus-per-task=8                    # 8 CPU cores
#SBATCH --mem=64G                            # 64 GB RAM
#SBATCH --time=04:00:00                      # 4 hours (Stage 1 only, ~2h expected)
#SBATCH --output=%x_%j.out                   # prom_v2.20_gated_<jobid>.out
#SBATCH --error=%x_%j.err                    # prom_v2.20_gated_<jobid>.err
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --mail-user=trf83244@uga.edu
#SBATCH --export=NONE

# ═══════════════════════════════════════════════════════════════════════════════
# PROMETHEUS v2.20 — Archetype-Gated ML-Only + Residual Correction
# Stage 1 only (2022-2025 validation)
# ═══════════════════════════════════════════════════════════════════════════════

echo "╔═══════════════════════════════════════════════════════════════╗"
echo "║  PROMETHEUS v2.20 — Sapelo2 GPU Job                          ║"
echo "║  Archetype-Gated ML-Only + Residual Correction               ║"
echo "╚═══════════════════════════════════════════════════════════════╝"
echo "Job ID     : $SLURM_JOB_ID"
echo "Node       : $(hostname)"
echo "GPUs       : $CUDA_VISIBLE_DEVICES"
echo "CPUs       : $SLURM_CPUS_PER_TASK"
echo "Start Time : $(date)"
echo ""

# ── Load modules ──
module purge
module load Python/3.10.8-GCCcore-12.2.0
module load CUDA/12.1.1
module load cuDNN/8.9.2.26-CUDA-12.1.1

# ── Activate venv ──
WORK_DIR="$SLURM_SUBMIT_DIR"
VENV_DIR="$HOME/venvs/prometheus_mmm2026"

echo "Using venv: $VENV_DIR"
source "$VENV_DIR/bin/activate"

cd "$WORK_DIR"

# ── Verify environment ──
echo "── Environment ──"
python3 -c "import torch; print(f'PyTorch {torch.__version__}  |  CUDA: {torch.cuda.is_available()}')"
python3 -c "import sklearn; print(f'scikit-learn {sklearn.__version__}')"
echo ""

# ── Syntax check ──
echo "── Syntax check ──"
python3 -c "import py_compile; py_compile.compile('generate_stage1_prometheus.py', doraise=True)" && echo "OK" || { echo "SYNTAX ERROR"; exit 1; }
echo ""

# ── Run v2.20 Stage 1 ──
echo "═══ Stage 1: v2.20 Archetype-Gated Predictions (2022-2025) ═══"
python3 generate_stage1_prometheus.py 2>&1 | tee "$WORK_DIR/output/prometheus_v2.20_stage1_${SLURM_JOB_ID}.log"
S1_EXIT=$?
echo ""
echo "Stage 1 exit code: $S1_EXIT"

# ── List outputs ──
echo ""
echo "── Output Files ──"
ls -lh "$WORK_DIR/output/v2.20_"* 2>/dev/null
ls -lh "$WORK_DIR/output/submissions/"*prometheus* 2>/dev/null

echo ""
echo "╔═══════════════════════════════════════════════════════════════╗"
echo "║  Job Complete — Exit Code: $S1_EXIT                          ║"
echo "║  End Time: $(date)                                           ║"
echo "╚═══════════════════════════════════════════════════════════════╝"

exit $S1_EXIT
