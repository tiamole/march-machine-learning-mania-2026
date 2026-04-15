#!/bin/bash
#SBATCH --job-name=prom_v2.28b
#SBATCH --partition=gpu_p
#SBATCH --gres=gpu:P100:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=prom_v2.28b_%j.out
#SBATCH --error=prom_v2.28b_%j.out
#SBATCH --mail-type=END,FAIL

echo "╔═══════════════════════════════════════════════════════════════════╗"
echo "║  PROMETHEUS v2.28b — F2-Only + Aligned Shrinkage Baselines      ║"
echo "║  Job: $SLURM_JOB_ID  Node: $SLURMD_NODENAME                 ║"
echo "║  Start: $(date)                                              ║"
echo "╚═══════════════════════════════════════════════════════════════╝"

cd ~/march-madness-2026
source ~/venvs/prometheus_mmm2026/bin/activate

echo ""
echo "── Environment ──"
python3 -c "import torch; print(f'PyTorch {torch.__version__}, CUDA {torch.cuda.is_available()}')"
python3 -c "import sklearn; print(f'scikit-learn {sklearn.__version__}')"
python3 -c "import scipy; print(f'scipy {scipy.__version__}')"
echo ""

# Syntax check first
echo "── Syntax Check ──"
python3 -c "
import py_compile, sys
try:
    py_compile.compile('generate_stage1_prometheus.py', doraise=True)
    print('SYNTAX_OK')
except py_compile.PyCompileError as e:
    print(f'SYNTAX_ERROR: {e}')
    sys.exit(1)
"
if [ $? -ne 0 ]; then
    echo "ABORT: Syntax error in generate_stage1_prometheus.py"
    exit 1
fi

echo ""
echo "── Running Stage 1 ──"
python3 generate_stage1_prometheus.py 2>&1 | tee prom_v2.28b_${SLURM_JOB_ID}.log
EXIT_CODE_S1=$?

echo ""
echo "Stage 1 exit code: $EXIT_CODE_S1"

if [ $EXIT_CODE_S1 -eq 0 ]; then
    echo ""
    echo "── Running Stage 2 ──"
    python3 generate_stage1_prometheus.py --stage2 2>&1 | tee -a prom_v2.28b_${SLURM_JOB_ID}.log
    EXIT_CODE_S2=$?
    echo ""
    echo "Stage 2 exit code: $EXIT_CODE_S2"
else
    echo "SKIP Stage 2: Stage 1 failed"
    EXIT_CODE_S2=1
fi

echo ""
echo "── Output Files ──"
ls -la ~/march-madness-2026/output/v2.28b_*.csv ~/march-madness-2026/output/v2.28b_*.json ~/march-madness-2026/output/submissions/submission_stage*_prometheus*.csv 2>/dev/null

echo ""
echo "╔═══════════════════════════════════════════════════════════════╗"
echo "║  Job Complete — S1=$EXIT_CODE_S1  S2=$EXIT_CODE_S2           ║"
echo "║  End Time: $(date)                                           ║"
echo "╚═══════════════════════════════════════════════════════════════╝"
