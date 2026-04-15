#!/bin/bash
#SBATCH --job-name=prom_seeds
#SBATCH --partition=gpu_p
#SBATCH --gres=gpu:P100:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --output=prom_seeds_%j.out
#SBATCH --error=prom_seeds_%j.out
#SBATCH --mail-type=END,FAIL

echo "╔═══════════════════════════════════════════════════════════════════╗"
echo "║  PROMETHEUS v2.28b — Multi-Seed Stability Test                  ║"
echo "║  Seeds: 42, 123, 7, 2026, 314                                  ║"
echo "║  Job: $SLURM_JOB_ID  Node: $SLURMD_NODENAME                    ║"
echo "║  Start: $(date)                                                 ║"
echo "╚═══════════════════════════════════════════════════════════════════╝"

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
echo "── Running Seed Stability Test ──"
python3 generate_stage1_prometheus.py --seed-stability 42,123,7,2026,314 2>&1 | tee prom_seeds_${SLURM_JOB_ID}.log
EXIT_CODE=$?

echo ""
echo "Seed stability exit code: $EXIT_CODE"

echo ""
echo "╔═══════════════════════════════════════════════════════════════╗"
echo "║  Job Complete — exit=$EXIT_CODE                              ║"
echo "║  End Time: $(date)                                           ║"
echo "╚═══════════════════════════════════════════════════════════════╝"
