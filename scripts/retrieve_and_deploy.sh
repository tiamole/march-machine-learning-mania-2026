#!/bin/bash
# ═══════════════════════════════════════════════════════════════════════
# S1: Retrieve v3.19 Results + Deploy S2 (v3.20)
# ═══════════════════════════════════════════════════════════════════════
# Run this interactively on Sapelo2 after SSH + Duo 2FA:
#   ssh trf83244@sapelo2.gacrc.uga.edu
#   bash retrieve_and_deploy.sh
# ═══════════════════════════════════════════════════════════════════════

set -e
cd ~/march-madness-2026

echo "============================================"
echo "  S1: v3.19 Job 43594723 Status"
echo "============================================"

# 1) Check job status
sacct -j 43594723 --format=JobID%20,State%12,ExitCode%8,Elapsed%12,MaxRSS%12 | head -30

echo ""
echo "============================================"
echo "  S1: v3.19 Results"
echo "============================================"

# 2) List result files
echo "--- Result files ---"
ls -lt ~/march-madness-2026/v319_results/ 2>/dev/null || echo "NO v319_results/ directory"
echo ""

# 3) Print each JSON
echo "--- JSON contents ---"
for f in ~/march-madness-2026/v319_results/E*.json; do
    if [ -f "$f" ]; then
        echo "==== $(basename $f) ===="
        cat "$f"
        echo ""
    fi
done

# 4) Check logs if no JSONs found
if [ ! -d ~/march-madness-2026/v319_results ] || [ -z "$(ls ~/march-madness-2026/v319_results/E*.json 2>/dev/null)" ]; then
    echo "--- No JSON results found. Checking logs ---"
    for f in ~/march-madness-2026/v319_logs/v319_*.err; do
        if [ -f "$f" ]; then
            echo "==== $(basename $f) (last 30 lines) ===="
            tail -30 "$f"
            echo ""
        fi
    done
fi

echo ""
echo "============================================"
echo "  S2: Deploy v3.20 Men-Only GNN Ablation"
echo "============================================"

# 5) Transfer v320 files (run from LOCAL before this, or use scp)
# These should already be synced. If not:
#   scp v320_gnn_ablation.py submit_v320.sh trf83244@sapelo2.gacrc.uga.edu:~/march-madness-2026/

# 6) Create output directories
mkdir -p v320_logs v320_results

# 7) Verify script
echo "--- v3.20 grid check ---"
python v320_gnn_ablation.py --list

# 8) Submit
echo ""
echo "--- Submitting v3.20 S2 array job ---"
sbatch submit_v320.sh
echo ""
echo "--- Queue status ---"
squeue -u trf83244
echo ""
echo "============================================"
echo "  DONE. Paste the output above back into chat."
echo "============================================"
