#!/bin/bash
# ═══════════════════════════════════════════════════════════════════════
# poll_v319_then_submit_v320.sh
# ═══════════════════════════════════════════════════════════════════════
# Run on Sapelo2 after v3.19 is submitted.
# Polls v3.19 status, prints results when done, then submits v3.20.
#
# Usage (on Sapelo2):
#   nohup bash poll_v319_then_submit_v320.sh &
# ═══════════════════════════════════════════════════════════════════════

JOB_ID=43594802
cd ~/march-madness-2026

echo "Monitoring v3.19 Job $JOB_ID..."
while true; do
    RUNNING=$(squeue -j $JOB_ID -h 2>/dev/null | wc -l)
    if [ "$RUNNING" -eq 0 ]; then
        echo "v3.19 Job $JOB_ID completed at $(date)"
        break
    fi
    echo "$(date): $RUNNING tasks still active"
    sleep 60
done

echo ""
echo "============================================"
echo "  v3.19 RESULTS"
echo "============================================"
for f in ~/march-madness-2026/v319_results/E*.json; do
    if [ -f "$f" ]; then
        echo "==== $(basename $f) ===="
        cat "$f"
        echo ""
    fi
done

# Check if any results were produced
N_RESULTS=$(ls ~/march-madness-2026/v319_results/E*.json 2>/dev/null | wc -l)
if [ "$N_RESULTS" -eq 0 ]; then
    echo "WARNING: No JSON results found. Checking error logs..."
    for f in ~/march-madness-2026/v319_logs/v319_*.err; do
        if [ -f "$f" ]; then
            echo "==== $(basename $f) ===="
            tail -20 "$f"
            echo ""
        fi
    done
fi

echo ""
echo "============================================"
echo "  Submitting v3.20 S2 (Men-only GNN ablation)"
echo "============================================"
mkdir -p v320_logs v320_results
sbatch --array=0-26 submit_v320.sh
echo ""
squeue -u trf83244
echo "Done at $(date)"
