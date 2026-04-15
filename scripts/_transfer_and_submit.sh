#!/bin/bash
# Transfer files to Sapelo2 and submit SLURM job
# Run from the project directory on the local machine

REMOTE="sapelo2"
REMOTE_DIR="kaggle_mmm"

echo "=== Creating remote directory structure ==="
ssh $REMOTE "mkdir -p ~/$REMOTE_DIR/data ~/$REMOTE_DIR/output"

echo "=== Transferring Python source files ==="
scp _rolling_eval.py v35_gnn_topo.py v3_strength_first.py _slurm_v318_eval.sh $REMOTE:~/$REMOTE_DIR/

echo "=== Transferring data files ==="
# Transfer data files (largest first)
scp data/MMasseyOrdinals.csv $REMOTE:~/$REMOTE_DIR/data/
scp data/MRegularSeasonDetailedResults.csv $REMOTE:~/$REMOTE_DIR/data/
scp data/WRegularSeasonDetailedResults.csv $REMOTE:~/$REMOTE_DIR/data/
scp data/MRegularSeasonCompactResults.csv $REMOTE:~/$REMOTE_DIR/data/
scp data/WRegularSeasonCompactResults.csv $REMOTE:~/$REMOTE_DIR/data/
scp data/MNCAATourneyCompactResults.csv $REMOTE:~/$REMOTE_DIR/data/
scp data/WNCAATourneyCompactResults.csv $REMOTE:~/$REMOTE_DIR/data/
scp data/MNCAATourneySeeds.csv $REMOTE:~/$REMOTE_DIR/data/
scp data/WNCAATourneySeeds.csv $REMOTE:~/$REMOTE_DIR/data/
scp data/SampleSubmissionStage1.csv $REMOTE:~/$REMOTE_DIR/data/

echo "=== Transferring output files (for Criterion 4) ==="
scp output/submission_v318_rep2.csv $REMOTE:~/$REMOTE_DIR/output/
scp output/v30_stage2_raw.csv $REMOTE:~/$REMOTE_DIR/output/

echo "=== Submitting SLURM job ==="
ssh $REMOTE "cd ~/$REMOTE_DIR && sbatch _slurm_v318_eval.sh"

echo "=== DONE ==="
