"""
Cache v3.5 GNN OOF predictions to disk.

Runs the GNN for one gender at a time to avoid OOM on 16GB machines.
Results are saved as .npz files that helix.py can load.

Usage:
  python cache_gnn.py M          # Cache Men's GNN predictions
  python cache_gnn.py W          # Cache Women's GNN predictions
  python cache_gnn.py M W        # Both (sequentially, separate processes)
"""

import argparse
import gc
import logging
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(name)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("CACHE_GNN")

OUTPUT_DIR = Path("output")
OUTPUT_DIR.mkdir(exist_ok=True)


def cache_path(gender):
    return OUTPUT_DIR / f"gnn_cache_{gender}.npz"


def run_one_gender(gender):
    """Run v35 GNN evaluation for one gender and save results."""
    import torch
    import v35_gnn_topo as v35

    log.info("Loading data for %s ...", gender)
    data = v35.load_data()
    log.info("Data loaded.")

    # Use single seed to reduce memory (3 seeds → 1 seed)
    log.info("Running v3.5 GNN %s evaluation (single seed) ...", gender)
    t0 = time.time()
    result = v35.evaluate_v35(data, gender, seeds=[42])
    elapsed = time.time() - t0
    log.info("GNN %s done in %.0fs", gender, elapsed)

    if not result or not result.get("results"):
        log.error("No GNN results for %s", gender)
        return

    # Flatten results into parallel arrays
    all_seasons = []
    all_game_ids = []  # stored as strings: "season_teamA_teamB"
    all_preds = []
    all_labels = []

    for sr in result["results"]:
        season = sr["season"]
        for i, gid in enumerate(sr["game_ids"]):
            all_seasons.append(season)
            # Normalize game_id to string
            if isinstance(gid, str):
                all_game_ids.append(gid)
            else:
                all_game_ids.append(f"{gid[0]}_{gid[1]}_{gid[2]}")
            all_preds.append(float(sr["preds"][i]))
            all_labels.append(float(sr["labels"][i]))

    out = cache_path(gender)
    np.savez_compressed(
        out,
        seasons=np.array(all_seasons, dtype=np.int32),
        game_ids=np.array(all_game_ids),
        preds=np.array(all_preds, dtype=np.float64),
        labels=np.array(all_labels, dtype=np.float64),
    )
    log.info("Cached %d predictions → %s (%.1f KB)",
             len(all_preds), out, out.stat().st_size / 1024)

    # Clean up
    del data, result
    gc.collect()


def main():
    parser = argparse.ArgumentParser(description="Cache GNN OOF predictions")
    parser.add_argument("genders", nargs="+", choices=["M", "W"],
                        help="Gender(s) to cache")
    parser.add_argument("--subprocess", action="store_true",
                        help="Run each gender in a separate process (safer)")
    args = parser.parse_args()

    if args.subprocess or len(args.genders) > 1:
        # Run each gender in its own process to guarantee memory isolation
        for g in args.genders:
            log.info("Spawning subprocess for %s ...", g)
            t0 = time.time()
            result = subprocess.run(
                [sys.executable, __file__, g],
                capture_output=False,
            )
            if result.returncode != 0:
                log.error("Subprocess for %s failed (rc=%d)", g, result.returncode)
                sys.exit(1)
            log.info("Subprocess %s done in %.0fs", g, time.time() - t0)
    else:
        run_one_gender(args.genders[0])


if __name__ == "__main__":
    main()
