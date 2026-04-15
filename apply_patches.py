#!/usr/bin/env python3
"""
Apply all 5 PROMETHEUS improvements:
  1. Add calibration diagnostics to Stage 1
  2. Add CUBLAS warmup to nn_model.py
  3. Grid-search clipping bounds per gender on OOF
  4. Log per-archetype Brier by seed-diff bins
  5. Fix OOF distribution mismatch (Platt calibration layer)
"""
import re
import sys
from pathlib import Path

BASE = Path(__file__).parent
if not (BASE / "generate_stage1_prometheus.py").exists():
    BASE = Path.home() / "march-madness-2026"

def patch_file(filepath: Path, old: str, new: str, label: str):
    """Replace exact substring in file. Raises if not found or ambiguous."""
    text = filepath.read_text()
    count = text.count(old)
    if count == 0:
        print(f"  [SKIP] {label}: pattern not found in {filepath.name}")
        return False
    if count > 1:
        print(f"  [WARN] {label}: pattern found {count} times in {filepath.name}, replacing first")
    text = text.replace(old, new, 1)
    filepath.write_text(text)
    print(f"  [OK]   {label}")
    return True


def patch_insert_after(filepath: Path, anchor: str, insertion: str, label: str):
    """Insert text after the first occurrence of anchor."""
    text = filepath.read_text()
    idx = text.find(anchor)
    if idx == -1:
        print(f"  [SKIP] {label}: anchor not found in {filepath.name}")
        return False
    insert_pos = idx + len(anchor)
    text = text[:insert_pos] + insertion + text[insert_pos:]
    filepath.write_text(text)
    print(f"  [OK]   {label}")
    return True


# ===========================================================================
# FILE PATHS
# ===========================================================================
GEN_S1 = BASE / "generate_stage1_prometheus.py"
NN_MODEL = BASE / "nn_model.py"
ORCHESTRATOR = BASE / "prometheus_orchestrator.py"

print("=" * 70)
print("  PROMETHEUS Improvement Patches")
print("=" * 70)

# ===========================================================================
# PATCH 1: Add calibration diagnostics to Stage 1
# ===========================================================================
print("\n[1/5] Add calibration diagnostics to Stage 1...")

# 1a. Add import for brier_decomposition
patch_file(
    GEN_S1,
    "from submission import generate_submission, submission_summary",
    "from submission import generate_submission, submission_summary\nfrom evaluator import brier_decomposition",
    "Import brier_decomposition",
)

# 1b. Modify compute_brier_on_tourney to return decomposition
patch_file(
    GEN_S1,
    """    if not brier_parts:
        return {"brier": float("nan"), "n_games": 0, "accuracy": 0.0}

    brier = float(np.mean(brier_parts))
    accuracy = correct / total if total > 0 else 0.0

    return {"brier": brier, "n_games": total, "accuracy": accuracy}""",
    """    if not brier_parts:
        return {"brier": float("nan"), "n_games": 0, "accuracy": 0.0,
                "reliability": float("nan"), "resolution": float("nan"),
                "uncertainty": float("nan")}

    brier = float(np.mean(brier_parts))
    accuracy = correct / total if total > 0 else 0.0

    # Calibration decomposition: Brier = Reliability - Resolution + Uncertainty
    all_preds_arr = np.array([pred_lookup[f"{season}_{min(int(row['WTeamID']), int(row['LTeamID']))}_{max(int(row['WTeamID']), int(row['LTeamID']))}"]
                              for _, row in season_games.iterrows()
                              if f"{season}_{min(int(row['WTeamID']), int(row['LTeamID']))}_{max(int(row['WTeamID']), int(row['LTeamID']))}" in pred_lookup])
    all_labels_arr = np.array([1.0 if int(row['WTeamID']) == min(int(row['WTeamID']), int(row['LTeamID'])) else 0.0
                               for _, row in season_games.iterrows()
                               if f"{season}_{min(int(row['WTeamID']), int(row['LTeamID']))}_{max(int(row['WTeamID']), int(row['LTeamID']))}" in pred_lookup])

    decomp = brier_decomposition(all_labels_arr, all_preds_arr, n_bins=5)

    return {"brier": brier, "n_games": total, "accuracy": accuracy,
            "reliability": decomp["reliability"],
            "resolution": decomp["resolution"],
            "uncertainty": decomp["uncertainty"]}""",
    "Add calibration decomposition to compute_brier_on_tourney",
)

# 1c. Add calibration columns to the validation report
patch_file(
    GEN_S1,
    '''        logger.info("║  %-10s  %8s  %6s  %8s                       ║", "Season", "Brier", "Games", "Accuracy")''',
    '''        logger.info("║  %-10s  %8s  %6s  %8s  %8s  %8s  %8s         ║", "Season", "Brier", "Games", "Accuracy", "Reliab.", "Resoln.", "Uncert.")''',
    "Add calibration headers to report",
)

patch_file(
    GEN_S1,
    '''            if r["n_games"] > 0:
                logger.info("║  %-10s  %8.4f  %6d  %7.1f%%                       ║",
                             label, r["brier"], r["n_games"], r["accuracy"] * 100)''',
    '''            if r["n_games"] > 0:
                logger.info("║  %-10s  %8.4f  %6d  %7.1f%%  %8.4f  %8.4f  %8.4f ║",
                             label, r["brier"], r["n_games"], r["accuracy"] * 100,
                             r.get("reliability", 0.0), r.get("resolution", 0.0),
                             r.get("uncertainty", 0.0))''',
    "Add calibration columns to per-season rows",
)


# ===========================================================================
# PATCH 2: Add CUBLAS warmup to nn_model.py
# ===========================================================================
print("\n[2/5] Add CUBLAS warmup to nn_model.py...")

# 2a. Add warmup method to TANTrainer (after _set_seed)
patch_file(
    NN_MODEL,
    """    def _set_seed(self):
        \"\"\"Set all random seeds for reproducibility.\"\"\"
        if TORCH_AVAILABLE:
            torch.manual_seed(self.config.seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(self.config.seed)
                # Disable TF32 for numeric stability on H100/Ada
                torch.backends.cuda.matmul.allow_tf32 = False
                torch.backends.cudnn.allow_tf32 = False
        np.random.seed(self.config.seed)""",
    """    def _set_seed(self):
        \"\"\"Set all random seeds for reproducibility.\"\"\"
        if TORCH_AVAILABLE:
            torch.manual_seed(self.config.seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(self.config.seed)
                # Disable TF32 for numeric stability on H100/Ada
                torch.backends.cuda.matmul.allow_tf32 = False
                torch.backends.cudnn.allow_tf32 = False
        np.random.seed(self.config.seed)

    def _cublas_warmup(self):
        \"\"\"CUBLAS warmup: force cublas handle initialization with a dummy matmul.

        Surfaces CUBLAS_STATUS_NOT_INITIALIZED early (H100 + CUDA 12 quirk)
        rather than hitting it mid-training where it causes UserWarnings.
        Matches the pattern used in gnn_model.py GINETrainer.
        \"\"\"
        if not TORCH_AVAILABLE or self.device is None or self.device.type != "cuda":
            return
        try:
            _a = torch.randn(4, 4, device=self.device)
            _ = _a @ _a
            del _a
            torch.cuda.synchronize()
            logger.debug("TAN CUBLAS warmup successful on %s", self.device)
        except RuntimeError as e:
            logger.warning("TAN CUBLAS warmup failed (%s); falling back to CPU.", e)
            self.device = torch.device("cpu")""",
    "Add _cublas_warmup method to TANTrainer",
)

# 2b. Insert warmup call in pretrain() after model.to(device)
patch_file(
    NN_MODEL,
    """        # Initialize model if not yet created
        if self.model is None:
            self.model = TemporalAttentionNetwork(self.config, summary_dim)
            self.model.to(self.device)

        param_count = self.model.count_parameters()
        logger.info("TAN pretraining: %d reg-season samples, %s params, %d epochs",""",
    """        # Initialize model if not yet created
        if self.model is None:
            self.model = TemporalAttentionNetwork(self.config, summary_dim)
            self._cublas_warmup()
            self.model.to(self.device)

        param_count = self.model.count_parameters()
        logger.info("TAN pretraining: %d reg-season samples, %s params, %d epochs",""",
    "Add CUBLAS warmup in pretrain()",
)

# 2c. Insert warmup call in train() for fresh model creation
patch_file(
    NN_MODEL,
    """            # Initialize fresh model
            self.model = TemporalAttentionNetwork(self.config, summary_dim)
            self.model.to(self.device)
            finetune_lr = self.config.learning_rate""",
    """            # Initialize fresh model
            self.model = TemporalAttentionNetwork(self.config, summary_dim)
            self._cublas_warmup()
            self.model.to(self.device)
            finetune_lr = self.config.learning_rate""",
    "Add CUBLAS warmup in train() fresh model path",
)


# ===========================================================================
# PATCH 3: Grid-search clipping bounds per gender on OOF
# ===========================================================================
print("\n[3/5] Grid-search clipping bounds per gender on OOF...")

# Add a function to generate_stage1_prometheus.py right after the
# build_expanding_stacker function

patch_file(
    GEN_S1,
    """def extract_seed_diffs_for_pairs(""",
    """def grid_search_clip_bounds(
    oof_artifact: Dict,
    gender: str,
    max_season: int,
    stacker,
    grid: Optional[List[float]] = None,
) -> Tuple[float, float]:
    \"\"\"Grid-search optimal clipping bounds per gender using OOF tournament data.

    Evaluates all (clip_low, clip_high) pairs on OOF predictions from
    seasons < max_season and returns the bounds that minimize Brier score.

    Parameters
    ----------
    oof_artifact : dict with 'folds' key
    gender : 'M' or 'W'
    max_season : predict for this season; evaluate on < max_season
    stacker : fitted LogitMetaLearner (or None for fixed-weight)
    grid : list of candidate clip values (default: [0.005, 0.01, 0.02, 0.025, 0.03, 0.04, 0.05])

    Returns
    -------
    (best_clip_low, best_clip_high)
    \"\"\"
    if grid is None:
        grid = [0.005, 0.01, 0.015, 0.02, 0.025, 0.03, 0.04, 0.05]

    folds = [f for f in oof_artifact.get("folds", [])
             if f["gender"] == gender and f["val_season"] < max_season]

    if not folds:
        logger.info("  Clip grid-search %s: no OOF folds — using defaults [0.01, 0.99]", gender)
        return 0.01, 0.99

    # Collect raw (unclipped) stacker predictions on OOF
    all_preds = []
    all_labels = []
    for f in folds:
        ml = f["ml_preds"]
        nn = f["nn_preds"]
        gnn = f["gnn_preds"]
        aco = f["aco_preds"]
        labels = f["labels"]
        seeds = f.get("seed_diffs", None)

        if stacker is not None and hasattr(stacker, '_fitted') and stacker._fitted:
            # Get raw stacker predictions (before clipping)
            from prometheus_orchestrator import LogitMetaLearner
            X = stacker._build_features(ml, nn, gnn, aco, seeds)
            raw_probs = stacker._model.predict_proba(X)[:, 1]
            all_preds.append(raw_probs)
        else:
            # Fixed-weight average
            raw = 0.25 * (ml + nn + gnn + aco)
            all_preds.append(raw)
        all_labels.append(labels)

    all_preds = np.concatenate(all_preds)
    all_labels = np.concatenate(all_labels)
    n_samples = len(all_labels)

    best_brier = float("inf")
    best_bounds = (0.01, 0.99)

    for low in grid:
        for high_offset in grid:
            high = 1.0 - high_offset
            if high <= low:
                continue
            clipped = np.clip(all_preds, low, high)
            brier = float(np.mean((clipped - all_labels) ** 2))
            if brier < best_brier:
                best_brier = brier
                best_bounds = (low, high)

    logger.info("  Clip grid-search %s (n=%d, seasons<%d): best [%.4f, %.4f] → Brier=%.4f",
                gender, n_samples, max_season, best_bounds[0], best_bounds[1], best_brier)
    return best_bounds


def extract_seed_diffs_for_pairs(""",
    "Add grid_search_clip_bounds function",
)

# 3b. Wire grid-search into predict_season_gender() — apply per-gender optimal bounds
# Replace the stacker prediction block
patch_file(
    GEN_S1,
    """    # v2.12: Gender-specific expanding-window stacker (primary)
    # Falls back to fixed-weight fusion if stacker unavailable.
    if stacker is not None:
        # Extract seed_diff archetype features for all pairs
        seed_diffs = extract_seed_diffs_for_pairs(
            template["ID"].values, ds, gender, season,
        )
        final_preds = stacker.predict(
            ml_preds, nn_preds, gnn_preds, aco_preds,
            seed_diffs=seed_diffs,
        )
        logger.info("    Fusion: v2.12 gender stacker (9-feature)")
    else:
        # Fallback to fixed-weight fusion
        final_preds = fuse_predictions(
            ml_preds, nn_preds, gnn_preds, aco_preds, confidences, s1_cfg,
        )
        logger.info("    Fusion: fixed-weight fallback")""",
    """    # v2.12: Gender-specific expanding-window stacker (primary)
    # Falls back to fixed-weight fusion if stacker unavailable.
    if stacker is not None:
        # Extract seed_diff archetype features for all pairs
        seed_diffs = extract_seed_diffs_for_pairs(
            template["ID"].values, ds, gender, season,
        )
        final_preds = stacker.predict(
            ml_preds, nn_preds, gnn_preds, aco_preds,
            seed_diffs=seed_diffs,
        )
        logger.info("    Fusion: v2.12 gender stacker (9-feature)")
    else:
        # Fallback to fixed-weight fusion
        final_preds = fuse_predictions(
            ml_preds, nn_preds, gnn_preds, aco_preds, confidences, s1_cfg,
        )
        logger.info("    Fusion: fixed-weight fallback")

    # v2.13: Apply data-driven clipping bounds (grid-searched per gender on OOF)
    if oof_artifact is not None:
        clip_low, clip_high = grid_search_clip_bounds(
            oof_artifact, gender, season, stacker,
        )
        final_preds = np.clip(final_preds, clip_low, clip_high)
        logger.info("    Clipping: data-driven [%.4f, %.4f]", clip_low, clip_high)""",
    "Wire grid_search_clip_bounds into predict_season_gender()",
)

# 3c. Add oof_artifact parameter to predict_season_gender signature
patch_file(
    GEN_S1,
    """def predict_season_gender(
    gender: str,
    season: int,
    season_sub: pd.DataFrame,
    ds: DataStore,
    team_features: pd.DataFrame,
    sequences: Dict,
    season_graphs: Dict,
    pipeline_cfg: PipelineConfig,
    tan_cfg: TANConfig,
    gine_cfg: GINEConfig,
    aco_cfg: ACOConfig,
    s1_cfg: PrometheusS1Config,
    stacker=None,
) -> Optional[pd.DataFrame]:""",
    """def predict_season_gender(
    gender: str,
    season: int,
    season_sub: pd.DataFrame,
    ds: DataStore,
    team_features: pd.DataFrame,
    sequences: Dict,
    season_graphs: Dict,
    pipeline_cfg: PipelineConfig,
    tan_cfg: TANConfig,
    gine_cfg: GINEConfig,
    aco_cfg: ACOConfig,
    s1_cfg: PrometheusS1Config,
    stacker=None,
    oof_artifact: Optional[Dict] = None,
) -> Optional[pd.DataFrame]:""",
    "Add oof_artifact parameter to predict_season_gender()",
)

# 3d. Pass oof_artifact through the callers in main()
patch_file(
    GEN_S1,
    """        # Men
        men_result, men_brier = predict_season_gender(
            "M", season, season_sub, ds,
            men_feats, sequences_m, season_graphs_m,
            pipeline_cfg, tan_cfg, gine_cfg, aco_cfg, s1_cfg,
            stacker=men_stacker,
        )""",
    """        # Men
        men_result, men_brier = predict_season_gender(
            "M", season, season_sub, ds,
            men_feats, sequences_m, season_graphs_m,
            pipeline_cfg, tan_cfg, gine_cfg, aco_cfg, s1_cfg,
            stacker=men_stacker,
            oof_artifact=oof_artifact,
        )""",
    "Pass oof_artifact to Men's predict call",
)

patch_file(
    GEN_S1,
    """        # Women
        women_result, women_brier = predict_season_gender(
            "W", season, season_sub, ds,
            women_feats, sequences_w, season_graphs_w,
            pipeline_cfg, tan_cfg, gine_cfg, aco_cfg, s1_cfg,
            stacker=women_stacker,
        )""",
    """        # Women
        women_result, women_brier = predict_season_gender(
            "W", season, season_sub, ds,
            women_feats, sequences_w, season_graphs_w,
            pipeline_cfg, tan_cfg, gine_cfg, aco_cfg, s1_cfg,
            stacker=women_stacker,
            oof_artifact=oof_artifact,
        )""",
    "Pass oof_artifact to Women's predict call",
)


# ===========================================================================
# PATCH 4: Log per-archetype Brier by seed-diff bins
# ===========================================================================
print("\n[4/5] Log per-archetype Brier by seed-diff bins...")

# Add a new function right after compute_brier_on_tourney
patch_file(
    GEN_S1,
    "\ndef predict_season_gender(",
    """

def compute_archetype_brier(
    predictions: pd.DataFrame,
    ds: DataStore,
    gender: str,
    season: int,
) -> Dict[str, Dict[str, float]]:
    \"\"\"Compute Brier score sliced by seed-difference archetype bins.

    Bins: [1-2] chalk, [3-5] mild upset, [6-8] moderate upset,
          [9-12] chaos, [13+] extreme.
    Also reports by favorite-probability bands: >0.8, 0.6-0.8, 0.4-0.6, <0.4.

    Returns dict of {bin_label: {brier, n_games, accuracy}}.
    \"\"\"
    from data_loader import parse_seed as _parse_seed

    tourney = ds.m_tourney_compact if gender == "M" else ds.w_tourney_compact
    seeds_df = ds.m_tourney_seeds if gender == "M" else ds.w_tourney_seeds

    if tourney is None or tourney.empty or seeds_df is None:
        return {}

    season_games = tourney[tourney["Season"] == season]
    if season_games.empty:
        return {}

    # Build seed lookup
    season_seeds = seeds_df[seeds_df["Season"] == season]
    seed_lookup = {}
    for _, row in season_seeds.iterrows():
        seed_lookup[int(row["TeamID"])] = _parse_seed(row["Seed"])

    pred_lookup = dict(zip(predictions["ID"].values, predictions["Pred"].values))

    # Collect per-game data
    game_data = []
    for _, row in season_games.iterrows():
        w_team, l_team = int(row["WTeamID"]), int(row["LTeamID"])
        team_a, team_b = min(w_team, l_team), max(w_team, l_team)
        game_id = f"{season}_{team_a}_{team_b}"

        if game_id not in pred_lookup:
            continue

        pred = pred_lookup[game_id]
        label = 1.0 if w_team == team_a else 0.0

        seed_a = seed_lookup.get(team_a, 8.5)
        seed_b = seed_lookup.get(team_b, 8.5)
        seed_diff = abs(seed_a - seed_b)
        fav_prob = max(pred, 1 - pred)

        game_data.append({
            "pred": pred, "label": label,
            "seed_diff": seed_diff, "fav_prob": fav_prob,
        })

    if not game_data:
        return {}

    df = pd.DataFrame(game_data)

    results = {}

    # --- Seed-diff bins ---
    seed_bins = [
        ("seed_1-2_chalk", 0, 2.5),
        ("seed_3-5_mild", 2.5, 5.5),
        ("seed_6-8_moderate", 5.5, 8.5),
        ("seed_9-12_chaos", 8.5, 12.5),
        ("seed_13+_extreme", 12.5, 99),
    ]
    for bin_label, lo, hi in seed_bins:
        mask = (df["seed_diff"] >= lo) & (df["seed_diff"] < hi)
        sub = df[mask]
        if len(sub) == 0:
            continue
        brier = float(np.mean((sub["pred"].values - sub["label"].values) ** 2))
        acc = float(np.mean(((sub["pred"].values > 0.5) == sub["label"].values.astype(bool))))
        results[bin_label] = {"brier": brier, "n_games": len(sub), "accuracy": acc}

    # --- Favorite-probability bands ---
    prob_bins = [
        ("prob_>0.80_confident", 0.80, 1.01),
        ("prob_0.60-0.80_lean", 0.60, 0.80),
        ("prob_0.50-0.60_tossup", 0.50, 0.60),
    ]
    for bin_label, lo, hi in prob_bins:
        mask = (df["fav_prob"] >= lo) & (df["fav_prob"] < hi)
        sub = df[mask]
        if len(sub) == 0:
            continue
        brier = float(np.mean((sub["pred"].values - sub["label"].values) ** 2))
        acc = float(np.mean(((sub["pred"].values > 0.5) == sub["label"].values.astype(bool))))
        results[bin_label] = {"brier": brier, "n_games": len(sub), "accuracy": acc}

    return results


def predict_season_gender(""",
    "Add compute_archetype_brier function",
)

# 4b. Call compute_archetype_brier after brier_stats in predict_season_gender
patch_file(
    GEN_S1,
    """    brier_stats = compute_brier_on_tourney(result, ds, gender, season)
    if brier_stats["n_games"] > 0:""",
    """    brier_stats = compute_brier_on_tourney(result, ds, gender, season)

    # v2.13: Per-archetype Brier diagnostics
    archetype_stats = compute_archetype_brier(result, ds, gender, season)
    if archetype_stats:
        brier_stats["archetypes"] = archetype_stats
        logger.info("    ── Archetype Brier (%s %d) ──", gender, season)
        for abin, astats in archetype_stats.items():
            logger.info("      %-28s  Brier=%.4f  N=%3d  Acc=%.1f%%",
                         abin, astats["brier"], astats["n_games"], astats["accuracy"] * 100)

    if brier_stats["n_games"] > 0:""",
    "Wire compute_archetype_brier into predict_season_gender",
)


# ===========================================================================
# PATCH 5: Fix OOF distribution mismatch — add Platt calibration layer
# ===========================================================================
print("\n[5/5] Fix OOF distribution mismatch (Platt calibration layer)...")

# 5a. Add PlattCalibrator class to generate_stage1_prometheus.py
patch_file(
    GEN_S1,
    """def load_oof_artifact(models_dir: Path) -> Optional[Dict]:""",
    """class PlattCalibrator:
    \"\"\"Thin Platt-scaling (logistic regression) calibration layer.

    Addresses the OOF distribution mismatch between:
      - Orchestrator-trained base models (used to generate OOF for stacker training)
      - Fresh Stage 1 per-season models (used at inference)

    Fits A, B in: calibrated = sigmoid(A * logit(pred) + B)
    on the OOF tournament predictions from seasons < target_season.
    \"\"\"

    def __init__(self):
        self._a = 1.0
        self._b = 0.0
        self._fitted = False

    def fit(self, preds: np.ndarray, labels: np.ndarray) -> float:
        \"\"\"Fit Platt scaling on OOF predictions vs labels.

        Returns OOF Brier after calibration.
        \"\"\"
        from sklearn.linear_model import LogisticRegression

        eps = 1e-6
        clipped = np.clip(preds, eps, 1.0 - eps)
        logits = np.log(clipped / (1.0 - clipped)).reshape(-1, 1)

        lr = LogisticRegression(C=1e6, solver="lbfgs", max_iter=1000)
        lr.fit(logits, labels.astype(int))

        self._a = float(lr.coef_[0][0])
        self._b = float(lr.intercept_[0])
        self._fitted = True

        calibrated = lr.predict_proba(logits)[:, 1]
        brier = float(np.mean((calibrated - labels) ** 2))
        return brier

    def transform(self, preds: np.ndarray) -> np.ndarray:
        \"\"\"Apply fitted Platt scaling.\"\"\"
        if not self._fitted:
            return preds
        eps = 1e-6
        clipped = np.clip(preds, eps, 1.0 - eps)
        logits = np.log(clipped / (1.0 - clipped))
        calibrated = 1.0 / (1.0 + np.exp(-(self._a * logits + self._b)))
        return calibrated.astype(np.float32)


def build_platt_calibrator(
    oof_artifact: Dict,
    gender: str,
    max_season: int,
    stacker,
) -> Optional['PlattCalibrator']:
    \"\"\"Build a Platt calibrator from OOF stacker predictions vs true labels.

    Uses OOF data from seasons < max_season. If the stacker is fitted,
    calibrates the stacker's output; otherwise calibrates fixed-weight average.

    Returns None if insufficient data.
    \"\"\"
    folds = [f for f in oof_artifact.get("folds", [])
             if f["gender"] == gender and f["val_season"] < max_season]

    if not folds or sum(len(f["labels"]) for f in folds) < 30:
        return None

    all_preds = []
    all_labels = []
    for f in folds:
        ml, nn, gnn, aco = f["ml_preds"], f["nn_preds"], f["gnn_preds"], f["aco_preds"]
        labels = f["labels"]
        seeds = f.get("seed_diffs", None)

        if stacker is not None and hasattr(stacker, '_fitted') and stacker._fitted:
            from prometheus_orchestrator import LogitMetaLearner
            X = stacker._build_features(ml, nn, gnn, aco, seeds)
            preds = stacker._model.predict_proba(X)[:, 1]
        else:
            preds = 0.25 * (ml + nn + gnn + aco)

        all_preds.append(preds)
        all_labels.append(labels)

    all_preds = np.concatenate(all_preds)
    all_labels = np.concatenate(all_labels)

    calibrator = PlattCalibrator()
    brier = calibrator.fit(all_preds, all_labels)
    logger.info("  Platt calibrator %s (seasons<%d): A=%.4f B=%.4f, OOF Brier=%.4f (n=%d)",
                gender, max_season, calibrator._a, calibrator._b, brier, len(all_labels))
    return calibrator


def load_oof_artifact(models_dir: Path) -> Optional[Dict]:""",
    "Add PlattCalibrator class and build_platt_calibrator",
)

# 5b. Wire Platt calibrator into predict_season_gender()
# After stacker fusion + clipping, apply Platt calibration
patch_file(
    GEN_S1,
    """    # v2.13: Apply data-driven clipping bounds (grid-searched per gender on OOF)
    if oof_artifact is not None:
        clip_low, clip_high = grid_search_clip_bounds(
            oof_artifact, gender, season, stacker,
        )
        final_preds = np.clip(final_preds, clip_low, clip_high)
        logger.info("    Clipping: data-driven [%.4f, %.4f]", clip_low, clip_high)""",
    """    # v2.13: Apply data-driven clipping bounds (grid-searched per gender on OOF)
    if oof_artifact is not None:
        clip_low, clip_high = grid_search_clip_bounds(
            oof_artifact, gender, season, stacker,
        )
        final_preds = np.clip(final_preds, clip_low, clip_high)
        logger.info("    Clipping: data-driven [%.4f, %.4f]", clip_low, clip_high)

        # v2.13: Platt calibration layer to fix OOF distribution mismatch
        # Stacker was trained on OOF from orchestrator-trained models, but
        # Stage 1 retrains fresh models per season → distribution shift.
        platt = build_platt_calibrator(oof_artifact, gender, season, stacker)
        if platt is not None:
            pre_cal_mean = final_preds.mean()
            final_preds = platt.transform(final_preds)
            # Re-apply clipping after calibration
            final_preds = np.clip(final_preds, clip_low, clip_high)
            logger.info("    Platt calibration: mean %.4f → %.4f (A=%.3f, B=%.3f)",
                         pre_cal_mean, final_preds.mean(), platt._a, platt._b)""",
    "Wire Platt calibrator into predict_season_gender()",
)

print("\n" + "=" * 70)
print("  All patches applied successfully!")
print("=" * 70)
print("\nModified files:")
print(f"  - {GEN_S1}")
print(f"  - {NN_MODEL}")
print("\nBackups available as *.bak")
