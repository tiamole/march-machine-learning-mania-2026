"""
Model Engine — March Machine Learning Mania 2026
==================================================
Trains, calibrates, and ensembles multiple models for predicting
NCAA tournament game outcomes. Optimized for Brier score minimization.
"""

import logging
import pickle
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_predict
from sklearn.preprocessing import StandardScaler

from config import PipelineConfig, MODELS_DIR, RANDOM_SEED

logger = logging.getLogger(__name__)

# Lazy imports for optional dependencies
def _import_xgboost():
    try:
        import xgboost as xgb
        return xgb
    except ImportError:
        logger.warning("XGBoost not installed. Install with: pip install xgboost")
        return None

def _import_lightgbm():
    try:
        import lightgbm as lgb
        return lgb
    except ImportError:
        logger.warning("LightGBM not installed. Install with: pip install lightgbm")
        return None

def _import_catboost():
    try:
        from catboost import CatBoostClassifier
        return CatBoostClassifier
    except ImportError:
        logger.warning("CatBoost not installed. Install with: pip install catboost")
        return None


# ═══════════════════════════════════════════════════════════════════════════════
# Model Training
# ═══════════════════════════════════════════════════════════════════════════════

def train_xgboost(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    cfg: PipelineConfig,
    X_val: Optional[pd.DataFrame] = None,
    y_val: Optional[pd.Series] = None,
) -> object:
    """Train an XGBoost classifier.

    Parameters
    ----------
    X_train, y_train : Training data.
    cfg : PipelineConfig with XGB hyperparameters.
    X_val, y_val : Optional validation data for early stopping.

    Returns
    -------
    Trained XGBClassifier or None if XGBoost unavailable.
    """
    xgb = _import_xgboost()
    if xgb is None:
        return None

    params = cfg.xgb
    model = xgb.XGBClassifier(
        n_estimators=params.n_estimators,
        max_depth=params.max_depth,
        learning_rate=params.learning_rate,
        subsample=params.subsample,
        colsample_bytree=params.colsample_bytree,
        min_child_weight=params.min_child_weight,
        gamma=params.gamma,
        reg_alpha=params.reg_alpha,
        reg_lambda=params.reg_lambda,
        objective=params.objective,
        eval_metric=params.eval_metric,
        random_state=params.seed,
        verbosity=0,
        early_stopping_rounds=50 if X_val is not None else None,
    )

    fit_params = {}
    if X_val is not None and y_val is not None:
        fit_params["eval_set"] = [(X_val, y_val)]
        fit_params["verbose"] = False

    model.fit(X_train, y_train, **fit_params)
    actual_trees = model.best_iteration + 1 if hasattr(model, 'best_iteration') and model.best_iteration is not None else params.n_estimators
    logger.info("XGBoost trained: %d/%d trees used, depth=%d", actual_trees, params.n_estimators, params.max_depth)

    return model


def train_lightgbm(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    cfg: PipelineConfig,
    X_val: Optional[pd.DataFrame] = None,
    y_val: Optional[pd.Series] = None,
) -> object:
    """Train a LightGBM classifier.

    Parameters
    ----------
    X_train, y_train : Training data.
    cfg : PipelineConfig with LGBM hyperparameters.
    X_val, y_val : Optional validation data for early stopping.

    Returns
    -------
    Trained LGBMClassifier or None if LightGBM unavailable.
    """
    lgb = _import_lightgbm()
    if lgb is None:
        return None

    params = cfg.lgbm
    model = lgb.LGBMClassifier(
        n_estimators=params.n_estimators,
        max_depth=params.max_depth,
        num_leaves=params.num_leaves,
        learning_rate=params.learning_rate,
        subsample=params.subsample,
        colsample_bytree=params.colsample_bytree,
        min_child_samples=params.min_child_samples,
        min_gain_to_split=params.min_gain_to_split,
        reg_alpha=params.reg_alpha,
        reg_lambda=params.reg_lambda,
        objective=params.objective,
        metric=params.metric,
        random_state=params.seed,
        verbose=params.verbose,
    )

    fit_params = {}
    if X_val is not None and y_val is not None:
        fit_params["eval_set"] = [(X_val, y_val)]
        fit_params["callbacks"] = [lgb.early_stopping(50, verbose=False), lgb.log_evaluation(-1)]

    model.fit(X_train, y_train, **fit_params)
    actual_trees = model.best_iteration_ if hasattr(model, 'best_iteration_') and model.best_iteration_ else params.n_estimators
    logger.info("LightGBM trained: %d/%d trees used, depth=%d", actual_trees, params.n_estimators, params.max_depth)

    return model


def train_catboost(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    cfg: PipelineConfig,
    X_val: Optional[pd.DataFrame] = None,
    y_val: Optional[pd.Series] = None,
) -> object:
    """Train a CatBoost classifier.

    CatBoost uses ordered boosting which reduces prediction shift on small
    datasets — particularly beneficial for NCAA tournament data (~1200 samples).

    Parameters
    ----------
    X_train, y_train : Training data.
    cfg : PipelineConfig with CatBoost hyperparameters.
    X_val, y_val : Optional validation data for early stopping.

    Returns
    -------
    Trained CatBoostClassifier or None if CatBoost unavailable.
    """
    CatBoostClassifier = _import_catboost()
    if CatBoostClassifier is None:
        return None

    params = cfg.catboost
    model = CatBoostClassifier(
        iterations=params.iterations,
        depth=params.depth,
        learning_rate=params.learning_rate,
        l2_leaf_reg=params.l2_leaf_reg,
        subsample=params.subsample,
        colsample_bylevel=params.colsample_bylevel,
        random_strength=params.random_strength,
        min_data_in_leaf=params.min_data_in_leaf,
        border_count=params.border_count,
        loss_function=params.loss_function,
        eval_metric=params.eval_metric,
        bootstrap_type=params.bootstrap_type,
        random_seed=params.random_seed,
        verbose=params.verbose,
        early_stopping_rounds=50 if X_val is not None else None,
    )

    # CatBoost handles NaN natively, but clean Inf values
    X_arr = X_train.values.copy()
    np.nan_to_num(X_arr, nan=np.nan, posinf=0.0, neginf=0.0, copy=False)
    X_train_cb = pd.DataFrame(X_arr, columns=X_train.columns, index=X_train.index)

    fit_params = {}
    if X_val is not None and y_val is not None:
        V_arr = X_val.values.copy()
        np.nan_to_num(V_arr, nan=np.nan, posinf=0.0, neginf=0.0, copy=False)
        X_val_cb = pd.DataFrame(V_arr, columns=X_val.columns, index=X_val.index)
        fit_params["eval_set"] = (X_val_cb, y_val)

    model.fit(X_train_cb, y_train, **fit_params)
    actual_trees = model.best_iteration_ if hasattr(model, 'best_iteration_') and model.best_iteration_ is not None else params.iterations
    logger.info("CatBoost trained: %d/%d trees used, depth=%d",
                actual_trees, params.iterations, params.depth)

    return model


def train_logistic_regression(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    cfg: PipelineConfig,
) -> dict:
    """Train a Logistic Regression classifier with StandardScaler.

    Parameters
    ----------
    X_train, y_train : Training data.
    cfg : PipelineConfig with LogReg hyperparameters.

    Returns
    -------
    dict with 'model' (LogisticRegression) and 'scaler' (StandardScaler).
    """
    params = cfg.logreg
    model = LogisticRegression(
        C=params.C,
        max_iter=params.max_iter,
        solver=params.solver,
        random_state=params.random_state,
    )
    # Handle NaN/Inf then scale features for convergence
    X_arr = X_train.values.copy()
    np.nan_to_num(X_arr, nan=0.0, posinf=0.0, neginf=0.0, copy=False)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_arr)
    model.fit(X_scaled, y_train)
    logger.info("Logistic Regression trained: C=%.4f (with StandardScaler)", params.C)

    return {"model": model, "scaler": scaler}


# ═══════════════════════════════════════════════════════════════════════════════
# v2.16: New Ensemble Members (6 additional models for 10-model ensemble)
# ═══════════════════════════════════════════════════════════════════════════════

def train_elasticnet(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    cfg: PipelineConfig,
) -> dict:
    """Train ElasticNet (L1+L2) Logistic Regression with StandardScaler.

    ElasticNet combines L1 sparsity (zeros out noisy features) with
    L2 ridge shrinkage. On 55 features with ~2,600 samples, this
    automatically prunes features that pure L2 LogReg keeps.

    Returns
    -------
    dict with 'model' (LogisticRegression) and 'scaler' (StandardScaler).
    """
    params = cfg.elasticnet
    model = LogisticRegression(
        penalty="elasticnet",
        C=params.C,
        l1_ratio=params.l1_ratio,
        solver="saga",        # Required for elasticnet penalty
        max_iter=params.max_iter,
        random_state=params.random_state,
    )
    X_arr = X_train.values.copy()
    np.nan_to_num(X_arr, nan=0.0, posinf=0.0, neginf=0.0, copy=False)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_arr)
    model.fit(X_scaled, y_train)

    # Count non-zero coefficients (features selected by L1)
    n_nonzero = np.sum(np.abs(model.coef_[0]) > 1e-8)
    n_total = model.coef_.shape[1]
    logger.info("ElasticNet trained: C=%.4f, l1_ratio=%.2f, %d/%d features kept",
                params.C, params.l1_ratio, n_nonzero, n_total)

    return {"model": model, "scaler": scaler}


def train_random_forest(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    cfg: PipelineConfig,
) -> object:
    """Train Random Forest classifier.

    Unlike GBDTs (sequential error correction), RF builds independent trees
    on bootstrap samples with random feature subsets. Naturally well-calibrated
    and provides a 'wisdom of crowds' effect. Key ensemble diversifier.

    Returns
    -------
    Trained RandomForestClassifier.
    """
    from sklearn.ensemble import RandomForestClassifier

    params = cfg.random_forest
    model = RandomForestClassifier(
        n_estimators=params.n_estimators,
        max_depth=params.max_depth,
        min_samples_leaf=params.min_samples_leaf,
        max_features=params.max_features,
        random_state=params.random_state,
        n_jobs=-1,
    )
    X_arr = X_train.values.copy()
    np.nan_to_num(X_arr, nan=0.0, posinf=0.0, neginf=0.0, copy=False)
    X_clean = pd.DataFrame(X_arr, columns=X_train.columns, index=X_train.index)
    model.fit(X_clean, y_train)
    logger.info("Random Forest trained: %d trees, depth=%d, min_leaf=%d",
                params.n_estimators, params.max_depth, params.min_samples_leaf)
    return model


def train_extratrees(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    cfg: PipelineConfig,
) -> object:
    """Train ExtraTrees (Extremely Randomized Trees) classifier.

    Even more randomized than RF: split thresholds are chosen at random
    (not optimized). This extreme randomization provides stronger
    regularization and lower variance on small datasets (~2,600 samples).

    Returns
    -------
    Trained ExtraTreesClassifier.
    """
    from sklearn.ensemble import ExtraTreesClassifier

    params = cfg.extratrees
    model = ExtraTreesClassifier(
        n_estimators=params.n_estimators,
        max_depth=params.max_depth,
        min_samples_leaf=params.min_samples_leaf,
        max_features=params.max_features,
        random_state=params.random_state,
        n_jobs=-1,
    )
    X_arr = X_train.values.copy()
    np.nan_to_num(X_arr, nan=0.0, posinf=0.0, neginf=0.0, copy=False)
    X_clean = pd.DataFrame(X_arr, columns=X_train.columns, index=X_train.index)
    model.fit(X_clean, y_train)
    logger.info("ExtraTrees trained: %d trees, depth=%d, min_leaf=%d",
                params.n_estimators, params.max_depth, params.min_samples_leaf)
    return model


def train_bayesian_ridge(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    cfg: PipelineConfig,
) -> object:
    """Train Bayesian Ridge classifier wrapper.

    BayesianRidge places priors on regression coefficients, estimating
    posterior distributions via evidence maximization. Naturally shrinks
    noisy features and quantifies uncertainty. Wrapped for classification.

    Returns
    -------
    Trained BayesianRidgeClassifier (custom wrapper).
    """
    params = cfg.bayesian_ridge
    model = BayesianRidgeClassifier(
        alpha_1=params.alpha_1,
        alpha_2=params.alpha_2,
        lambda_1=params.lambda_1,
        lambda_2=params.lambda_2,
        max_iter=params.max_iter,
    )
    model.fit(X_train, y_train)
    return model


# ─────────────────────────────────────────────────────────────────────────────
# Custom Model Classes (Elo/BT, Seed Baseline, Bayesian Ridge wrapper)
# ─────────────────────────────────────────────────────────────────────────────

class BayesianRidgeClassifier:
    """Wrapper around sklearn BayesianRidge for binary classification.

    BayesianRidge is a regressor; we fit it on 0/1 labels and clip output
    to [0, 1] to produce calibrated probabilities. The Bayesian shrinkage
    naturally prevents overconfidence — critical for Brier score optimization.
    """

    def __init__(self, alpha_1=1e-6, alpha_2=1e-6, lambda_1=1e-6,
                 lambda_2=1e-6, max_iter=300):
        from sklearn.linear_model import BayesianRidge
        self._model = BayesianRidge(
            alpha_1=alpha_1, alpha_2=alpha_2,
            lambda_1=lambda_1, lambda_2=lambda_2,
            max_iter=max_iter,
        )
        self._scaler = StandardScaler()
        self._fitted = False

    def fit(self, X, y):
        X_arr = X.values.copy() if hasattr(X, 'values') else X.copy()
        np.nan_to_num(X_arr, nan=0.0, posinf=0.0, neginf=0.0, copy=False)
        X_scaled = self._scaler.fit_transform(X_arr)
        y_arr = y.values if hasattr(y, 'values') else y
        self._model.fit(X_scaled, y_arr)
        self._fitted = True
        logger.info("BayesianRidge trained: alpha=%.4e, lambda=%.4e",
                     self._model.alpha_, self._model.lambda_)
        return self

    def predict_proba(self, X):
        if not self._fitted:
            n = len(X)
            return np.column_stack([np.full(n, 0.5), np.full(n, 0.5)])
        X_arr = X.values.copy() if hasattr(X, 'values') else X.copy()
        np.nan_to_num(X_arr, nan=0.0, posinf=0.0, neginf=0.0, copy=False)
        X_scaled = self._scaler.transform(X_arr)
        raw = self._model.predict(X_scaled)
        probs = np.clip(raw, 0.001, 0.999)
        return np.column_stack([1.0 - probs, probs])


class EloModel:
    """Bradley-Terry / Elo probability model.

    Captures the transitive nature of sports rankings by using ONLY
    Elo-related features (Diff_Elo, Diff_EloRD) to fit a logistic model.
    This is essentially a Bradley-Terry model: P(A beats B) = sigmoid(strength_A - strength_B).

    Unlike the full ML ensemble that uses all 55 features, this model
    is restricted to ranking-derived features only — providing a
    fundamentally different inductive bias (transitive strength).
    """

    def __init__(self, random_state=RANDOM_SEED):
        self._model = LogisticRegression(
            C=1.0, max_iter=2000, solver='lbfgs',
            random_state=random_state,
        )
        self._scaler = StandardScaler()
        self._elo_cols = None
        self._fitted = False

    def fit(self, X, y):
        """Fit on only Elo-related columns."""
        elo_patterns = ['Diff_Elo', 'Diff_EloRD', 'Diff_GlickoRD']
        cols = X.columns if hasattr(X, 'columns') else [f"f{i}" for i in range(X.shape[1])]
        self._elo_cols = [c for c in cols if any(p in c for p in elo_patterns)]

        if not self._elo_cols:
            logger.warning("EloModel: No Elo columns found in features. Skipping fit.")
            return self

        X_elo = X[self._elo_cols].values.copy()
        np.nan_to_num(X_elo, nan=0.0, posinf=0.0, neginf=0.0, copy=False)
        X_scaled = self._scaler.fit_transform(X_elo)
        y_arr = y.values if hasattr(y, 'values') else y
        self._model.fit(X_scaled, y_arr)
        self._fitted = True

        logger.info("EloModel (Bradley-Terry) trained on %d features: %s",
                     len(self._elo_cols), self._elo_cols)
        return self

    def predict_proba(self, X):
        if not self._fitted:
            n = len(X)
            return np.column_stack([np.full(n, 0.5), np.full(n, 0.5)])
        X_elo = X[self._elo_cols].values.copy()
        np.nan_to_num(X_elo, nan=0.0, posinf=0.0, neginf=0.0, copy=False)
        X_scaled = self._scaler.transform(X_elo)
        return self._model.predict_proba(X_scaled)


class SeedBaselineModel:
    """Seed-only baseline model — deterministic anchor.

    Uses ONLY seed-related features (Diff_SeedNum, Diff_SeedHistWinRate)
    to produce predictions. This is the 'sanity check' model: if the
    full ensemble can't beat a simple seed-based prediction, something
    is wrong.

    Historically, seed alone predicts ~74% of tournament games correctly,
    making it a surprisingly strong baseline and a valuable ensemble member
    that prevents overcomplication.
    """

    def __init__(self, random_state=RANDOM_SEED):
        self._model = LogisticRegression(
            C=1.0, max_iter=2000, solver='lbfgs',
            random_state=random_state,
        )
        self._scaler = StandardScaler()
        self._seed_cols = None
        self._fitted = False

    def fit(self, X, y):
        """Fit on only seed-related columns."""
        seed_patterns = ['Diff_SeedNum', 'Diff_SeedHistWinRate']
        cols = X.columns if hasattr(X, 'columns') else [f"f{i}" for i in range(X.shape[1])]
        self._seed_cols = [c for c in cols if any(p in c for p in seed_patterns)]

        if not self._seed_cols:
            logger.warning("SeedBaselineModel: No Seed columns found. Skipping fit.")
            return self

        X_seed = X[self._seed_cols].values.copy()
        np.nan_to_num(X_seed, nan=0.0, posinf=0.0, neginf=0.0, copy=False)
        X_scaled = self._scaler.fit_transform(X_seed)
        y_arr = y.values if hasattr(y, 'values') else y
        self._model.fit(X_scaled, y_arr)
        self._fitted = True

        logger.info("SeedBaseline trained on %d features: %s",
                     len(self._seed_cols), self._seed_cols)
        return self

    def predict_proba(self, X):
        if not self._fitted:
            n = len(X)
            return np.column_stack([np.full(n, 0.5), np.full(n, 0.5)])
        X_seed = X[self._seed_cols].values.copy()
        np.nan_to_num(X_seed, nan=0.0, posinf=0.0, neginf=0.0, copy=False)
        X_scaled = self._scaler.transform(X_seed)
        return self._model.predict_proba(X_scaled)


# ═══════════════════════════════════════════════════════════════════════════════
# Beta Calibration
# ═══════════════════════════════════════════════════════════════════════════════

class BetaCalibrator:
    """Beta calibration for probability predictions.

    Fits q = sigmoid(a * logit(p) + b) which is equivalent to
    logistic regression on the logit of predictions.
    More stable than isotonic regression for small validation sets,
    more flexible than Platt scaling, and preserves monotonicity.

    Reference: Kull, Flach & Silva (2017) "Beta calibration: a well-founded
    and easily implemented improvement on logistic calibration for binary
    classifiers" (AISTATS 2017).
    """

    def __init__(self, clip_low: float = 0.025, clip_high: float = 0.975):
        self.clip_low = clip_low
        self.clip_high = clip_high
        self._a: float = 1.0  # logit coefficient
        self._b: float = 0.0  # intercept
        self._fitted = False

    def fit(self, predictions: np.ndarray, labels: np.ndarray):
        """Fit beta calibration on predicted probabilities vs actual outcomes.

        Parameters
        ----------
        predictions : (N,) predicted probabilities
        labels : (N,) binary outcomes (0 or 1)
        """
        if len(predictions) < 10:
            logger.warning("BetaCalibrator: too few samples (%d), skipping.", len(predictions))
            return

        from sklearn.linear_model import LogisticRegression

        # Clip predictions to avoid log(0)
        p = np.clip(predictions, 1e-6, 1.0 - 1e-6)
        logit_p = np.log(p / (1.0 - p))

        # Fit logistic regression: P(y=1) = sigmoid(a * logit(p) + b)
        X = logit_p.reshape(-1, 1)
        model = LogisticRegression(C=1e6, solver="lbfgs", max_iter=2000)
        model.fit(X, labels.astype(int))

        self._a = float(model.coef_[0][0])
        self._b = float(model.intercept_[0])
        self._fitted = True

        logger.info("BetaCalibrator fitted: a=%.4f, b=%.4f (N=%d)",
                     self._a, self._b, len(labels))

    def predict(self, predictions: np.ndarray) -> np.ndarray:
        """Apply beta calibration to predictions.

        Parameters
        ----------
        predictions : (N,) raw predicted probabilities

        Returns
        -------
        calibrated : (N,) calibrated probabilities clipped to [clip_low, clip_high]
        """
        if not self._fitted:
            return np.clip(predictions, self.clip_low, self.clip_high)

        p = np.clip(predictions, 1e-6, 1.0 - 1e-6)
        logit_p = np.log(p / (1.0 - p))
        calibrated = 1.0 / (1.0 + np.exp(-(self._a * logit_p + self._b)))

        return np.clip(calibrated, self.clip_low, self.clip_high)


class TemperatureScaler:
    """Single-parameter temperature scaling for probability calibration.

    v2.18: Fits T in: calibrated = sigmoid(logit(p) / T)

    More conservative than Beta calibration — only
    stretches/compresses the probability distribution uniformly,
    CANNOT warp or re-rank predictions.  Ideal when the model
    ranking is already correct (Men's ensemble) but needs mild
    sharpening or softening.

    T < 1 → sharper (more confident)
    T > 1 → softer (less confident)
    T = 1 → identity (no change)
    """

    def __init__(self, clip_low: float = 0.025, clip_high: float = 0.975):
        self.clip_low = clip_low
        self.clip_high = clip_high
        self._T: float = 1.0
        self._fitted = False

    def fit(self, predictions: np.ndarray, labels: np.ndarray):
        """Fit temperature T by minimizing Brier score on validation data."""
        if len(predictions) < 10:
            logger.warning("TemperatureScaler: too few samples (%d), skipping.",
                           len(predictions))
            return

        from scipy.optimize import minimize_scalar

        p = np.clip(predictions, 1e-6, 1.0 - 1e-6)
        logits = np.log(p / (1.0 - p))
        labels_arr = labels.values if hasattr(labels, 'values') else labels

        def brier_at_T(T):
            cal = 1.0 / (1.0 + np.exp(-logits / max(T, 0.01)))
            return float(np.mean((cal - labels_arr) ** 2))

        uncal_brier = brier_at_T(1.0)
        result = minimize_scalar(brier_at_T, bounds=(0.5, 3.0), method='bounded')
        self._T = float(result.x)
        self._fitted = True

        logger.info("TemperatureScaler fitted: T=%.4f (N=%d, Brier %.4f → %.4f)",
                     self._T, len(labels_arr), uncal_brier, result.fun)

    def predict(self, predictions: np.ndarray) -> np.ndarray:
        """Apply temperature scaling."""
        if not self._fitted:
            return np.clip(predictions, self.clip_low, self.clip_high)

        p = np.clip(predictions, 1e-6, 1.0 - 1e-6)
        logits = np.log(p / (1.0 - p))
        calibrated = 1.0 / (1.0 + np.exp(-logits / self._T))

        return np.clip(calibrated, self.clip_low, self.clip_high)


# ═══════════════════════════════════════════════════════════════════════════════
# Ensemble & Calibration
# ═══════════════════════════════════════════════════════════════════════════════

class MarchMadnessEnsemble:
    """Gender-specific ensemble with maximum inductive bias diversity.

    v2.18: Gender-aware model selection and calibration.
      - Men: 5 models (RF/bagging-heavy), temperature scaling
        (BetaCalibrator was WARPING predictions — M 2023 raw Brier 0.2137
        → post-cal 0.2506, +0.037 damage)
      - Women: 6 models (broad diversity), Beta calibration
        (ensemble already beats ALL individual models)

    Model roster (10 available):
      - GBDT trio: XGBoost, LightGBM, CatBoost
      - Bagging duo: Random Forest, ExtraTrees
      - Linear duo: Logistic Regression L2, ElasticNet L1+L2
      - Probabilistic: Elo/Bradley-Terry
      - Bayesian: Bayesian Ridge
      - Deterministic: Seed Baseline
    """

    MODEL_NAMES = [
        "xgb", "lgbm", "catboost",         # GBDT trio
        "logreg", "elasticnet",             # Linear duo
        "random_forest", "extratrees",      # Bagging duo
        "elo_model",                        # Probabilistic ranking
        "bayesian_ridge",                   # Bayesian
        "seed_baseline",                    # Deterministic anchor
    ]

    def __init__(self, cfg: PipelineConfig, gender: str = "M"):
        self.cfg = cfg
        self.gender = gender
        self.models: Dict[str, object] = {}
        self.weights: Dict[str, float] = {}
        self.calibrator = None
        self._fitted = False
        self.feature_names_: Optional[list] = None
        self._scalers: Dict[str, StandardScaler] = {}  # model_name -> scaler

        # v2.18: Gender-specific model selection and calibration
        gcfg = cfg.gender_ensemble
        if gender == "M":
            self._active_models = set(gcfg.men_models)
            self._gender_weights = dict(zip(gcfg.men_models, gcfg.men_weights))
            self._calibration_method = gcfg.men_calibration
        else:
            self._active_models = set(gcfg.women_models)
            self._gender_weights = dict(zip(gcfg.women_models, gcfg.women_weights))
            self._calibration_method = gcfg.women_calibration

        logger.info("Ensemble(%s): active=%s, cal=%s",
                     gender, sorted(self._active_models), self._calibration_method)

    def train(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        X_val: Optional[pd.DataFrame] = None,
        y_val: Optional[pd.Series] = None,
    ) -> "MarchMadnessEnsemble":
        """Train all ensemble members.

        Parameters
        ----------
        X_train, y_train : Training data.
        X_val, y_val : Optional validation data.

        Returns
        -------
        self
        """
        logger.info("Training %s %d-model ensemble on %d samples × %d features...",
                     self.gender, len(self._active_models), len(X_train), X_train.shape[1])

        # Clean data — use numpy for faster inf/nan replacement
        X_arr = X_train.values.copy()
        np.nan_to_num(X_arr, nan=0.0, posinf=0.0, neginf=0.0, copy=False)
        X_train_clean = pd.DataFrame(X_arr, columns=X_train.columns, index=X_train.index)
        self.feature_names_ = list(X_train_clean.columns)
        if X_val is not None:
            V_arr = X_val.values.copy()
            np.nan_to_num(V_arr, nan=0.0, posinf=0.0, neginf=0.0, copy=False)
            X_val_clean = pd.DataFrame(V_arr, columns=X_val.columns, index=X_val.index)
        else:
            X_val_clean = None

        # v2.18: Gender-specific weight map (only active models)
        weight_map = self._gender_weights

        # ── 1. XGBoost (GBDT — histogram splitting) ──
        if "xgb" in self._active_models:
            xgb_model = train_xgboost(X_train_clean, y_train, self.cfg, X_val_clean, y_val)
            if xgb_model is not None:
                self.models["xgb"] = xgb_model
                self.weights["xgb"] = weight_map["xgb"]

        # ── 2. LightGBM (GBDT — leaf-wise growth) ──
        if "lgbm" in self._active_models:
            lgbm_model = train_lightgbm(X_train_clean, y_train, self.cfg, X_val_clean, y_val)
            if lgbm_model is not None:
                self.models["lgbm"] = lgbm_model
                self.weights["lgbm"] = weight_map["lgbm"]

        # ── 3. CatBoost (GBDT — ordered boosting) ──
        if "catboost" in self._active_models:
            cb_model = train_catboost(X_train_clean, y_train, self.cfg, X_val_clean, y_val)
            if cb_model is not None:
                self.models["catboost"] = cb_model
                self.weights["catboost"] = weight_map["catboost"]

        # ── 4. Logistic Regression L2 (linear baseline) ──
        if "logreg" in self._active_models:
            logreg_result = train_logistic_regression(X_train_clean, y_train, self.cfg)
            if isinstance(logreg_result, dict):
                self.models["logreg"] = logreg_result["model"]
                self._scalers["logreg"] = logreg_result["scaler"]
            else:
                self.models["logreg"] = logreg_result
            self.weights["logreg"] = weight_map["logreg"]

        # ── 5. ElasticNet L1+L2 (sparse linear — auto feature pruning) ──
        if "elasticnet" in self._active_models:
            try:
                enet_result = train_elasticnet(X_train_clean, y_train, self.cfg)
                if isinstance(enet_result, dict):
                    self.models["elasticnet"] = enet_result["model"]
                    self._scalers["elasticnet"] = enet_result["scaler"]
                else:
                    self.models["elasticnet"] = enet_result
                self.weights["elasticnet"] = weight_map["elasticnet"]
            except Exception as e:
                logger.warning("ElasticNet training failed: %s", e)

        # ── 6. Random Forest (bagging — decorrelated trees) ──
        if "random_forest" in self._active_models:
            try:
                rf_model = train_random_forest(X_train_clean, y_train, self.cfg)
                if rf_model is not None:
                    self.models["random_forest"] = rf_model
                    self.weights["random_forest"] = weight_map["random_forest"]
            except Exception as e:
                logger.warning("Random Forest training failed: %s", e)

        # ── 7. ExtraTrees (bagging — extreme randomization) ──
        if "extratrees" in self._active_models:
            try:
                et_model = train_extratrees(X_train_clean, y_train, self.cfg)
                if et_model is not None:
                    self.models["extratrees"] = et_model
                    self.weights["extratrees"] = weight_map["extratrees"]
            except Exception as e:
                logger.warning("ExtraTrees training failed: %s", e)

        # ── 8. Elo/Bradley-Terry (probabilistic transitive strength) ──
        if "elo_model" in self._active_models:
            try:
                elo = EloModel(random_state=self.cfg.random_seed)
                elo.fit(X_train_clean, y_train)
                if elo._fitted:
                    self.models["elo_model"] = elo
                    self.weights["elo_model"] = weight_map["elo_model"]
                else:
                    logger.warning("EloModel: not fitted (no Elo columns found)")
            except Exception as e:
                logger.warning("EloModel training failed: %s", e)

        # ── 9. Bayesian Ridge (uncertainty-aware shrinkage) ──
        if "bayesian_ridge" in self._active_models:
            try:
                br_model = train_bayesian_ridge(X_train_clean, y_train, self.cfg)
                if br_model is not None:
                    self.models["bayesian_ridge"] = br_model
                    self.weights["bayesian_ridge"] = weight_map["bayesian_ridge"]
            except Exception as e:
                logger.warning("BayesianRidge training failed: %s", e)

        # ── 10. Seed Baseline (deterministic historical anchor) ──
        if "seed_baseline" in self._active_models:
            try:
                seed_model = SeedBaselineModel(random_state=self.cfg.random_seed)
                seed_model.fit(X_train_clean, y_train)
                if seed_model._fitted:
                    self.models["seed_baseline"] = seed_model
                    self.weights["seed_baseline"] = weight_map["seed_baseline"]
                else:
                    logger.warning("SeedBaseline: not fitted (no Seed columns found)")
            except Exception as e:
                logger.warning("SeedBaseline training failed: %s", e)

        # Normalize weights to sum to 1.0
        total_weight = sum(self.weights.values())
        self.weights = {k: v / total_weight for k, v in self.weights.items()}

        logger.info("Ensemble(%s): %d/%d models trained successfully",
                     self.gender, len(self.models), len(self._active_models))
        logger.info("Ensemble models: %s", list(self.models.keys()))
        logger.info("Ensemble weights: %s",
                     {k: f"{v:.3f}" for k, v in self.weights.items()})

        # Fit calibrator on validation data if available
        if (self.cfg.ensemble.use_isotonic_calibration
                and X_val_clean is not None and y_val is not None):
            self._fit_calibrator(X_val_clean, y_val)

        self._fitted = True
        return self

    def _fit_calibrator(self, X_val: pd.DataFrame, y_val: pd.Series):
        """Fit gender-appropriate calibrator on validation predictions.

        v2.18: Men use TemperatureScaler (can't warp, only stretch/compress).
               Women use BetaCalibrator (net positive from ablation data).
               'none' skips calibration entirely.
        """
        raw_preds = self._raw_predict(X_val)
        try:
            if self._calibration_method == "temperature":
                cal = TemperatureScaler(
                    clip_low=self.cfg.ensemble.clip_low,
                    clip_high=self.cfg.ensemble.clip_high,
                )
            elif self._calibration_method == "beta":
                cal = BetaCalibrator(
                    clip_low=self.cfg.ensemble.clip_low,
                    clip_high=self.cfg.ensemble.clip_high,
                )
            elif self._calibration_method == "none":
                logger.info("Calibration disabled for %s ensemble.", self.gender)
                self.calibrator = None
                return
            else:
                logger.warning("Unknown calibration method '%s', skipping.",
                               self._calibration_method)
                self.calibrator = None
                return

            cal.fit(raw_preds, y_val.values if hasattr(y_val, 'values') else y_val)
            if cal._fitted:
                self.calibrator = cal
                logger.info("Calibrator(%s) fitted: %s", self.gender,
                             self._calibration_method)
            else:
                self.calibrator = None
        except Exception as e:
            logger.warning("%s calibration failed: %s. Using raw predictions.",
                           self._calibration_method, e)
            self.calibrator = None

    def _raw_predict(self, X: pd.DataFrame) -> np.ndarray:
        """Generate weighted average prediction from all 10 models."""
        # Use numpy for faster inf/nan replacement
        X_arr = X.values.copy()
        np.nan_to_num(X_arr, nan=0.0, posinf=0.0, neginf=0.0, copy=False)
        X_clean = pd.DataFrame(X_arr, columns=X.columns, index=X.index)

        preds = np.zeros(len(X_clean))
        for name, model in self.models.items():
            try:
                # Models with externally stored scalers (logreg, elasticnet)
                if name in self._scalers:
                    X_input = self._scalers[name].transform(X_clean)
                    p = model.predict_proba(X_input)[:, 1]
                # CatBoost needs special NaN handling
                elif name == "catboost":
                    X_cb = X_clean.copy()
                    p = model.predict_proba(X_cb)[:, 1]
                # Custom classes (elo_model, seed_baseline, bayesian_ridge)
                # handle their own scaling/column selection internally
                elif name in ("elo_model", "seed_baseline", "bayesian_ridge"):
                    p = model.predict_proba(X_clean)[:, 1]
                # Standard sklearn models (xgb, lgbm, random_forest, extratrees)
                else:
                    p = model.predict_proba(X_clean)[:, 1]

                preds += self.weights[name] * p
            except Exception as e:
                logger.warning("Model %s prediction failed: %s", name, e)

        return preds

    def predict_individual(self, X: pd.DataFrame) -> Dict[str, np.ndarray]:
        """Generate per-model predictions (clipped, no ensemble weighting).

        Each model predicts independently on the same input features,
        clipped to [clip_low, clip_high]. Used for per-model Brier
        evaluation during walk-forward validation.

        Parameters
        ----------
        X : pd.DataFrame
            Feature matrix for prediction.

        Returns
        -------
        Dict[str, np.ndarray]
            Model name -> clipped probability array.
        """
        if not self._fitted:
            raise RuntimeError("Ensemble not yet trained. Call train() first.")

        X_arr = X.values.copy()
        np.nan_to_num(X_arr, nan=0.0, posinf=0.0, neginf=0.0, copy=False)
        X_clean = pd.DataFrame(X_arr, columns=X.columns, index=X.index)

        individual = {}
        for name, model in self.models.items():
            try:
                if name in self._scalers:
                    X_input = self._scalers[name].transform(X_clean)
                    p = model.predict_proba(X_input)[:, 1]
                elif name == "catboost":
                    X_cb = X_clean.copy()
                    p = model.predict_proba(X_cb)[:, 1]
                elif name in ("elo_model", "seed_baseline", "bayesian_ridge"):
                    p = model.predict_proba(X_clean)[:, 1]
                else:
                    p = model.predict_proba(X_clean)[:, 1]

                individual[name] = np.clip(
                    p,
                    self.cfg.ensemble.clip_low,
                    self.cfg.ensemble.clip_high,
                )
            except Exception as e:
                logger.warning("Model %s individual predict failed: %s", name, e)

        return individual

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Generate calibrated, clipped predictions.

        Parameters
        ----------
        X : pd.DataFrame
            Feature matrix for prediction.

        Returns
        -------
        np.ndarray
            Predicted probabilities, clipped to [clip_low, clip_high].
        """
        if not self._fitted:
            raise RuntimeError("Ensemble not yet trained. Call train() first.")

        raw = self._raw_predict(X)

        # Apply calibration if available
        if self.calibrator is not None:
            calibrated = self.calibrator.predict(raw)
        else:
            calibrated = raw

        # Clip to prevent extreme predictions
        clipped = np.clip(
            calibrated,
            self.cfg.ensemble.clip_low,
            self.cfg.ensemble.clip_high
        )

        return clipped

    def get_feature_importance(self) -> pd.DataFrame:
        """Extract feature importance from tree-based models.

        Returns
        -------
        pd.DataFrame
            Feature importance table sorted by mean importance.
        """
        importances = {}

        for name in ["xgb", "lgbm", "catboost", "random_forest", "extratrees"]:
            if name in self.models:
                model = self.models[name]
                try:
                    imp = model.feature_importances_
                    if hasattr(model, "feature_names_in_"):
                        feat_names = model.feature_names_in_
                    else:
                        feat_names = [f"f{i}" for i in range(len(imp))]
                    importances[name] = dict(zip(feat_names, imp))
                except Exception:
                    pass

        if not importances:
            return pd.DataFrame()

        imp_df = pd.DataFrame(importances)
        imp_df["mean_importance"] = imp_df.mean(axis=1)
        imp_df = imp_df.sort_values("mean_importance", ascending=False)

        return imp_df

    def save(self, filepath: Path):
        """Serialize ensemble to disk."""
        with open(filepath, "wb") as f:
            pickle.dump({
                "models": self.models,
                "weights": self.weights,
                "calibrator": self.calibrator,
                "cfg": self.cfg.ensemble,
                "feature_names": self.feature_names_,
                "scalers": self._scalers,
            }, f)
        logger.info("Ensemble saved to %s", filepath)

    @classmethod
    def load(cls, filepath: Path, cfg: PipelineConfig, gender: str = "M") -> "MarchMadnessEnsemble":
        """Load ensemble from disk."""
        with open(filepath, "rb") as f:
            data = pickle.load(f)
        ensemble = cls(cfg, gender=gender)
        ensemble.models = data["models"]
        ensemble.weights = data["weights"]
        ensemble.calibrator = data["calibrator"]
        ensemble.feature_names_ = data.get("feature_names")
        ensemble._scalers = data.get("scalers", {})
        # Backward compatibility: old saves used _logreg_scaler
        if not ensemble._scalers and "logreg_scaler" in data:
            if data["logreg_scaler"] is not None:
                ensemble._scalers["logreg"] = data["logreg_scaler"]
        ensemble._fitted = True
        logger.info("Ensemble loaded from %s", filepath)
        return ensemble
