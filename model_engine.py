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
        learning_rate=params.learning_rate,
        subsample=params.subsample,
        colsample_bytree=params.colsample_bytree,
        min_child_samples=params.min_child_samples,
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
        penalty=params.penalty,
        random_state=params.random_state,
    )
    # Handle NaN/Inf then scale features for convergence
    X_clean = X_train.replace([np.inf, -np.inf], np.nan).fillna(0)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_clean)
    model.fit(X_scaled, y_train)
    logger.info("Logistic Regression trained: C=%.4f (with StandardScaler)", params.C)

    return {"model": model, "scaler": scaler}


# ═══════════════════════════════════════════════════════════════════════════════
# Ensemble & Calibration
# ═══════════════════════════════════════════════════════════════════════════════

class MarchMadnessEnsemble:
    """Ensemble of multiple models with optional isotonic calibration.

    Combines predictions from XGBoost, LightGBM, and Logistic Regression
    using weighted averaging, then optionally applies isotonic regression
    calibration for Brier score optimization.
    """

    def __init__(self, cfg: PipelineConfig):
        self.cfg = cfg
        self.models: Dict[str, object] = {}
        self.weights: Dict[str, float] = {}
        self.calibrator = None
        self._fitted = False
        self.feature_names_: Optional[list] = None
        self._logreg_scaler: Optional[StandardScaler] = None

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
        logger.info("Training ensemble on %d samples × %d features...",
                     len(X_train), X_train.shape[1])

        # Clean data
        X_train_clean = X_train.replace([np.inf, -np.inf], np.nan).fillna(0)
        self.feature_names_ = list(X_train_clean.columns)
        if X_val is not None:
            X_val_clean = X_val.replace([np.inf, -np.inf], np.nan).fillna(0)
        else:
            X_val_clean = None

        # Train individual models
        weight_map = {
            "xgb": self.cfg.ensemble.model_weights[0],
            "lgbm": self.cfg.ensemble.model_weights[1],
            "logreg": self.cfg.ensemble.model_weights[2],
        }

        # XGBoost
        xgb_model = train_xgboost(X_train_clean, y_train, self.cfg, X_val_clean, y_val)
        if xgb_model is not None:
            self.models["xgb"] = xgb_model
            self.weights["xgb"] = weight_map["xgb"]

        # LightGBM
        lgbm_model = train_lightgbm(X_train_clean, y_train, self.cfg, X_val_clean, y_val)
        if lgbm_model is not None:
            self.models["lgbm"] = lgbm_model
            self.weights["lgbm"] = weight_map["lgbm"]

        # Logistic Regression (with StandardScaler)
        logreg_result = train_logistic_regression(X_train_clean, y_train, self.cfg)
        if isinstance(logreg_result, dict):
            self.models["logreg"] = logreg_result["model"]
            self._logreg_scaler = logreg_result["scaler"]
        else:
            self.models["logreg"] = logreg_result
        self.weights["logreg"] = weight_map["logreg"]

        # Normalize weights
        total_weight = sum(self.weights.values())
        self.weights = {k: v / total_weight for k, v in self.weights.items()}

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
        """Fit isotonic regression calibrator on validation predictions."""
        raw_preds = self._raw_predict(X_val)
        try:
            from sklearn.isotonic import IsotonicRegression
            self.calibrator = IsotonicRegression(
                y_min=self.cfg.ensemble.clip_low,
                y_max=self.cfg.ensemble.clip_high,
                out_of_bounds="clip"
            )
            self.calibrator.fit(raw_preds, y_val)
            logger.info("Isotonic calibration fitted on %d validation samples", len(y_val))
        except Exception as e:
            logger.warning("Calibration failed: %s. Using raw predictions.", e)
            self.calibrator = None

    def _raw_predict(self, X: pd.DataFrame) -> np.ndarray:
        """Generate weighted average prediction from all models."""
        X_clean = X.replace([np.inf, -np.inf], np.nan).fillna(0)
        preds = np.zeros(len(X_clean))

        for name, model in self.models.items():
            try:
                if name == "logreg" and self._logreg_scaler is not None:
                    X_input = self._logreg_scaler.transform(X_clean)
                else:
                    X_input = X_clean
                p = model.predict_proba(X_input)[:, 1]
                preds += self.weights[name] * p
            except Exception as e:
                logger.warning("Model %s prediction failed: %s", name, e)

        return preds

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

        for name in ["xgb", "lgbm"]:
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
                "logreg_scaler": self._logreg_scaler,
            }, f)
        logger.info("Ensemble saved to %s", filepath)

    @classmethod
    def load(cls, filepath: Path, cfg: PipelineConfig) -> "MarchMadnessEnsemble":
        """Load ensemble from disk."""
        with open(filepath, "rb") as f:
            data = pickle.load(f)
        ensemble = cls(cfg)
        ensemble.models = data["models"]
        ensemble.weights = data["weights"]
        ensemble.calibrator = data["calibrator"]
        ensemble.feature_names_ = data.get("feature_names")
        ensemble._logreg_scaler = data.get("logreg_scaler")
        ensemble._fitted = True
        logger.info("Ensemble loaded from %s", filepath)
        return ensemble
