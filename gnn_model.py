"""
GINE Model — PROMETHEUS Framework
===================================
Patent-Pending: Graph Isomorphism Network with Edge Features (GINE)
for NCAA Basketball Tournament Prediction.

Architecture:
  1. Node feature projection → hidden dimensions
  2. Multiple GINEConv layers with residual connections & BatchNorm
  3. Node embeddings capture team strength via opponent-network structure
  4. Matchup MLP head: [diff, product, team_a, team_b] → win probability

The GINE convolution leverages edge features (game-level statistics)
to produce opponent-contextualized team embeddings. This captures
transitive relationships (A beat B who beat C) and conference-level
dynamics that sequential or tabular models miss.

Author  : Taiwo Feyijimi
Date    : March 2026
License : MIT
"""

import logging
import math
import sys
import types
from typing import Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)

# ═══════════════════════════════════════════════════════════════════════════════
# torch._dynamo Compatibility Workaround
# ═══════════════════════════════════════════════════════════════════════════════
# Python 3.14 + OneDrive paths can trigger torch._dynamo import failures.
# Pre-install a stub BEFORE importing torch to prevent AttributeError.
if not hasattr(sys.modules.get("torch", None), "_dynamo"):
    _stub = types.ModuleType("torch._dynamo")
    _stub.config = types.SimpleNamespace(suppress_errors=True)
    sys.modules.setdefault("torch._dynamo", _stub)
    sys.modules.setdefault("torch._dynamo.config", _stub.config)


# ═══════════════════════════════════════════════════════════════════════════════
# PyTorch + PyTorch Geometric Availability
# ═══════════════════════════════════════════════════════════════════════════════
TORCH_AVAILABLE = False
PYG_AVAILABLE = False

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.utils.data import Dataset, DataLoader
    TORCH_AVAILABLE = True
except ImportError:
    pass

try:
    from torch_geometric.nn import GINEConv, global_mean_pool, global_add_pool
    from torch_geometric.data import Data, Batch
    PYG_AVAILABLE = True and TORCH_AVAILABLE
except ImportError:
    PYG_AVAILABLE = False

# Stubs for when PyTorch/PyG is unavailable (allows import without error)
if not TORCH_AVAILABLE:
    torch = types.SimpleNamespace(
        Tensor=object,
        no_grad=lambda: types.SimpleNamespace(__enter__=lambda s: None, __exit__=lambda *a: None),
        tensor=lambda *a, **kw: None,
        zeros=lambda *a, **kw: None,
        float32=None,
        long=None,
        device=str,
        manual_seed=lambda *a: None,
        sigmoid=lambda *a: None,
        cat=lambda *a, **kw: None,
    )
    nn = types.SimpleNamespace(
        Module=object,
        Linear=object,
        Dropout=object,
        BatchNorm1d=object,
        ModuleList=list,
        Sequential=object,
        Parameter=object,
        GELU=object,
        ReLU=object,
        BCELoss=object,
        init=types.SimpleNamespace(xavier_uniform_=lambda *a: None, zeros_=lambda *a: None),
        utils=types.SimpleNamespace(clip_grad_norm_=lambda *a: None),
    )
    F = None

if not PYG_AVAILABLE and TORCH_AVAILABLE:
    # PyTorch available but PyG is not
    logger.warning("torch-geometric not installed. GINE pipeline will use fallback.")

from config import RANDOM_SEED, CURRENT_SEASON

# ═══════════════════════════════════════════════════════════════════════════════
# Configuration
# ═══════════════════════════════════════════════════════════════════════════════

class GINEConfig:
    """GINE hyperparameters for NCAA tournament prediction."""

    # Architecture
    node_hidden_dim: int = 128        # Hidden dimension for node embeddings
    n_layers: int = 4                 # Number of GINEConv layers
    dropout: float = 0.15             # Dropout rate
    train_eps: bool = True            # Learnable epsilon in GIN aggregation

    # Matchup MLP head
    mlp_hidden: int = 128             # First MLP hidden layer
    mlp_hidden2: int = 64             # Second MLP hidden layer

    # Training
    learning_rate: float = 5e-4
    weight_decay: float = 3e-4
    epochs: int = 100
    patience: int = 20                # Early stopping patience
    lr_schedule: str = "cosine"       # cosine | step

    # Calibration
    temperature: float = 1.0          # Learned temperature scaling

    # Reproducibility
    seed: int = RANDOM_SEED

    def __init__(self, **kwargs):
        for k, v in kwargs.items():
            if hasattr(self, k):
                setattr(self, k, v)


if not PYG_AVAILABLE:
    logger.warning("PyG not available. GINE pipeline will use fallback predictions.")


# ═══════════════════════════════════════════════════════════════════════════════
# GINE Matchup Network
# ═══════════════════════════════════════════════════════════════════════════════

if PYG_AVAILABLE:

    class GINEMatchupNetwork(nn.Module):
        """GINE-based NCAA tournament matchup prediction network.

        Architecture:
            1. Node feature projection: (node_feat_dim) → node_hidden_dim
            2. N layers of GINEConv with residual connections + BatchNorm
            3. For each matchup: extract team embeddings from node outputs
            4. Matchup MLP: [diff, product, team_a, team_b] → probability

        The network processes the full season graph in a single forward pass,
        then predicts multiple matchups from the resulting node embeddings.
        """

        def __init__(self, config: GINEConfig, node_feat_dim: int, edge_feat_dim: int):
            super().__init__()
            self.config = config
            h = config.node_hidden_dim

            # Node feature projection
            self.node_proj = nn.Sequential(
                nn.Linear(node_feat_dim, h),
                nn.ReLU(),
                nn.Dropout(config.dropout),
            )

            # GINEConv layers
            self.convs = nn.ModuleList()
            self.norms = nn.ModuleList()  # LayerNorm for small-graph stability

            for _ in range(config.n_layers):
                # Inner MLP for GINEConv
                mlp = nn.Sequential(
                    nn.Linear(h, h),
                    nn.ReLU(),
                    nn.Linear(h, h),
                )
                conv = GINEConv(
                    nn=mlp,
                    edge_dim=edge_feat_dim,
                    train_eps=config.train_eps,
                )
                self.convs.append(conv)
                self.norms.append(nn.LayerNorm(h))  # LayerNorm instead of BatchNorm1d

            # Matchup MLP head
            # Input: [diff, product, team_a_embed, team_b_embed] = 4 * h
            mlp_input_dim = h * 4
            self.matchup_head = nn.Sequential(
                nn.Linear(mlp_input_dim, config.mlp_hidden),
                nn.GELU(),
                nn.Dropout(config.dropout),
                nn.Linear(config.mlp_hidden, config.mlp_hidden2),
                nn.GELU(),
                nn.Dropout(config.dropout),
                nn.Linear(config.mlp_hidden2, 1),
            )

            # Temperature scaling for calibration
            self.temperature = nn.Parameter(
                torch.tensor(config.temperature, dtype=torch.float32)
            )

            # Initialize weights
            self._init_weights()

        def _init_weights(self):
            """Xavier initialization for linear layers."""
            for m in self.modules():
                if isinstance(m, nn.Linear):
                    nn.init.xavier_uniform_(m.weight)
                    if m.bias is not None:
                        nn.init.zeros_(m.bias)

        def encode_graph(self, data) -> torch.Tensor:
            """Run GINE on the season graph to produce node embeddings.

            Parameters
            ----------
            data : torch_geometric.data.Data
                Season graph (x, edge_index, edge_attr).

            Returns
            -------
            node_embeddings : (N_nodes, node_hidden_dim)
            """
            x = self.node_proj(data.x)

            for conv, norm in zip(self.convs, self.norms):
                x_new = conv(x, data.edge_index, data.edge_attr)
                x_new = norm(x_new)
                x_new = F.relu(x_new)
                x_new = F.dropout(x_new, p=self.config.dropout, training=self.training)
                x = x + x_new  # Residual connection

            return x

        def predict_matchups(
            self,
            node_embeddings: torch.Tensor,
            team_a_idx: torch.Tensor,
            team_b_idx: torch.Tensor,            return_logits: bool = False,        ) -> torch.Tensor:
            """Predict win probabilities for matchups given node embeddings.

            Parameters
            ----------
            node_embeddings : (N_nodes, hidden_dim)
            team_a_idx : (N_matchups,) node indices for TeamA
            team_b_idx : (N_matchups,) node indices for TeamB

            Returns
            -------
            probs : (N_matchups,) win probability for TeamA (or raw logits if return_logits=True)
            """
            repr_a = node_embeddings[team_a_idx]
            repr_b = node_embeddings[team_b_idx]

            diff = repr_a - repr_b
            product = repr_a * repr_b
            matchup = torch.cat([diff, product, repr_a, repr_b], dim=-1)

            logit = self.matchup_head(matchup).squeeze(-1)

            if return_logits:
                return logit

            prob = torch.sigmoid(logit / self.temperature.clamp(min=0.1))
            return prob

        def count_parameters(self) -> int:
            """Count total trainable parameters."""
            return sum(p.numel() for p in self.parameters() if p.requires_grad)


# ═══════════════════════════════════════════════════════════════════════════════
# GINE Trainer
# ═══════════════════════════════════════════════════════════════════════════════

class GINETrainer:
    """Handles training, validation, and prediction for the GINE model.

    Implements Brier-score-aware training with early stopping, cosine
    learning rate scheduling, and season-level batching (one graph per season).
    """

    def __init__(self, config: Optional[GINEConfig] = None):
        self.config = config or GINEConfig()
        self.model = None
        self._fallback = None
        # Use GPU if available, with fallback to CPU on CUBLAS errors
        if PYG_AVAILABLE or TORCH_AVAILABLE:
            if torch.cuda.is_available():
                self.device = torch.device("cuda")
                logger.info("GINE will attempt GPU training (fallback to CPU on error).")
            else:
                self.device = torch.device("cpu")
            self._set_seed()
        else:
            self.device = None

    def _set_seed(self):
        """Set random seeds for reproducibility."""
        if TORCH_AVAILABLE:
            torch.manual_seed(self.config.seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(self.config.seed)
                # Disable TF32 for numeric stability on H100/Ada
                torch.backends.cuda.matmul.allow_tf32 = False
                torch.backends.cudnn.allow_tf32 = False
        np.random.seed(self.config.seed)

    def train(
        self,
        graph_refs: List,
        team_a_indices: List[int],
        team_b_indices: List[int],
        labels: np.ndarray,
        season_ids: np.ndarray,
        val_graph_refs: Optional[List] = None,
        val_team_a: Optional[List[int]] = None,
        val_team_b: Optional[List[int]] = None,
        val_labels: Optional[np.ndarray] = None,
        val_season_ids: Optional[np.ndarray] = None,
    ) -> Dict[str, List[float]]:
        """Train the GINE model on historical tournament matchups.

        Training proceeds by season: for each season, the full graph is
        processed, and loss is computed over that season's tournament matchups.

        Parameters
        ----------
        graph_refs : list of SeasonGraph
            One per training matchup.
        team_a_indices, team_b_indices : list of int
            Node indices for teams A and B in each matchup.
        labels : (N,) binary labels.
        season_ids : (N,) season for each sample.
        val_* : optional validation data (same structure).

        Returns
        -------
        history : dict with 'train_loss', 'val_loss', 'val_brier' lists.
        """
        if not PYG_AVAILABLE or len(labels) == 0:
            logger.warning("Cannot train GINE (PYG=%s, samples=%d).",
                           PYG_AVAILABLE, len(labels))
            return {"train_loss": [], "val_loss": [], "val_brier": []}

        # Try GPU training; fall back to CPU on CUBLAS/runtime errors
        try:
            return self._train_impl(
                graph_refs, team_a_indices, team_b_indices, labels, season_ids,
                val_graph_refs, val_team_a, val_team_b, val_labels, val_season_ids,
            )
        except RuntimeError as e:
            if self.device.type == "cuda":
                logger.warning("GPU training failed (%s). Retrying on CPU.", e)
                self.device = torch.device("cpu")
                return self._train_impl(
                    graph_refs, team_a_indices, team_b_indices, labels, season_ids,
                    val_graph_refs, val_team_a, val_team_b, val_labels, val_season_ids,
                )
            raise

    def _train_impl(
        self,
        graph_refs, team_a_indices, team_b_indices, labels, season_ids,
        val_graph_refs=None, val_team_a=None, val_team_b=None,
        val_labels=None, val_season_ids=None,
    ):
        """Internal training implementation (may run on GPU or CPU)."""

        # Determine feature dimensions from first graph
        first_graph = graph_refs[0]
        node_feat_dim = first_graph.node_feature_dim
        edge_feat_dim = first_graph.edge_feature_dim

        # Initialize model
        self.model = GINEMatchupNetwork(self.config, node_feat_dim, edge_feat_dim)
        self.model.to(self.device)

        # CUBLAS warmup: a small dummy matmul to force cublas initialization
        # and surface CUBLAS_STATUS_NOT_INITIALIZED early (H100 + CUDA 12 quirk)
        if self.device.type == "cuda":
            try:
                _a = torch.randn(2, 2, device=self.device)
                _ = _a @ _a
                del _a
                torch.cuda.synchronize()
            except RuntimeError as e:
                logger.warning("CUBLAS warmup failed (%s); will fall back to CPU.", e)
                raise  # caught by train() → retries on CPU

        param_count = self.model.count_parameters()
        logger.info("GINE parameters: %s (%.2f MB)",
                    f"{param_count:,}", param_count * 4 / 1e6)

        # Optimizer
        optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=self.config.learning_rate,
            weight_decay=self.config.weight_decay,
        )

        # LR scheduler
        if self.config.lr_schedule == "cosine":
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=self.config.epochs, eta_min=1e-6
            )
        else:
            scheduler = torch.optim.lr_scheduler.StepLR(
                optimizer, step_size=25, gamma=0.5
            )

        # v2.6 G1: MSELoss directly optimizes Brier score
        # BCEWithLogitsLoss optimizes log-loss which is NOT the competition metric
        # We apply sigmoid manually before MSE to get probability-space loss
        criterion = nn.MSELoss()

        # Group training matchups by season for efficient batching
        season_groups = self._group_by_season(
            graph_refs, team_a_indices, team_b_indices, labels, season_ids
        )

        # Group validation data if provided
        val_season_groups = None
        if val_graph_refs is not None and val_labels is not None and len(val_labels) > 0:
            val_season_groups = self._group_by_season(
                val_graph_refs, val_team_a, val_team_b, val_labels, val_season_ids
            )

        # Training loop
        history = {"train_loss": [], "val_loss": [], "val_brier": []}
        best_val_loss = float("inf")
        best_state = None
        patience_counter = 0

        for epoch in range(self.config.epochs):
            # ── Train ─────────────────────────────────────────────────
            self.model.train()
            epoch_loss = 0.0
            n_matchups = 0

            for sid, group in season_groups.items():
                data = group["graph"].data.to(self.device)

                # Sanitize graph tensors — guard against NaN/Inf from feature engineering
                if data.x is not None:
                    data.x = torch.nan_to_num(data.x, nan=0.0, posinf=0.0, neginf=0.0)
                if data.edge_attr is not None:
                    data.edge_attr = torch.nan_to_num(data.edge_attr, nan=0.0, posinf=0.0, neginf=0.0)

                a_idx = torch.tensor(group["a"], dtype=torch.long, device=self.device)
                b_idx = torch.tensor(group["b"], dtype=torch.long, device=self.device)
                y = torch.tensor(group["y"], dtype=torch.float32, device=self.device)

                # v2.7 N4: Label smoothing ε=0.05 for training (reduces overconfidence)
                y = y * 0.9 + 0.05

                optimizer.zero_grad(set_to_none=True)

                node_emb = self.model.encode_graph(data)
                logits = self.model.predict_matchups(node_emb, a_idx, b_idx, return_logits=True)

                # Diagnostic: detect NaN source at epoch 0
                if epoch == 0 and n_matchups == 0:
                    _nan_emb = torch.isnan(node_emb).any().item()
                    _nan_log = torch.isnan(logits).any().item()
                    if _nan_emb or _nan_log:
                        logger.warning(
                            "GNN NaN diag (season %s): node_emb_nan=%s, logits_nan=%s, "
                            "x_range=[%.4f,%.4f], edge_range=[%.4f,%.4f]",
                            sid, _nan_emb, _nan_log,
                            data.x.min().item(), data.x.max().item(),
                            data.edge_attr.min().item() if data.edge_attr is not None else 0,
                            data.edge_attr.max().item() if data.edge_attr is not None else 0,
                        )

                # v2.6 G1: Apply sigmoid to logits for MSELoss (Brier-optimal)
                probs = torch.sigmoid(logits).clamp(0.001, 0.999)
                loss = criterion(probs, y)
                loss.backward()

                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                optimizer.step()

                epoch_loss += loss.item() * len(y)
                n_matchups += len(y)

            avg_train_loss = epoch_loss / max(n_matchups, 1)
            history["train_loss"].append(avg_train_loss)

            # NaN detection: abort if training diverges
            if math.isnan(avg_train_loss) or math.isinf(avg_train_loss):
                logger.error("NaN/Inf in GNN training at epoch %d. Aborting.", epoch)
                if self.device.type == "cuda":
                    raise RuntimeError(
                        f"NaN/Inf at epoch {epoch} on GPU — triggering CPU fallback"
                    )
                break  # on CPU, just stop gracefully

            # ── Validate ──────────────────────────────────────────────
            val_loss = float("inf")
            val_brier = float("inf")
            if val_season_groups is not None:
                val_loss, val_brier = self._validate(val_season_groups, criterion)

            history["val_loss"].append(val_loss)
            history["val_brier"].append(val_brier)

            scheduler.step()

            # Early stopping
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_state = {k: v.cpu().clone() for k, v in self.model.state_dict().items()}
                patience_counter = 0
            else:
                patience_counter += 1

            if epoch % 10 == 0 or patience_counter == 0:
                logger.info(
                    "GNN Epoch %3d | train=%.4f | val=%.4f | brier=%.4f | lr=%.1e%s",
                    epoch, avg_train_loss, val_loss, val_brier,
                    optimizer.param_groups[0]["lr"],
                    " *" if patience_counter == 0 else "",
                )

            if patience_counter >= self.config.patience:
                logger.info("GNN Early stopping at epoch %d (patience=%d)",
                            epoch, self.config.patience)
                break

        # Restore best model
        if best_state is not None:
            self.model.load_state_dict(best_state)
            logger.info("Restored best GINE model (val_loss=%.4f)", best_val_loss)

        self.model.eval()
        return history

    def _group_by_season(
        self,
        graph_refs: List,
        team_a: List[int],
        team_b: List[int],
        labels: np.ndarray,
        season_ids: np.ndarray,
    ) -> Dict[int, Dict]:
        """Group matchups by season for efficient graph processing."""
        groups = {}
        for i in range(len(labels)):
            sid = int(season_ids[i])
            if sid not in groups:
                groups[sid] = {"graph": graph_refs[i], "a": [], "b": [], "y": []}
            groups[sid]["a"].append(team_a[i])
            groups[sid]["b"].append(team_b[i])
            groups[sid]["y"].append(float(labels[i]))
        return groups

    def _validate(
        self,
        season_groups: Dict[int, Dict],
        criterion,
    ) -> Tuple[float, float]:
        """Compute validation loss and Brier score."""
        self.model.eval()
        all_preds, all_labels = [], []
        total_loss = 0.0
        n_matchups = 0

        with torch.no_grad():
            for sid, group in season_groups.items():
                data = group["graph"].data.to(self.device)
                if data.x is not None:
                    data.x = torch.nan_to_num(data.x, nan=0.0, posinf=0.0, neginf=0.0)
                if data.edge_attr is not None:
                    data.edge_attr = torch.nan_to_num(data.edge_attr, nan=0.0, posinf=0.0, neginf=0.0)
                a_idx = torch.tensor(group["a"], dtype=torch.long, device=self.device)
                b_idx = torch.tensor(group["b"], dtype=torch.long, device=self.device)
                y = torch.tensor(group["y"], dtype=torch.float32, device=self.device)

                node_emb = self.model.encode_graph(data)
                logits = self.model.predict_matchups(node_emb, a_idx, b_idx, return_logits=True)
                pred = torch.sigmoid(logits).clamp(0.001, 0.999)

                # v2.6 G1: Validation loss now uses MSE on probabilities (consistent with training)
                loss = criterion(pred, y)
                total_loss += loss.item() * len(y)
                n_matchups += len(y)

                all_preds.extend(pred.cpu().numpy().tolist())
                all_labels.extend(y.cpu().numpy().tolist())

        avg_loss = total_loss / max(n_matchups, 1)

        preds = np.array(all_preds)
        labels_arr = np.array(all_labels)
        brier = float(np.mean((preds - labels_arr) ** 2))

        return avg_loss, brier

    def predict(
        self,
        season_graph,
        team_a_indices: List[int],
        team_b_indices: List[int],
        valid_mask: Optional[List[bool]] = None,
    ) -> np.ndarray:
        """Generate predictions with the trained GINE model.

        Parameters
        ----------
        season_graph : SeasonGraph
            Graph for the prediction season.
        team_a_indices, team_b_indices : list of int
            Node indices for each matchup.
        valid_mask : list of bool, optional
            True if both teams are in the graph. Invalid → 0.5.

        Returns
        -------
        probs : (N,) numpy array of win probabilities.
        """
        n = len(team_a_indices)

        if self.model is None or season_graph is None:
            logger.warning("GINE model not trained or no graph. Returning 0.5 fallback.")
            return np.full(n, 0.5, dtype=np.float32)

        if not PYG_AVAILABLE:
            return np.full(n, 0.5, dtype=np.float32)

        self.model.eval()
        data = season_graph.data.to(self.device)
        if data.x is not None:
            data.x = torch.nan_to_num(data.x, nan=0.0, posinf=0.0, neginf=0.0)
        if data.edge_attr is not None:
            data.edge_attr = torch.nan_to_num(data.edge_attr, nan=0.0, posinf=0.0, neginf=0.0)

        # Only predict for valid matchups
        if valid_mask is None:
            valid_mask = [True] * n

        valid_indices = [i for i, v in enumerate(valid_mask) if v]

        if not valid_indices:
            return np.full(n, 0.5, dtype=np.float32)

        valid_a = [team_a_indices[i] for i in valid_indices]
        valid_b = [team_b_indices[i] for i in valid_indices]

        a_idx = torch.tensor(valid_a, dtype=torch.long, device=self.device)
        b_idx = torch.tensor(valid_b, dtype=torch.long, device=self.device)

        with torch.no_grad():
            node_emb = self.model.encode_graph(data)
            valid_preds = self.model.predict_matchups(node_emb, a_idx, b_idx)
            valid_preds = valid_preds.clamp(0.001, 0.999).cpu().numpy()

        # Assemble full prediction array
        result = np.full(n, 0.5, dtype=np.float32)
        for j, idx in enumerate(valid_indices):
            result[idx] = valid_preds[j]

        return result

    def save(self, path: str):
        """Save model state dict and config."""
        if self.model is None:
            logger.warning("No GINE model to save.")
            return
        if not TORCH_AVAILABLE:
            return
        torch.save({
            "state_dict": self.model.state_dict(),
            "config": vars(self.config),
            "node_feat_dim": self.model.node_proj[0].in_features,
            "edge_feat_dim": self.model.convs[0].edge_dim if hasattr(self.model.convs[0], 'edge_dim') else 10,
        }, path)
        logger.info("GINE model saved to %s", path)

    def load(self, path: str):
        """Load model from saved checkpoint."""
        if not PYG_AVAILABLE:
            logger.warning("Cannot load GINE model (PyG not available).")
            return
        checkpoint = torch.load(path, map_location=self.device, weights_only=False)
        self.config = GINEConfig(**checkpoint["config"])
        node_feat_dim = checkpoint["node_feat_dim"]
        edge_feat_dim = checkpoint.get("edge_feat_dim", 10)
        self.model = GINEMatchupNetwork(self.config, node_feat_dim, edge_feat_dim)
        self.model.load_state_dict(checkpoint["state_dict"])
        self.model.to(self.device)
        self.model.eval()
        logger.info("GINE model loaded from %s", path)


# ═══════════════════════════════════════════════════════════════════════════════
# Fallback (when PyTorch Geometric is unavailable)
# ═══════════════════════════════════════════════════════════════════════════════

class FallbackGNN:
    """CPU-only fallback when PyTorch Geometric is not installed.

    Uses a simple logistic regression on team feature differences,
    providing baseline predictions when graph-based modeling is unavailable.
    """

    def __init__(self):
        self.lr = None
        self.scaler = None

    def train(self, summary: np.ndarray, labels: np.ndarray):
        """Fit a logistic regression on summary feature differences."""
        from sklearn.linear_model import LogisticRegression
        from sklearn.preprocessing import StandardScaler

        self.scaler = StandardScaler()
        X = self.scaler.fit_transform(summary)

        self.lr = LogisticRegression(C=1.0, max_iter=2000, random_state=RANDOM_SEED)
        self.lr.fit(X, (labels > 0.5).astype(int))
        logger.info("FallbackGNN trained (LogReg on summary features).")

    def predict(self, summary: np.ndarray) -> np.ndarray:
        """Predict probabilities using the fallback model."""
        if self.lr is None:
            return np.full(len(summary), 0.5, dtype=np.float32)
        X = self.scaler.transform(summary)
        return self.lr.predict_proba(X)[:, 1].astype(np.float32)
