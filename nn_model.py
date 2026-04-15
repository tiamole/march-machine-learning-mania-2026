"""
Temporal Attention Network (TAN) — PROMETHEUS Framework
========================================================
Patent-Pending: A lightweight Transformer-based neural network for
NCAA basketball tournament win probability prediction.

The architecture processes per-team game sequences through a Transformer
encoder with positional encoding, then fuses the temporal representations
with static season-summary features via a cross-attention bridge. A matchup
MLP head produces calibrated win probabilities.

Key innovations:
  1. Sequence-level modeling of team trajectories (momentum, hot/cold streaks)
  2. Cross-attention fusion of temporal and static feature spaces
  3. Temperature-scaled calibration optimized for Brier score
  4. CPU-friendly architecture (< 2M parameters, < 60s training)

Author  : Taiwo Feyijimi
Date    : March 2026
License : MIT
"""

import logging
import math
from typing import Dict, List, Optional, Tuple

import os
import sys
import types
import numpy as np

# ── Python 3.14 + OneDrive fix ──────────────────────────────────────────────
# torch._dynamo lazy-imports trigger inspect.getframeinfo → os.path.realpath
# which hangs on OneDrive reparse-point paths in Python 3.14.
# Solution: register a lightweight stub *before* torch is imported so the
# real (crashing) module is never loaded.
os.environ["TORCHDYNAMO_DISABLE"] = "1"

def _install_dynamo_stub():
    """Create a minimal torch._dynamo stub that short-circuits compilation."""
    stub = types.ModuleType("torch._dynamo")
    stub.__path__ = []

    def _noop_disable(fn=None, recursive=True, wrapping=True):
        return fn if fn is not None else (lambda f: f)

    def _noop(*args, **kwargs):
        pass

    def _noop_decorator(fn=None, **kwargs):
        return fn if fn is not None else (lambda f: f)

    stub.disable = _noop_disable
    stub.config = types.SimpleNamespace(
        suppress_errors=True,
        cache_size_limit=64,
        accumulated_cache_size_limit=256,
    )
    stub.reset = _noop
    stub.is_compiling = lambda: False
    stub.graph_break = _noop
    stub.allow_in_graph = _noop_decorator
    stub.assume_constant_result = _noop_decorator
    stub.mark_dynamic = _noop
    stub.maybe_mark_dynamic = _noop
    stub.forbid_in_graph = _noop_decorator

    # Register sub-modules that PyTorch internals may reference
    for submod_name in ["config", "utils", "external_utils"]:
        full_name = f"torch._dynamo.{submod_name}"
        if full_name not in sys.modules:
            sub = types.ModuleType(full_name)
            sys.modules[full_name] = sub

    sys.modules["torch._dynamo"] = stub

_install_dynamo_stub()

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.utils.data import Dataset, DataLoader
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False
    # Provide dummy base classes so module-level class definitions compile
    # (these classes are only instantiated when TORCH_AVAILABLE is True)
    import types
    torch = types.SimpleNamespace(
        zeros=lambda *a, **kw: None,
        arange=lambda *a, **kw: None,
        exp=lambda *a, **kw: None,
        sin=lambda *a, **kw: None,
        cos=lambda *a, **kw: None,
        tensor=lambda *a, **kw: None,
        no_grad=lambda: (lambda f: f),
        from_numpy=lambda *a: None,
        Tensor=object,
        device=str,
        manual_seed=lambda *a: None,
    )
    nn = types.SimpleNamespace(
        Module=object,
        Linear=object,
        Dropout=object,
        LayerNorm=object,
        MultiheadAttention=object,
        TransformerEncoderLayer=object,
        TransformerEncoder=object,
        Sequential=object,
        Parameter=object,
        GELU=object,
        ReLU=object,
        BCELoss=object,
        init=types.SimpleNamespace(xavier_uniform_=lambda *a: None, zeros_=lambda *a: None),
        utils=types.SimpleNamespace(clip_grad_norm_=lambda *a: None),
    )
    F = None

    class Dataset:
        pass

    class DataLoader:
        pass

from config import RANDOM_SEED, CURRENT_SEASON

logger = logging.getLogger(__name__)

# ═══════════════════════════════════════════════════════════════════════════════
# Configuration
# ═══════════════════════════════════════════════════════════════════════════════

class TANConfig:
    """Temporal Attention Network hyperparameters."""
    # Architecture
    seq_feature_dim: int = 14       # Per-game feature dimension (from nn_data_engine)
    d_model: int = 96               # Transformer hidden dimension
    n_heads: int = 4                # Number of attention heads
    n_encoder_layers: int = 3       # Transformer encoder layers
    dropout: float = 0.12           # Dropout rate
    ff_dim: int = 192               # Feed-forward dimension

    # Cross-attention bridge
    cross_attn_heads: int = 4       # Heads for cross-attention

    # Matchup MLP head
    mlp_hidden: int = 160           # First hidden layer
    mlp_hidden2: int = 80           # Second hidden layer

    # Training
    learning_rate: float = 8e-4
    weight_decay: float = 2e-4
    batch_size: int = 64
    epochs: int = 80
    patience: int = 15              # Early stopping patience
    lr_schedule: str = "cosine"     # cosine | step

    # Calibration
    temperature: float = 1.0        # Learned temperature scaling

    # Reproducibility
    seed: int = RANDOM_SEED

    def __init__(self, **kwargs):
        for k, v in kwargs.items():
            if hasattr(self, k):
                setattr(self, k, v)


if not TORCH_AVAILABLE:
    logger.warning("PyTorch not available. TAN pipeline will use fallback predictions.")


# ═══════════════════════════════════════════════════════════════════════════════
# Positional Encoding
# ═══════════════════════════════════════════════════════════════════════════════

class PositionalEncoding(nn.Module):
    """Sinusoidal positional encoding for sequence position information."""

    def __init__(self, d_model: int, max_len: int = 100, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)

        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)  # (1, max_len, d_model)
        self.register_buffer("pe", pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Add positional encoding to input embeddings.

        Parameters
        ----------
        x : (batch, seq_len, d_model)

        Returns
        -------
        (batch, seq_len, d_model)
        """
        x = x + self.pe[:, :x.size(1), :]
        return self.dropout(x)


# ═══════════════════════════════════════════════════════════════════════════════
# Cross-Attention Bridge
# ═══════════════════════════════════════════════════════════════════════════════

class CrossAttentionBridge(nn.Module):
    """Fuses temporal sequence representation with static summary features.

    The static features attend to the sequence output via cross-attention,
    allowing the network to learn which game-level patterns are most
    relevant given the team's aggregate profile.
    """

    def __init__(self, d_model: int, summary_dim: int, n_heads: int = 2, dropout: float = 0.1):
        super().__init__()
        self.summary_proj = nn.Linear(summary_dim, d_model)
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=d_model, num_heads=n_heads,
            dropout=dropout, batch_first=True,
        )
        self.norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        seq_output: torch.Tensor,
        summary: torch.Tensor,
    ) -> torch.Tensor:
        """Cross-attend summary features to sequence output.

        Parameters
        ----------
        seq_output : (batch, seq_len, d_model)
            Transformer encoder output for one team.
        summary : (batch, summary_dim)
            Static season-summary feature vector.

        Returns
        -------
        fused : (batch, d_model)
            Fused representation.
        """
        # Project summary to query space: (batch, 1, d_model)
        query = self.summary_proj(summary).unsqueeze(1)

        # Cross-attend to sequence
        attn_out, _ = self.cross_attn(
            query=query, key=seq_output, value=seq_output
        )
        attn_out = self.norm(query + self.dropout(attn_out))

        return attn_out.squeeze(1)  # (batch, d_model)


# ═══════════════════════════════════════════════════════════════════════════════
# Temporal Attention Network
# ═══════════════════════════════════════════════════════════════════════════════

class TemporalAttentionNetwork(nn.Module):
    """Main TAN architecture for NCAA basketball prediction.

    Architecture:
        1. Input projection: game features → d_model
        2. Positional encoding
        3. Transformer encoder (temporal patterns)
        4. Cross-attention bridge (fuse with static features)
        5. Matchup MLP head (predict win probability)

    The network processes both teams' sequences independently through
    the shared encoder, then combines their representations with
    element-wise difference and product operations.
    """

    def __init__(self, config: TANConfig, summary_dim: int):
        super().__init__()
        self.config = config

        # Input projection
        self.input_proj = nn.Sequential(
            nn.Linear(config.seq_feature_dim, config.d_model),
            nn.ReLU(),
            nn.Dropout(config.dropout),
        )

        # Positional encoding
        self.pos_enc = PositionalEncoding(
            config.d_model, max_len=50, dropout=config.dropout
        )

        # Transformer encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=config.d_model,
            nhead=config.n_heads,
            dim_feedforward=config.ff_dim,
            dropout=config.dropout,
            activation="gelu",
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            encoder_layer, num_layers=config.n_encoder_layers,
            enable_nested_tensor=False,  # Prevent to_padded_tensor crash on large batches
        )

        # Cross-attention bridge
        self.cross_bridge = CrossAttentionBridge(
            d_model=config.d_model,
            summary_dim=summary_dim,
            n_heads=config.cross_attn_heads,
            dropout=config.dropout,
        )

        # Matchup MLP head
        # Input: concat of [diff, product, team_a_repr, team_b_repr]
        mlp_input_dim = config.d_model * 4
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

    def _encode_team(
        self,
        seq: torch.Tensor,
        summary: torch.Tensor,
    ) -> torch.Tensor:
        """Encode one team's trajectory into a fixed-size representation.

        Parameters
        ----------
        seq : (batch, max_seq_len, seq_feature_dim)
        summary : (batch, summary_dim)

        Returns
        -------
        repr : (batch, d_model)
        """
        # Create padding mask (all-zero rows are padding)
        pad_mask = (seq.abs().sum(dim=-1) == 0)  # (batch, seq_len)

        # Project input features to d_model
        x = self.input_proj(seq)  # (batch, seq_len, d_model)

        # Add positional encoding
        x = self.pos_enc(x)

        # Transformer encoder with padding mask
        x = self.encoder(x, src_key_padding_mask=pad_mask)

        # Cross-attention bridge: fuse with static features
        fused = self.cross_bridge(x, summary)

        return fused

    def forward(
        self,
        seq_a: torch.Tensor,
        seq_b: torch.Tensor,
        summary: torch.Tensor,
    ) -> torch.Tensor:
        """Predict win probability for TeamA over TeamB.

        Parameters
        ----------
        seq_a : (batch, max_seq_len, seq_feature_dim)
            GameA sequences.
        seq_b : (batch, max_seq_len, seq_feature_dim)
            GameB sequences.
        summary : (batch, summary_dim)
            Static feature differences (A - B).

        Returns
        -------
        probs : (batch,)
            Win probability for TeamA.
        """
        # Encode each team (shared encoder weights)
        repr_a = self._encode_team(seq_a, summary)
        repr_b = self._encode_team(seq_b, summary)

        # Matchup features: difference + product + individual
        diff = repr_a - repr_b
        product = repr_a * repr_b
        matchup = torch.cat([diff, product, repr_a, repr_b], dim=-1)

        # MLP head → logit
        logit = self.matchup_head(matchup).squeeze(-1)

        # Temperature-scaled probability
        prob = torch.sigmoid(logit / self.temperature.clamp(min=0.1))

        return prob

    def count_parameters(self) -> int:
        """Count total trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


# ═══════════════════════════════════════════════════════════════════════════════
# Dataset
# ═══════════════════════════════════════════════════════════════════════════════

class MatchupDataset(Dataset):
    """PyTorch dataset for tournament matchup prediction."""

    def __init__(
        self,
        seq_a: np.ndarray,
        seq_b: np.ndarray,
        summary: np.ndarray,
        labels: Optional[np.ndarray] = None,
    ):
        self.seq_a = torch.from_numpy(seq_a).float()
        self.seq_b = torch.from_numpy(seq_b).float()
        self.summary = torch.from_numpy(summary).float()
        self.labels = torch.from_numpy(labels).float() if labels is not None else None

    def __len__(self):
        return len(self.seq_a)

    def __getitem__(self, idx):
        item = {
            "seq_a": self.seq_a[idx],
            "seq_b": self.seq_b[idx],
            "summary": self.summary[idx],
        }
        if self.labels is not None:
            item["label"] = self.labels[idx]
        return item


# ═══════════════════════════════════════════════════════════════════════════════
# Training & Evaluation
# ═══════════════════════════════════════════════════════════════════════════════

class TANTrainer:
    """Handles training, validation, and prediction for the TAN model.

    Implements Brier-score-aware training with early stopping,
    cosine learning rate scheduling, and temperature calibration.
    """

    def __init__(self, config: Optional[TANConfig] = None):
        self.config = config or TANConfig()
        self.model = None
        self._fallback = None
        if TORCH_AVAILABLE:
            self.device = torch.device("cpu")  # CPU-only for Kaggle compatibility
            self._set_seed()
        else:
            self.device = None

    def _set_seed(self):
        """Set all random seeds for reproducibility."""
        if TORCH_AVAILABLE:
            torch.manual_seed(self.config.seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(self.config.seed)
                # Disable TF32 for numeric stability on H100/Ada
                torch.backends.cuda.matmul.allow_tf32 = False
                torch.backends.cudnn.allow_tf32 = False
        np.random.seed(self.config.seed)

    def pretrain(
        self,
        seq_a: np.ndarray,
        seq_b: np.ndarray,
        summary: np.ndarray,
        labels: np.ndarray,
        epochs: int = 35,
        learning_rate: float = 1.2e-3,
    ) -> Dict[str, List[float]]:
        """Pretrain TAN on regular-season games (multitask pretraining).

        Trains the model on the (much larger) regular-season dataset to
        learn general basketball matchup prediction before tournament
        fine-tuning. Uses a higher learning rate and fewer epochs.

        Parameters
        ----------
        seq_a, seq_b : (N, max_seq_len, feat_dim)
            Regular-season game sequences.
        summary : (N, summary_dim)
            Summary feature differences.
        labels : (N,)
            Binary outcomes.
        epochs : int
            Pretraining epochs (default 35).
        learning_rate : float
            Higher LR for pretraining (default 1.2e-3).

        Returns
        -------
        history : dict with 'train_loss' list.
        """
        if not TORCH_AVAILABLE or len(labels) < 50:
            logger.info("Skipping pretraining (torch=%s, n=%d).", TORCH_AVAILABLE, len(labels))
            return {"train_loss": []}

        summary_dim = summary.shape[1]

        # Initialize model if not yet created
        if self.model is None:
            self.model = TemporalAttentionNetwork(self.config, summary_dim)
            self.model.to(self.device)

        param_count = self.model.count_parameters()
        logger.info("TAN pretraining: %d reg-season samples, %s params, %d epochs",
                     len(labels), f"{param_count:,}", epochs)

        # v2.8: Removed label smoothing from pretraining (was hurting meta-learner signal)

        # Dataset
        train_ds = MatchupDataset(seq_a, seq_b, summary, labels)
        train_loader = DataLoader(
            train_ds, batch_size=self.config.batch_size * 2,
            shuffle=True, drop_last=False,
        )

        # Optimizer with higher LR for pretraining
        optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=learning_rate,
            weight_decay=self.config.weight_decay * 2,  # Stronger regularization
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=epochs, eta_min=1e-5
        )
        # v2.6 N1: MSELoss for pretraining too (consistency with fine-tuning)
        criterion = nn.MSELoss()

        history = {"train_loss": []}

        for epoch in range(epochs):
            self.model.train()
            epoch_loss = 0.0
            n_batches = 0

            for batch in train_loader:
                s_a = batch["seq_a"].to(self.device)
                s_b = batch["seq_b"].to(self.device)
                s = batch["summary"].to(self.device)
                y = batch["label"].to(self.device)

                optimizer.zero_grad(set_to_none=True)
                pred = self.model(s_a, s_b, s).clamp(0.001, 0.999)
                loss = criterion(pred, y)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                optimizer.step()

                epoch_loss += loss.item()
                n_batches += 1

            avg_loss = epoch_loss / max(n_batches, 1)
            history["train_loss"].append(avg_loss)
            scheduler.step()

            if epoch % 10 == 0 or epoch == epochs - 1:
                logger.info("Pretrain epoch %3d | loss=%.4f | lr=%.1e",
                            epoch, avg_loss, optimizer.param_groups[0]["lr"])

        logger.info("Pretraining complete. Final loss=%.4f", history["train_loss"][-1])
        return history

    def train(
        self,
        seq_a: np.ndarray,
        seq_b: np.ndarray,
        summary: np.ndarray,
        labels: np.ndarray,
        val_seq_a: Optional[np.ndarray] = None,
        val_seq_b: Optional[np.ndarray] = None,
        val_summary: Optional[np.ndarray] = None,
        val_labels: Optional[np.ndarray] = None,
    ) -> Dict[str, List[float]]:
        """Train (or fine-tune) the TAN model.

        If pretrain() was called first, this fine-tunes the pretrained model
        with a reduced learning rate. Otherwise trains from scratch.

        Parameters
        ----------
        seq_a, seq_b : (N, max_seq_len, feat_dim)
            Training game sequences for teams A and B.
        summary : (N, summary_dim)
            Training summary feature differences.
        labels : (N,)
            Binary labels (1 = TeamA won).
        val_* : same shapes
            Optional validation data for early stopping.

        Returns
        -------
        history : dict with 'train_loss', 'val_loss', 'val_brier' lists.
        """
        summary_dim = summary.shape[1]

        # Detect fine-tuning vs training from scratch
        is_finetuning = self.model is not None
        if is_finetuning:
            logger.info("TAN fine-tuning pretrained model on %d tournament samples.", len(labels))
            # Use lower LR for fine-tuning to preserve pretrained representations
            finetune_lr = self.config.learning_rate * 0.4
        else:
            # Initialize fresh model
            self.model = TemporalAttentionNetwork(self.config, summary_dim)
            self.model.to(self.device)
            finetune_lr = self.config.learning_rate

        param_count = self.model.count_parameters()
        logger.info("TAN parameters: %s (%.2f MB), lr=%.1e%s",
                    f"{param_count:,}", param_count * 4 / 1e6, finetune_lr,
                    " [fine-tune]" if is_finetuning else "")

        # v2.7 N3: Symmetry swap augmentation — double training data
        # Swapping Team A/B and flipping labels creates valid training pairs
        # since P(A beats B) = 1 - P(B beats A)
        aug_seq_a = np.concatenate([seq_a, seq_b], axis=0)
        aug_seq_b = np.concatenate([seq_b, seq_a], axis=0)
        aug_summary = np.concatenate([summary, -summary], axis=0)
        aug_labels = np.concatenate([labels, 1.0 - labels], axis=0)

        # v2.8: Removed label smoothing from TAN — it compressed predictions toward 0.5,
        # causing the meta-learner to assign NEGATIVE weight to TAN (NN coef: -0.145).
        # Clean 0/1 labels let TAN produce sharper logits that the meta-learner can use.

        logger.info("TAN training: %d original + %d augmented = %d samples (no label smoothing)",
                    len(labels), len(labels), len(aug_labels))

        # Datasets
        train_ds = MatchupDataset(aug_seq_a, aug_seq_b, aug_summary, aug_labels)
        train_loader = DataLoader(
            train_ds, batch_size=self.config.batch_size,
            shuffle=True, drop_last=False,
        )

        val_loader = None
        if val_seq_a is not None:
            val_ds = MatchupDataset(val_seq_a, val_seq_b, val_summary, val_labels)
            val_loader = DataLoader(
                val_ds, batch_size=self.config.batch_size * 2,
                shuffle=False, drop_last=False,
            )

        # Optimizer
        optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=finetune_lr,
            weight_decay=self.config.weight_decay,
        )

        # LR scheduler
        if self.config.lr_schedule == "cosine":
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=self.config.epochs, eta_min=1e-6
            )
        else:
            scheduler = torch.optim.lr_scheduler.StepLR(
                optimizer, step_size=20, gamma=0.5
            )

        # v2.6 N1: MSELoss directly optimizes Brier score (sum of squared errors)
        # BCELoss optimizes log-loss which is NOT the competition metric
        criterion = nn.MSELoss()

        # Training loop
        history = {"train_loss": [], "val_loss": [], "val_brier": []}
        best_val_loss = float("inf")
        best_state = None
        patience_counter = 0

        for epoch in range(self.config.epochs):
            # -- Train --
            self.model.train()
            epoch_loss = 0.0
            n_batches = 0

            for batch in train_loader:
                s_a = batch["seq_a"].to(self.device)
                s_b = batch["seq_b"].to(self.device)
                s = batch["summary"].to(self.device)
                y = batch["label"].to(self.device)

                optimizer.zero_grad(set_to_none=True)  # Faster than filling with zeros
                pred = self.model(s_a, s_b, s)
                pred = pred.clamp(0.001, 0.999)  # Numerical stability
                loss = criterion(pred, y)
                loss.backward()

                # Gradient clipping
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                optimizer.step()

                epoch_loss += loss.item()
                n_batches += 1

            avg_train_loss = epoch_loss / max(n_batches, 1)
            history["train_loss"].append(avg_train_loss)

            # -- Validate --
            val_loss = float("inf")
            val_brier = float("inf")
            if val_loader is not None:
                val_loss, val_brier = self._validate(val_loader, criterion)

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
                    "Epoch %3d | train_loss=%.4f | val_loss=%.4f | val_brier=%.4f | lr=%.1e%s",
                    epoch, avg_train_loss, val_loss, val_brier,
                    optimizer.param_groups[0]["lr"],
                    " *" if patience_counter == 0 else "",
                )

            if patience_counter >= self.config.patience:
                logger.info("Early stopping at epoch %d (patience=%d)",
                            epoch, self.config.patience)
                break

        # Restore best model
        if best_state is not None:
            self.model.load_state_dict(best_state)
            logger.info("Restored best model (val_loss=%.4f)", best_val_loss)

        self.model.eval()
        return history

    def _validate(
        self,
        val_loader: DataLoader,
        criterion: nn.Module,
    ) -> Tuple[float, float]:
        """Compute validation loss and Brier score."""
        self.model.eval()
        total_loss = 0.0
        all_preds, all_labels = [], []

        with torch.no_grad():
            for batch in val_loader:
                s_a = batch["seq_a"].to(self.device)
                s_b = batch["seq_b"].to(self.device)
                s = batch["summary"].to(self.device)
                y = batch["label"].to(self.device)

                pred = self.model(s_a, s_b, s).clamp(0.001, 0.999)
                loss = criterion(pred, y)
                total_loss += loss.item()

                all_preds.append(pred.cpu().numpy())
                all_labels.append(y.cpu().numpy())

        avg_loss = total_loss / max(len(val_loader), 1)

        # Brier score
        preds = np.concatenate(all_preds)
        labels = np.concatenate(all_labels)
        brier = float(np.mean((preds - labels) ** 2))

        return avg_loss, brier

    def predict(
        self,
        seq_a: np.ndarray,
        seq_b: np.ndarray,
        summary: np.ndarray,
    ) -> np.ndarray:
        """Generate predictions with the trained model.

        Parameters
        ----------
        seq_a, seq_b : (N, max_seq_len, feat_dim)
        summary : (N, summary_dim)

        Returns
        -------
        probs : (N,) numpy array of win probabilities.
        """
        if self.model is None:
            logger.warning("TAN model not trained, returning 0.5 fallback.")
            return np.full(len(seq_a), 0.5, dtype=np.float32)

        self.model.eval()
        ds = MatchupDataset(seq_a, seq_b, summary)
        loader = DataLoader(ds, batch_size=self.config.batch_size * 4, shuffle=False)  # Larger batches for inference

        all_preds = []
        with torch.no_grad():
            for batch in loader:
                s_a = batch["seq_a"].to(self.device)
                s_b = batch["seq_b"].to(self.device)
                s = batch["summary"].to(self.device)

                pred = self.model(s_a, s_b, s).clamp(0.001, 0.999)
                all_preds.append(pred.cpu().numpy())

        return np.concatenate(all_preds)

    def save(self, path: str):
        """Save model state dict and config."""
        if self.model is None:
            logger.warning("No model to save.")
            return
        torch.save({
            "state_dict": self.model.state_dict(),
            "config": vars(self.config),
            "summary_dim": self.model.cross_bridge.summary_proj.in_features,
        }, path)
        logger.info("TAN model saved to %s", path)

    def load(self, path: str):
        """Load model from saved checkpoint."""
        checkpoint = torch.load(path, map_location=self.device, weights_only=False)
        self.config = TANConfig(**checkpoint["config"])
        summary_dim = checkpoint["summary_dim"]
        self.model = TemporalAttentionNetwork(self.config, summary_dim)
        self.model.load_state_dict(checkpoint["state_dict"])
        self.model.to(self.device)
        self.model.eval()
        logger.info("TAN model loaded from %s", path)


# ═══════════════════════════════════════════════════════════════════════════════
# Temporal Cross-Validation
# ═══════════════════════════════════════════════════════════════════════════════

def temporal_cv_nn(
    seq_a: np.ndarray,
    seq_b: np.ndarray,
    summary: np.ndarray,
    labels: np.ndarray,
    seasons: np.ndarray,
    val_seasons: List[int],
    config: Optional[TANConfig] = None,
) -> Dict[str, object]:
    """Run temporal cross-validation for the TAN model.

    For each validation season, trains on all prior seasons and
    evaluates on the validation season.

    Parameters
    ----------
    seq_a, seq_b : (N, max_seq_len, feat_dim)
    summary : (N, summary_dim)
    labels : (N,)
    seasons : (N,) season IDs
    val_seasons : list of int
    config : TANConfig, optional

    Returns
    -------
    dict with 'fold_briers', 'mean_brier', 'std_brier', 'predictions'
    """
    if not TORCH_AVAILABLE:
        logger.warning("PyTorch unavailable. Returning fallback CV results.")
        return {
            "fold_briers": [],
            "mean_brier": 0.25,
            "std_brier": 0.0,
            "predictions": {},
        }

    cfg = config or TANConfig()
    fold_briers = []
    all_predictions = {}

    for val_season in val_seasons:
        train_mask = seasons < val_season
        val_mask = seasons == val_season

        if train_mask.sum() < 30 or val_mask.sum() < 5:
            logger.info("Skipping NN CV season %d (train=%d, val=%d)",
                        val_season, train_mask.sum(), val_mask.sum())
            continue

        trainer = TANTrainer(cfg)

        history = trainer.train(
            seq_a[train_mask], seq_b[train_mask],
            summary[train_mask], labels[train_mask],
            seq_a[val_mask], seq_b[val_mask],
            summary[val_mask], labels[val_mask],
        )

        preds = trainer.predict(
            seq_a[val_mask], seq_b[val_mask], summary[val_mask]
        )

        brier = float(np.mean((preds - labels[val_mask]) ** 2))
        fold_briers.append(brier)
        all_predictions[val_season] = preds

        logger.info("NN CV Season %d: Brier=%.4f (n=%d)",
                    val_season, brier, val_mask.sum())

    mean_brier = float(np.mean(fold_briers)) if fold_briers else 0.25
    std_brier = float(np.std(fold_briers)) if fold_briers else 0.0

    logger.info("NN Temporal CV: mean_brier=%.4f ± %.4f (%d folds)",
                mean_brier, std_brier, len(fold_briers))

    return {
        "fold_briers": fold_briers,
        "mean_brier": mean_brier,
        "std_brier": std_brier,
        "predictions": all_predictions,
    }


# ═══════════════════════════════════════════════════════════════════════════════
# Fallback (when PyTorch unavailable)
# ═══════════════════════════════════════════════════════════════════════════════

class FallbackTAN:
    """CPU-only fallback when PyTorch is not installed.

    Returns seed + Elo-derived probabilities using a simple logistic model
    derived from the summary feature differences.
    """

    def __init__(self):
        self.weights = None
        self.bias = 0.0

    def train(self, summary: np.ndarray, labels: np.ndarray):
        """Fit a simple logistic model on summary features."""
        from sklearn.linear_model import LogisticRegression
        from sklearn.preprocessing import StandardScaler

        self.scaler = StandardScaler()
        X = self.scaler.fit_transform(summary)

        self.lr = LogisticRegression(C=1.0, max_iter=2000, random_state=RANDOM_SEED)
        self.lr.fit(X, (labels > 0.5).astype(int))
        logger.info("FallbackTAN trained (LogReg on summary features).")

    def predict(self, summary: np.ndarray) -> np.ndarray:
        """Predict probabilities using the fallback model."""
        if self.lr is None:
            return np.full(len(summary), 0.5, dtype=np.float32)
        X = self.scaler.transform(summary)
        return self.lr.predict_proba(X)[:, 1].astype(np.float32)
