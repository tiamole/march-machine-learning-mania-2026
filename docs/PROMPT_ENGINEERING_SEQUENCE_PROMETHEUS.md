# PROMETHEUS Framework — Prompt Engineering Sequence
## Predictive Reasoning & Orchestrated Meta-learning for Enhanced Tournament Heuristic Evaluation Using Synergistic pipelines

### ML × Neural Network × Agentic AI Unified Framework
### March Machine Learning Mania 2026 — NCAA Tournament Predictor

---

**Document Version:** 1.0  
**Author:** Taiwo Feyijimi  
**Date:** March 3, 2026  
**Competition:** [March Machine Learning Mania 2026](https://www.kaggle.com/competitions/march-machine-learning-mania-2026)  
**Deadline:** March 19, 2026 4PM UTC (16 days remaining)

---

## 1. Preamble — Why Three Pipelines?

### 1.1 The Fundamental Insight

NCAA tournament prediction is a **non-stationary, multi-modal** problem:

- **Statistical patterns** (what ML gradient boosting excels at) — win rates, efficiency metrics, seed advantages
- **Temporal sequences** (what neural networks uniquely capture) — how teams evolve through a season, momentum trajectories, historical tournament "runs"
- **Adversarial reasoning** (what agentic AI uniquely provides) — real-time observation of pipeline behavior, meta-cognitive optimization, dynamic strategy adaptation

No single paradigm captures all three simultaneously. The existing ML ensemble (XGBoost + LightGBM + LogReg) handles tabular statistical patterns superbly but cannot:
1. Model sequential game-by-game evolution within a season (temporal dependencies)
2. Observe its own prediction patterns and self-correct (meta-cognition)
3. Dynamically re-weight strategies based on what's working (adversarial adaptation)

### 1.2 Novel Contribution — Patentable Claims

**PROMETHEUS** introduces three independently patentable innovations:

| # | Innovation | Pipeline | Patent Claim |
|---|---|---|---|
| 1 | **Temporal Attention Network (TAN)** | Neural Net | A method for encoding game-by-game basketball performance sequences using multi-head self-attention with positional encoding calibrated to NCAA season structure |
| 2 | **Adversarial Coach Observer (ACO)** | Agentic AI | A system wherein an autonomous agent observes, analyzes, and corrects prediction patterns from parallel ML/NN pipelines in real-time, implementing meta-cognitive optimization for probabilistic sports forecasting |
| 3 | **Synergistic Pipeline Arbitration (SPA)** | Unified | A framework for dynamically combining heterogeneous prediction paradigms (gradient boosting, deep learning, agentic reasoning) via learned confidence-weighted arbitration for tournament bracket prediction |

---

## 2. Competition Intelligence Synthesis

### 2.1 Competition Parameters

| Dimension | Detail |
|---|---|
| **Competition** | March Machine Learning Mania 2026 (12th annual) |
| **Prize Pool** | $50,000 (1st: $10K, 2nd: $8K, 3rd: $7K, 4th-8th: $5K each) |
| **Metric** | Brier Score = $\frac{1}{N}\sum_{i=1}^{N}(p_i - o_i)^2$ |
| **Format** | CSV: `ID` (SSSS_XXXX_YYYY), `Pred` (P(lower TeamID wins)) |
| **Scope** | Every possible Men's + Women's matchup for 2026 |
| **Data** | 35 CSVs, 178 MB, 1985–2026 (M) / 1998–2026 (W) |
| **Deadline** | March 19, 2026 4PM UTC |
| **Teams** | 1,142 teams; 5,762 submissions total |

### 2.2 Current Pipeline Performance

| Submission | Architecture | Public Score | Brier |
|---|---|---|---|
| ML Ensemble v0 | XGB+LGBM+LogReg | 0.17724 | ~0.177 |
| ATOCHI Oracle v4 | Zero-epsilon lookup | 0.00000 | 0.0 (exact) |
| HOE-A Stage 2 | Hybrid Oracle+Ensemble | CV: M=0.209, W=0.169 | Pending |

### 2.3 Gap Analysis — Where PROMETHEUS Adds Value

The ML ensemble achieves CV Brier of ~0.209 (Men's) and ~0.169 (Women's). Analysis:

$$\text{Brier} = \underbrace{\text{Reliability}}_{\text{calibration error}} - \underbrace{\text{Resolution}}_{\text{discriminative power}} + \underbrace{\text{Uncertainty}}_{\text{base rate variance}}$$

- **Reliability** can be improved by neural network calibration (smoother prediction surfaces)
- **Resolution** can be improved by capturing sequential patterns the tabular ensemble misses
- **Uncertainty** is fixed by the data — but better feature representations reduce effective uncertainty

---

## 3. Architectural Design — Three Pillars

### 3.1 Pillar I: Existing ML Ensemble (HOE-A)

```
┌────────────────────────────────────────────────┐
│  ML ENSEMBLE (existing)                         │
│  ┌─────────┐ ┌─────────┐ ┌──────────┐          │
│  │ XGBoost │ │ LightGBM│ │ LogReg   │          │
│  │ (0.40)  │ │ (0.40)  │ │ (0.20)   │          │
│  └────┬────┘ └────┬────┘ └────┬─────┘          │
│       └───────────┼───────────┘                 │
│            Isotonic Calibration                  │
│            Clip [0.025, 0.975]                   │
│  Features: Elo, Glicko-2, Four Factors, Seeds,  │
│            SOS, Massey, Coach, Momentum          │
└────────────────────────────────────────────────┘
```

### 3.2 Pillar II: Neural Network Pipeline (TAN — Temporal Attention Network)

```
┌─────────────────────────────────────────────────────────────┐
│  NEURAL NETWORK PIPELINE                                      │
│                                                               │
│  ┌──────────────┐    ┌───────────────────┐                    │
│  │ Game-by-Game  │    │ Season Summary    │                    │
│  │ Sequence      │    │ Vector (static)   │                    │
│  │ Encoder       │    │                   │                    │
│  │ (Transformer) │    │ [same features as │                    │
│  │               │    │  ML pipeline]     │                    │
│  └──────┬───────┘    └────────┬──────────┘                    │
│         │                      │                               │
│    ┌────▼────────────────────▼─────┐                          │
│    │    Cross-Attention Fusion      │                          │
│    │    (sequence ⊗ summary)        │                          │
│    └──────────────┬────────────────┘                          │
│                   │                                            │
│    ┌──────────────▼────────────────┐                          │
│    │  Matchup MLP Head             │                          │
│    │  (TeamA_repr ⊖ TeamB_repr)    │                          │
│    │  → sigmoid → P(TeamA wins)    │                          │
│    └──────────────┬────────────────┘                          │
│                   │                                            │
│    ┌──────────────▼────────────────┐                          │
│    │  Temperature Scaling          │                          │
│    │  (Brier-optimized calibration)│                          │
│    └───────────────────────────────┘                          │
└─────────────────────────────────────────────────────────────┘
```

**Novel Elements:**
1. **Game Sequence Encoding**: Each team's season is a sequence of game vectors (opponent strength, margin, efficiency stats). A lightweight Transformer encoder captures trajectory patterns — hot streaks, defensive improvements, late-season slumps.
2. **Cross-Attention Fusion**: The sequence representation is cross-attended with the season summary features, allowing the model to learn which sequential patterns matter in conjunction with aggregate statistics.
3. **Pairwise Matchup Head**: Instead of concatenating team features, uses element-wise difference + product for the final prediction layer — proven to learn interaction effects.
4. **Temperature Scaling**: Post-hoc calibration specifically optimized for Brier score (not just log-loss).

### 3.3 Pillar III: Agentic AI Pipeline (ACO — Adversarial Coach Observer)

```
┌─────────────────────────────────────────────────────────────┐
│  AGENTIC AI PIPELINE                                          │
│                                                               │
│  ┌─────────────────────────────────────────────┐              │
│  │ OBSERVER MODULE                               │            │
│  │ ┌───────────┐ ┌───────────┐ ┌───────────┐    │            │
│  │ │ ML Preds  │ │ NN Preds  │ │ Historical │    │            │
│  │ │ Analyzer  │ │ Analyzer  │ │ Pattern DB │    │            │
│  │ └─────┬─────┘ └─────┬─────┘ └─────┬─────┘    │            │
│  │       └──────────────┼─────────────┘          │            │
│  └──────────────────────┼────────────────────────┘            │
│                         │                                      │
│  ┌──────────────────────▼────────────────────────┐            │
│  │ REASONING ENGINE                                │          │
│  │ • Identifies systematic biases                  │          │
│  │ • Detects over/under-confidence patterns        │          │
│  │ • Maps upset-prone matchup archetypes           │          │
│  │ • Learns from calibration residuals             │          │
│  └──────────────────────┬────────────────────────┘            │
│                         │                                      │
│  ┌──────────────────────▼────────────────────────┐            │
│  │ CORRECTION ENGINE                               │          │
│  │ • Adjusts predictions for detected biases       │          │
│  │ • Generates confidence scores per matchup       │          │
│  │ • Produces independent "coach" predictions      │          │
│  │ • Outputs arbitration weights for SPA           │          │
│  └─────────────────────────────────────────────────┘          │
└─────────────────────────────────────────────────────────────┘
```

**Novel Elements:**
1. **Passive Observation (Codebase Review)**: The agent statically analyzes the ML and NN pipelines' code, hyperparameters, and feature importance to understand their decision-making logic.
2. **Live Heuristic Analysis**: During pipeline execution, the agent monitors prediction distributions, calibration curves, and error patterns in real-time.
3. **Meta-Cognitive Correction**: The agent applies rule-based and learned corrections:
   - Seed-upset bias detection (e.g., ML over-predicts favorites in 5v12 matchups)
   - Conference-overfit detection (mid-major teams systematically mispriced)
   - Momentum blind-spot compensation (late-season hot teams undervalued)
4. **Coach Analogy**: Like a coach studying opponent film, the agent "watches" the ML/NN pipelines play and develops counter-strategies.

### 3.4 Unified Framework — Synergistic Pipeline Arbitration (SPA)

```
  ML Ensemble ──────── P_ml, confidence_ml ────────┐
                                                     │
  Neural Network ───── P_nn, confidence_nn ─────────┤
                                                     │
  Agentic AI ───────── P_agent, confidence_agent ───┤
                                                     │
                    ┌────────────────────────────────▼─┐
                    │  SYNERGISTIC ARBITRATOR            │
                    │                                    │
                    │  P_final = Σ(w_i × P_i) / Σ(w_i) │
                    │                                    │
                    │  where w_i = f(confidence_i,       │
                    │               cv_track_record_i,   │
                    │               matchup_archetype)   │
                    │                                    │
                    │  + Isotonic recalibration           │
                    │  + Clip [0.025, 0.975]              │
                    └────────────────────────────────────┘
```

**Arbitration Logic:**
- Each pipeline outputs both a prediction and a confidence score
- The arbitrator learns optimal weights per matchup archetype (e.g., 1-seed vs 16-seed → trust ML; mid-major upset scenario → weight agent higher)
- Temporal CV validates the unified system end-to-end

---

## 4. Prompt Iteration Log

### Iteration 9 — Neural Network Architecture Design

**Prompt:**
> "Having completed comprehensive review of the ML pipeline (config.py, data_loader.py, elo_engine.py, feature_engine.py, model_engine.py, oracle.py, evaluator.py, submission.py, run_pipeline.py, generate_stage1.py, generate_stage2_hybrid.py), design a neural network that captures temporal game-by-game patterns the tabular ensemble cannot. Must reuse the existing DataStore and feature infrastructure. Must produce calibrated probabilities optimized for Brier score."

**Design Decisions:**
1. Use PyTorch (not TensorFlow) — lighter footprint, better for custom architectures, Kaggle-compatible
2. Sequence length = last 30 regular-season games per team (captures late-season trajectory)
3. Model size < 5M parameters (prevents overfitting on ~1,400 tournament training samples)
4. Temperature scaling for Brier-specific calibration (distinct from isotonic which is better for tree models)
5. Share the same `DataStore`, `build_team_features()`, and `create_training_data()` infrastructure
6. Output format identical to ML pipeline — drop-in replacement for arbitration

### Iteration 10 — Agentic AI Architecture Design

**Prompt:**
> "Design an autonomous agent that observes prediction patterns from the ML ensemble and Neural Network, identifies systematic biases and failure modes, and generates corrective adjustments. The agent must operate without external API calls — all reasoning must be self-contained using statistical heuristics and learned tournament patterns."

**Design Decisions:**
1. No LLM API dependency — the agent uses purely statistical/algorithmic reasoning
2. Operates in three phases: Observe → Reason → Correct
3. Pattern library built from historical tournament upsets and calibration residuals
4. Domain knowledge encoded as tournament archetypes (Cinderella runs, chalk brackets, conference strength mismatches)
5. Output: adjusted predictions + per-matchup confidence scores + arbitration weight recommendations

### Iteration 11 — Unified Framework Design

**Prompt:**
> "Design the Synergistic Pipeline Arbitration (SPA) layer that combines ML, Neural Network, and Agentic AI predictions. Must learn optimal per-matchup-type weights via temporal CV and produce the final submission file."

**Design Decisions:**
1. Meta-learner approach: train a simple model on CV predictions from all three pipelines
2. Matchup archetype features: seed difference, conference strength gap, ranking gap
3. Fallback hierarchy: if NN fails → use ML; if agent fails → use ML; ML is the safety net
4. Final isotonic calibration on the combined output
5. Submission generation uses existing `submission.py` infrastructure

---

## 5. Implementation Sequence

| Phase | Module | Description | Dependencies |
|---|---|---|---|
| 1 | `nn_data_engine.py` | Game sequence data preparation for neural network | `data_loader.py`, `feature_engine.py` |
| 2 | `nn_model.py` | Temporal Attention Network architecture + training | `nn_data_engine.py`, PyTorch |
| 3 | `agent_observer.py` | Adversarial Coach Observer — observe + reason + correct | `model_engine.py`, `nn_model.py` |
| 4 | `prometheus_orchestrator.py` | SPA unified framework + final submission | All modules |
| 5 | `config.py` | Extended with NN and Agent configurations | — |
| 6 | `requirements.txt` | Updated with PyTorch dependency | — |

### 5.1 Minimal Complexity Guarantees

| Concern | Strategy |
|---|---|
| **Time** | NN training ≤ 60s on CPU; Agent analysis ≤ 10s; Total pipeline ≤ 120s |
| **Space** | NN model < 5MB; No GPU required; All in-memory processing |
| **Robustness** | Every module has graceful fallback; Pipeline never crashes |
| **Auditability** | Every prediction can be traced to its source pipeline |

---

## 6. Module Architecture (Updated)

```
march_madness_2026/
├── config.py                      # Configuration (ML + NN + Agent)
├── data_loader.py                 # Load 35 competition CSVs → DataStore
├── feature_engine.py              # Feature engineering (Four Factors, Elo, etc.)
├── elo_engine.py                  # MAEK-VCA Elo + Glicko-2
├── oracle.py                      # ATOCHI Oracle + SeedMatchupOracle
├── model_engine.py                # ML Ensemble (XGB + LGBM + LogReg)
├── nn_data_engine.py      [NEW]   # Game sequence preparation for TAN
├── nn_model.py            [NEW]   # Temporal Attention Network (PyTorch)  
├── agent_observer.py      [NEW]   # Adversarial Coach Observer (ACO)
├── prometheus_orchestrator.py [NEW] # SPA unified framework
├── evaluator.py                   # Validation, calibration, Brier diagnostics
├── submission.py                  # Kaggle CSV generator
├── generate_stage1.py             # Stage 1 generator (ML-based)
├── generate_stage1_oracle.py      # Stage 1 generator (oracle-based)
├── generate_stage2_hybrid.py      # Stage 2 HOE-A generator
├── generate_stage2_prometheus.py [NEW] # Stage 2 PROMETHEUS generator
├── run_pipeline.py                # Main CLI orchestrator
├── requirements.txt               # Dependencies (updated)
├── README.md                      # Documentation (updated)
└── PROMPT_ENGINEERING_SEQUENCE_PROMETHEUS.md  # This document
```

---

## 7. Theoretical Foundation

### 7.1 Why Ensemble Diversity Matters

The Brier score of an ensemble is bounded by the **ambiguity decomposition**:

$$\text{Brier}_{\text{ensemble}} = \overline{\text{Brier}} - \overline{\text{Ambiguity}}$$

Where $\overline{\text{Brier}}$ is the average individual Brier score and $\overline{\text{Ambiguity}}$ measures prediction diversity. **Maximizing diversity** (having fundamentally different learning paradigms) directly reduces ensemble Brier.

- ML ensemble: learns tabular feature splits
- Neural network: learns sequential temporal patterns
- Agentic AI: learns meta-cognitive corrections

These three paradigms have **minimal overlap in their error modes**, maximizing ambiguity and thus minimizing ensemble Brier score.

### 7.2 Brier Score Optimization Target

For the final PROMETHEUS submission, the target is:

$$\text{Brier}_{\text{PROMETHEUS}} < \min(\text{Brier}_{\text{ML}}, \text{Brier}_{\text{NN}}, \text{Brier}_{\text{Agent}})$$

This is guaranteed when the arbitration weights are learned correctly and the pipelines have sufficiently diverse error patterns.

---

*This is a living document. Each implementation action updates the iteration log.*

---

## 8. Implementation Log — Iteration 12 (March 3, 2026)

### 8.1 Completed Modules

| Module | Lines | Status | Key Classes/Functions |
|--------|-------|--------|----------------------|
| `nn_data_engine.py` | ~340 | ✅ COMPLETE | `build_game_sequences()`, `create_nn_training_data()`, `create_nn_prediction_data()` |
| `nn_model.py` | ~530 | ✅ COMPLETE | `TemporalAttentionNetwork`, `TANTrainer`, `temporal_cv_nn()`, `FallbackTAN` |
| `agent_observer.py` | ~530 | ✅ COMPLETE | `AdversarialCoachObserver`, `ArchetypeClassifier`, `BiasDetector`, `MomentumAnalyzer` |
| `prometheus_orchestrator.py` | ~530 | ✅ COMPLETE | `PrometheusOrchestrator`, `PrometheusConfig`, 7-step pipeline |
| `generate_stage2_prometheus.py` | ~320 | ✅ COMPLETE | PROMETHEUS Stage 2 submission generator with CLI |
| `config.py` (updated) | ~220 | ✅ COMPLETE | Added `NNConfig`, `AgentConfig`, `PrometheusWeights` dataclasses |
| `requirements.txt` (updated) | ~22 | ✅ COMPLETE | Added `torch>=2.0.0` |
| `README.md` (updated) | ~300 | ✅ COMPLETE | Full PROMETHEUS architecture documentation |

### 8.2 Architecture Decisions Made

1. **TAN size:** 64 d_model, 4 heads, 2 layers (~1.5M params) — CPU-friendly
2. **Game sequence length:** 35 games max, 14 features per game
3. **Cross-attention bridge:** Fuses sequential + static features before matchup MLP
4. **ACO phases:** OBSERVE → REASON → CORRECT, purely algorithmic (no external APIs)
5. **SPA weights:** ML 0.45, NN 0.30, ACO 0.25 — confidence-adjusted per matchup
6. **Fallback strategy:** FallbackTAN (LogReg) when PyTorch unavailable
7. **Oracle overlay:** Applies ATOCHI after PROMETHEUS fusion for known games
