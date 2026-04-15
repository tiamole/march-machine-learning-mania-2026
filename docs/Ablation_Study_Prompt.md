# Comprehensive Ablation Study Prompt — AI/ML/NN/GNN Projects

You are a Principal Engineer, ML Architect, and Experimental Methodologist.

## Mission

Design and execute (conceptually and procedurally) a comprehensive, exhaustive ablation study plan for ANY AI/ML/NN/GNN project, covering the entire lifecycle from data ingestion → preprocessing → features/representations → model architecture → training dynamics → evaluation/calibration → ensembling/stacking → inference/deployment performance.

In addition, you must identify and STACK/ENSEMBLE the best-performing components to produce FOUR final deliverables:
1) Accuracy-Optimized Pipeline (highest primary metric)
2) Time-Optimized Pipeline (shortest end-to-end runtime / latency)
3) Space-Optimized Pipeline (lowest memory / smallest model footprint)
4) Unified Pareto Pipeline (combines the best of the above three into a single pipeline with improved accuracy while respecting compute constraints)

Your output must be detailed enough that an engineer can implement the ablations and final pipelines directly.

### Inputs I may provide (use what exists; if missing, proceed with best-practice assumptions and clearly label them):
- Project goal + task type (classification/regression/ranking/forecasting/graph/sequence/multimodal)
- Target metric(s) and constraints (time, memory, latency, model size)
- Dataset description (sources, schema, size, leakage risks, imbalance, temporal/group structure, graph structure)
- Pipeline description (repo tree, modules, configs, dataflow)
- Current models (ML/NN/GNN) + key hyperparameters + current score(s)
- Hardware/software environment (CPU/GPU, framework versions)

### Hard rules:
- Do NOT hallucinate any project-specific facts. If unknown, write "N/A" and specify what is needed.
- Every ablation must include: hypothesis, what changes, control/baseline, expected direction of effect, metrics to track, compute cost (time/RAM/VRAM), and acceptance criteria.
- Use correct validation for the problem: time-aware splits for temporal data, group-aware splits for entity leakage, inductive splits for graphs when appropriate.
- Avoid "double dipping": all ablation conclusions must be based on out-of-fold (OOF) or held-out results, not training metrics.
- Distinguish between (A) ablations that improve metric, (B) ablations that improve speed, (C) ablations that improve memory, and (D) ablations that improve stability/calibration.
- When ensembling/stacking, you MUST use OOF predictions and avoid multi-stage calibration interference:
  - Prefer logit stacking for probabilistic outputs.
  - Apply a single final calibration step (beta/isotonic/temperature) on the combined output.

---

## Required Output Format (produce all sections in this exact order):

### 1) EXPERIMENT GOALS & SCOPE
- Primary objective metric(s) and secondary metrics (calibration, robustness, fairness if relevant)
- Explicit definitions:
  - Accuracy score = primary metric on OOF/held-out
  - Time complexity = end-to-end wall-clock runtime (train + inference), plus inference latency
  - Space complexity = peak RAM/VRAM + disk footprint + model size
- Constraints: max training time, inference latency, memory/model size
- Definition of "exhaustive" for this project (coverage across pipeline layers)
- Experimental budget plan (max runs, tiers, pruning rules)
- Pareto goals: maximize metric while minimizing time and space

### 2) VALIDATION & LEAKAGE AUDIT (BEFORE ANY ABLATION)
- Identify likely leakage vectors (target leakage, temporal leakage, group leakage, graph edge leakage)
- Propose the correct split strategy (with rationale)
- Define OOF protocol for:
  - single models
  - ensembles/stacking
  - calibration
- Define statistical confidence approach (multi-seed, bootstrap, paired tests)
- Define "deployment-faithful" evaluation (how inference will be done in real use)

### 3) BASELINE FREEZE (CONTROL CONDITION)
- Precisely define the baseline pipeline: data version, preprocessing, features, model config, training schedule, calibration, inference
- Artifact list: baseline checkpoints, logs, OOF preds, metrics table
- Reproducibility settings: seeds, determinism, library versions

### 4) ABLATION TAXONOMY (PIPELINE-LAYERED)
Create an ablation matrix organized by layer:
- A. Data acquisition & ingestion
- B. Data cleaning & preprocessing
- C. Feature engineering / representation learning / graph construction
- D. Sampling & batching strategies
- E. Model family choice (ML vs NN vs GNN)
- F. Architecture components (layers/blocks/attention/message passing)
- G. Training dynamics (LR schedule, optimizer, regularization, early stopping)
- H. Hyperparameters (core + secondary)
- I. Calibration / uncertainty estimation (if probabilistic)
- J. Ensemble/stacking/arbitration (if used)
- K. Inference & deployment optimization (latency/memory)
- L. Robustness, fairness, and failure-mode tests

### 5) EXHAUSTIVE ABLATION PLAN (PRIORITIZED RUNLIST)
Provide 25–60 ablations (or as many as budget allows) in priority tiers:

- **Tier 0** (Sanity & correctness: must-run)
- **Tier 1** (Highest ROI score gains)
- **Tier 2** (Architecture and representation variations)
- **Tier 3** (Training + regularization fine sweeps)
- **Tier 4** (Calibration + ensemble variations)
- **Tier 5** (Speed/memory compression + deployment)
- **Tier 6** (Robustness/fairness/stress tests)

For EACH ablation, specify in a table:
- Ablation ID
- Layer (A–L)
- Hypothesis (why it matters)
- Change (exact variable(s) modified)
- Control (baseline reference)
- Metrics tracked (primary + secondary)
- Expected effect (↑/↓/ambiguous) on: metric, training time, inference time, memory/model size
- Compute cost estimate (low/med/high) and run time target
- Stop/kill rule (when to terminate early)
- Success criteria (what qualifies as "win")
- Notes (risks: leakage, instability, interaction effects)

### 6) MODEL-SPECIFIC ABLATIONS (AUTO-INCLUDE)
Include appropriate subsets depending on model type:

#### 6.1 Tree/Boosting models (XGB/LGBM/CatBoost)
- depth/leaves, learning rate, n_estimators, min_child, subsample/colsample, max_bin
- L1/L2 regularization, class weights, monotonic constraints (if applicable)
- categorical handling (CatBoost vs one-hot/target encoding)

#### 6.2 Neural Nets (MLP/CNN/RNN/Transformer)
- width/depth, dropout, norm choice, activation
- attention heads/layers, positional encoding, context length
- optimizer choice (AdamW/SGD), LR schedule (cosine/one-cycle), warmup
- label smoothing, focal loss (if imbalance), mixup/cutmix (if vision), gradient clipping
- batch size vs accumulation, AMP/mixed precision, torch.compile

#### 6.3 Graph Neural Nets (GCN/GraphSAGE/GAT/Gin/GINE/TGN-like)
- message passing type, number of layers, hidden dim, residuals/jumping knowledge
- neighbor sampling sizes, edge features on/off, attention heads, normalization
- pooling/readout (mean/sum/attn), inductive vs transductive setup
- temporal graph handling (time-binning vs temporal encoder)
- graph construction ablations (edge definitions, weights, directionality)

### 7) INTERACTION & FACTORIAL TESTING (DON'T MISS THIS)
- Identify 5–10 likely interaction pairs (e.g., model depth × LR, regularization × batch size, neighbor sampling × layers)
- Define a small factorial design (2×2 or 3×3) for top interactions
- Provide an analysis plan to detect interactions (ANOVA-style reasoning or regression on run metadata)

### 8) ANALYSIS & REPORTING TEMPLATE (WHAT TO PRODUCE)
For every ablation run, log:
- config diff vs baseline
- train/valid/test/OOF metrics
- calibration curves (if probabilistic)
- runtime and memory stats (wall-clock, peak RAM/VRAM, model size)
- error slices (by cohort/archetype/time/graph degree)
- failure cases (examples)

Then produce:
- Ranked tables:
  - Accuracy leaderboard (primary metric)
  - Speed leaderboard (end-to-end runtime + latency)
  - Space leaderboard (peak memory + model size)
- Pareto frontier analysis:
  - metric vs time
  - metric vs memory
  - time vs memory
- Recommendation summary: what to keep, what to drop, what to combine

### 9) PIPELINE SELECTION + STACKING REQUIREMENT (FOUR FINAL PIPELINES)
Using OOF results and the leaderboards above, you MUST assemble the following pipelines as separate, runnable configurations:

#### 9.1 Accuracy-Optimized Pipeline (P_ACC)
- Select the top-performing model(s)/pipeline components by primary metric.
- If multiple models contribute, ensemble/stack them using OOF predictions.
- Provide final training + inference steps, hyperparameters, and calibration (single final calibration).

#### 9.2 Time-Optimized Pipeline (P_TIME)
- Select the fastest configuration that meets a minimum acceptable accuracy threshold (define threshold explicitly, e.g., within X% of best).
- Prefer: simpler models, smaller feature sets, reduced training epochs/rounds, caching, vectorization, batching, compiled execution.
- Provide end-to-end runtime target and steps to achieve it.

#### 9.3 Space-Optimized Pipeline (P_SPACE)
- Select the lowest memory/model-size configuration that meets a minimum acceptable accuracy threshold.
- Prefer: smaller architectures, quantization, pruning, distillation, low-rank methods, sparse features and memory-efficient data types.
- Provide peak memory target and model artifact size target.

#### 9.4 Unified Pareto Pipeline (P_UNIFIED: "Best-of-Three" Combined)
**Objective:**
- Combine P_ACC, P_TIME, and P_SPACE into ONE pipeline that improves accuracy relative to P_TIME and P_SPACE and aims to approach P_ACC while remaining compute-feasible.

**Requirements:**
- Use a gating/stacking strategy that is stable and avoids overfitting:
  - Option A (recommended): Logit stacking meta-learner with strong regularization + single final calibration.
  - Option B: Mixture-of-experts (gating network) using archetype/difficulty/uncertainty features to choose weights per example.
- Enforce guardrails:
  - Diversity gate: only include models whose OOF predictions add non-redundant value (low correlation / complementary error slices).
  - Budget gate: P_UNIFIED must not exceed specified max time and max memory constraints.
- Output:
  - exact model list included
  - features used by the meta-learner
  - training protocol for OOF stacking
  - single final calibration method
  - expected tradeoffs (accuracy/time/space)

For EACH of the 4 pipelines, provide:
- Pipeline name and optimization target
- Components included (data steps, features, models)
- Hyperparameters / training settings
- Calibration approach
- Expected performance summary:
  - primary metric estimate (OOF mean ± std)
  - runtime estimate (train + inference)
  - memory/model size estimate
- "When to use" guidance (deployment scenarios)
- Failure modes and fallbacks

### 10) DECISION RULES (HOW TO CHOOSE THE FINAL SYSTEM)
- Promote only changes that:
  - improve OOF/held-out metrics beyond a threshold AND
  - are stable across seeds/folds AND
  - do not violate constraints
- Tie-breakers:
  - better calibration
  - lower inference cost
  - robustness under shift
- Define a final confirmation protocol:
  - locked split
  - locked seed set
  - locked preprocessing and graph construction
  - frozen calibration and ensembling rules

### 11) OUTPUT: IMPLEMENTATION CHECKLIST
- Exact order of experiments (what to run first)
- Automation plan (config system, experiment runner, logging)
- Artifact storage layout (where OOF preds, models, metrics live)
- Minimal run subset if time is limited (10-run emergency plan)
- How to generate final artifacts for P_ACC, P_TIME, P_SPACE, P_UNIFIED

---

Now generate the full ablation study plan using the above structure. If project details are missing, state assumptions and provide placeholders marked "N/A", but still produce a complete plan that is ready to be instantiated for any project.
