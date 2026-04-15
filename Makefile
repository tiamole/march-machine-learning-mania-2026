# ═══════════════════════════════════════════════════════════════════════════════
# PROMETHEUS Framework — March Machine Learning Mania 2026
# ═══════════════════════════════════════════════════════════════════════════════
# Usage:
#   make setup       — Create venv and install all dependencies
#   make data        — Download competition data from Kaggle
#   make train       — Train ML ensemble only
#   make prometheus   — Run full PROMETHEUS 4-pipeline framework
#   make helix       — Run HELIX cross-representation meta-learner
#   make submit-s1   — Generate Stage 1 submission
#   make submit-s2   — Generate Stage 2 submission
#   make validate    — Run temporal cross-validation
#   make test        — Run smoke tests and submission validation
#   make clean       — Remove generated artifacts (models, submissions, logs)
#   make help        — Show this help message
# ═══════════════════════════════════════════════════════════════════════════════

PYTHON     ?= python
VENV_DIR   ?= .venv
PIP        := $(VENV_DIR)/bin/pip
PY         := $(VENV_DIR)/bin/python
SHELL      := /bin/bash

# Detect OS for venv activation path
ifeq ($(OS),Windows_NT)
    PIP  := $(VENV_DIR)/Scripts/pip
    PY   := $(VENV_DIR)/Scripts/python
endif

# ─── Directories ──────────────────────────────────────────────────────────────
DATA_DIR   := data
OUTPUT_DIR := output
MODELS_DIR := $(OUTPUT_DIR)/models
SUB_DIR    := $(OUTPUT_DIR)/submissions

.PHONY: help setup venv install data train prometheus helix \
        submit-s1 submit-s2 validate test clean clean-all lint

# ─── Default Target ───────────────────────────────────────────────────────────
help:
	@echo ""
	@echo "═══════════════════════════════════════════════════════════════"
	@echo "  PROMETHEUS Framework — March Machine Learning Mania 2026"
	@echo "═══════════════════════════════════════════════════════════════"
	@echo ""
	@echo "  Setup:"
	@echo "    make setup          Create venv and install all dependencies"
	@echo "    make data           Download competition data from Kaggle"
	@echo ""
	@echo "  Training & Prediction:"
	@echo "    make train          Train ML ensemble only"
	@echo "    make prometheus     Run full PROMETHEUS 4-pipeline framework"
	@echo "    make helix          Run HELIX cross-representation meta-learner"
	@echo "    make validate       Run temporal cross-validation (12 folds)"
	@echo ""
	@echo "  Submissions:"
	@echo "    make submit-s1      Generate Stage 1 submission (2022-2025)"
	@echo "    make submit-s2      Generate Stage 2 submission (2026 live)"
	@echo ""
	@echo "  Quality:"
	@echo "    make test           Run smoke tests and submission validation"
	@echo "    make lint           Basic code quality checks"
	@echo ""
	@echo "  Cleanup:"
	@echo "    make clean          Remove generated artifacts"
	@echo "    make clean-all      Remove artifacts + virtual environment"
	@echo ""

# ─── Setup ────────────────────────────────────────────────────────────────────
venv:
	@echo "Creating virtual environment in $(VENV_DIR)..."
	$(PYTHON) -m venv $(VENV_DIR)

install: venv
	@echo "Installing dependencies..."
	$(PIP) install --upgrade pip
	$(PIP) install -r requirements.txt
	$(PIP) install torch --index-url https://download.pytorch.org/whl/cpu
	$(PIP) install torch-geometric
	@echo "Dependencies installed successfully."

setup: install
	@mkdir -p $(DATA_DIR) $(OUTPUT_DIR) $(MODELS_DIR) $(SUB_DIR)
	@echo ""
	@echo "Setup complete. Activate the environment:"
	@echo "  source $(VENV_DIR)/bin/activate     # macOS/Linux"
	@echo "  $(VENV_DIR)\\Scripts\\activate        # Windows"
	@echo ""
	@echo "Then download data:  make data"

# ─── Data ─────────────────────────────────────────────────────────────────────
data:
	@echo "Downloading competition data from Kaggle..."
	$(PY) run_pipeline.py --mode download
	@echo "Data downloaded to $(DATA_DIR)/"

# ─── Training ─────────────────────────────────────────────────────────────────
train:
	@echo "Training ML ensemble..."
	$(PY) run_pipeline.py --mode train

prometheus:
	@echo "Running full PROMETHEUS framework (4 pipelines)..."
	$(PY) prometheus_orchestrator.py --mode full

prometheus-local:
	@echo "Running PROMETHEUS (CPU-optimized local variant)..."
	$(PY) prometheus_orchestrator_local.py

helix:
	@echo "Running HELIX meta-learner..."
	$(PY) helix.py --eval

# ─── Validation ───────────────────────────────────────────────────────────────
validate:
	@echo "Running temporal cross-validation..."
	$(PY) run_pipeline.py --mode validate

validate-prometheus:
	@echo "Running PROMETHEUS validation..."
	$(PY) prometheus_orchestrator.py --mode validate

# ─── Submissions ──────────────────────────────────────────────────────────────
submit-s1:
	@echo "Generating Stage 1 submission..."
	$(PY) generate_stage1.py

submit-s2:
	@echo "Generating Stage 2 submission (PROMETHEUS)..."
	$(PY) generate_stage2_prometheus.py

submit-s2-hybrid:
	@echo "Generating Stage 2 submission (HOE-A)..."
	$(PY) generate_stage2_hybrid.py

submit-helix:
	@echo "Generating HELIX submission..."
	$(PY) helix.py --submit

# ─── Utilities ────────────────────────────────────────────────────────────────
cache-gnn:
	@echo "Pre-computing GNN predictions..."
	$(PY) cache_gnn.py

ablation:
	@echo "Usage: make ablation EXP=A02"
	@echo "Running ablation experiment $(EXP)..."
	$(PY) run_ablation.py --experiment $(EXP)

# ─── Testing ──────────────────────────────────────────────────────────────────
test:
	@echo "Running smoke tests..."
	$(PY) smoke_imports.py
	@echo "Validating submission format..."
	$(PY) validate_submission.py
	@echo "All tests passed."

lint:
	@echo "Running basic code checks..."
	$(PY) -m py_compile config.py
	$(PY) -m py_compile data_loader.py
	$(PY) -m py_compile feature_engine.py
	$(PY) -m py_compile model_engine.py
	$(PY) -m py_compile run_pipeline.py
	@echo "Core modules compile successfully."

# ─── Cleanup ──────────────────────────────────────────────────────────────────
clean:
	@echo "Removing generated artifacts..."
	rm -rf __pycache__/ *.pyc
	rm -rf $(OUTPUT_DIR)/models/*.pkl
	rm -rf $(OUTPUT_DIR)/submissions/*.csv
	rm -rf $(OUTPUT_DIR)/*.log $(OUTPUT_DIR)/*.txt
	rm -rf $(OUTPUT_DIR)/gnn_cache_*.npz
	rm -rf $(OUTPUT_DIR)/calibration_*.csv
	rm -rf $(OUTPUT_DIR)/feature_importance_*.csv
	@echo "Cleaned."

clean-all: clean
	@echo "Removing virtual environment..."
	rm -rf $(VENV_DIR)
	@echo "Full cleanup done."
