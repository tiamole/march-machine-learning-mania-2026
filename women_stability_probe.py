"""Women-only stability probe: run Women GNN eval twice, compare."""
import sys, types, warnings
warnings.filterwarnings("ignore", category=FutureWarning)
if not hasattr(sys.modules.get("torch", None), "_dynamo"):
    _stub = types.ModuleType("torch._dynamo")
    _stub.config = types.SimpleNamespace(suppress_errors=True)
    _stub.disable = lambda fn=None, recursive=True, wrapping=False: (fn if fn is not None else (lambda f: f))
    _stub.is_compiling = lambda: False; _stub.graph_break = lambda: None
    _stub.allow_in_graph = lambda fn: fn; _stub.assume_constant_result = lambda fn: fn
    _stub.mark_dynamic = lambda *a, **kw: None; _stub.mark_static = lambda *a, **kw: None
    sys.modules.setdefault("torch._dynamo", _stub)
    sys.modules.setdefault("torch._dynamo.config", _stub.config)
import torch, numpy as np, logging

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger("w_probe")

import v35_gnn_topo as v35

log.info("Loading data...")
data = v35.load_data()
log.info("Data loaded.")

results = []
for run in range(2):
    log.info("=== Women Run %d (deterministic=True, seeds=[7,42,314]) ===", run + 1)
    r = v35.evaluate_v35(data, "W", deterministic=True)
    # Extract per-season Brier from the results
    per_season = {}
    for sr in r["results"]:
        s = sr["season"]
        brier = np.mean((np.array(sr["preds"]) - np.array(sr["labels"])) ** 2)
        per_season[s] = brier
    results.append(per_season)
    overall = r["overall_brier"]
    log.info("  Run %d overall Brier: %.6f", run + 1, overall)

# Compare
log.info("")
log.info("=== STABILITY CHECK ===")
seasons = sorted(set(results[0].keys()) & set(results[1].keys()))
max_diff = 0.0
for s in seasons:
    d = abs(results[0][s] - results[1][s])
    max_diff = max(max_diff, d)
    if d > 1e-6:
        log.info("  %d: run1=%.6f run2=%.6f diff=%.6f", s, results[0][s], results[1][s], d)
log.info("  Max per-season Brier diff: %.8f", max_diff)
if max_diff < 1e-6:
    log.info("  PASS: Women is bitwise reproducible across runs")
else:
    log.info("  FAIL: Women still has cross-run drift (max diff=%.8f)", max_diff)
