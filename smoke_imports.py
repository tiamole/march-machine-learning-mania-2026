#!/usr/bin/env python3
"""Quick import smoke test for v3.19/v3.20 dependencies."""
import sys
sys.path.insert(0, ".")
try:
    import v3_strength_first as v30
    print("v30 import OK")
    print("  has load_data:", hasattr(v30, "load_data"))
    print("  has evaluate_expanding_window:", hasattr(v30, "evaluate_expanding_window"))
except Exception as e:
    print(f"v30 FAIL: {e}")

try:
    import v35_gnn_topo as v35
    print("v35 import OK")
    print("  has load_data:", hasattr(v35, "load_data"))
    print("  has evaluate_v35:", hasattr(v35, "evaluate_v35"))
except Exception as e:
    print(f"v35 FAIL: {e}")

print("ALL DONE")
