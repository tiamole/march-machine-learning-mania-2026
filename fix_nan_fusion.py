"""Fix NaN fusion bug in prometheus_orchestrator.py"""
import pathlib

f = pathlib.Path("prometheus_orchestrator.py")
text = f.read_text()

old = """        # Determine which pipelines are meaningfully contributing
        nn_active = np.var(nn_preds) > 0.001
        gnn_active = np.var(gnn_preds) > 0.001"""

new = """        # Determine which pipelines are meaningfully contributing
        # Replace NaN values first to prevent 0 * NaN = NaN in fusion
        nn_preds = np.where(np.isfinite(nn_preds), nn_preds, 0.5)
        gnn_preds = np.where(np.isfinite(gnn_preds), gnn_preds, 0.5)
        aco_preds = np.where(np.isfinite(aco_preds), aco_preds, ml_preds)

        nn_active = np.var(nn_preds) > 0.001
        gnn_active = np.var(gnn_preds) > 0.001"""

assert old in text, "Pattern not found!"
text = text.replace(old, new, 1)
f.write_text(text)
print("Fix applied successfully.")
