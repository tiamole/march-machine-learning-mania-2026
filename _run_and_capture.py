"""Wrapper: runs v318_conservative.py --eval-only and captures all output."""
import subprocess, sys
result = subprocess.run(
    [sys.executable, "v318_conservative.py", "--eval-only"],
    capture_output=True, text=True
)
with open("v318_newdata_full.txt", "w") as f:
    f.write(result.stdout)
    if result.stderr:
        f.write("\n--- STDERR ---\n")
        f.write(result.stderr)
print(f"Done. Exit code: {result.returncode}")
print(f"Output written to v318_newdata_full.txt ({len(result.stdout)+len(result.stderr)} chars)")
