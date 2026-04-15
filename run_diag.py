"""Run helix.py experiments and write diagnostics to output/cache_diag.txt"""
import subprocess, sys, os
os.chdir(os.path.dirname(os.path.abspath(__file__)))

experiments = [
    ("minimal_C1", ['--eval-only', '--no-power-gate', '--stacker-C', '1.0', '--features', 'minimal']),
    ("core_C1", ['--eval-only', '--no-power-gate', '--stacker-C', '1.0', '--features', 'core']),
    ("minimal_loo", ['--eval-only', '--no-power-gate', '--loo-cv', '--features', 'minimal']),
]

results = []
for name, extra_args in experiments:
    print(f"Running {name}...")
    result = subprocess.run(
        [sys.executable, 'helix.py'] + extra_args,
        capture_output=True, text=True,
        timeout=600
    )
    # Extract key lines
    lines = (result.stderr or '').split('\n')
    key_lines = [l for l in lines if any(x in l for x in
        ['OVERALL: HELIX', 'HELIX Brier:', 'vs R2', 'vs R3', 'Total time', 'Final model'])]
    results.append(f"=== {name} (RC={result.returncode}) ===\n" + '\n'.join(key_lines) + '\n')

with open('output/cache_diag.txt', 'w') as f:
    f.write('\n'.join(results))
print('Done. Check output/cache_diag.txt')
