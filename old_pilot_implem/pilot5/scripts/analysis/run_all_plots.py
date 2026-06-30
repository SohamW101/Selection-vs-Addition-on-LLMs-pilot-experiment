"""
Run all four analysis plots in sequence.

Usage:
    python scripts/analysis/run_all_plots.py

Before running, open plot2 and plot3 files and set WANDA_SPARSITY
to the value you decided upon from the Plot 1 results.
"""

import subprocess
import sys
from pathlib import Path

SCRIPTS = [
    "plot1_wanda_sparsity_trends.py",
    "plot2_bar_method_comparison.py",
    "plot3_wanda_vs_rand_mask.py",
    "plot4_wanda_vs_lora_vs_N.py",
]

HERE = Path(__file__).resolve().parent

for script in SCRIPTS:
    path = HERE / script
    print(f"\n{'='*60}")
    print(f" Running: {script}")
    print(f"{'='*60}")
    result = subprocess.run([sys.executable, str(path)], check=False)
    if result.returncode != 0:
        print(f"  [WARNING] {script} exited with code {result.returncode}")
    else:
        print(f"  [OK] {script} completed successfully.")

print("\nAll plots done. Check the 'plots/' directory.")
