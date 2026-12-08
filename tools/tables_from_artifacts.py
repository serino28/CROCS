"""Rebuild the four Results tables of the paper (probing, steering, strength, over-refusal) from the released numbers in
artifacts/numbers, without running anything on a GPU. Output: results_released/paper/tables/.

    python tools/tables_from_artifacts.py
"""
import os
import shutil
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "results_released")
os.makedirs(f"{OUT}/paper", exist_ok=True)
os.makedirs(f"{OUT}/r2", exist_ok=True)
shutil.copy(f"{ROOT}/artifacts/numbers/supp_data.json", f"{OUT}/paper/supp_data.json")
shutil.copy(f"{ROOT}/artifacts/numbers/sweep_summary.csv", f"{OUT}/r2/summary_r2.csv")
env = dict(os.environ, CROCS_RESULTS=OUT)
subprocess.run([sys.executable, f"{ROOT}/paper/tables/build_tables.py"], env=env, check=True)
