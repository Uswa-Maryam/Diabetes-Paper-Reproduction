"""Run the whole project in the right order: python Code/run_all.py"""
import subprocess
import sys
from pathlib import Path

here = Path(__file__).resolve().parent
for script in ["eda.py", "diabetes_prediction.py", "experiment_b.py", "experiment_c.py",
               "experiment_d.py", "evaluation_c.py", "day5_reproducibility.py",
               "paper_faithful.py", "repeated_cv.py", "experiment_e_recall.py"]:
    print(f"\n######## {script} ########", flush=True)
    subprocess.run([sys.executable, str(here / script)], check=True, cwd=here.parent)
