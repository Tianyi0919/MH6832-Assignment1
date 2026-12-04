"""Reproduce all experiments and run the independent verification checks."""
import subprocess
import sys
from pathlib import Path

root = Path(__file__).resolve().parent
for script in ['task1.py','task2.py','task3.py','verify.py','build_reports.py']:
    subprocess.run([sys.executable,str(root/script)],cwd=root,check=True)
