"""Kaggle job: run_suite.py dasalc_yahoo_istellas (code and data come from the attached datasets)."""
import glob, subprocess, sys  # noqa: E401
hits = sorted(glob.glob("/kaggle/input/**/run_suite.py", recursive=True))
assert hits, "no dataset with run_suite.py attached: check kernel-metadata.json"
subprocess.run("nvidia-smi; nproc; free -g; cat /kaggle/input/*/CODE_VERSION /kaggle/input/*/*/CODE_VERSION 2>/dev/null", shell=True)
rc = subprocess.call([sys.executable, hits[0], "dasalc_yahoo_istellas"])
print("run_suite exit code", rc)  # exit 0 anyway: Kaggle keeps the outputs
