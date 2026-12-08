"""Kaggle job: run_suite.py lgbm_istella_l1000 (code and data come from the attached datasets)."""
import glob, subprocess, sys  # noqa: E401
hits = sorted(glob.glob("/kaggle/input/**/run_suite.py", recursive=True))
assert hits, "no dataset with run_suite.py attached: check kernel-metadata.json"
subprocess.run("nproc; free -g; cat /kaggle/input/*/CODE_VERSION /kaggle/input/*/*/CODE_VERSION 2>/dev/null", shell=True)
rc = subprocess.call([sys.executable, hits[0], "lgbm_istella_l1000"])
print("run_suite exit code", rc)  # exit 0 anyway: Kaggle keeps the outputs
