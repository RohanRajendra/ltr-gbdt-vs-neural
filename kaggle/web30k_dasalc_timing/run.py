"""Kaggle job: time DASALC on MSLR-WEB30K Fold 1 on a GPU.

Expects the private dataset rohanrajendra12/ltr-web30k-f1, which holds
train.txt, vali.txt, test.txt (Kaggle unzips the uploaded .gz files) and a flat copy of
ltr/{__init__,data,metrics,dasalc}.py and run_dasalc.py.
Each config writes /kaggle/working/results/dasalc/MSLR-WEB30K_f1<tag>.json and
/kaggle/working/results/log_<tag>.txt (download from the Output tab).
"""
import glob
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

# Find the dataset wherever Kaggle mounted it.
hits = glob.glob("/kaggle/input/**/run_dasalc.py", recursive=True)
assert hits, "dataset not attached: add rohanrajendra12/ltr-web30k-f1 as input"
src = Path(hits[0]).parent
print("dataset at", src, flush=True)

work = Path("/kaggle/working")
pkg = work / "code" / "ltr"
pkg.mkdir(parents=True, exist_ok=True)
for f in ("__init__.py", "data.py", "metrics.py", "dasalc.py"):
    shutil.copy(src / f, pkg / f)

raw = work / "raw" / "MSLR-WEB30K" / "Fold1"
raw.mkdir(parents=True, exist_ok=True)
# Kaggle decompresses .gz on upload, so accept either train.txt or train.txt.gz.
for stem in ("train.txt", "vali.txt", "test.txt"):
    found = [src / n for n in (stem, stem + ".gz") if (src / n).exists()]
    assert found, f"{stem} missing in {src}: {sorted(p.name for p in src.iterdir())}"
    link = raw / found[0].name
    if not link.exists():
        os.symlink(found[0], link)
    print("linked", link, "->", found[0], flush=True)

results = work / "results"
results.mkdir(parents=True, exist_ok=True)
# Cache stays on: the first config parses the text files, later ones load the .npz.
env = dict(os.environ, LTR_DATA_ROOT=str(work / "raw"), LTR_RESULTS_DIR=str(results),
           LTR_CACHE_DIR=str(work / "cache"), PYTHONPATH=str(work / "code"), PYTHONUNBUFFERED="1")
subprocess.run(["nvidia-smi"])
subprocess.run(["nproc"])
subprocess.run(["free", "-g"])
subprocess.run([sys.executable, "-c", "import torch; print('torch', torch.__version__, 'cuda', torch.version.cuda, "
                "'available', torch.cuda.is_available()); x = torch.randn(64, 64, device='cuda'); print('cuda ok', (x @ x).sum().item())"])
sys.stdout.flush()

base = ["MSLR-WEB30K", "--fold", "1"]
CONFIGS = [
    ("_t_pilot", "--hidden 512 --layers 3 --noise 0 --epochs 30 --patience 5"),
    ("_t_paper", "--hidden 512 --layers 3 --attn-layers 4 --heads 2 --head-size 100 --noise 1.5 "
                 "--batch 128 --list-size 200 --epochs 30 --patience 5"),
    ("_t_h2048", "--hidden 2048 --epochs 3 --patience 99"),
    ("_t_h4096", "--hidden 4096 --epochs 3 --patience 99"),
]
for tag, args in CONFIGS:
    cmd = [sys.executable, str(src / "run_dasalc.py"), *base, *args.split(), "--tag", tag]
    print(f"\n=== {tag}: {' '.join(cmd[2:])}", flush=True)
    t0 = time.time()
    with open(results / f"log_{tag}.txt", "w") as log:
        p = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        for line in p.stdout:  # tee: Kaggle's log and our own file
            print(line, end="", flush=True)
            log.write(line)
        rc = p.wait()
    print(f"=== {tag}: exit {rc}, wall {time.time() - t0:.0f}s", flush=True)

# Keep the Output tab to results only (the .npz cache is ~2 GB).
for d in ("cache", "code", "raw"):
    shutil.rmtree(work / d, ignore_errors=True)
