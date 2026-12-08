"""Write one Colab notebook per session: notebooks/colab_<session>.ipynb.

    python scripts/make_notebooks.py

Every notebook is the same runner (mount Drive, copy code + data, resume, run the suites in
order); only the suites, the runtime to pick and the expected time differ.
"""
import json
from pathlib import Path

# session -> (suites run in order, runtime to choose, expected time, status note)
SESSIONS = {
    "A_web30k": (["dasalc_web30k"], "T4 GPU", "~2 h", "done Dec 8 (T4)"),
    "C_trainfrac_web30k": (["dasalc_trainfrac_web30k"], "T4 GPU", "~20 min", "done Dec 8 (T4); needs A's outputs"),
    "D_istella_full": (["dasalc_istella"], "L4 GPU (~53 GB RAM)", "~1.5 h", "done Dec 8 (L4)"),
    "E1_long_web30k": (["dasalc_long_web30k"], "L4 GPU", "~3-4 h", "longer training"),
    "E2_long_yahoo": (["dasalc_long_yahoo"], "L4 GPU", "~3 h", "longer training"),
    "E3_long_istella_s": (["dasalc_long_istella_s"], "L4 GPU", "~3 h", "longer training"),
    "E4_long_istella_full": (["dasalc_long_istella"], "L4 GPU (~53 GB RAM)", "~3.5 h", "longer training"),
}

DATA = {"dasalc_web30k": ["data_web30k.zip"], "dasalc_trainfrac_web30k": ["data_web30k.zip"],
        "dasalc_yahoo_istellas": ["data_yahoo.zip", "data_istella_s.zip"],
        "dasalc_istella": ["data_istella_full.zip"],
        "dasalc_long_web30k": ["data_web30k.zip"], "dasalc_long_yahoo": ["data_yahoo.zip"],
        "dasalc_long_istella_s": ["data_istella_s.zip"], "dasalc_long_istella": ["data_istella_full.zip"],
        **{f"dasalc_fulllist_web30k_s{s}": ["data_web30k.zip"] for s in (0, 1, 2)}}

SETUP = '''
# Mount Drive, copy code and data to the Colab disk, unpack, and resume from earlier outputs.
import glob, os, shutil, subprocess, sys
from google.colab import drive
drive.mount("/content/drive")
DATA = {data}
os.chdir("/content")
data_zips = sorted({{z for s in SUITES for z in DATA[s]}})
for z in ["code.zip"] + data_zips:
    src = os.path.join(DRIVE_DIR, z)
    assert os.path.exists(src), f"missing {{src}}: upload it to My Drive/ltr"
    if not os.path.exists(z):
        print("copying", z); shutil.copy(src, z)
subprocess.run(["unzip", "-oq", "code.zip", "-d", "code"], check=True)
for z in data_zips:
    print("unzip", z); subprocess.run(["unzip", "-nq", z, "-d", "data"], check=True)
# Resume each suite; the training-fraction suite also reads A's results to pick its config.
resume = set(SUITES) | ({{"dasalc_web30k"}} if "dasalc_trainfrac_web30k" in SUITES else set())
for s in sorted(resume):
    z = os.path.join(DRIVE_DIR, f"outputs_{{s}}.zip")
    if os.path.exists(z):
        subprocess.run(["unzip", "-nq", z, "-d", "results"], check=True)
        print("resumed from", z)
print(sorted(glob.glob("results/*/*.json")))
'''

RUN = '''
# Run the suites one after another. The first run of each dataset is quiet while it parses the
# text files (WEB30K ~5 min, full Istella ~25 min): don't stop it.
for SUITE in SUITES:
    env = dict(os.environ, LTR_OUTPUTS_ZIP=os.path.join(DRIVE_DIR, f"outputs_{SUITE}.zip"))
    cmd = [sys.executable, "/content/code/scripts/run_suite.py", SUITE]
    p = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    for line in p.stdout:
        print(line, end="")
    print(f"##### {SUITE}: exit code {p.wait()}", flush=True)
'''

DOWNLOAD = '''
# Optional: download the outputs zip(s) to this computer.
from google.colab import files
for SUITE in SUITES:
    files.download(os.path.join(DRIVE_DIR, f"outputs_{SUITE}.zip"))
'''


def cell(kind, text):
    c = {"cell_type": kind, "metadata": {}, "source": text.strip("\n").splitlines(keepends=True)}
    if kind == "code":
        c.update(execution_count=None, outputs=[])
    return c


def main():
    out = Path(__file__).resolve().parents[1] / "notebooks"
    for name, (suites, runtime, time, note) in SESSIONS.items():
        head = f"""
# Colab session {name.replace('_', ' ', 1)}: {', '.join(f'`{s}`' for s in suites)}
Runtime: **{runtime}**. Expected time: {time}. Status: {note}.

1. This notebook must have **its own runtime**: open it as its own notebook (File → Upload notebook).
   Two tabs of the same notebook share one runtime, so stopping one stops the other.
2. Runtime → Change runtime type → **{runtime.split(' (')[0]}** → Save.
3. Runtime → Run all. Allow Google Drive access.
4. Results are saved to **My Drive/ltr/outputs_&lt;suite&gt;.zip** after every config. If the session
   drops, start a fresh runtime and Run all again: finished configs are skipped.
"""
        settings = f"""
SUITES = {suites!r}  # run in this order
DRIVE_DIR = "/content/drive/MyDrive/ltr"
!nvidia-smi --query-gpu=name,memory.total --format=csv; free -g | head -2
"""
        data = {s: DATA[s] for s in suites}
        cells = [cell("markdown", head), cell("code", settings),
                 cell("code", SETUP.format(data=repr(data))), cell("code", RUN), cell("code", DOWNLOAD)]
        nb = {"cells": cells, "metadata": {"accelerator": "GPU", "colab": {"provenance": []},
              "kernelspec": {"display_name": "Python 3", "name": "python3"},
              "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 0}
        (out / f"colab_{name}.ipynb").write_text(json.dumps(nb, indent=1) + "\n")
        print("wrote", f"notebooks/colab_{name}.ipynb")
    write_parallel(out)
    write_parallel(out, "colab_F_fulllist_web30k.ipynb", F_HEAD, F_SUITES, status="status_F", scale="3.0",
                   lanes="3")


# ---- One notebook that runs all four longer-training suites at once on one GPU ----
PAR_SUITES = ["dasalc_long_istella", "dasalc_long_web30k", "dasalc_long_yahoo", "dasalc_long_istella_s"]

F_SUITES = [f"dasalc_fulllist_web30k_s{s}" for s in (0, 1, 2)]

F_HEAD = """
# Colab session F: WEB30K DASALC trained on whole lists (3 seeds in parallel)
Runtime: **A100 GPU** if available, else **L4 GPU**. Expected time: about 2-4 h.

The test: DASALC trails λMART mostly on queries with more than 200 documents, and it is trained on
lists randomly cut to 200 documents. These runs are identical to `_long_h512_noise0` (session E)
except that training uses every document of every query (`--list-size 0`).
The three seeds train side by side on one GPU (each needs at most ~7 GB); each run's time cap is
tripled because they share the GPU.

**Before starting:** replace `code.zip` in **My Drive/ltr** with the new `dist/code.zip` from the laptop.
`data_web30k.zip` is already there.

1. Open this notebook on its own (File → Upload notebook). Close the session-E notebook first
   (Runtime → Manage sessions → Terminate).
2. Runtime → Change runtime type → **A100 GPU** (or L4) → Save.
3. Runtime → Run all. Allow Google Drive access. Keep the tab open.
4. Saved to **My Drive/ltr** while it runs: `outputs_dasalc_fulllist_web30k_s<seed>.zip` when a seed
   finishes, and `status_F.txt` + `status_F_lane_logs/` every 5 min.
5. If the runtime drops: Runtime → Disconnect and delete runtime, then Run all again.
"""

PAR_HEAD = """
# Colab session E (all): the four longer-training suites in ONE notebook, in parallel
Runtime: **L4 GPU** (about 53 GB RAM, needed for full Istella). Expected time: about 6-8 h.

The suites train side by side on the same GPU (each run uses at most ~2.5 GB of the L4's 24 GB).
They load their data one at a time, because loading is the memory peak. Running in parallel does not change what is trained (same data, seeds and settings); only the
time per epoch goes up, so each run's time cap is doubled to stop a run being cut short.
The JSONs record this, and their timings are not used in the report.

1. Open this notebook on its own (File → Upload notebook).
2. Runtime → Change runtime type → **L4 GPU** → Save.
3. Runtime → Run all. Allow Google Drive access. Keep the tab open.
4. Everything is saved to **My Drive/ltr** while it runs:
   `outputs_<suite>.zip` after every finished config, and `status.txt` + `lane_logs/` every 5 min.
5. If the runtime drops: Runtime → Disconnect and delete runtime, then Run all again.
   Finished configs are skipped.
"""

PAR_SETTINGS = """
SUITES = %(suites)r  # longest first
DRIVE_DIR = "/content/drive/MyDrive/ltr"
STATUS = %(status)r  # status file and lane-log folder on Drive: <STATUS>.txt, <STATUS>_lane_logs/
BUDGET_SCALE = %(scale)s  # parallel runs are slower: stretch each run's time cap
import os
LANES = %(lanes)s  # suites running at the same time
print("CPUs:", os.cpu_count(), "-> suites in parallel:", LANES)
!nvidia-smi --query-gpu=name,memory.total --format=csv; free -g | head -2
"""

PAR_SETUP = """
# Mount Drive, copy code and data to the Colab disk, unpack, and resume each suite into its own folder.
import glob, os, shutil, subprocess, sys
from google.colab import drive
drive.mount("/content/drive")
DATA = %(data)r
os.chdir("/content")
data_zips = sorted({z for s in SUITES for z in DATA[s]})
for z in ["code.zip"] + data_zips:
    src = os.path.join(DRIVE_DIR, z)
    assert os.path.exists(src), f"missing {src}: upload it to My Drive/ltr"
    if not os.path.exists(z):
        print("copying", z); shutil.copy(src, z)
subprocess.run(["unzip", "-oq", "code.zip", "-d", "code"], check=True)
for z in data_zips:
    print("unzip", z); subprocess.run(["unzip", "-nq", z, "-d", "data"], check=True)
for s in SUITES:
    z = os.path.join(DRIVE_DIR, f"outputs_{s}.zip")
    if os.path.exists(z):
        rc = subprocess.run(["unzip", "-nq", z, "-d", f"results/{s}"]).returncode
        # rc 1 = warnings only; anything else: unreadable zip (e.g. Drive sync), so start that suite fresh
        print("resumed from" if rc <= 1 else f"WARNING: could not read (unzip exit {rc}), not resuming:", z)
print(sorted(glob.glob("results/*/*/*.json")))
"""

PAR_RUN = """
# Start the suites in parallel lanes and print a status table every 5 minutes (also saved to Drive).
# Only ONE suite loads its data at a time (loading is the memory peak: full Istella alone needs
# ~15 GB); training then runs in parallel. Leave this cell running.
import threading, time, datetime
from IPython.display import clear_output
sys.path.insert(0, "/content/code/configs")
from suites import SUITES as ALL
lanes = [SUITES[i::LANES] for i in range(LANES)]
state = {s: "waiting" for s in SUITES}
load_lock = threading.Lock()
min_free = [None]
LOG_DIR = os.path.join(DRIVE_DIR, "lane_logs" if STATUS == "status" else f"{STATUS}_lane_logs")
os.makedirs(LOG_DIR, exist_ok=True)

def read(path):
    return open(path, errors="ignore").read() if os.path.exists(path) else ""

def data_loaded(path):  # the suite's data is in memory (or the suite ended)
    t = read(path)
    return any(k in t for k in (" on cuda", " on cpu", " finished;", "Traceback"))

def run_lane(suites):
    for s in suites:
        env = dict(os.environ, LTR_SUITE_RESULTS=f"/content/results/{s}",
                   LTR_OUTPUTS_ZIP=os.path.join(DRIVE_DIR, f"outputs_{s}.zip"),
                   LTR_TIME_BUDGET_SCALE=str(BUDGET_SCALE), OMP_NUM_THREADS="2",
                   LTR_RUN_NOTE=f"Colab, {LANES} suites in parallel on one GPU: timings not comparable")
        path = f"/content/lane_{s}.log"
        log = open(path, "w")
        with load_lock:
            state[s] = "loading data"
            p = subprocess.Popen([sys.executable, "/content/code/scripts/run_suite.py", s],
                                 env=env, stdout=log, stderr=subprocess.STDOUT)
            while p.poll() is None and not data_loaded(path):
                time.sleep(10)
        state[s] = "training"
        rc = p.wait()
        log.close()
        state[s] = f"finished (exit {rc})"

def ram_gb():
    m = dict(l.split(":") for l in open("/proc/meminfo"))
    kb = lambda k: int(m[k].split()[0]) / 1e6
    return kb("MemTotal"), kb("MemAvailable")

def last_line(path):
    lines = [l for l in read(path).splitlines() if l.strip()]
    return lines[-1][:110] if lines else ""

def status():
    total, free = ram_gb()
    min_free[0] = free if min_free[0] is None else min(min_free[0], free)
    rows = [f"{datetime.datetime.now():%H:%M} UTC   RAM free {free:.1f} of {total:.1f} GB "
            f"(lowest seen {min_free[0]:.1f} GB)"]
    for s in SUITES:
        done = len(glob.glob(f"/content/results/{s}/dasalc/*.json"))
        rows.append(f"{s:24s} {done}/{len(ALL[s])} configs done  {state[s]}")
        rows.append(f"    {last_line(f'/content/lane_{s}.log')}")
        if os.path.exists(f"/content/lane_{s}.log"):
            shutil.copy(f"/content/lane_{s}.log", os.path.join(LOG_DIR, f"{s}.log"))
    text = "\\n".join(rows)
    open(os.path.join(DRIVE_DIR, f"{STATUS}.txt"), "w").write(text + "\\n")
    clear_output(wait=True)
    print(text, flush=True)

threads = [threading.Thread(target=run_lane, args=(l,)) for l in lanes]
for t in threads:
    t.start()
    time.sleep(2)  # lane order = SUITES order: full Istella loads first
last = 0
while any(t.is_alive() for t in threads):
    if time.time() - last > 300:
        status(); last = time.time()
    else:
        free = ram_gb()[1]
        min_free[0] = free if min_free[0] is None else min(min_free[0], free)
    time.sleep(15)  # sample RAM every 15 s, print every 5 min
status()
print("ALL DONE")
"""

PAR_SUMMARY = """
# Summary of every finished run (vali and test NDCG@5, skip rule).
import json
for s in SUITES:
    for f in sorted(glob.glob(f"/content/results/{s}/dasalc/*.json")):
        d = json.load(open(f))
        print(f"{d['dataset']:12s} {d['args']['tag']:22s} epochs {d['epochs_run']:3d} "
              f"({d['stopped_by']:11s}) vali {d['best_vali_ndcg5']:.4f}  test {d['ndcg@5_skip']:.4f}")
"""


def write_parallel(out, name=None, head=PAR_HEAD, suites=PAR_SUITES, status="status", scale="2.0",
                   lanes="4 if os.cpu_count() >= 8 else 2"):
    v = dict(suites=suites, status=status, scale=scale, lanes=lanes, data={s: DATA[s] for s in suites})
    cells = [cell("markdown", head), cell("code", PAR_SETTINGS % v), cell("code", PAR_SETUP % v),
             cell("code", PAR_RUN), cell("code", PAR_SUMMARY)]
    nb = {"cells": cells, "metadata": {"accelerator": "GPU", "colab": {"provenance": []},
          "kernelspec": {"display_name": "Python 3", "name": "python3"},
          "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 0}
    name = name or "colab_E_all_long_parallel.ipynb"
    (out / name).write_text(json.dumps(nb, indent=1) + "\n")
    print(f"wrote notebooks/{name}")


if __name__ == "__main__":
    main()
