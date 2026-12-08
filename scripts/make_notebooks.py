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
        "dasalc_long_istella_s": ["data_istella_s.zip"], "dasalc_long_istella": ["data_istella_full.zip"]}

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


if __name__ == "__main__":
    main()
