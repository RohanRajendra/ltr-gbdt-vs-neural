"""Run a job suite (configs/suites.py) on the laptop, Colab or Kaggle.

    uv run python scripts/run_suite.py lgbm_grid_web30k            # laptop
    python code/scripts/run_suite.py dasalc_web30k                 # Colab (code.zip unzipped)
    python /kaggle/input/<ds>/run_suite.py dasalc_istella          # Kaggle (flat code copy)
Options: --only TAG[,TAG]  --smoke (tiny runs into <results>/_smoke, always re-run)  --list

Environment: /kaggle/working -> Kaggle, /content -> Colab, else the laptop. On Kaggle and Colab
every data folder holds a marker file `ltr_layout.txt` naming where its files belong under the
data root (e.g. "MSLR-WEB30K/Fold1"); the files are symlinked there and LTR_DATA_ROOT,
LTR_RESULTS_DIR and LTR_CACHE_DIR are set for the child scripts.
A config whose results JSON exists is skipped, so re-running resumes. On Colab, outputs.zip (or $LTR_OUTPUTS_ZIP)
(results, scores, models, logs; never the cache) is rewritten after every config.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO_LAYOUT = (HERE.parent / "src" / "ltr").exists()
LTR_FILES = ("__init__.py", "data.py", "metrics.py", "dasalc.py")

if os.environ.get("LTR_SUITE_WORK"):  # local dry run of the Kaggle/Colab path
    ENV, WORK, INPUTS = "sim", Path(os.environ["LTR_SUITE_WORK"]), [Path(os.environ["LTR_SUITE_INPUT"])]
elif Path("/kaggle/working").exists():
    ENV, WORK, INPUTS = "kaggle", Path("/kaggle/working"), [Path("/kaggle/input")]
elif Path("/content").exists():
    ENV, WORK, INPUTS = "colab", Path("/content"), [Path("/content/data")]
else:
    ENV, WORK, INPUTS = "laptop", HERE.parent, []

sys.path.insert(0, str(HERE.parent / "configs" if REPO_LAYOUT else HERE))
from suites import DATA, POST, SUITES  # noqa: E402


def setup_env() -> tuple[dict, Path]:
    env = dict(os.environ, PYTHONUNBUFFERED="1")
    if REPO_LAYOUT:
        code = HERE.parent / "src"
    else:  # flat copy (Kaggle dataset): rebuild the ltr package
        code = WORK / "code"
        (code / "ltr").mkdir(parents=True, exist_ok=True)
        for f in LTR_FILES:
            shutil.copy(HERE / f, code / "ltr" / f)
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(code), env.get("PYTHONPATH")]))
    if ENV == "laptop":
        results = Path(env.get("LTR_RESULTS_DIR", WORK / "results"))
        return env, results
    # LTR_SUITE_RESULTS: one results folder per suite when several suites run in parallel.
    raw, results = WORK / "raw", Path(env.get("LTR_SUITE_RESULTS", WORK / "results"))
    for marker in sorted(m for root in INPUTS for m in root.rglob("ltr_layout.txt")):
        dest = raw / marker.read_text().strip()
        dest.mkdir(parents=True, exist_ok=True)
        for f in sorted(marker.parent.iterdir()):
            if f.suffix in (".txt", ".gz", ".svm") and f.name != "ltr_layout.txt" and f.is_file():
                link = dest / f.name
                try:
                    os.symlink(f, link)
                except FileExistsError:  # linked already (or by a suite running in parallel)
                    pass
                print(f"linked {link} -> {f}", flush=True)
    env.update(LTR_DATA_ROOT=str(raw), LTR_RESULTS_DIR=str(results),
               LTR_CACHE_DIR=env.get("LTR_CACHE_DIR", str(WORK / "cache")) if ENV == "sim" else str(WORK / "cache"))
    return env, results


def out_json(results: Path, script: str, args: list[str], tag: str) -> Path:
    fold = args[args.index("--fold") + 1] if "--fold" in args else "1"
    kind = "lgbm" if "lgbm" in script else "dasalc"
    return results / kind / f"{args[0]}_f{fold}{tag}.json"


def smoke_args(script: str, args: list[str]) -> list[str]:
    args = list(args)
    if args[0] == "istella":  # full Istella doesn't fit a laptop: smoke-test on Istella-S
        args[0] = "istella-s"
    args += ["--max-queries", "200"]
    if "lgbm" in script:
        for flag, v in (("--max-trees", "20"), ("--eval-trees", "5,10,20")):
            if flag in args:
                args[args.index(flag) + 1] = v
            else:
                args += [flag, v]
    else:
        args += ["--epochs", "1"]
    return args


def keep_best_model(results: Path, configs) -> None:
    """Delete the saved models of every grid config except the vali NDCG@5 winner."""
    runs = []
    for tag, script, args in configs:
        p = out_json(results, script, args, tag)
        if p.exists():
            r = json.loads(p.read_text())
            runs.append((r["by_trees"][str(r["chosen_trees"])]["vali_ndcg5_skip"], p))
    if not runs:
        return
    best = max(runs)[1]
    for _, p in runs:
        m = p.with_name(p.stem + ".lgb.txt")
        if p != best and m.exists():
            m.unlink()
    print(f"grid winner (model kept): {best.name}", flush=True)


def write_zip(results: Path, zpath: Path) -> None:
    tmp = zpath.with_suffix(".tmp")
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as z:
        for f in sorted(results.rglob("*")):
            if f.is_file():
                z.write(f, f.relative_to(results))
    tmp.replace(zpath)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("suite", choices=sorted(SUITES))
    ap.add_argument("--only", default=None, help="comma list of tags")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--list", action="store_true")
    a = ap.parse_args()

    env, results = setup_env()
    configs = SUITES[a.suite]
    if a.only:
        keep = set(a.only.split(","))
        configs = [c for c in configs if c[0] in keep]
        assert configs, f"no config tagged {a.only} in {a.suite}"
    if a.smoke:
        results = results / "_smoke"  # never skipped, never mixed with real results
        env["LTR_RESULTS_DIR"] = str(results)
    results.mkdir(parents=True, exist_ok=True)
    print(f"suite {a.suite}: {len(configs)} configs, env {ENV}, results {results}, "
          f"data {DATA.get(a.suite)}", flush=True)

    # Colab: LTR_OUTPUTS_ZIP can point into Google Drive, so outputs survive a disconnect.
    zpath = Path(os.environ.get("LTR_OUTPUTS_ZIP", WORK / "outputs.zip"))
    failed = []
    for tag, script, args in configs:
        if callable(args):
            if a.list:
                print(f"{tag}: {script} <resolved at run time>")
                continue
            try:
                args = args(results)
            except Exception as e:  # e.g. the grid it depends on hasn't run
                print(f"=== {tag}: cannot resolve args: {e}", flush=True)
                failed.append(tag)
                continue
        if a.smoke:
            args = smoke_args(script, args)
        if a.list:
            print(f"{tag}: {script} {' '.join(args)}")
            continue
        out = out_json(results, script, args, tag)
        if out.exists() and not a.smoke:
            print(f"=== {tag}: done already ({out.name}), skipping", flush=True)
            continue
        cmd = [sys.executable, str(HERE / script), *args, "--tag", tag]
        log = results / "logs" / f"{out.stem}.txt"
        log.parent.mkdir(parents=True, exist_ok=True)
        print(f"\n=== {tag}: {' '.join(cmd[1:])}", flush=True)
        t0 = time.time()
        with open(log, "w") as fh:
            p = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            for line in p.stdout:  # tee: console and our log file
                print(line, end="", flush=True)
                fh.write(line)
            rc = p.wait()
        print(f"=== {tag}: exit {rc}, wall {time.time() - t0:.0f}s", flush=True)
        if rc != 0:
            failed.append(tag)
        if ENV in ("colab", "sim"):
            write_zip(results, zpath)
    if a.list:
        return 0

    for step in POST.get(a.suite, []):
        if step == "keep_best_model":
            keep_best_model(results, [c for c in SUITES[a.suite] if not callable(c[2])])
    if ENV in ("colab", "sim"):
        write_zip(results, zpath)
    if ENV in ("kaggle", "sim"):  # keep the Output tab to results only (the .npz cache can be ~10 GB)
        for d in ("cache", "code", "raw"):
            shutil.rmtree(WORK / d, ignore_errors=True)
    print(f"suite {a.suite} finished; failed: {failed or 'none'}", flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
