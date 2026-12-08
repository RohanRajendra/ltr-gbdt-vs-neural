"""Job suites for scripts/run_suite.py.

SUITES: name -> list of (tag, script, args). args[0] is the dataset. args may also be a
function results_dir -> list, resolved when the config starts (for "use the grid winner").
POST: name -> list of post-steps run after the suite ("keep_best_model").
The tag is the results file suffix: results/<lgbm|dasalc>/<dataset>_f<fold><tag>.json.
"""
from __future__ import annotations

import json
from pathlib import Path

LEAVES = (200, 500, 1000)
LRS = (0.01, 0.05, 0.1, 0.5)
TREES = ["--max-trees", "1000", "--eval-trees", "300,500,1000"]
SAVE = ["--save-scores", "--save-model"]

# Qin et al. WEB30K settings (docs/KAGGLE.md Job 2) plus the output-layer dropout.
PAPER = ["--hidden", "512", "--layers", "3", "--attn-layers", "4", "--heads", "2",
         "--head-size", "100", "--noise", "1.5", "--batch", "128", "--list-size", "200",
         "--out-dropout", "0.4", "--patience", "10"]


NOISE0 = ["--noise", "0"]  # later flags win in argparse, so this overrides PAPER's 1.5


def with_opt(args: list[str], flag: str, value) -> list[str]:
    """Copy of args with flag set to value (replaced if present, appended if not)."""
    args = list(args)
    if flag in args:
        args[args.index(flag) + 1] = str(value)
    else:
        args += [flag, str(value)]
    return args


def lgbm_grid(dataset: str, leaves=LEAVES, lrs=LRS):
    return [(f"_g_l{l}_lr{lr}", "run_lgbm.py",
             [dataset, "--leaves", str(l), "--lr", str(lr), *TREES, *SAVE])
            for l in leaves for lr in lrs]


def _best_json(results: Path, kind: str, dataset: str, prefix: str, key):
    runs = [json.loads(p.read_text()) for p in (results / kind).glob(f"{dataset}_f1{prefix}*.json")]
    runs = [r for r in runs if "frac" not in r.get("tag", r.get("args", {}).get("tag", ""))]
    return max(runs, key=key) if runs else None


def lgbm_winner_frac(frac: float):
    """Grid-winner leaves/lr on WEB30K, with a fraction of the training queries."""
    def resolve(results: Path) -> list[str]:
        best = _best_json(results, "lgbm", "MSLR-WEB30K", "_g_",
                          key=lambda r: r["by_trees"][str(r["chosen_trees"])]["vali_ndcg5_skip"])
        if best is None:
            raise RuntimeError("no lgbm_grid_web30k results yet: run that suite first")
        print(f"grid winner: {best['tag']}", flush=True)
        return ["MSLR-WEB30K", "--leaves", str(best["args"]["leaves"]), "--lr", str(best["args"]["lr"]),
                *TREES, "--save-scores", "--train-frac", str(frac), "--frac-seed", "0"]
    return resolve


def dasalc(dataset: str, epochs: int, seed: int = 0, budget_min: float = 60, extra=()):
    return [dataset, *PAPER, "--epochs", str(epochs), "--seed", str(seed),
            "--time-budget-min", str(budget_min), *extra, *SAVE]


def dasalc_winner_frac(frac: float):
    """Best dasalc_web30k config by vali NDCG@5 (falls back to the paper h512 config)."""
    def resolve(results: Path) -> list[str]:
        best = _best_json(results, "dasalc", "MSLR-WEB30K", "_p_", key=lambda r: r["best_vali_ndcg5"])
        if best is None:
            print("no dasalc_web30k results here: using the paper h512 config", flush=True)
            args = dasalc("MSLR-WEB30K", 60)
        else:
            print(f"best dasalc_web30k config: {best['args']['tag']}", flush=True)
            b = best["args"]
            args = with_opt(with_opt(with_opt(dasalc("MSLR-WEB30K", b["epochs"]), "--hidden", b["hidden"]),
                                     "--noise", b["noise"]), "--seed", 0)
        return [*args, "--train-frac", str(frac), "--frac-seed", "0"]
    return resolve


def dasalc_long(dataset: str, seed: int, noise0: bool, hidden: int = 512):
    """Longer training (added Dec 8 after sessions A and D hit their epoch caps with vali still
    rising). Noise 0 converges fast: 100 epochs, patience 10. Noise 1.5 learns slowly and its vali
    is noisy: 200 epochs, patience 30. 75 min cap per run either way."""
    args = dasalc(dataset, 100 if noise0 else 200, seed=seed, budget_min=75,
                  extra=NOISE0 if noise0 else ())
    args = with_opt(args, "--hidden", hidden)
    return args if noise0 else with_opt(args, "--patience", 30)


def long_suite(dataset: str, big: bool = False):
    """Noise 0 x 3 seeds first (cheap), then noise 1.5 x 3 seeds; optionally hidden 1024."""
    runs = [(f"_long_h512{'_noise0' if n0 else ''}_s{s}", "run_dasalc.py", dasalc_long(dataset, s, n0))
            for n0 in (True, False) for s in (0, 1, 2)]
    if big:
        runs.append(("_long_h1024_s0", "run_dasalc.py", dasalc_long(dataset, 0, False, hidden=1024)))
    return runs


SUITES: dict[str, list] = {
    # Laptop, CPU. Each: 3 leaves x 4 learning rates, 1000 trees scored at 300/500/1000.
    "lgbm_grid_web30k": lgbm_grid("MSLR-WEB30K"),
    "lgbm_grid_yahoo": lgbm_grid("yahoo-set1"),
    "lgbm_grid_web10k": lgbm_grid("MSLR-WEB10K"),
    "lgbm_trainfrac_web30k": [(f"_frac{f}_s0", "run_lgbm.py", lgbm_winner_frac(f)) for f in (0.1, 0.3)],
    # Kaggle CPU, full Istella (needs ~20 GB RAM): one kernel per leaves value.
    **{f"lgbm_istella_l{l}": lgbm_grid("istella", leaves=(l,), lrs=(0.05, 0.1)) for l in LEAVES},
    # Laptop, added Dec 8 for the analysis: Istella-S gets the same grid as full Istella, and
    # MQ2007/MQ2008 rerun their original setting (31 leaves, early stopping) with saved scores.
    "lgbm_grid_istella_s": lgbm_grid("istella-s", lrs=(0.05, 0.1)),
    "lgbm_small": [("_es_l31", "run_lgbm.py", [d, "--leaves", "31", "--min-leaf", "20", "--save-scores"])
                   for d in ("MQ2007", "MQ2008")],
    # GPU (Colab A, Kaggle duplicate).
    "dasalc_web30k": [
        ("_p_h512_s0", "run_dasalc.py", dasalc("MSLR-WEB30K", 60)),
        ("_p_h1024_s0", "run_dasalc.py", with_opt(dasalc("MSLR-WEB30K", 40), "--hidden", 1024)),
        ("_p_h2048_s0", "run_dasalc.py", with_opt(dasalc("MSLR-WEB30K", 30), "--hidden", 2048)),
        ("_p_h512_noise0_s0", "run_dasalc.py", with_opt(dasalc("MSLR-WEB30K", 40), "--noise", 0)),
        ("_p_h512_s1", "run_dasalc.py", dasalc("MSLR-WEB30K", 60, seed=1)),
        ("_p_h512_s2", "run_dasalc.py", dasalc("MSLR-WEB30K", 60, seed=2)),
        # Added after session A: noise 0 won on vali by ~5 points, so it gets seeds too.
        *[(f"_p_h512_noise0_s{s}", "run_dasalc.py", dasalc("MSLR-WEB30K", 40, seed=s, extra=NOISE0))
          for s in (1, 2)],
    ],
    # GPU (Colab B, Kaggle duplicate). Yahoo: log1p is off automatically.
    # Noise 0 first (best on WEB30K vali in session A), then the paper's noise 1.5.
    "dasalc_yahoo_istellas": [
        (f"_p_h512{n}_s{s}", "run_dasalc.py", dasalc(d, 40 if n else 60, seed=s, budget_min=45,
                                                   extra=NOISE0 if n else ()))
        for n in ("_noise0", "") for d in ("yahoo-set1", "istella-s") for s in (0, 1, 2)
    ],
    # Needs ~30 GB RAM: Kaggle GPU, or Colab with High-RAM. Noise 0 first (session A), then the
    # paper's noise 1.5. (The Kaggle copy pushed Dec 7 has only the three paper runs.)
    "dasalc_istella": [
        (f"_p_h512{n}_s{s}", "run_dasalc.py", dasalc("istella", 30, seed=s, budget_min=90,
                                                   extra=NOISE0 if n else ()))
        for n in ("_noise0", "") for s in (0, 1, 2)
    ],
    # Colab C.
    "dasalc_trainfrac_web30k": [(f"_p_best_frac{f}_s0", "run_dasalc.py", dasalc_winner_frac(f))
                                for f in (0.1, 0.3)],
    # Laptop (MPS): small datasets, where the crossover may sit.
    "dasalc_small": [(f"_p_h512{n}_s0", "run_dasalc.py", dasalc(d, 60, budget_min=60,
                                                                extra=NOISE0 if n else ()))
                     for n in ("_noise0", "") for d in ("MQ2007", "MQ2008", "MSLR-WEB10K")],
    # Longer training, one suite per dataset (Colab L4, one notebook each).
    "dasalc_long_web30k": long_suite("MSLR-WEB30K", big=True),
    "dasalc_long_yahoo": long_suite("yahoo-set1"),
    "dasalc_long_istella_s": long_suite("istella-s"),
    "dasalc_long_istella": long_suite("istella"),
    # Added Dec 8 after the per-query analysis: DASALC trails λMART mostly on lists longer than the
    # 200 docs it is trained on. Same as _long_h512_noise0 except --list-size 0 (whole lists in
    # training). One suite per seed so a notebook can run the seeds in parallel.
    **{f"dasalc_fulllist_web30k_s{s}": [(f"_long_h512_noise0_full_s{s}", "run_dasalc.py",
                                         with_opt(dasalc_long("MSLR-WEB30K", s, True), "--list-size", 0))]
       for s in (0, 1, 2)},
}

POST = {name: ["keep_best_model"] for name in SUITES if name.startswith("lgbm_grid") or
        name.startswith("lgbm_istella")}

# Datasets each suite reads, so Kaggle/Colab know which inputs to expect.
DATA = {
    "lgbm_grid_web30k": ["MSLR-WEB30K"], "lgbm_grid_yahoo": ["yahoo-set1"],
    "lgbm_grid_web10k": ["MSLR-WEB10K"], "lgbm_trainfrac_web30k": ["MSLR-WEB30K"],
    **{f"lgbm_istella_l{l}": ["istella"] for l in LEAVES},
    "lgbm_grid_istella_s": ["istella-s"], "lgbm_small": ["MQ2007", "MQ2008"],
    "dasalc_web30k": ["MSLR-WEB30K"], "dasalc_yahoo_istellas": ["yahoo-set1", "istella-s"],
    "dasalc_istella": ["istella"], "dasalc_trainfrac_web30k": ["MSLR-WEB30K"],
    "dasalc_small": ["MQ2007", "MQ2008", "MSLR-WEB10K"],
    "dasalc_long_web30k": ["MSLR-WEB30K"], "dasalc_long_yahoo": ["yahoo-set1"],
    "dasalc_long_istella_s": ["istella-s"], "dasalc_long_istella": ["istella"],
    **{f"dasalc_fulllist_web30k_s{s}": ["MSLR-WEB30K"] for s in (0, 1, 2)},
}
