"""Train DASALC on one dataset/fold; same splits and metric code as the LightGBM baseline.

Example:
    uv run python scripts/run_dasalc.py MQ2008 --fold 1 --epochs 30
Writes results/dasalc/<dataset>_f<fold><tag>.json, and with --save-scores / --save-model
<same stem>_test_scores.npy (float32, test-file order) and <same stem>.pt (best state_dict).
A nonzero --seed is added to the tag as _s<seed> unless the tag already has it.
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
import torch

from ltr.dasalc import DASALC, log1p_transform, softmax_ce_loss
from ltr.data import RESULTS, head_queries, load_split, sample_queries
from ltr.metrics import mean_ndcg

p = argparse.ArgumentParser()
p.add_argument("dataset")
p.add_argument("--fold", type=int, default=1)
p.add_argument("--epochs", type=int, default=30)
p.add_argument("--batch", type=int, default=64, help="queries per batch")
p.add_argument("--list-size", type=int, default=200, help="docs sampled per query in training")
p.add_argument("--lr", type=float, default=1e-3)
p.add_argument("--hidden", type=int, default=512)
p.add_argument("--layers", type=int, default=3)
p.add_argument("--dropout", type=float, default=0.0, help="after every tower block; not in the paper")
p.add_argument("--out-dropout", type=float, default=0.0,
               help="dropout before the output layer only (the paper's 0.4)")
p.add_argument("--noise", type=float, default=None,
               help="Gaussian noise sigma; default 1.5 (paper, Web30K), or 0 with --no-attn")
p.add_argument("--patience", type=int, default=5)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--attn-layers", type=int, default=3, help="paper range 3-6")
p.add_argument("--heads", type=int, default=4, help="paper range 2-5")
p.add_argument("--head-size", type=int, default=64, help="attention head size z (not given in paper)")
p.add_argument("--log1p", choices=("auto", "on", "off"), default="auto",
               help="auto = off for Yahoo (already normalised, as in the paper), on otherwise")
p.add_argument("--no-attn", action="store_true", help="plain DNN: no self-attention / latent cross")
p.add_argument("--tag", default="", help="suffix for the results file name")
p.add_argument("--save-scores", action="store_true")
p.add_argument("--save-model", action="store_true")
p.add_argument("--train-frac", type=float, default=1.0, help="seeded fraction of train queries")
p.add_argument("--frac-seed", type=int, default=0)
p.add_argument("--max-queries", type=int, default=None, help="smoke tests: first N queries per split")
p.add_argument("--time-budget-min", type=float, default=None,
               help="stop before an epoch that would end past this many minutes of training")
a = p.parse_args()
# Parallel runs share one GPU and are slower: LTR_TIME_BUDGET_SCALE stretches the budget so a run
# is not cut short just because it shares the GPU. LTR_RUN_NOTE is stored in the JSON.
budget_min = a.time_budget_min and a.time_budget_min * float(os.environ.get("LTR_TIME_BUDGET_SCALE", "1"))
if a.seed and f"_s{a.seed}" not in a.tag:
    a.tag += f"_s{a.seed}"
if a.noise is None:
    a.noise = 0.0 if a.no_attn else 1.5  # the paper's plain DNN is best without noise (Table 8)
use_log1p = a.log1p == "on" or (a.log1p == "auto" and not a.dataset.startswith("yahoo"))

torch.manual_seed(a.seed)  # also seeds CUDA / MPS
rng = np.random.default_rng(a.seed)  # list sampling and batch shuffling
dev = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"


def to_lists(split):
    # In place: the lists are views into split.X, so full Istella needs no second copy.
    X = log1p_transform(split.X, use_log1p, inplace=True)
    starts = np.r_[0, np.cumsum(split.group)[:-1]]
    return [(X[s:s + n], split.y[s:s + n]) for s, n in zip(starts, split.group)]


def batches(lists, bs, cap=None, shuffle=False):
    idx = rng.permutation(len(lists)) if shuffle else np.arange(len(lists))
    for i in range(0, len(idx), bs):
        chunk = []
        for j in idx[i:i + bs]:
            x, y = lists[j]
            if cap and len(y) > cap:
                pick = rng.choice(len(y), cap, replace=False)
                x, y = x[pick], y[pick]
            chunk.append((x, y))
        L = max(len(y) for _, y in chunk)
        X = np.zeros((len(chunk), L, chunk[0][0].shape[1]), np.float32)
        Y = np.zeros((len(chunk), L), np.float32)
        M = np.zeros((len(chunk), L), bool)
        for k, (x, y) in enumerate(chunk):
            X[k, :len(y)], Y[k, :len(y)], M[k, :len(y)] = x, y, True
        yield (torch.from_numpy(X).to(dev), torch.from_numpy(Y).to(dev), torch.from_numpy(M).to(dev))


@torch.no_grad()
def predict(model, lists):
    model.eval()
    out = []
    for X, _, M in batches(lists, 16):  # full lists (up to ~1,250 docs): keep attention memory small
        s = model(X, M)
        out += [s[k][M[k]].cpu().numpy() for k in range(len(s))]
    return np.concatenate(out)


print(f"loading {a.dataset} (first load parses the text files: ~5 min for WEB30K, "
      "~30 min for full Istella; then it uses the .npz cache)", flush=True)
t0 = time.time()
tr, va, te = (load_split(a.dataset, s, a.fold) for s in ("train", "vali", "test"))
if a.max_queries:
    tr, va, te = (head_queries(s, a.max_queries) for s in (tr, va, te))
n_train_full = tr.n_queries
if a.train_frac < 1:
    tr = sample_queries(tr, a.train_frac, a.frac_seed)
n_features = tr.X.shape[1]
Ltr, Lva, Lte = to_lists(tr), to_lists(va), to_lists(te)
t_load = time.time() - t0
print(f"{a.dataset} f{a.fold} on {dev}: {len(Ltr)} train q, load {t_load:.0f}s, "
      f"log1p {'on' if use_log1p else 'off'}, noise {a.noise}, attention {'off' if a.no_attn else 'on'}")

model = DASALC(n_features, hidden=a.hidden, layers=a.layers, noise_std=a.noise,
               use_attn=not a.no_attn, attn_layers=a.attn_layers, heads=a.heads,
               head_size=a.head_size, dropout=a.dropout, out_dropout=a.out_dropout).to(dev)
opt = torch.optim.Adam(model.parameters(), lr=a.lr)

best, best_state, bad, t0 = -1.0, None, 0, time.time()
epoch_sec, stopped_by = [], "epochs"
for ep in range(a.epochs):
    if budget_min and epoch_sec and (
            time.time() - t0 + np.mean(epoch_sec[-3:]) > 60 * budget_min):
        stopped_by = "time_budget"
        print(f"time budget {budget_min:.0f} min: stopping after {len(epoch_sec)} epochs", flush=True)
        break
    t_ep = time.time()
    model.train()
    losses = []
    for X, Y, M in batches(Ltr, a.batch, cap=a.list_size, shuffle=True):
        if M.sum() < 2:
            continue
        loss = softmax_ce_loss(model(X, M), Y, M)
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())
    v = mean_ndcg(va.y, predict(model, Lva), va.group, 5)  # .cpu() in predict syncs the GPU
    epoch_sec.append(round(time.time() - t_ep, 1))
    print(f"epoch {ep + 1}: loss {np.mean(losses):.4f}  vali ndcg@5 {v:.4f}  {epoch_sec[-1]:.0f}s", flush=True)
    if v > best:
        best, bad = v, 0
        best_state = {k: t.detach().clone() for k, t in model.state_dict().items()}
    else:
        bad += 1
        if bad >= a.patience:
            stopped_by = "patience"
            break
t_train = time.time() - t0

model.load_state_dict(best_state)
t0 = time.time()
score = predict(model, Lte)
t_pred = time.time() - t0

res = dict(dataset=a.dataset, fold=a.fold, args=vars(a), log1p=use_log1p, device=dev,
           epochs_run=len(epoch_sec), stopped_by=stopped_by, time_budget_min_effective=budget_min,
           run_note=os.environ.get("LTR_RUN_NOTE", ""),
           n_train_queries=len(Ltr), n_train_queries_full=n_train_full,
           best_vali_ndcg5=round(best, 4), load_sec=round(t_load, 1), train_sec=round(t_train, 1),
           epoch_sec=epoch_sec, predict_ms_per_query=round(1000 * t_pred / te.n_queries, 4))
if dev == "cuda":
    res.update(gpu_name=torch.cuda.get_device_name(),
               peak_gpu_mem_gb=round(torch.cuda.max_memory_allocated() / 1e9, 2))
for k in (1, 5, 10):
    for empty in ("one", "zero", "skip"):
        res[f"ndcg@{k}_{empty}"] = round(mean_ndcg(te.y, score, te.group, k, empty), 4)
out = RESULTS / "dasalc" / f"{a.dataset}_f{a.fold}{a.tag}.json"
out.parent.mkdir(parents=True, exist_ok=True)
if a.save_scores:
    np.save(out.with_name(out.stem + "_test_scores.npy"), score.astype(np.float32))
if a.save_model:
    torch.save({k: t.cpu() for k, t in best_state.items()}, out.with_name(out.stem + ".pt"))
out.write_text(json.dumps(res, indent=2))  # last, so its presence means the run finished
print(json.dumps({k: v for k, v in res.items() if k != "args"}, indent=2))
