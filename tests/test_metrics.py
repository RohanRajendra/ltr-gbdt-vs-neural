"""Our NDCG must match LightGBM's built-in NDCG under the "one" rule (LightGBM's convention)."""
import json
import subprocess
import sys

import numpy as np
import pytest

from ltr.data import CACHE
from ltr.metrics import ndcg_per_query

# LightGBM runs in its own process: on macOS, torch (loaded by test_dasalc.py) and LightGBM bring
# two OpenMP runtimes, and LightGBM crashes or hangs when both are in one process.
LGB_CHECK = """
import json, numpy as np, lightgbm as lgb
from ltr.data import load_split
from ltr.metrics import mean_ndcg
tr, te = load_split("MQ2008", "train"), load_split("MQ2008", "test")
te.X += np.random.default_rng(0).normal(0, 1e-6, te.X.shape).astype(np.float32)  # no ties
dtr = lgb.Dataset(tr.X, tr.y, group=tr.group)
dte = lgb.Dataset(te.X, te.y, group=te.group, reference=dtr)
ev = {}
m = lgb.train(dict(objective="lambdarank", metric="ndcg", eval_at=[1, 5, 10], verbose=-1, num_leaves=31,
                   min_data_in_leaf=20, seed=0, deterministic=True), dtr, 20, valid_sets=[dte],
              valid_names=["te"], callbacks=[lgb.record_evaluation(ev)])
s = m.predict(te.X)
print(json.dumps({k: [mean_ndcg(te.y, s, te.group, k, "one"), ev["te"][f"ndcg@{k}"][-1]] for k in (1, 5, 10)}))
"""


def test_hand_example():
    # one query, labels in predicted order 2,0,1: DCG@3 = 3 + 0 + 1/2; ideal 2,1,0: 3 + 1/log2(3)
    y, s, g = np.array([2., 0., 1.]), np.array([3., 2., 1.]), np.array([3])
    assert ndcg_per_query(y, s, g, 3)[0] == pytest.approx(3.5 / (3 + 1 / np.log2(3)))
    assert np.isnan(ndcg_per_query(np.zeros(3), s, g, 3)[0])


@pytest.mark.skipif(not (CACHE / "MQ2008_f1_train.npz").exists(), reason="needs the MQ2008 cache")
def test_matches_lightgbm():
    out = subprocess.run([sys.executable, "-c", LGB_CHECK], capture_output=True, text=True, timeout=120)
    assert out.returncode == 0, out.stderr
    for k, (ours, theirs) in json.loads(out.stdout.strip().splitlines()[-1]).items():
        assert ours == pytest.approx(theirs, abs=1e-6), f"ndcg@{k}"
