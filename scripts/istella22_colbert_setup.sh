#!/usr/bin/env bash
# Builds an isolated Python 3.11 env with the exact package versions tested on the laptop,
# so nothing Colab preinstalls (its own torch, torchvision, transformers) is touched or used.
#   bash istella22_colbert_setup.sh /content/colbert_env [--cuda]
# --cuda also checks that torch sees the GPU, has kernels for it and can run fp16.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
ENV="${1:?usage: istella22_colbert_setup.sh ENV_DIR [--cuda]}"
shift
python3 -m pip install -q uv==0.11.17
if [ ! -x "$ENV/bin/python" ]; then
  python3 -m uv venv -q --managed-python --python 3.11 "$ENV"
fi
python3 -m uv pip sync -q --python "$ENV/bin/python" "$HERE/istella22_colbert_requirements.txt"
"$ENV/bin/python" - "$@" <<'PY'
import sys
from importlib.metadata import version
want = {"torch": "2.11.0", "transformers": "5.3.0", "sentence-transformers": "5.3.0", "pylate": "1.6.0"}
got = {k: version(k) for k in want}
assert got == want, f"package versions differ from the tested ones: {got}"
import torch
from pylate import models  # the import that failed with Colab's own packages
print(f"python {sys.version.split()[0]}, " + ", ".join(f"{k} {v}" for k, v in got.items()))
if "--cuda" in sys.argv:
    assert torch.cuda.is_available(), "torch sees no GPU (Runtime > Change runtime type > T4 GPU)"
    cap = torch.cuda.get_device_capability(0)
    arch = f"sm_{cap[0]}{cap[1]}"
    archs = torch.cuda.get_arch_list()
    def runs_on_gpu(a):  # sm_XY code runs on same-major GPUs with minor >= Y; compute_XY (PTX) on any >= XY
        kind, n = a.split("_")
        mj, mn = divmod(int(n), 10)
        return (mj, mn) <= cap if kind == "compute" else (mj == cap[0] and mn <= cap[1])
    assert any(runs_on_gpu(a) for a in archs), f"torch {torch.__version__} has no kernels for {arch}: {archs}"
    print(f"torch arch list {archs}")
    x = torch.randn(256, 256, device="cuda", dtype=torch.float16)
    assert torch.isfinite((x @ x).float()).all()
    print(f"GPU {torch.cuda.get_device_name(0)} ({arch}), CUDA {torch.version.cuda}: ok")
print("ENV OK")
PY
