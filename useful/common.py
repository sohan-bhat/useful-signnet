import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "4")

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "signnet"))

from layers import Conv, Dense, Flatten, MaxPool, ReLU  # noqa: E402
from losses import Softmax_CrossEntropy  # noqa: E402
from network import Network  # noqa: E402

GTSRB = Path(os.environ.get("USEFUL_GTSRB", ROOT.parent / "signnet" / "data"))
CACHE = ROOT / "data" / "gtsrb32.npz"
RUNS = ROOT / "runs"
RESULTS = ROOT / "results"

# SignNet train.py settings
EPOCHS = 50
LR = 0.005
LR_DECAY = 0.95
BATCH = 64
EVAL_BATCH = 64
N_CLASSES = 43


def build():
    # same layers and init as SignNet train.py
    return Network([
        Conv(32, 3, 3), ReLU(), MaxPool(2),
        Conv(64, 3, 32), ReLU(), MaxPool(2),
        Flatten(),
        Dense(2304, 128), ReLU(),
        Dense(128, N_CLASSES),
    ])


def get_weights(net):
    return [(l.weights.copy(), l.biases.copy()) for l in net.parameters()]


def set_weights(net, ws):
    for l, (w, b) in zip(net.parameters(), ws):
        l.weights = w.copy()
        l.biases = b.copy()


def save_weights(net, path):
    d = {}
    for i, (w, b) in enumerate(get_weights(net)):
        d[f"w{i}"] = w
        d[f"b{i}"] = b
    tmp = str(path) + ".tmp.npz"
    np.savez(tmp, **d)
    os.replace(tmp, path)


def load_weights(net, path):
    with np.load(path) as z:
        n = len(net.parameters())
        set_weights(net, [(z[f"w{i}"], z[f"b{i}"]) for i in range(n)])


def load_data():
    # uint8 cache of SignNet data.load_data, scaled as SignNet get_data does
    if not CACHE.exists():
        raise SystemExit("run: python -m useful.prep")
    with np.load(CACHE) as z:
        xtr, ytr, xte, yte = z["xtr"], z["ytr"], z["xte"], z["yte"]
    return xtr / 255.0, ytr.astype(np.int64), xte / 255.0, yte.astype(np.int64)


def logits(net, X, batch=EVAL_BATCH):
    out = np.empty((X.shape[0], N_CLASSES))
    for s in range(0, X.shape[0], batch):
        out[s:s + batch] = net.forward(X[s:s + batch])
    return out


def softmax(z):
    e = np.exp(z - z.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


def ce_per_example(z, y):
    m = z.max(axis=1, keepdims=True)
    lse = (m + np.log(np.exp(z - m).sum(axis=1, keepdims=True)))[:, 0]
    return lse - z[np.arange(len(y)), y]
