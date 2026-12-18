import json
import shutil
import tempfile
from pathlib import Path

import numpy as np

from useful import collect
from useful import common as C
from useful import train as T
from useful.kmeans import kmeans
from useful.select import select


def _agree(a, b):
    return max(np.mean(a == b), np.mean(a == 1 - b))


def _inertia(X, lab):
    return sum(((X[lab == j] - X[lab == j].mean(0)) ** 2).sum() for j in (0, 1) if (lab == j).any())


def test_kmeans_vs_sklearn():
    try:
        from sklearn.cluster import KMeans
    except ImportError:
        print("skip sklearn")
        return
    rs = np.random.RandomState(0)
    worst, gap = 1.0, 0.0
    for t in range(20):
        n = rs.randint(50, 600)
        z = rs.randn(n, C.N_CLASSES) * rs.uniform(0.5, 4)
        z[: n // 3, rs.randint(C.N_CLASSES)] += rs.uniform(0, 6)
        X = C.softmax(z)
        # separated pair, same labels expected
        Xs = X.copy()
        Xs[: n // 2] = C.softmax(z[: n // 2] + 8 * np.eye(C.N_CLASSES)[t % C.N_CLASSES])
        worst = min(worst, _agree(kmeans(Xs, 2, 10, seed=t),
                                  KMeans(n_clusters=2, n_init=10, random_state=t).fit_predict(Xs)))
        # unclear structure, same best inertia over 6 seeds expected
        ours = min(_inertia(X, kmeans(X, 2, 10, seed=s)) for s in range(6))
        ref = min(_inertia(X, KMeans(n_clusters=2, n_init=10, random_state=s).fit_predict(X)) for s in range(6))
        gap = max(gap, (ours - ref) / ref)
    print("kmeans agreement min", worst, "inertia gap max", gap)
    assert worst > 0.99 and gap < 1e-3


def test_select_picks_high_gn():
    rs = np.random.RandomState(1)
    y = np.repeat(np.arange(C.N_CLASSES), 30)
    acts = np.zeros((len(y), C.N_CLASSES))
    hard = np.zeros(len(y), bool)
    for c in range(C.N_CLASSES):
        i = np.where(y == c)[0]
        h = i[: 10 + c % 7]
        hard[h] = True
        acts[i, c] = 0.95
        acts[h, c] = 0.3
        acts[h, (c + 1) % C.N_CLASSES] = 0.6
    acts += rs.uniform(0, 0.01, acts.shape)
    acts /= acts.sum(1, keepdims=True)
    gn = np.linalg.norm(acts - np.eye(C.N_CLASSES)[y], axis=1)
    st = {"acts": acts, "gn": gn, "loss": -np.log(acts[np.arange(len(y)), y]), "correct": acts.argmax(1) == y}
    extra, rows = select(st, y, seed=0)
    assert set(extra) == set(np.where(hard)[0]) and len(extra) == hard.sum()
    assert all(r["gn_up"] > r["gn_keep"] for r in rows)


def test_same_init():
    np.random.seed(3)
    a = C.get_weights(C.build())
    np.random.seed(3)
    b = C.get_weights(C.build())
    assert all(np.array_equal(x[0], y[0]) and np.array_equal(x[1], y[1]) for x, y in zip(a, b))


def test_smoke_resume_useful():
    Xtr, ytr, Xte, yte = C.load_data()
    rs = np.random.RandomState(0)
    itr = np.concatenate([rs.choice(np.where(ytr == c)[0], 6, replace=False) for c in range(C.N_CLASSES)])
    ite = np.concatenate([rs.choice(np.where(yte == c)[0], 3, replace=False) for c in range(C.N_CLASSES)])
    data = (Xtr[itr], ytr[itr], Xte[ite], yte[ite])
    tmp = Path(tempfile.mkdtemp())
    old = (C.RUNS, C.RESULTS, C.EPOCHS)
    try:
        C.EPOCHS = 3
        C.RUNS, C.RESULTS = tmp / "a", tmp / "ra"
        T.run("base", 1, None, data, log=lambda m: None)
        wa = np.load(C.RUNS / "base_s1" / "final.npz")
        ra = T._read_rows(C.RUNS / "base_s1" / "epochs.csv")

        C.RUNS = tmp / "b"
        stop = tmp / "STOP"
        assert T.run("base", 1, None, data, stop_file=stop, log=lambda m: None,
                     on_epoch=lambda: stop.touch()) == "stopped"
        stop.unlink()
        assert T.run("base", 1, None, data, stop_file=stop, log=lambda m: None) == "done"
        wb = np.load(C.RUNS / "base_s1" / "final.npz")
        rb = T._read_rows(C.RUNS / "base_s1" / "epochs.csv")
        assert all(np.array_equal(wa[k], wb[k]) for k in wa.files), "resume changed weights"
        key = ("train_loss", "train_acc", "test_acc", "lr")
        assert [[r[k] for k in key] for r in ra] == [[r[k] for k in key] for r in rb]

        T.run("useful", 1, 1, data, log=lambda m: None)
        d = C.RUNS / "useful_t01_s1"
        extra = np.load(d / "extra.npy")
        meta = json.load(open(d / "meta.json"))
        assert meta["n_extra"] == len(extra) > 0 and len(set(extra)) == len(extra)
        np.random.seed(1)
        w0 = C.get_weights(C.build())
        with np.load(C.RUNS / "base_s1" / "w00.npz") as z:
            assert np.array_equal(z["w0"], w0[0][0])
        collect.main(yte=data[3])
        for f in ("epochs.csv", "classes.csv", "upsample.csv", "runs.csv", "summary.csv"):
            assert (C.RESULTS / f).exists(), f
        print("smoke ok", len(extra), "extra of", len(itr))
    finally:
        C.RUNS, C.RESULTS, C.EPOCHS = old
        shutil.rmtree(tmp)


if __name__ == "__main__":
    for name, f in list(globals().items()):
        if name.startswith("test_"):
            f()
            print(name, "ok")
