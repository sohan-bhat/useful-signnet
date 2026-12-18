import csv
import json
import os
import pickle
import time

import numpy as np

from useful import common as C
from useful.select import select, stats

KEEP_W = 30  # baseline weights kept for epochs 0..KEEP_W, phase 1 of USEFUL
FIELDS = ["run", "method", "seed", "sep_epoch", "epoch", "lr", "train_loss", "train_acc",
          "train_err", "test_acc", "sec_train", "sec_eval"]


def _read_rows(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def run_name(method, seed, sep=None):
    return f"base_s{seed}" if method == "base" else f"useful_t{sep:02d}_s{seed}"


def _atomic_pickle(obj, path):
    tmp = str(path) + ".tmp"
    with open(tmp, "wb") as f:
        pickle.dump(obj, f)
    os.replace(tmp, path)


def _write_csv(rows, fields, path):
    tmp = str(path) + ".tmp"
    with open(tmp, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    os.replace(tmp, path)


def _upsample(seed, sep, X, y, d):
    # phase 1 = baseline with the same seed trained for sep epochs
    w = C.RUNS / run_name("base", seed) / f"w{sep:02d}.npz"
    net = C.build()
    C.load_weights(net, w)
    st = stats(net, X, y)
    extra, rows = select(st, y, seed)
    for r in rows:
        r.update(run=run_name("useful", seed, sep), seed=seed, sep_epoch=sep)
    fields = ["run", "seed", "sep_epoch"] + [k for k in rows[0] if k not in ("run", "seed", "sep_epoch")]
    _write_csv(rows, fields, d / "upsample.csv")
    np.save(d / "extra.npy", extra)
    return extra


def run(method, seed, sep, data, stop_file=None, log=print, on_epoch=None):
    Xtr, ytr, Xte, yte = data
    name = run_name(method, seed, sep)
    d = C.RUNS / name
    d.mkdir(parents=True, exist_ok=True)
    if (d / "done.json").exists():
        return "done"

    extra = np.empty(0, dtype=np.int64)
    if method == "useful":
        extra = np.load(d / "extra.npy") if (d / "extra.npy").exists() else _upsample(seed, sep, Xtr, ytr, d)
    pool = np.concatenate([np.arange(len(ytr)), extra])
    with open(d / "meta.json", "w") as f:
        json.dump({"n_base": len(ytr), "n_extra": len(extra)}, f)

    # same seed gives the same initial weights for baseline and USEFUL, TADA rewind_to_start
    np.random.seed(seed)
    net = C.build()
    ce = C.Softmax_CrossEntropy()
    state_path = d / "state.pkl"
    if state_path.exists():
        with open(state_path, "rb") as f:
            S = pickle.load(f)
        C.set_weights(net, S["weights"])
        np.random.set_state(S["rng"])
        log(f"{name} resume {S['epoch']}")
    else:
        S = {"epoch": 0, "lr": C.LR, "rows": [], "pred": [], "n_pool": len(pool)}
        if method == "base":
            C.save_weights(net, d / "w00.npz")
    assert S["n_pool"] == len(pool)

    while S["epoch"] < C.EPOCHS:
        if stop_file is not None and stop_file.exists():
            return "stopped"
        t0 = time.time()
        lr = S["lr"]
        order = pool[np.random.permutation(len(pool))]
        tot = 0.0
        for s in range(0, len(order), C.BATCH):
            ib = order[s:s + C.BATCH]
            out = net.forward(Xtr[ib])
            loss = ce.forward(out, ytr[ib])
            ce.backward()
            net.backward(ce.dinputs)
            for layer in net.parameters():
                layer.weights -= lr * layer.dweights
                layer.biases -= lr * layer.dbiases
            tot += loss * len(ib)
        t1 = time.time()
        tr_acc = 100.0 * np.mean(C.logits(net, Xtr).argmax(1) == ytr)
        pred = C.logits(net, Xte).argmax(1).astype(np.int8)
        te_acc = 100.0 * np.mean(pred == yte)
        t2 = time.time()
        e = S["epoch"] + 1
        S["rows"].append({
            "run": name, "method": method, "seed": seed, "sep_epoch": sep if sep is not None else "",
            "epoch": e, "lr": round(lr, 8), "train_loss": round(tot / len(order), 6),
            "train_acc": round(tr_acc, 4), "train_err": round(100.0 - tr_acc, 4),
            "test_acc": round(te_acc, 4), "sec_train": round(t1 - t0, 1), "sec_eval": round(t2 - t1, 1),
        })
        S["pred"].append(pred)
        S["lr"] = lr * C.LR_DECAY
        S["epoch"] = e
        S["weights"] = C.get_weights(net)
        S["rng"] = np.random.get_state()
        if method == "base" and e <= KEEP_W:
            C.save_weights(net, d / f"w{e:02d}.npz")
        _atomic_pickle(S, state_path)
        _write_csv(S["rows"], FIELDS, d / "epochs.csv")
        np.save(d / "pred_test.npy", np.stack(S["pred"]))
        log(f"{name} {e} {tr_acc:.2f} {te_acc:.2f} {t1 - t0:.0f}s {t2 - t1:.0f}s")
        if on_epoch is not None:
            on_epoch()

    C.save_weights(net, d / "final.npz")
    acc = [r["test_acc"] for r in S["rows"]]
    b = int(np.argmax(acc))
    with open(d / "done.json", "w") as f:
        json.dump({"final_acc": acc[-1], "best_acc": acc[b], "best_epoch": b + 1,
                   "n_pool": len(pool), "n_extra": len(extra)}, f)
    return "done"
