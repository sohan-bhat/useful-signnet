import csv
import json
import os

import numpy as np

from useful import common as C

ORDER = {"base": 0, "useful": 1}


def _read(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def _write(rows, fields, name):
    C.RESULTS.mkdir(exist_ok=True)
    path = C.RESULTS / name
    tmp = f"{path}.{os.getpid()}.tmp"
    with open(tmp, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    os.replace(tmp, path)


def _key(meta):
    return (ORDER[meta["method"]], int(meta["sep_epoch"] or 0), int(meta["seed"]))


def _r(x, n=4):
    return "" if x is None or (isinstance(x, float) and np.isnan(x)) else round(float(x), n)


def _stats(v):
    v = np.asarray(v, dtype=float)
    sd = v.std(ddof=1) if len(v) > 1 else np.nan
    return len(v), v.mean(), sd, v.min(), v.max()


def main(yte=None):
    if yte is None:
        with np.load(C.CACHE) as z:
            yte = z["yte"].astype(np.int64)
    n_cls = np.bincount(yte, minlength=C.N_CLASSES)

    runs = []
    for d in sorted(C.RUNS.glob("*_s*")):
        if (d / "epochs.csv").exists():
            rows = _read(d / "epochs.csv")
            if rows:
                runs.append((d, rows))
    runs.sort(key=lambda t: _key(t[1][0]))

    epochs, classes, upsample, per_run = [], [], [], []
    for d, rows in runs:
        m = rows[0]
        meta = {k: m[k] for k in ("run", "method", "seed", "sep_epoch")}
        epochs += rows
        if (d / "pred_test.npy").exists():
            pred = np.load(d / "pred_test.npy")
            for i, p in enumerate(pred):
                hit = np.bincount(yte[p == yte], minlength=C.N_CLASSES)
                for c in range(C.N_CLASSES):
                    classes.append({**meta, "epoch": i + 1, "class": c, "n_test": int(n_cls[c]),
                                    "test_acc": _r(100.0 * hit[c] / n_cls[c]) if n_cls[c] else ""})
        if (d / "upsample.csv").exists():
            upsample += _read(d / "upsample.csv")
        acc = [float(r["test_acc"]) for r in rows]
        b = int(np.argmax(acc))
        done = (d / "done.json").exists()
        with open(d / "meta.json") as f:
            n = json.load(f)
        per_run.append({**meta, "epochs": len(rows), "done": int(done), "n_train": n["n_base"] + n["n_extra"],
                        "n_extra": n["n_extra"], "final_acc": acc[-1], "best_acc": acc[b], "best_epoch": b + 1})

    if epochs:
        _write(epochs, list(epochs[0].keys()), "epochs.csv")
    if classes:
        _write(classes, list(classes[0].keys()), "classes.csv")
    if upsample:
        _write(upsample, list(upsample[0].keys()), "upsample.csv")
    if per_run:
        _write(per_run, list(per_run[0].keys()), "runs.csv")

    # summary of finished runs, select last = final epoch, select test = best epoch by test accuracy
    done = [r for r in per_run if r["done"]]
    base = {r["seed"]: r for r in done if r["method"] == "base"}
    groups = {}
    for r in done:
        groups.setdefault((r["method"], r["sep_epoch"]), []).append(r)
    summary = []
    for (method, sep), rs in sorted(groups.items(), key=lambda t: (ORDER[t[0][0]], int(t[0][1] or 0))):
        for sel, col in (("last", "final_acc"), ("test", "best_acc")):
            n, mean, sd, lo, hi = _stats([r[col] for r in rs])
            delta = [r[col] - base[r["seed"]][col] for r in rs if method != "base" and r["seed"] in base]
            dn, dmean, dsd, _, _ = _stats(delta) if delta else (0, None, None, None, None)
            summary.append({"method": method, "sep_epoch": sep, "select": sel, "n": n,
                            "mean": _r(mean), "sd": _r(sd), "min": _r(lo), "max": _r(hi),
                            "delta_n": dn, "delta_mean": _r(dmean), "delta_sd": _r(dsd),
                            "best_epoch_mean": _r(np.mean([r["best_epoch"] for r in rs]), 1) if sel == "test" else ""})
    if summary:
        _write(summary, list(summary[0].keys()), "summary.csv")


if __name__ == "__main__":
    main()
