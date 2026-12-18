import numpy as np

from useful.common import N_CLASSES, ce_per_example, logits, softmax
from useful.kmeans import kmeans

# TADA training/sh/cifar10_useful.sh settings
CLUSTERS = 2          # aus_clusters
UP_INDEX = 1          # upsample_cluster_indices=[1], clusters sorted by mean score ascending
WEIGHT = 2            # aus_weight, each picked example appears WEIGHT times
N_INIT = 10           # KMeans n_init in training/aus.py


def stats(net, X, y):
    z = logits(net, X)
    p = softmax(z)
    onehot = np.eye(N_CLASSES)[y]
    return {
        "acts": p,                                   # aus_cluster_by=activations
        "gn": np.linalg.norm(p - onehot, axis=1),    # aus_score=grad_norm
        "loss": ce_per_example(z, y),
        "correct": (z.argmax(1) == y),
    }


def select(st, y, seed):
    up, rows = [], []
    for c in range(N_CLASSES):
        idx = np.where(y == c)[0]
        lab = kmeans(st["acts"][idx], k=CLUSTERS, n_init=N_INIT, seed=seed)
        score = [st["gn"][idx[lab == j]].mean() if (lab == j).any() else np.nan for j in range(CLUSTERS)]
        # sorted(zip(score, cluster), reverse=False)[UP_INDEX] in TADA select_by_clustering
        order = sorted(range(CLUSTERS), key=lambda j: score[j])
        pick = idx[lab == order[UP_INDEX]]
        keep = np.setdiff1d(idx, pick)
        up.append(pick)
        rows.append({
            "class": c,
            "n_train": len(idx),
            "n_up": len(pick),
            "n_keep": len(keep),
            "gn_up": st["gn"][pick].mean(),
            "gn_keep": st["gn"][keep].mean(),
            "loss_up": st["loss"][pick].mean(),
            "loss_keep": st["loss"][keep].mean(),
            "acc_up": 100.0 * st["correct"][pick].mean(),
            "acc_keep": 100.0 * st["correct"][keep].mean(),
        })
    up = np.concatenate(up)
    extra = np.tile(up, WEIGHT - 1)
    return extra, rows
