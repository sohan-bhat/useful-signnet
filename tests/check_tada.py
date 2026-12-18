import contextlib
import io
import sys
import types

import numpy as np

from useful import common as C
from useful.select import select, stats

# runs TADA training/aus.py select_by_clustering on the same outputs as the port
sys.path.insert(0, str(C.ROOT / "tada"))
sys.modules["training.data_utils"] = types.ModuleType("training.data_utils")
sys.modules["training.data_utils"].get_dataloaders = None
import torch  # noqa: E402
from training.aus import select_by_clustering  # noqa: E402


class Args(dict):
    __getattr__ = dict.get


def main(seed, sep):
    Xtr, ytr, _, _ = C.load_data()
    net = C.build()
    C.load_weights(net, C.RUNS / f"base_s{seed}" / f"w{sep:02d}.npz")
    st = stats(net, Xtr, ytr)
    extra, _ = select(st, ytr, seed)
    args = Args(num_classes=C.N_CLASSES, aus_clusters=2, seed=seed, aus_cluster_by="activations",
                upsample_cluster_indices=[1], downsample_cluster_indices=[])
    sd = {"list_acts": torch.tensor(st["acts"], dtype=torch.float32), "list_logits": None,
          "list_labels": torch.tensor(ytr)}
    with contextlib.redirect_stdout(io.StringIO()):
        up, _ = select_by_clustering(args, sd, len(ytr), torch.tensor(st["gn"], dtype=torch.float32), False)
    a, b = set(extra.tolist()), set(int(i) for i in up)
    print("seed", seed, "sep", sep, "port", len(a), "tada", len(b), "both", len(a & b), "diff", len(a ^ b))
    for c in range(C.N_CLASSES):
        i = set(np.where(ytr == c)[0].tolist())
        if (a ^ b) & i:
            print("class", c, "n", len(i), "port", len(a & i), "tada", len(b & i), "diff", len((a ^ b) & i))


if __name__ == "__main__":
    main(int(sys.argv[1]), int(sys.argv[2]))
