import os
import sys

import numpy as np

from useful.common import CACHE, GTSRB, ROOT

sys.path.insert(0, str(ROOT / "signnet"))
from data import load_data  # noqa: E402  SignNet loader, PIL resize to 32x32


def main():
    if CACHE.exists():
        print(CACHE)
        return
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    xtr, ytr = load_data(str(GTSRB / "Train.csv"), str(GTSRB))
    xte, yte = load_data(str(GTSRB / "Test.csv"), str(GTSRB))
    assert xtr.dtype == np.uint8 and xtr.shape[1:] == (32, 32, 3), xtr.shape
    tmp = str(CACHE) + ".tmp.npz"
    np.savez(tmp, xtr=xtr, ytr=ytr.astype(np.int16), xte=xte, yte=yte.astype(np.int16))
    os.replace(tmp, CACHE)
    print(CACHE, xtr.shape, xte.shape)


if __name__ == "__main__":
    main()
