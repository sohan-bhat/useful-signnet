import numpy as np

# NumPy port of sklearn KMeans(init="k-means++", algorithm="lloyd", max_iter=300, tol=1e-4)
# as TADA calls it in training/aus.py, KMeans(n_clusters=2, n_init=10, random_state=seed)


def _sqdist(A, B):
    d = (A * A).sum(1)[:, None] - 2.0 * A @ B.T + (B * B).sum(1)[None, :]
    return np.maximum(d, 0.0)


def _plusplus(X, k, rs):
    n = X.shape[0]
    trials = 2 + int(np.log(k))
    centers = np.empty((k, X.shape[1]))
    centers[0] = X[rs.randint(n)]
    closest = _sqdist(centers[:1], X)[0]
    pot = closest.sum()
    for c in range(1, k):
        r = rs.uniform(size=trials) * pot
        ids = np.searchsorted(np.cumsum(closest), r)
        ids = np.clip(ids, None, n - 1)
        d = np.minimum(closest, _sqdist(X[ids], X))
        p = d.sum(1)
        b = int(np.argmin(p))
        pot, closest = p[b], d[b]
        centers[c] = X[ids[b]]
    return centers


def _lloyd(X, centers, tol, max_iter=300):
    k = centers.shape[0]
    labels = np.argmin(_sqdist(X, centers), axis=1)
    strict = False
    for _ in range(max_iter):
        new = np.empty_like(centers)
        for j in range(k):
            m = labels == j
            if m.any():
                new[j] = X[m].mean(0)
            else:
                # empty cluster goes to the point farthest from its center
                far = np.argmax(((X - centers[labels]) ** 2).sum(1))
                new[j] = X[far]
        shift = ((new - centers) ** 2).sum()
        centers = new
        new_labels = np.argmin(_sqdist(X, centers), axis=1)
        if np.array_equal(new_labels, labels):
            strict = True
            labels = new_labels
            break
        labels = new_labels
        if shift <= tol:
            break
    if not strict:
        labels = np.argmin(_sqdist(X, centers), axis=1)
    inertia = ((X - centers[labels]) ** 2).sum()
    return labels, centers, inertia


def kmeans(X, k=2, n_init=10, seed=0):
    X = np.asarray(X, dtype=np.float64)
    X = X - X.mean(0)
    tol = np.mean(np.var(X, axis=0)) * 1e-4
    rs = np.random.RandomState(seed)
    best = None
    for _ in range(n_init):
        c0 = _plusplus(X, k, rs)
        labels, centers, inertia = _lloyd(X, c0, tol)
        if best is None or inertia < best[1]:
            best = (labels, inertia)
    return best[0]
