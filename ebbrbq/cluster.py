from dataclasses import dataclass

import numpy as np
from numba import njit, prange

from .core import RaBitQ, code_dot, quantize_query
from .index import assign, kmeans

OUT, IN, UNSURE = 0, 1, 2
CAP = 4096


@njit(fastmath=True, cache=True)
def _sq_dist(a, b):
    s = np.float32(0)
    for i in range(a.shape[0]):
        s += (a[i] - b[i]) * (a[i] - b[i])
    return s


@njit(fastmath=True, cache=True)
def _classify(i, c, j0, j1, g, status):
    """Classify points j0..j1 of cluster c as inside, outside or unsure. Returns exact distances used."""
    x, xr, cr, radius, starts, cluster, planes, ones, scale, err, res_sq, eps, z = g
    d = xr.shape[1]
    eps_sq = eps * eps
    if z <= 0:
        for j in range(j0, j1):
            status[j - j0] = IN if _sq_dist(x[i], x[j]) <= eps_sq else OUT
        return j1 - j0
    v = xr[i] - cr[c]
    vv = np.float32(0)
    for t in range(d):
        vv += v[t] * v[t]
    buf = np.empty((4, d // 64), np.uint64)
    lo, step, total = quantize_query(v, 4, buf)
    noise = np.float32(2 * z / np.sqrt(d - 1))
    rounding = np.float32(step * step / 12 * d * (d - 1))
    for j in range(j0, j1):
        est = vv + res_sq[j] - 2 * scale[j] * code_dot(planes[j], ones[j], buf, lo, step, total, d)
        width = noise * np.sqrt(err[j] * err[j] * vv + scale[j] * scale[j] * rounding)
        if j == i or est + width <= eps_sq:
            status[j - j0] = IN
        elif est - width > eps_sq:
            status[j - j0] = OUT
        else:
            status[j - j0] = UNSURE
    return 0


@njit(fastmath=True, cache=True)
def _reachable(i, c, g):
    x, xr, cr, radius, starts, cluster, planes, ones, scale, err, res_sq, eps, z = g
    return starts[c] < starts[c + 1] and np.sqrt(_sq_dist(xr[i], cr[c])) <= (radius[c] + eps) * np.float32(1.0001)


@njit(cache=True)
def _is_core(i, g, min_samples, near):
    """For non-core points, near[:count] ends up holding every neighbor."""
    x, starts, cluster, eps = g[0], g[4], g[5], g[11]
    unsure = np.empty(x.shape[0], np.int32)
    status = np.empty(np.diff(starts).max(), np.uint8)
    found, m, exact = 0, 0, 0
    for step in range(len(starts)):
        c = cluster[i] if step == 0 else step - 1
        if (step and c == cluster[i]) or not _reachable(i, c, g):
            continue
        exact += _classify(i, c, starts[c], starts[c + 1], g, status)
        for j in range(starts[c], starts[c + 1]):
            s = status[j - starts[c]]
            if s == IN:
                near[found] = j
                found += 1
                if found == min_samples:
                    return found, exact
            elif s == UNSURE:
                unsure[m] = j
                m += 1
    for t in range(m):
        exact += 1
        if _sq_dist(x[i], x[unsure[t]]) <= eps * eps:
            near[found] = unsure[t]
            found += 1
            if found == min_samples:
                break
    return found, exact


@njit(parallel=True, cache=True)
def _cores(g, min_samples):
    n = g[0].shape[0]
    stats = np.empty((n, 2), np.int64)
    near = np.empty((n, min_samples), np.int32)
    for i in prange(n):
        stats[i] = _is_core(i, g, min_samples, near[i])
    return stats[:, 0], near, stats[:, 1].sum()


@njit(cache=True)
def _find(parent, i):
    while parent[i] != i:
        parent[i] = parent[parent[i]]
        i = parent[i]
    return i


@njit(cache=True)
def _links(i, begin, g, core, root, out):
    """Core points j in [begin, i) that may connect to i and are not yet in its component."""
    starts = g[4]
    status = np.empty(np.diff(starts).max(), np.uint8)
    m, exact = 0, 0
    for c in range(len(starts) - 1):
        j0, j1 = max(starts[c], begin), min(starts[c + 1], i)
        if j0 >= j1 or not _reachable(i, c, g):
            continue
        exact += _classify(i, c, j0, j1, g, status)
        for j in range(j0, j1):
            s = status[j - j0]
            if s != OUT and core[j] and root[j] != root[i]:
                if m == out.shape[0]:
                    return m, j, exact
                out[m] = j if s == IN else -j - 1
                m += 1
    return m, i, exact


@njit(parallel=True, cache=True)
def _link_block(rows, begin, g, core, root, out, stats):
    for r in prange(rows.shape[0]):
        stats[r] = _links(rows[r], begin[r], g, core, root, out[r])


@njit(cache=True)
def _roots(parent):
    # Parents always precede children, so one forward pass is enough.
    root = parent.copy()
    for i in range(root.shape[0]):
        root[i] = root[root[i]]
    return root


@njit(cache=True)
def _merge(rows, out, stats, parent, x, eps):
    exact = 0
    for sure in (True, False):
        for r in range(rows.shape[0]):
            for t in range(stats[r, 0]):
                j = out[r, t]
                if (j >= 0) != sure:
                    continue
                j = j if sure else -j - 1
                a, b = _find(parent, rows[r]), _find(parent, j)
                if a == b:
                    continue
                if not sure:
                    exact += 1
                    if _sq_dist(x[rows[r]], x[j]) > eps * eps:
                        continue
                parent[max(a, b)] = min(a, b)
    return exact


@njit(cache=True)
def _attach(root, core, count, near):
    """Give each non-core point the component of a core neighbor, or -1."""
    for i in range(root.shape[0]):
        if core[i]:
            continue
        root[i] = -1
        for j in near[i, : count[i]]:
            if core[j]:
                root[i] = root[j]
                break


@dataclass
class Clustering:
    labels: np.ndarray  # -1 marks noise
    core: np.ndarray
    exact: int  # full-precision distances computed


def dbscan(x, eps, min_samples=5, z=4.0, nlist=64, seed=0):
    """Euclidean DBSCAN that computes an exact distance only when a RaBitQ interval straddles eps
    and the answer can still change the clustering.

    z is the interval half-width in standard deviations; z=0 turns the codes off (exact baseline).
    """
    x = np.asarray(x, np.float32)
    n = len(x)
    centroids = kmeans(x, min(nlist, n), seed=seed)
    a = assign(x, centroids, 1)[:, 0]
    order = np.argsort(a, kind="stable")
    x, a = x[order], a[order]
    starts = np.concatenate([[0], np.cumsum(np.bincount(a, minlength=len(centroids)))])
    r = x - centroids[a]
    res_sq = (r * r).sum(1)
    radius = np.zeros(len(centroids), np.float32)
    np.maximum.at(radius, a, np.sqrt(res_sq))
    rq = RaBitQ(x.shape[1], seed=seed)
    c = rq.encode(r)
    g = (x, rq.rotate(x), rq.rotate(centroids), radius, starts, a, c.planes, c.ones, c.scale, c.err, res_sq,
         np.float32(eps), np.float32(z))

    count, near, exact = _cores(g, min_samples)
    core = count >= min_samples
    parent = np.arange(n)
    todo, todo_begin = np.flatnonzero(core), np.zeros(core.sum(), np.int64)
    out = np.empty((256, CAP), np.int64)
    while len(todo):
        rows, begin = todo[:256], todo_begin[:256]
        stats = np.zeros((len(rows), 3), np.int64)
        _link_block(rows, begin, g, core, _roots(parent), out, stats)
        exact += stats[:, 2].sum() + _merge(rows, out, stats, parent, x, np.float32(eps))
        again = stats[:, 1] < rows
        todo = np.concatenate([rows[again], todo[256:]])
        todo_begin = np.concatenate([stats[again, 1], todo_begin[256:]])

    root = _roots(parent)
    _attach(root, core, count, near)
    labels = np.full(n, -1)
    keep = root >= 0
    labels[order[keep]] = np.unique(root[keep], return_inverse=True)[1]
    is_core = np.empty(n, bool)
    is_core[order] = core
    return Clustering(labels, is_core, int(exact))
