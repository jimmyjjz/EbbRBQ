from dataclasses import dataclass

import numpy as np
from numba import get_num_threads, get_thread_id, njit, prange

from .core import RaBitQ, code_dot, quantize_query


def kmeans(x, k, iters=10, seed=0):
    rng = np.random.default_rng(seed)
    sample = x[rng.choice(len(x), min(len(x), 100 * k), replace=False)]
    c = sample[rng.choice(len(sample), k, replace=False)].copy()
    for _ in range(iters):
        a = assign(sample, c, 1)[:, 0]
        n = np.bincount(a, minlength=k)
        order = np.argsort(a, kind="stable")
        starts = np.concatenate([[0], np.cumsum(n)[:-1]])
        full = n > 0
        c[full] = np.add.reduceat(sample[order], starts[full], axis=0) / n[full, None]
        c[~full] = sample[rng.choice(len(sample), (~full).sum())]
    return c


def assign(x, c, m, metric="l2"):
    """Ids of the m best centroids for each row, best first."""
    out = np.empty((len(x), m), np.int64)
    sq = (c * c).sum(1) if metric == "l2" else 0
    for s in range(0, len(x), 8192):
        d = sq - 2 * x[s : s + 8192] @ c.T
        top = np.argpartition(d, m - 1, axis=1)[:, :m]
        out[s : s + 8192] = np.take_along_axis(top, np.argsort(np.take_along_axis(d, top, 1), 1), 1)
    return out


@njit(fastmath=True, cache=True)
def _dot(a, b):
    s = np.float32(0)
    for i in range(a.shape[0]):
        s += a[i] * b[i]
    return s


@njit(cache=True)
def _push(heap_d, heap_i, d, i):
    """Insert into an ascending fixed-size list."""
    j = heap_d.shape[0] - 1
    while j > 0 and heap_d[j - 1] > d:
        heap_d[j], heap_i[j] = heap_d[j - 1], heap_i[j - 1]
        j -= 1
    heap_d[j], heap_i[j] = d, i


@njit(fastmath=True, cache=True)
def _search_one(q, qr, qs, probes, base, starts, w, base_sq, cdots, anchors_r, anchors_s, planes, ones, scale, err,
                const, sketch, sketch_step, slot, r_planes, r_ones, r_scale, r_err, eps, rerank, query_bits, hits,
                ids, dist):
    d = qr.shape[0]
    last = dist.shape[0] - 1
    exact, refined, m = 0, 0, 0
    noise = np.float32(2 * eps / np.sqrt(d - 1))
    fine_sq = ((1 << r_planes.shape[1]) - 1) ** 2 / 3  # mean squared code entry, for query rounding noise
    planes_q = np.empty((query_bits, d // 64), np.uint64)
    fine_q = np.empty((8, d // 64), np.uint64)
    n_cand = 0
    if rerank > 0:
        for c in probes:
            n_cand += starts[c + 1] - starts[c]
    cand_d = np.empty(n_cand, np.float32)
    cand_i = np.empty(n_cand, np.int64)

    for c in probes:
        if starts[c] == starts[c + 1]:
            continue
        v = qr - anchors_r[c]
        s = qs - anchors_s[c]
        vv = _dot(v, v)
        rest = max(vv - _dot(s, s), np.float32(0))
        lo, step, total = quantize_query(v, query_bits, planes_q)
        rounding = np.float32(step * step / 12 * d * (d - 1))
        have_fine = False
        flo, fstep, ftotal, frounding = lo, step, total, rounding
        for j in range(starts[c], starts[c + 1]):
            ip = code_dot(planes[j], ones[j], planes_q, lo, step, total, d)
            if s.shape[0]:
                a = np.float32(0)
                for t in range(s.shape[0]):
                    a += np.float32(sketch[j, t]) * s[t]
                ip += a * sketch_step
            est = const[j] + cdots[c] - 2 * scale[j] * ip
            if rerank > 0:
                cand_d[m], cand_i[m] = est, j
                m += 1
                continue
            width = noise * np.sqrt(err[j] * err[j] * rest + scale[j] * scale[j] * rounding)
            if est - width >= dist[last]:
                continue
            r = slot[j]
            if r >= 0:
                if not have_fine:
                    flo, fstep, ftotal = quantize_query(v, 8, fine_q)
                    frounding = np.float32(fstep * fstep / 12 * d * (d - 1) * fine_sq)
                    have_fine = True
                refined += 1
                ip = r_scale[r] * code_dot(r_planes[r], r_ones[r], fine_q, flo, fstep, ftotal, d)
                width = noise * np.sqrt(r_err[r] * r_err[r] * vv + r_scale[r] * r_scale[r] * frounding)
                if const[j] + cdots[c] - 2 * ip - width >= dist[last]:
                    continue
            exact += 1
            if hits.shape[0]:
                hits[j] += 1
            e = w * base_sq[j] - 2 * _dot(q, base[j])
            if e < dist[last]:
                _push(dist, ids, e, j)

    if rerank > 0:
        r = min(rerank, m)
        picks = np.argpartition(cand_d, r - 1)[:r] if r < m else np.arange(m)
        for p in picks:
            j = cand_i[p]
            e = w * base_sq[j] - 2 * _dot(q, base[j])
            if e < dist[last]:
                _push(dist, ids, e, j)
        exact = r
    return exact, refined


@njit(parallel=True, cache=True)
def _search(q, qr, qs, probes, base, starts, w, base_sq, cdots, anchors_r, anchors_s, planes, ones, scale, err,
            const, sketch, sketch_step, slot, r_planes, r_ones, r_scale, r_err, eps, k, rerank, query_bits, hits):
    nq = q.shape[0]
    ids = np.full((nq, k), -1, np.int64)
    dist = np.full((nq, k), np.inf, np.float32)
    counts = np.zeros((nq, 2), np.int64)
    for i in prange(nq):
        counts[i] = _search_one(
            q[i], qr[i], qs[i], probes[i], base, starts, w, base_sq, cdots[i], anchors_r, anchors_s, planes, ones,
            scale, err, const, sketch, sketch_step, slot, r_planes, r_ones, r_scale, r_err, eps, rerank, query_bits,
            hits[get_thread_id()], ids[i], dist[i])
    return ids, dist, counts[:, 0], counts[:, 1]


@dataclass
class Result:
    ids: np.ndarray
    scores: np.ndarray  # squared L2 distance, or inner product
    exact: np.ndarray  # full-precision vectors read, per query
    refined: np.ndarray  # extra-bit codes read, per query


class Index:
    """IVF + RaBitQ with three optional, query-trained additions.

    sketch:  store the code's error along the top `sketch` query directions (1 byte each).
    anchor:  what queries are centered on: "centroid" (standard), "mean" (the average training query) or
             "cluster" (the average training query that probes each cluster). No extra storage.
    refine:  give extra-bit codes to the vectors training queries fetch most often (see `refine`).
    """

    def __init__(self, dim, nlist=256, metric="l2", sketch=0, anchor="centroid", code_dim=None, seed=0):
        if metric not in ("l2", "ip"):
            raise ValueError("metric must be 'l2' or 'ip'")
        if anchor not in ("centroid", "mean", "cluster"):
            raise ValueError("anchor must be 'centroid', 'mean' or 'cluster'")
        if sketch > dim:
            raise ValueError("sketch must be at most dim")
        self.nlist, self.metric, self.k, self.anchor, self.seed = nlist, metric, sketch, anchor, seed
        self.rq = RaBitQ(dim, 1, code_dim, seed)
        self.w = np.float32(metric == "l2")

    def fit(self, x, queries=None, train_probe=16, directions="query", centroids=None):
        """directions='data' takes the sketch directions from x instead of from the queries."""
        if queries is None and (self.anchor != "centroid" or (self.k and directions == "query")):
            raise ValueError("anchor and sketch need training queries")
        x = np.asarray(x, np.float32)
        self.centroids = kmeans(x, self.nlist, seed=self.seed) if centroids is None else centroids
        a = assign(x, self.centroids, 1)[:, 0]
        self.order = np.argsort(a, kind="stable")
        self.starts = np.concatenate([[0], np.cumsum(np.bincount(a, minlength=self.nlist))])
        self.base, a = x[self.order], a[self.order]
        self.base_sq = (self.base**2).sum(1)
        self.anchors = self.centroids
        if queries is not None:
            queries = np.asarray(queries, np.float32)
            probes = assign(queries, self.centroids, min(train_probe, self.nlist), self.metric)
            if self.anchor == "mean":
                self.anchors = np.tile(queries.mean(0), (self.nlist, 1))
            elif self.anchor == "cluster":
                self.anchors = self._anchors(queries, probes)

        r = self.base - self.centroids[a]
        self.residual_cluster = a
        self.const = self.w * self.base_sq - 2 * np.einsum("ij,ij->i", r, self.anchors[a])
        self.codes = self.rq.encode(r)
        self.directions = np.zeros((x.shape[1], 0), np.float32)
        self.sketch, self.step = np.zeros((len(x), 0), np.int8), np.float32(0)
        if self.k:
            cov = self._second_moment(queries, probes) if directions == "query" else r.T @ r
            self.directions = np.linalg.eigh(cov)[1][:, : -self.k - 1 : -1].astype(np.float32)
            e = r - self.rq.decode(self.codes)
            coef = e @ self.directions / np.maximum(self.codes.scale, 1e-30)[:, None]
            self.step = np.float32(np.abs(coef).max() / 127)
            self.sketch = np.round(coef / self.step).astype(np.int8)
            e -= (self.sketch * (self.step * self.codes.scale[:, None])) @ self.directions.T
            self.codes.err = np.linalg.norm(e, axis=1)
        self.slot = np.full(len(x), -1, np.int32)
        self.extra = RaBitQ(x.shape[1], 1, self.rq.code_dim, self.seed).encode(r[:0])
        return self

    def _anchors(self, q, probes, prior=16):
        """Mean query per cluster, shrunk toward a global linear map of the centroid."""
        flat, qs = probes.ravel(), np.repeat(np.arange(len(q)), probes.shape[1])
        n = np.bincount(flat, minlength=self.nlist)[:, None]
        total = np.zeros_like(self.centroids)
        for s in range(0, len(flat), 65536):
            np.add.at(total, flat[s : s + 65536], q[qs[s : s + 65536]])
        cm, qm = (n * self.centroids).sum(0) / n.sum(), total.sum(0) / n.sum()
        dc = self.centroids - cm
        beta = (dc * (total - n * qm)).sum() / (n * dc * dc).sum()
        return ((total + prior * (qm + beta * dc)) / (n + prior)).astype(np.float32)

    def _second_moment(self, q, probes):
        cov = np.zeros((q.shape[1],) * 2)
        for p in range(probes.shape[1]):
            v = q - self.anchors[probes[:, p]]
            cov += v.T @ v
        return cov

    def query_energy(self, q, nprobe=16):
        """Share of query energy the sketch directions capture. Below about 0.2, use longer codes instead."""
        v = q - self.anchors[assign(q, self.centroids, 1, self.metric)[:, 0]]
        return float(((v @ self.directions) ** 2).sum() / (v**2).sum())

    def refine(self, queries=None, fraction=0.1, bits=4, nprobe=16, k=10, chosen=None):
        """Store `bits`-bit codes for the fraction of vectors that `queries` fetch most often."""
        if chosen is None:
            hits = np.zeros((get_num_threads(), len(self.base)), np.int32)
            self._run(queries, k, nprobe, 1.9, 0, 4, hits)
            chosen = self.order[np.argsort(-hits.sum(0), kind="stable")[: int(fraction * len(self.base))]]
        self.slot[:] = -1
        inverse = np.empty_like(self.order)
        inverse[self.order] = np.arange(len(self.order))
        rows = inverse[chosen]
        self.slot[rows] = np.arange(len(rows))
        rq = RaBitQ(self.base.shape[1], bits, self.rq.code_dim, self.seed)
        self.extra = rq.encode(self.base[rows] - self.centroids[self.residual_cluster[rows]])
        return self

    def bytes_per_vector(self):
        c, e = self.codes, self.extra
        refined = e.planes[0].nbytes + 8 if len(e.err) else 0
        return c.planes[0].nbytes + 12 + self.k + refined * len(e.err) / len(self.base)

    def _run(self, q, k, nprobe, eps, rerank, query_bits, hits=None):
        q = np.ascontiguousarray(q, np.float32)
        c, e = self.codes, self.extra
        if hits is None:
            hits = np.zeros((get_num_threads(), 0), np.int32)
        probes = assign(q, self.centroids, min(nprobe, self.nlist), self.metric)
        return _search(
            q, self.rq.rotate(q), np.ascontiguousarray(q @ self.directions), probes, self.base, self.starts, self.w,
            self.base_sq, -2 * q @ self.centroids.T, self.rq.rotate(self.anchors),
            np.ascontiguousarray(self.anchors @ self.directions), c.planes, c.ones, c.scale, c.err, self.const,
            self.sketch, self.step, self.slot, e.planes, e.ones, e.scale, e.err, eps, k, rerank, query_bits, hits)

    def search(self, q, k=10, nprobe=16, eps=1.9, rerank=0, query_bits=4):
        """rerank=0 rescans whatever the error bound cannot rule out; rerank=R rescans the R best estimates."""
        ids, d, exact, refined = self._run(q, k, nprobe, eps, rerank, query_bits)
        scores = d + (np.asarray(q) ** 2).sum(1)[:, None] if self.metric == "l2" else -d / 2
        return Result(np.where(ids >= 0, self.order[ids], -1), scores, exact, refined)
