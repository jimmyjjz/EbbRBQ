from dataclasses import dataclass

import numpy as np
from numba import njit, prange

from .core import RaBitQ, code_dot, quantize_query


@njit(fastmath=True, cache=True)
def _exact(q, tokens):
    total = np.float32(0)
    for i in range(q.shape[0]):
        best = np.float32(-np.inf)
        for j in range(tokens.shape[0]):
            s = np.float32(0)
            for t in range(q.shape[1]):
                s += q[i, t] * tokens[j, t]
            best = max(best, s)
        total += best
    return total


@njit(fastmath=True, cache=True)
def _score(q, qr, shift, tokens, offsets, planes, ones, scale, err, const, z, safe, query_bits):
    """Estimated score and upper bound for every document."""
    nt, d = qr.shape
    n = offsets.shape[0] - 1
    bits = np.empty((nt, query_bits, d // 64), np.uint64)
    info = np.empty((nt, 3), np.float32)
    for i in range(nt):
        info[i, 0], info[i, 1], total = quantize_query(qr[i], query_bits, bits[i])
        info[i, 2] = total
    gram = (qr @ qr.T) / np.float32(d - 1)
    code_sq = 1.0 if planes.shape[1] == 1 else ((1 << planes.shape[1]) - 1) ** 2 / 3
    rounding = info[:, 1] ** 2 / 12 * np.float32(d * code_sq)
    est = np.empty(n, np.float32)
    upper = np.empty(n, np.float32)
    pick = np.empty(nt, np.int64)
    for doc in range(n):
        total, bound = np.float32(0), np.float32(0)
        for i in range(nt):
            best, best_up = np.float32(-np.inf), np.float32(-np.inf)
            for j in range(offsets[doc], offsets[doc + 1]):
                s = const[j] + scale[j] * code_dot(planes[j], ones[j], bits[i], info[i, 0], info[i, 1], info[i, 2], d)
                if s > best:
                    best = s
                    pick[i] = j
                if safe:
                    w = z * np.sqrt(err[j] * err[j] * gram[i, i] + scale[j] * scale[j] * rounding[i])
                    best_up = max(best_up, s + w)
            total += best + shift[i]
            bound += best_up + shift[i]
        if not safe:
            # Query tokens matched to the same document token share its error, so their covariances add.
            var = np.float32(0)
            for i in range(nt):
                e = err[pick[i]]
                var += scale[pick[i]] ** 2 * rounding[i]
                for k in range(nt):
                    if pick[k] == pick[i]:
                        var += e * e * gram[i, k]
            bound = total + z * np.sqrt(max(var, np.float32(0)))
        est[doc], upper[doc] = total, bound
    return est, upper


@njit(parallel=True, cache=True)
def _search(q, qr, shift, tokens, offsets, planes, ones, scale, err, const, k, z, safe, rerank, query_bits):
    nq = q.shape[0]
    ids = np.empty((nq, k), np.int64)
    scores = np.empty((nq, k), np.float32)
    exact = np.empty(nq, np.int64)
    for i in prange(nq):
        if rerank < 0:
            upper = np.full(offsets.shape[0] - 1, np.float32(np.inf))
        else:
            est, upper = _score(q[i], qr[i], shift[i], tokens, offsets, planes, ones, scale, err, const, z, safe,
                                query_bits)
            if rerank:
                upper = est
        best = np.full(k, np.float32(-np.inf))
        best_i = np.full(k, -1)
        m = 0
        for doc in np.argsort(-upper):
            if (rerank > 0 and m == rerank) or (rerank == 0 and upper[doc] < best[-1]):
                break
            s = _exact(q[i], tokens[offsets[doc] : offsets[doc + 1]])
            m += 1
            if s > best[-1]:
                p = k - 1
                while p > 0 and best[p - 1] < s:
                    best[p], best_i[p] = best[p - 1], best_i[p - 1]
                    p -= 1
                best[p], best_i[p] = s, doc
        ids[i], scores[i], exact[i] = best_i, best, m
    return ids, scores, exact


@dataclass
class DocResult:
    ids: np.ndarray
    scores: np.ndarray
    exact: np.ndarray  # documents scored at full precision, per query


class MaxSim:
    """Late-interaction (ColBERT-style) top-k: score(q, doc) = sum over query tokens of the best doc-token match."""

    def __init__(self, dim, bits=1, seed=0):
        self.rq = RaBitQ(dim, bits, seed=seed)
        self.query_bits = 4 if bits == 1 else 8

    def fit(self, tokens, offsets, queries=None):
        """offsets[i]:offsets[i+1] are the tokens of document i. Training queries, if given, set the query center."""
        if (np.diff(offsets) <= 0).any():
            raise ValueError("every document needs at least one token")
        self.tokens, self.offsets = np.ascontiguousarray(tokens, np.float32), np.asarray(offsets, np.int64)
        self.center = self.tokens.mean(0)
        dim = self.tokens.shape[1]
        self.anchor = self.center if queries is None else np.asarray(queries, np.float32).reshape(-1, dim).mean(0)
        r = self.tokens - self.center
        self.const = r @ self.anchor
        self.codes = self.rq.encode(r)
        return self

    def search(self, q, k=10, z=3.0, bound="joint", rerank=0):
        """q: (n, tokens, dim). Documents are scored exactly in order of their upper bound until none can enter the top k.

        bound="safe" bounds every token match separately; "joint" bounds the error of the summed score.
        rerank=R scores the R best estimates instead; rerank=-1 scores everything (exact baseline).
        """
        if bound not in ("safe", "joint"):
            raise ValueError("bound must be 'safe' or 'joint'")
        q = np.ascontiguousarray(q, np.float32)
        n, t, dim = q.shape
        qr = self.rq.rotate(q.reshape(-1, dim) - self.anchor).reshape(n, t, -1)
        c = self.codes
        return DocResult(*_search(q, qr, q @ self.center, self.tokens, self.offsets, c.planes, c.ones, c.scale, c.err,
                                  self.const, min(k, len(self.offsets) - 1), np.float32(z), bound == "safe", rerank,
                                  self.query_bits))
