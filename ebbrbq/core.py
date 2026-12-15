from dataclasses import dataclass

import numpy as np
from numba import njit, prange, types
from numba.extending import intrinsic


@intrinsic
def popcount(typingctx, x):
    def gen(context, builder, sig, args):
        return builder.ctpop(args[0])

    return types.uint64(types.uint64), gen


@njit(fastmath=True, cache=True)
def quantize_query(v, bits, planes):
    """Scalar-quantize v into bit planes. Returns (low, step, sum of codes)."""
    levels = (1 << bits) - 1
    lo, hi = v[0], v[0]
    for x in v:
        lo, hi = min(lo, x), max(hi, x)
    step = (hi - lo) / levels if hi > lo else np.float32(1.0)
    planes[:] = 0
    total = 0
    for i in range(v.shape[0]):
        u = min(levels, int((v[i] - lo) / step + np.float32(0.5)))
        total += u
        for b in range(bits):
            planes[b, i >> 6] |= np.uint64((u >> b) & 1) << np.uint64(i & 63)
    return lo, step, total


@njit(fastmath=True, cache=True)
def code_dot(code, ones, planes, lo, step, total, dim):
    """<2u - (2^B - 1), v> for a B-bit code u stored as planes, v the quantized query."""
    acc = 0
    for b in range(code.shape[0]):
        for p in range(planes.shape[0]):
            c = np.uint64(0)
            for w in range(code.shape[1]):
                c += popcount(code[b, w] & planes[p, w])
            acc += int(c) << (b + p)
    m = (1 << code.shape[0]) - 1
    return 2 * (step * acc + lo * ones) - m * (step * total + lo * dim)


@njit(parallel=True, fastmath=True, cache=True)
def _encode(x, bits):
    """x is rotated. Returns bit planes, sum of codes, and s such that s * code ~ x with <x - s*code, x> = 0."""
    n, d = x.shape
    planes = np.zeros((n, bits, d // 64), np.uint64)
    ones = np.empty(n, np.int32)
    scale = np.empty(n, np.float32)
    top = (1 << bits) - 1
    half = 1 << (bits - 1)
    for i in prange(n):
        biggest = np.float32(1e-30)
        for j in range(d):
            biggest = max(biggest, abs(x[i, j]))
        best, best_t = -1.0, 1.0
        trials = 1 if bits == 1 else 48
        for t in range(trials):
            f = half * (0.3 + 0.7 * (t + 1) / trials) / biggest
            xy, yy = 0.0, 0.0
            for j in range(d):
                a = abs(x[i, j])
                y = 2 * min(half - 1, int(a * f)) + 1
                xy += a * y
                yy += y * y
            if xy * xy / yy > best:
                best, best_t = xy * xy / yy, f
        xx, xy, total = 0.0, 0.0, 0
        for j in range(d):
            a = min(half - 1, int(abs(x[i, j]) * best_t))
            u = half + a if x[i, j] >= 0 else half - 1 - a
            total += u
            xx += x[i, j] * x[i, j]
            xy += x[i, j] * (2 * u - top)
            for b in range(bits):
                planes[i, b, j >> 6] |= np.uint64((u >> b) & 1) << np.uint64(j & 63)
        ones[i] = total
        scale[i] = xx / xy if xy > 0 else 0.0
    return planes, ones, scale


@njit(parallel=True, cache=True)
def _unpack(planes, scale, d):
    n, bits, _ = planes.shape
    out = np.empty((n, d), np.float32)
    top = (1 << bits) - 1
    for i in prange(n):
        for j in range(d):
            u = 0
            for b in range(bits):
                u |= int((planes[i, b, j >> 6] >> np.uint64(j & 63)) & np.uint64(1)) << b
            out[i, j] = scale[i] * (2 * u - top)
    return out


@dataclass
class Codes:
    planes: np.ndarray
    ones: np.ndarray
    scale: np.ndarray
    err: np.ndarray  # norm of the part of x the code (and sketch) does not explain


class RaBitQ:
    """Randomized quantizer. Dimensions are padded to code_dim (a multiple of 64) before rotation."""

    def __init__(self, dim, bits=1, code_dim=None, seed=0):
        self.dim, self.bits = dim, bits
        self.code_dim = -(-(code_dim or dim) // 64) * 64
        if self.code_dim < dim:
            raise ValueError("code_dim must be at least dim")
        g = np.random.default_rng(seed).standard_normal((self.code_dim, self.code_dim))
        self.rotation = np.linalg.qr(g)[0][:dim].astype(np.float32)

    def rotate(self, x):
        return np.ascontiguousarray(np.asarray(x, np.float32) @ self.rotation)

    def encode(self, x):
        r = self.rotate(x)
        planes, ones, scale = _encode(r, self.bits)
        err = np.linalg.norm(r - _unpack(planes, scale, self.code_dim), axis=1)
        return Codes(planes, ones, scale, err)

    def decode(self, codes):
        return _unpack(codes.planes, codes.scale, self.code_dim) @ self.rotation.T


@njit(parallel=True, fastmath=True, cache=True)
def _dots(planes, ones, scale, q, bits):
    out = np.empty((q.shape[0], planes.shape[0]), np.float32)
    d = q.shape[1]
    for i in prange(q.shape[0]):
        buf = np.empty((bits, d // 64), np.uint64)
        lo, step, total = quantize_query(q[i], bits, buf)
        for j in range(planes.shape[0]):
            out[i, j] = scale[j] * code_dot(planes[j], ones[j], buf, lo, step, total, d)
    return out


def estimate_dots(rq, codes, q, query_bits=None):
    """Estimated inner products between rows of q and the encoded vectors."""
    query_bits = query_bits or (4 if rq.bits == 1 else 8)
    return _dots(codes.planes, codes.ones, codes.scale, rq.rotate(q), query_bits)
