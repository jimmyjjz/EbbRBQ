import io
import sys
import urllib.request
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent / "data"
VIBE = "https://huggingface.co/datasets/vector-index-bench/vibe/resolve/main/"


class RangeFile(io.RawIOBase):
    """Read-only seekable view of a remote file, so only the needed slices are downloaded."""

    def __init__(self, url, block=1 << 22):
        self.block, self.pos, self.cache = block, 0, {}
        with urllib.request.urlopen(urllib.request.Request(url, method="HEAD")) as r:
            self.url, self.size = r.url, int(r.headers["Content-Length"])

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=0):
        self.pos = offset + (0, self.pos, self.size)[whence]
        return self.pos

    def _get(self, start, stop):
        req = urllib.request.Request(self.url, headers={"Range": f"bytes={start}-{stop - 1}"})
        with urllib.request.urlopen(req) as r:
            return r.read()

    def _block(self, b):
        if b not in self.cache:
            if len(self.cache) > 16:
                self.cache.pop(next(iter(self.cache)))
            self.cache[b] = self._get(b * self.block, min((b + 1) * self.block, self.size))
        return self.cache[b]

    def readinto(self, buf):
        # h5py does not retry short reads, so always fill buf completely.
        n = min(len(buf), self.size - self.pos)
        if n >= self.block:
            data = self._get(self.pos, self.pos + n)
        else:
            first = self.pos // self.block
            last = (self.pos + max(n, 1) - 1) // self.block
            data = b"".join(self._block(b) for b in range(first, last + 1))[self.pos - first * self.block :][:n]
        if len(data) != n:
            raise OSError(f"short read: {len(data)} of {n} bytes")
        buf[:n] = data
        self.pos += n
        return n


def open_vibe(name):
    import h5py

    return h5py.File(RangeFile(VIBE + name + ".hdf5"), "r")


SETS = {
    "coco": ("coco-nomic-768-normalized", "ip"),
    "laion": ("laion-clip-512-normalized", "ip"),
    "yandex": ("yandex-200-cosine", "ip"),
    "llama": ("llama-128-ip", "ip"),
    "agnews": ("agnews-mxbai-1024-euclidean", "l2"),
}


def unit(x):
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def load(name, n=100_000, n_learn=10_000):
    """Returns base, training queries, test queries, metric."""
    key, metric = SETS[name]
    path = ROOT / f"{name}-{n}-{n_learn}.npz"
    if not path.exists():
        ROOT.mkdir(exist_ok=True)
        print(f"downloading slice of {key}", file=sys.stderr)
        f = open_vibe(key)
        base, test = f["train"][:n], f["test"][:]
        learn = f["learn"][:n_learn] if "learn" in f else f["train"][n : n + n_learn]
        assert all(np.abs(a).sum(1).all() for a in (base, learn, test))
        np.savez(path, base=base, learn=learn, test=test)
    d = np.load(path)
    out = [d[k].astype(np.float32) for k in ("base", "learn", "test")]
    if "cosine" in key:
        out = [unit(x) for x in out]
    return (*out, metric)


def load_colbert(n_docs=8_000):
    """Returns token matrix, document offsets, queries of shape (n, 32, dim)."""
    path = ROOT / f"colbert-{n_docs}.npz"
    if not path.exists():
        ROOT.mkdir(exist_ok=True)
        print("downloading slice of cqadupstack-colbert", file=sys.stderr)
        f = open_vibe("cqadupstack-colbert-128-chamfer")
        counts, qc = f["train_counts"][:n_docs], f["test_counts"][:]
        assert (qc == 32).all()
        tokens, queries = f["train"][: counts.sum()], f["test"][:]
        assert np.abs(tokens).sum(1).all() and np.abs(queries).sum(1).all()
        np.savez(path, tokens=tokens, counts=counts, queries=queries)
    d = np.load(path)
    offsets = np.concatenate([[0], np.cumsum(d["counts"])])
    return d["tokens"].astype(np.float32), offsets, d["queries"].astype(np.float32).reshape(-1, 32, 128)


if __name__ == "__main__":
    for name in SETS:
        print(name, *(getattr(x, "shape", x) for x in load(name)))
    t, o, q = load_colbert()
    print("colbert", t.shape, len(o) - 1, q.shape)
