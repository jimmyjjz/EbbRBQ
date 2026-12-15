import numpy as np
import pytest
from sklearn.cluster import DBSCAN

from ebbrbq import Index, MaxSim, RaBitQ, dbscan, estimate_dots


def unit(x):
    return (x / np.linalg.norm(x, axis=-1, keepdims=True)).astype(np.float32)


@pytest.fixture(scope="module")
def shifted():
    """Queries share a strong offset that the data does not have."""
    rng = np.random.default_rng(0)
    x = unit(rng.standard_normal((5000, 128)))
    q = unit(rng.standard_normal((1200, 128)) + 1.5 * rng.standard_normal(128))
    return x, q[:1000], q[1000:]


def recall(truth, ids):
    return np.mean([len(set(a) & set(b)) / len(a) for a, b in zip(truth, ids)])


@pytest.mark.parametrize("bits,limit", [(1, 0.08), (4, 0.015)])
def test_estimates_are_unbiased(bits, limit):
    rng = np.random.default_rng(1)
    x, q = unit(rng.standard_normal((2000, 128))), unit(rng.standard_normal((50, 128)))
    rq = RaBitQ(128, bits)
    error = estimate_dots(rq, rq.encode(x), q) - q @ x.T
    assert abs(error.mean()) < 0.002
    assert error.std() < limit


@pytest.mark.parametrize("metric", ["l2", "ip"])
@pytest.mark.parametrize("kw", [{}, {"anchor": "mean"}, {"anchor": "cluster", "sketch": 16}])
def test_search_matches_brute_force(shifted, metric, kw):
    x, learn, q = shifted
    s = q @ x.T if metric == "ip" else -((q[:, None] - x[None]) ** 2).sum(-1)
    truth = np.argsort(-s, 1)[:, :10]
    result = Index(128, 16, metric, **kw).fit(x, learn).search(q, nprobe=16, eps=4.0)
    assert recall(truth, result.ids) > 0.995
    best = np.take_along_axis(s, truth, 1)
    np.testing.assert_allclose(result.scores if metric == "ip" else -result.scores, best, atol=1e-3)


def test_query_centering_reads_fewer_vectors(shifted):
    x, learn, q = shifted
    reads = [Index(128, 16, "ip", anchor=a).fit(x, learn).search(q).exact.mean() for a in ("centroid", "cluster")]
    assert reads[1] < reads[0]


def test_refine_reads_fewer_vectors(shifted):
    x, learn, q = shifted
    index = Index(128, 16, "ip").fit(x)
    before = index.search(q)
    after = index.refine(learn, 0.2).search(q)
    assert after.exact.mean() < before.exact.mean()
    assert recall(before.ids, after.ids) > 0.99


def test_dbscan_matches_sklearn():
    rng = np.random.default_rng(2)
    x = np.concatenate([c + rng.standard_normal((300, 64)) * 0.1 for c in rng.standard_normal((5, 64))]
                       + [rng.standard_normal((200, 64))]).astype(np.float32)
    ours, ref = dbscan(x, 1.1, 10), DBSCAN(eps=1.1, min_samples=10).fit(x)
    core = np.zeros(len(x), bool)
    core[ref.core_sample_indices_] = True
    assert (ours.core == core).all()
    assert ((ours.labels < 0) == (ref.labels_ < 0)).all()
    pairs = set(zip(ours.labels[core], ref.labels_[core]))
    assert len(pairs) == len(set(ref.labels_[core])) == len(set(ours.labels[core])) >= 5


@pytest.mark.parametrize("bound", ["safe", "joint"])
def test_maxsim_matches_exact(bound):
    rng = np.random.default_rng(3)
    counts = rng.integers(5, 30, 300)
    tokens, q = unit(rng.standard_normal((counts.sum(), 128))), unit(rng.standard_normal((20, 8, 128)))
    index = MaxSim(128).fit(tokens, np.concatenate([[0], np.cumsum(counts)]))
    result = index.search(q, z=4.0, bound=bound)
    assert recall(index.search(q, rerank=-1).ids, result.ids) > 0.99


def test_bad_arguments():
    with pytest.raises(ValueError):
        Index(64, metric="cosine")
    with pytest.raises(ValueError):
        Index(64, anchor="cluster").fit(np.zeros((300, 64)))
    with pytest.raises(ValueError):
        RaBitQ(128, code_dim=64)
