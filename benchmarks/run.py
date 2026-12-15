import argparse
import time

import numpy as np
from data import SETS, load, load_colbert

from ebbrbq import Index, MaxSim, dbscan
from ebbrbq.index import kmeans


def recall(truth, ids):
    return np.mean([len(set(a) & set(b)) / len(a) for a, b in zip(truth, ids)])


def search():
    print("| dataset | variant | bytes/vector | recall@10 | full vectors read |\n|---|---|---|---|---|")
    for name in SETS:
        x, learn, q, metric = load(name)
        dim, nprobe = x.shape[1], 128 if name == "coco" else 32
        s = q @ x.T if metric == "ip" else 2 * q @ x.T - (x**2).sum(1)
        truth = np.argpartition(-s, 10, 1)[:, :10]
        centroids = kmeans(x, 256)
        longer = -(-dim // 64) * 64 + 128
        variants = {
            "RaBitQ": {},
            "query mean": dict(anchor="mean"),
            "query per cluster": dict(anchor="cluster"),
            "per cluster + longer code": dict(anchor="cluster", code_dim=longer),
            "per cluster + sketch": dict(anchor="cluster", sketch=16),
        }
        for label, kw in variants.items():
            index = Index(dim, 256, metric, **kw).fit(x, learn, centroids=centroids)
            runs = [(label, index.search(q, nprobe=nprobe), index.bytes_per_vector())]
            if label == "query per cluster":
                index.refine(learn, 0.1, nprobe=nprobe)
                runs.append(("per cluster + 10% refined", index.search(q, nprobe=nprobe), index.bytes_per_vector()))
                rows = np.random.default_rng(0).permutation(len(x))[: len(x) // 10]
                index.refine(chosen=rows)
                runs.append(("per cluster + 10% random", index.search(q, nprobe=nprobe), index.bytes_per_vector()))
            for tag, r, size in runs:
                print(f"| {name} | {tag} | {size:.0f} | {recall(truth, r.ids):.3f} | {r.exact.mean():.0f} |", flush=True)


def cluster(n=30_000):
    from sklearn.cluster import DBSCAN
    from sklearn.metrics import adjusted_rand_score

    dbscan(np.random.default_rng(0).random((500, 64)), 0.5)
    print("| dataset | eps | exact distances | seconds | sklearn seconds | same core/noise | ARI |\n" + "|---" * 7 + "|")
    for name in ("agnews", "coco", "laion"):
        x = load(name)[0][:n]
        d = np.sqrt(np.maximum(0, (x[:500] ** 2).sum(1)[:, None] + (x**2).sum(1) - 2 * x[:500] @ x.T))
        for quantile in (0.1, 0.3, 0.5):
            eps = np.quantile(np.sort(d, 1)[:, 10], quantile)
            t0 = time.perf_counter()
            ours = dbscan(x, eps, 10)
            t1 = time.perf_counter()
            ref = DBSCAN(eps=eps, min_samples=10, algorithm="brute", n_jobs=-1).fit(x)
            t2 = time.perf_counter()
            core = np.zeros(n, bool)
            core[ref.core_sample_indices_] = True
            same = (core == ours.core).all() and ((ours.labels < 0) == (ref.labels_ < 0)).all()
            ari = adjusted_rand_score(ref.labels_[core], ours.labels[core])
            print(f"| {name} | {eps:.3f} | {ours.exact / 1e6:.2f}M of {n * n / 1e6:.0f}M | {t1 - t0:.1f} "
                  f"| {t2 - t1:.1f} | {same} | {ari:.4f} |", flush=True)


def maxsim(n_queries=100):
    tokens, offsets, queries = load_colbert()
    learn, q = queries[500:], queries[:n_queries]
    truth = None
    print("| center | stopping rule | recall@10 | documents scored exactly |\n|---|---|---|---|")
    for center, train in (("data mean", None), ("query mean", learn)):
        index = MaxSim(tokens.shape[1]).fit(tokens, offsets, train)
        truth = index.search(q, rerank=-1).ids if truth is None else truth
        for label, kw in {"safe bound, z=2": dict(bound="safe", z=2), "joint bound, z=2": dict(z=2),
                          "joint bound, z=1": dict(z=1), "fixed 50": dict(rerank=50)}.items():
            r = index.search(q, **kw)
            print(f"| {center} | {label} | {recall(truth, r.ids):.4f} | {r.exact.mean():.0f} of {len(offsets) - 1} |",
                  flush=True)


if __name__ == "__main__":
    jobs = {"search": search, "cluster": cluster, "maxsim": maxsim}
    p = argparse.ArgumentParser()
    p.add_argument("job", choices=jobs)
    jobs[p.parse_args().job]()
