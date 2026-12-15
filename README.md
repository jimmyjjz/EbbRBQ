# EbbRBQ

Anchor RaBitQ near your queries, and the error ebbs.

Four extensions to [RaBitQ](https://arxiv.org/abs/2405.12497) vector quantization, in Python and Numba.
An independent research prototype, not affiliated with the RaBitQ authors.

| Extension | Idea |
|---|---|
| Query centering | Center each IVF cluster on the training queries that probe it, not on its centroid. No extra storage. |
| Error sketch | Store each code's error along the top query directions, one byte per direction. |
| Selective refinement | Give 4-bit codes only to the vectors that training queries fetch most often. |
| Bounds beyond search | Use RaBitQ's error bounds to skip exact work in DBSCAN and ColBERT-style MaxSim. |

## Usage

```
pip install -e .[dev]
```

```python
from ebbrbq import Index, MaxSim, dbscan

index = Index(dim=768, nlist=256, metric="ip", anchor="cluster", sketch=16).fit(x, training_queries)
index.refine(training_queries, fraction=0.1)
result = index.search(queries, k=10, nprobe=32)   # result.ids, result.scores, result.exact

clusters = dbscan(x, eps=0.3, min_samples=10)     # clusters.labels

docs = MaxSim(dim=128).fit(tokens, offsets, training_queries)
result = docs.search(queries, k=10)               # queries: (n, tokens, dim)
```

## Results

First 100k vectors of each [VIBE](https://huggingface.co/datasets/vector-index-bench/vibe) dataset, 10k training
queries, 1,000 separate test queries, 256 clusters, 32 probed (128 for coco).

**Search: full-precision vectors read per query** (bytes per vector in brackets)

| Dataset | RaBitQ | One query mean | Per cluster | + 10% refined | + longer code | + sketch |
|---|---|---|---|---|---|---|
| coco (text to image) | 3051 (108) | 504 (108) | 418 (108) | 328 (147) | 356 (124) | 309 (124) |
| laion (text to image) | 935 (76) | 340 (76) | 319 (76) | 247 (102) | 260 (92) | 255 (92) |
| yandex (text to image) | 527 (44) | 454 (44) | 374 (44) | 293 (58) | 260 (60) | 220 (60) |
| llama (attention) | 8349 (28) | 455 (28) | 415 (28) | 107 (35) | 240 (44) | 191 (44) |
| agnews (queries resemble data) | 91 (140) | 97 (140) | 92 (140) | 84 (192) | 89 (156) | 87 (156) |

Recall@10 stays within 0.01 across the variants of each dataset. The largest drop from an addition is on yandex, where
the sketch lowers it from 0.953 to 0.949.

- Centering does most of the work, and a single global query mean gets most of that.
- It helps only when queries are distributed differently from the data.
- The sketch reads fewer vectors than a longer code of equal size, but on laion the gap is negligible.
- Refinement is a clear win only on llama, where a few vectors are fetched constantly.

**DBSCAN**, 30k points: core points, noise and clusters matched scikit-learn in all 9 settings, with at most 0.73M
exact distances out of 900M pairs. Running time was about the same as scikit-learn's brute force.

**MaxSim**, 8,000 documents, 100 queries, recall@10 of 1.0: the joint bound (z=2) scored 137 documents exactly,
against 1,022 for the safe bound. With centering on the data mean instead of the query mean, it was 272.

## Limitations

- Reads of full vectors drop, but this is not tuned for speed. The scan kernel is slower than it should be, and MaxSim
  is no faster than exact scoring when everything is in memory.
- The sketch's error bound is slightly too tight when `dim` is not a multiple of 64, which explains the yandex recall
  dip. Raise `eps` to compensate.
- Not compared with MRQ, SAQ or the official RaBitQ library.
- Error bounds are statistical, so results are exact only with high probability.

## Reproduce

```
python benchmarks/run.py search    # or: cluster, maxsim
pytest
```

The first run downloads about 1.4 GB of dataset slices into `data/`, which git ignores.

## License

MIT. The datasets have their own terms and are not included.
