# EbbRBQ

Place RaBitQ near your queries, and the error ebbs.

Four extensions to [RaBitQ](https://arxiv.org/abs/2405.12497) vector quantization, in Python and Numba. Not affiliated with the RaBitQ authors.

- **Query centering:** center each cluster on the queries that probe it. No extra storage.
- **Error sketch:** store each code's error along the top query directions.
- **Selective refinement:** give 4-bit codes to the most-fetched vectors.
- **Bounds beyond search:** skip exact work in DBSCAN and ColBERT-style MaxSim.

## Usage

```
pip install -e .[dev]
```

```python
from ebbrbq import Index, MaxSim, dbscan

index = Index(dim=768, nlist=256, metric="ip", anchor="cluster", sketch=16).fit(x, training_queries)
result = index.search(queries, k=10, nprobe=32)   # result.ids, result.scores

clusters = dbscan(x, eps=0.3, min_samples=10)     # clusters.labels

docs = MaxSim(dim=128).fit(tokens, offsets, training_queries)
result = docs.search(token_queries, k=10)         # token_queries: (n, tokens, dim)
```

## Results

Full vectors read per query, on 100k-vector slices of [VIBE](https://huggingface.co/datasets/vector-index-bench/vibe). Recall@10 stays within 0.01 per dataset.

| Dataset | RaBitQ | + centering | + centering, sketch |
|---|---|---|---|
| coco | 3051 | 418 | 309 |
| laion | 935 | 319 | 255 |
| yandex | 527 | 374 | 220 |
| llama | 8349 | 415 | 191 |
| agnews | 91 | 92 | 87 |

Centering adds no storage; the sketch adds 16 bytes per vector. Both help only when queries are distributed differently from the data (not agnews).

## Limitations

- Fewer reads, but not tuned for speed.
- The sketch's error bound is slightly tight when `dim` is not a multiple of 64. Raise `eps` to compensate.
- Not compared with MRQ, SAQ or the official RaBitQ library.

## Reproduce

```
python benchmarks/run.py search    # or: cluster, maxsim (downloads 1.4 GB)
pytest
```

## License

MIT
