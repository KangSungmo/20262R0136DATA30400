# v2 pipeline: BM25 + dense bi-encoder + ModernBERT cross-encoder, with assignment-aware post-processing

```
reviews ×5 ─┬─ BM25 (bm25s, title×2+store+features+description) ──┐
            └─ fine-tuned ModernBERT bi-encoder (InfoNCE, both directions) ─┤
                                                                            ▼
          candidate union  →  drop the 20k train products  →  z-score fusion
                                                                            ▼
                         top-50 → ModernBERT cross-encoder (existing epoch-2 checkpoint)
                                                                            ▼
               fused score → inverted softmax over all test queries → top-10
```

Why the two post-processing steps matter (validation, 2k held-out queries, BM25 only):

| BM25 variant | R@10 |
|---|---|
| raw, all 50k products | 0.361 |
| + drop train products (pool 32k) | 0.446 |
| + inverted softmax over val+test queries | 0.596 |

* **Drop train products.** The 20k train queries cover 20k distinct products, so a test query's product
  is not among them.
* **Inverted softmax** `s'(q,i) = z(q,i) − a·t·log Σ_q' exp(z(q',i)/t)`: one Sinkhorn column step on the
  query–product bipartite graph. An item that many queries like is a generic "hub" and is pushed down;
  an item one query likes far more than all others is pushed up.

Run everything (SageMaker L4): `bash v2/run_all.sh`. Outputs land in `v2_outputs/`.
Seeds are fixed in `common.set_seed(42)`.
