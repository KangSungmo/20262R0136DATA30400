# DATA304 final project: review -> product matching

Given five reviews of an unknown product, rank the 50,000 catalog products (Recall@10).

Submitted system (`v2/`, Kaggle public 0.90341):

```
5 reviews ─┬─ BM25 ─────────────────────────────────┐
           └─ two fine-tuned ModernBERT-large bi-encoders (BE) ─┤  top 100 -> date-aware cut -> 50 candidates
                                                               ▼
   base ModernBERT cross-encoder (CE) + fusion + seen-review feature + review-date step        ("prior")
                                                               ▼
   large ModernBERT CE over all 50 candidates (reviews read in both orders when they are cut off)
                                                               ▼
   large ModernBERT listwise reranker on the top-20
                                                               ▼
   label-free share matching for products with train reviews + review-time profile step
                                                               ▼
   for products with train reviews: review-metadata match (dates, helpful votes, rating, verified flag, length)
   + ModernBERT-large review-to-review CE (the query's reviews against the product's train reviews) -> top-10
```

* How to reproduce the submitted file, run on a new query file, or retrain: [REPRODUCE.md](REPRODUCE.md) (section F)
* Two-minute CPU check that the code gives the submitted file byte for byte: `bash v2/check_final.sh`
* Weights: GitHub release `v1.0` of this repository, fetched by `bash v2/fetch_final.sh`
* First version of the pipeline and early experiments: [v2/README.md](v2/README.md) and the notebooks in this directory
