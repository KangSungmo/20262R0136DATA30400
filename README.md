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
* First version of the pipeline and early experiments: [v2/README.md](v2/README.md) and the notebooks in
  [phase2_finetuned_rerank/](phase2_finetuned_rerank)

## Repository layout: the three experiment phases of the report

The report (Table 1) tells the work in three experiment phases. Each phase has a folder with a README: what the phase
adds, its rows of Table 1, the scripts it uses and the commands to run it. ("Stage" in this repository always means one of
the ten steps of the submitted pipeline, REPRODUCE.md section F0.)

| Folder | Experiment phase of the report | Kaggle public at the end of the phase |
|---|---|---|
| [phase1_baselines/](phase1_baselines) | Experiment Phase 1: Lexical & zero-shot baselines (BM25, inverted softmax; nothing is trained) | 0.527 |
| [phase2_finetuned_rerank/](phase2_finetuned_rerank) | Experiment Phase 2: Fine-tuned retrieve-and-rerank (bi-encoder, cross-encoder, review dates, listwise reranker) | 0.84751 |
| [phase3_scaleup_seen/](phase3_scaleup_seen) | Experiment Phase 3: Scaling up & exploiting seen products (large models; review metadata and review text of products with train reviews) | 0.90341 (submitted) |

| Other paths | What |
|---|---|
| `v2/` | all code. The three phases share it (data loading, BM25, fusion, cross-encoder scoring), so it is one folder; every phase README lists its own scripts |
| `data304_outputs/` | train / validation split, GPT-4o mini logs and labels, executed notebooks |
| `catalog.json`, `train_gold.json`, `test_queries.json` | the data of the course |
| `REPRODUCE.md`, `requirements.txt` | how to reproduce, environment |
