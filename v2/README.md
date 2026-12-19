# v2 pipeline: BM25 + dense bi-encoder + ModernBERT cross-encoder, with assignment-aware post-processing

> **This file describes the first version of the v2 pipeline.** The submitted system is described in
> [REPRODUCE.md](../REPRODUCE.md), section F. One thing below is no longer done: train products are NOT dropped
> (about half of the test answers are train products); their train reviews are used as a feature instead.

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

## Reranker experiments (design doc "아이디어 1": Alex's attention reranker)

`run_attn.sh` runs after `run_all.sh` on the same instance; nothing in the main pipeline changes.

| step | what | GPU |
|---|---|---|
| `STEP=a0` | fused-ranking funnel recall@{10..400} (`FUNNEL` line), union files for the reranker, top-100 candidate files | none |
| `STEP=a1` | control: cross-encoder on top-100 instead of top-50 (ranks 1-50 reuse `*_cross.npz`) | cross ×1 |
| `STEP=a3` | `attn_features.py` (dense_val model tokens, PCA-128) + `attn_rerank.py` (AttentionScorer as a residual on the fused score, listwise CE, 5-fold on the 2k val) + cross on its top-50 | features ~10 min, scorer tens of min |

The reranker trains only on val queries (the dense model saw the 18k split-train queries, so their
candidates are too easy); test is scored by the mean of the 5 fold models. Weights, AdamW state and
RNG are saved per fold and epoch in `v2_outputs/attn_<tag>/`, and a stopped run resumes.

## Running long jobs on SageMaker (terminal only)

Terminal: `bash v2/job.sh NAME python script.py ...` (add `STOP=1` in front to stop the instance when it succeeds).
job.sh also runs `keepalive.py`, which keeps a Jupyter kernel (session `keepalive_job.ipynb`) busy while any
job.sh job runs, so the 60-min idle stop never fires; check for `KEEPALIVE OK` in its output. If it prints
`KEEPALIVE FAILED`, run the same loop in a notebook cell instead:
```
import time, subprocess
while subprocess.run("pgrep -f '[j]ob.sh'", shell=True).returncode == 0:
    time.sleep(60)
print('no job running')
```
