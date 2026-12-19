# DATA304 final project: review -> product matching

Given five reviews of an unknown product, rank the 50,000 catalog products (Recall@10).

## 🪂🚀 How to reproduce

Pick the row that fits. Each one is **one script**, run from the repository root after `git clone`. 🏎️ and 🏋️ install the
requirements and download what they need by themselves.

| | You want | Run this | Needs | Time |
|---|---|---|---|---|
| ⚡ | **Quick check, no GPU**: the code gives the submitted file byte for byte | `bash reproduce_check.sh` | a CPU and `pip install -r requirements.txt` | 2 min |
| 🏎️ | **Inference only**: released weights -> submission file | `bash reproduce_inference.sh` | one 80 GB GPU (NVIDIA H100), internet | about 3 h |
| 🏋️ | **Training included**: train the models, then the same inference | `nohup bash reproduce_train.sh > train.log 2>&1 &` | one 80 GB GPU (NVIDIA H100), internet | about 10 h |

* **Result** of 🏎️ and 🏋️:
  `v2_outputs/submission_x_mbL5_mbmL5_gate_ceLrtta_w1.0_lwLn_w1.0_time0.30_r2r0.75d50_metaplus1.5_matched.csv`
  (the submitted file scored 0.90341 on the public leaderboard). The last line of the script is `REPRODUCE_INFERENCE DONE`
  / `REPRODUCE_TRAIN DONE`.
* 🏎️ downloads the 16 weight files (9.1 GB, GitHub release `v1.0`), checks their sha256, runs the ten stages and compares
  its result with the submitted file. A new GPU run is not bit-exact (bfloat16 arithmetic), so a few borderline products
  can differ; ⚡ is the exact check and needs no GPU.
* 🏋️ trains the two large bi-encoders, the large cross-encoder, the large listwise reranker and the review-to-review
  cross-encoder from their public start checkpoints, then runs 🏎️ with these weights. One model is not retrained and comes
  from the release: the base cross-encoder `epoch_02` (made by the notebooks in
  [phase2_finetuned_rerank/base_ce_notebooks/](phase2_finetuned_rerank/base_ce_notebooks)). A stopped run continues where it
  was; `DRY_RUN=1 bash reproduce_train.sh` prints every command without running it. Retrained weights differ slightly
  from the released ones (GPU arithmetic), so the result is close to the submitted file, not identical.
* **Another query file** (format of `test_queries.json`): `QUERIES_FILE=/abs/path/queries.json bash reproduce_inference.sh`
* **How these scripts were checked.** Our GPU runs used the commands that 🏎️ and 🏋️ call (REPRODUCE.md sections F3 and F4).
  The three scripts were added afterwards and tested without a GPU: ⚡ end to end; 🏎️ on the released weights with the stored
  scores of the GPU stages (it ends with the submitted file, byte for byte); 🏋️ as a dry run with every option checked
  against the training scripts and the logs of our runs, plus its CPU parts (steps 0 and 1, and the candidate lists of
  step 4, which come out identical to those of our run). The GPU steps were not run again through the wrappers.
* Every single command, the files and the validation numbers: [REPRODUCE.md](REPRODUCE.md).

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

The results table of the report (Recall@10 by configuration) tells the work in three experiment phases. Each phase has a
folder with a README: what the phase adds, its rows of that table, the scripts it uses and the commands to run it. ("Stage" in this repository always means one of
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
