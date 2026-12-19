# Reproducing the submission

> **Draft status.** Items marked **[PENDING]** depend on things still open (weight upload, final fusion
> parameters). Remove this note when they are filled in.

Task: for each query (5 reviews of one product) rank the 50,000 catalog products; metric Recall@10.
All code for the final system is in `v2/`. The notebooks in the repository root are the earlier ColBERT
experiments; one of them trained the cross-encoder checkpoint the final system still uses (section 4).

## 0. What is where

| Item | Where | Size |
|---|---|---|
| Data: `catalog.json`, `train_gold.json`, `test_queries.json` | repo root (git) | 190 MB |
| 18k / 2k product-disjoint train/val split, seed 42 | `data304_outputs/split.json` (git) | 0.3 MB |
| GPT-4o mini product aspect labels | `data304_outputs/metadata_aspects.json` (git) | 15 MB |
| GPT-4o mini prompts, raw requests/responses, call log | `data304_outputs/llm/*.jsonl.gz` (git) | 23 MB |
| Executed notebooks (with outputs) of the CE lineage | `data304_outputs/run_notebooks/` (git) | 3.6 MB |
| Fusion parameters tuned on val **[PENDING: final file]** | `v2/params/*.json` (git) | KB |
| Bi-encoder "BE" weights (ModernBERT-base, fine-tuned) | GitHub Release `v1.0`: `be_rr01_model.tar` | ~0.6 GB |
| Cross-encoder "CE" weights (ModernBERT-base, fine-tuned, `epoch_02`) | GitHub Release `v1.0`: `ce_epoch02.pt` | ~0.6 GB |
| Run manifests (args, seed, library versions per stage) | GitHub Release `v1.0` + `v2_outputs/*_manifest.json` | KB |

Only public pretrained weights are used: `answerdotai/ModernBERT-base` (MLM pretraining only; see its model
card). No retrieval/QA checkpoint trained on Amazon data is used.

## 1. Environment

* 1x CUDA GPU with 24 GB (NVIDIA L4 on an AWS SageMaker notebook instance). CPU-only works for the BM25 and
  fusion steps but the encoders are far too slow on CPU.
* `pip install -r requirements.txt` (torch: use the CUDA build of your machine).
* Pre-flight check (library versions, GPU, sha256 of the data files, query-file format):

```bash
python v2/env_check.py                                  # must end with ENV_CHECK OK
python v2/env_check.py --queries /abs/path/queries.json # also validates a new query file
```

Long jobs on SageMaker: `bash v2/job.sh NAME COMMAND...` runs a command in the background with a log in
`~/SageMaker/logs/NAME.log` (last line `JOB_EXIT <code>`), refuses to start a second GPU job, installs
`transformers>=4.48` if missing and keeps the notebook instance from idle-stopping. Without SageMaker, run the
command directly from `v2/`.

## 2. Inference on a new query file (no training)

The query file must have the format of `test_queries.json`: a JSON list of
`{"query_id": ..., "reviews": [{"text", "rating", "helpful_vote", "verified_purchase", "timestamp"}, ...]}`.

```bash
git clone https://github.com/KangSungmo/20262R0136DATA30400 && cd 20262R0136DATA30400
pip install -r requirements.txt
bash v2/release.sh fetch          # downloads the trained weights into v2_outputs/, checks sha256 -> FETCH DONE
python v2/env_check.py --queries /abs/path/new_queries.json

QUERIES=/abs/path/new_queries.json NAME=new CROSS_CKPT=$PWD/v2_outputs/cross_epoch02_weights.pt \
  bash v2/predict.sh
# -> v2_outputs/pred_new/submission.csv   (header query_id,item_id_1..item_id_10)
```

What `predict.sh` does (each step is skipped if its output exists, so a stopped run resumes):

| step | script | what | time (L4, 20k queries) |
|---|---|---|---|
| 1 | `bm25_retrieve.py` | BM25 (bm25s, k1 1.2, b 0.75, title x2 + store + features + description) top-400 | ~10 min CPU |
| 2 | `dense_encode.py` | BE embeddings of the queries (catalog embeddings come from the release) | ~10 min |
| 3 | `fuse.py` + `era_rerank.py` (cut mode) | z-score fusion BM25 + BE, inverted softmax over the query file; the 50 CE candidates are picked inside the stage-1 top-100 with the review-date score added (`LAM_CUT=0.7`, `CUT_ERA=kde`, `POOL=100`; `LAM_CUT=0` = plain top-50) | ~5 min CPU |
| 4 | `cross_rerank.py` | CE scores the 50 candidates of every query (resumable) | ~4.7 h |
| 5 | `fuse.py` | final fusion BM25 + BE + CE, inverted softmax | ~2 min CPU |
| 6 | `era_rerank.py` | review-date rerank of the top-50 (`--known 1 --known_feat kde --lam 1.0 --lam_known 1.0`) | ~5 min CPU |

Notes for a new query file:
* **Inverted softmax uses the whole query file** (it pushes down products that many queries like). Its
  strength depends on how many queries are scored together; the weights were tuned with ~22k queries
  (2k val + 19,858 test) in the population. **[PENDING: R@10 vs. population size measurement]**
* The era step reads each review's `timestamp` and fits a small TF-IDF ridge on the train review dates
  (deterministic, ~1 min). It also uses the actual review dates of the 20k train products.
* Any number of reviews per query works; a review without `timestamp` simply gets no date adjustment.
* Rehearsal of the grading situation: `bash v2/run_rehearsal.sh` (GPU ~30 min) writes the 2k val queries
  (products unseen in training) as a stand-alone query file, runs `predict.sh` on it with `HOLDOUT_VAL=1`
  (val products' review dates are not used) and prints `REHEARSAL ... R@10` lines.

## 3. Training from scratch

Seeds are fixed (`common.set_seed(42)`, split seed 42). GPU kernels are not bit-deterministic, so retrained
weights differ slightly from the released ones; expect validation R@10 within about ±0.5 pt.

**Inference determinism.** With the released weights, results are identical only in the same environment
(pinned numpy/scipy/scikit-learn in `requirements.txt`, the env `job.sh` selects on SageMaker). Another
numpy/scipy build changes the CPU fusion and era steps slightly: on the Kaggle test file, numpy 1.26.4 vs
2.2.6 changed the top-10 set of 28.5% of queries (9.7 of 10 items shared) while the score moved by 0.0001.
Run from `v2/` (or through `job.sh`). Every training script saves weights + tokenizer + a manifest.

| # | command | output | GPU time |
|---|---|---|---|
| T1 | `python bm25_retrieve.py` | `bm25_topk.npz` (train + test top-400) | CPU 10 min |
| T2 | `python dense_train.py --mode val --rr_weight 0.1 --tag val_rr01` | `dense_val_rr01_model/` (BE), `dense_val_rr01.npz` | ~2 h |
| T3 | `python fuse.py --mode val --dense ../v2_outputs/dense_val_rr01.npz --params ../v2_outputs/fuse_params_rr01_stage1.json --save_cands 50 --cands_tag _rr01` | stage-1 params, val top-50 | CPU |
| T4 | CE: section 4 | `cross_epoch02_weights.pt` | see section 4 |
| T5 | `bash run_rr01.sh` steps 2-3 (CE on val top-50, final fusion search on val) | `val_cross_rr01.npz`, `fuse_params_final_rr01.json` | ~20 min |

T2 trains the BE on the 18k split-train queries only (the 2k val queries stay unseen and are used to tune
fusion weights); the same model is used for the test queries. Loss: InfoNCE query->doc with in-batch + 1
BM25 hard negative (ranks 3-60), reverse InfoNCE doc->query, + 0.1 x review-review InfoNCE (2 vs 3 reviews
of the same query); 3 epochs, batch 32, lr 3e-5, warmup 6%, temperature 0.05, query 512 / doc 256 tokens.

## 4. The cross-encoder (CE)

**4a. Original CE (`epoch_02`)** was trained by `DATA304_ModernBERT_Cross_Training_PairLoss.ipynb`
(ModernBERT-base, 3 epochs on the 18k split-train queries, lr 2e-5, seed 42, 4 queries per AdamW step,
max length 1024, gold + 4 hard + 2 random + 1 sibling-category + 1 same-category negatives; loss = listwise
ranking CE + 0.1 class-balanced pair BCE + 0.1 aspect loss on the GPT-4o mini aspect labels; epoch 2 selected
on 350 val queries). Its hard negatives come from the ColBERT retriever trained in the notebooks:

1. `DATA304_ColBERT_MultiAspect.ipynb` - GPT-4o mini aspect labels (section 5), ColBERT (DistilBERT) training
2. `DATA304_Additional_Training.ipynb` - ColBERT extra epochs
3. `DATA304_Additional_Training_Epoch_5_6.ipynb` - ColBERT epochs 5-6, token index (FAISS)
4. `DATA304_ModernBERT_Cross_Training_PairLoss.ipynb` - CE, uses the ColBERT epoch-5 index for hard negatives

`cross_epoch02_weights.pt` = `{'model_state_dict': ...}` of that checkpoint without the optimizer and without the
aspect heads (inference needs only the encoder and the ranking head).

**4b. Retraining ablations (not used in the final system).** Both continue `epoch_02` for 1 epoch on its own
mistakes (CE ranks 3-15 among the BM25+BE top-50 of each split-train query + 2 random negatives) and both lost on
val (final fused R@10 0.731 with `epoch_02`): `ce_r1` (no cap) 0.7265, `ce_r2` (each item used as a hard negative
at most twice) 0.7295. With the cap, 180k hard slots exceed what the pool can fill: 35% came from CE ranks 3-15,
19% from deeper ranks, 45% random. Commands (ce_r1: same without `--neg_cap 2`):

```bash
python dense_train.py --mode val --tag val          # BE without the rr term (its embeddings define the train candidates)
python train_union.py --dense ../v2_outputs/dense_val.npz --out ../v2_outputs/union_train.npz
python moe_prep.py --k 50                           # train_cands_top50.npz
python cross_rerank.py --cands ../v2_outputs/train_cands_top50.npz --topn 50 --ckpt ../v2_outputs/cross_epoch02_weights.pt --out ../v2_outputs/train_cross_top50.npz   # ~4.5 h
TAG=ce_r2 CE_ARGS="--neg_cap 2 --aspect_w 0" bash run_ce_retrain.sh   # ~4 h, writes ce_r2/weights.pt + val gate
```

## 5. GPT-4o mini usage (course rule: prompts, outputs and call count)

* One use only: product aspect extraction from **catalog metadata** (title, store, features, description;
  truncated to 200/100/700/900 characters). No review text is ever sent.
* Model `gpt-4o-mini`, temperature 0, JSON output, at most 64 products per request.
* System prompt: `SYSTEM_PROMPT` in `DATA304_ColBERT_MultiAspect.ipynb` (aspect extraction cell).
* Logs (gzipped): `data304_outputs/llm/llm_attempts.jsonl.gz` (one line per API call, written before the call),
  `llm_inputs.jsonl.gz` (request messages), `llm_outputs.jsonl.gz` (raw responses + token usage); result:
  `data304_outputs/metadata_aspects.json`.
* **785 API calls** in total (785 base requests, 0 retries; limit 1000), covering all 50,000 products;
  12,397,984 prompt + 4,501,432 completion tokens.
* `python v2/llm_audit.py` recomputes these numbers and checks that no request contains review text
  (only catalog fields; 3,000 random review snippets searched in all requests: 0 found).

## 6. Validation numbers to expect

2k val queries (products unseen in training), inverted softmax over val + test queries:

| system | val R@10 |
|---|---|
| BM25 | 0.362 |
| BM25 + inverted softmax | 0.507 |
| BM25 + BE + inverted softmax (stage 1) | 0.674 |
| + CE on top-50 (final fusion) | **[PENDING]** |
| + review-date (era) rerank | **[PENDING]** |
