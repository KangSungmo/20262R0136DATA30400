# Reproducing the submission

Task: for each query (5 reviews of one product) rank the 50,000 catalog products; metric Recall@10.
**Shortest way: one script per case, see the top of [README.md](README.md)** (`reproduce_check.sh`, `reproduce_inference.sh`,
`reproduce_train.sh`). This file gives every command behind them.

All code is in `v2/`. The repository is laid out by the three experiment phases of the report (its results table):
`phase1_baselines/`, `phase2_finetuned_rerank/`, `phase3_scaleup_seen/`. Each phase folder has a README that names the
rows of that table, the scripts of `v2/` and the commands of that phase. The notebooks in `phase2_finetuned_rerank/` are the
earlier ColBERT experiments; four of them (`base_ce_notebooks/`) trained the base cross-encoder checkpoint the final
system still uses (section 4).

**The submitted system is described in section F (Kaggle public 0.90341).** Sections 0-6 describe the base
pipeline (BM25 + base bi-encoder + base cross-encoder, Kaggle public 0.84751). Its code (`predict.sh`, `fuse.py`,
`era_rerank.py`), its base cross-encoder and its GPT-4o mini usage are still part of the final system; items marked
**[PENDING]** in sections 0-6 concern only that earlier base system.

## F. Final system (submitted file, Kaggle public 0.90341)

### F0. Stages

| # | Stage | What | Code |
|---|---|---|---|
| 1 | Candidates | BM25 + two bi-encoders (BE) used as one (0.5 / 0.5 mix of the two cosines), inverted softmax, top 100 | `bm25_retrieve.py`, `dense_train.py`, `be_concat.py`, `fuse.py` |
| 2 | Date-aware cut | 100 -> 50 candidates | `era_rerank.py` (inside `predict.sh`) |
| 3 | Base cross-encoder (CE) | ModernBERT-base `epoch_02` (section 4a) scores the 50 | `cross_rerank.py` |
| 4 | Fusion, seen-review feature, date step | final fusion, BM25 review<->train-review feature (weight 0.2), date step (median + calibrated scale) -> "prior" | `fuse.py`, `rev_retrieve.py`, `era_rerank.py` |
| 5 | Large CE over all 50 | prior + 1.0 * sd50(prior) * z50(CE); ModernBERT-large, input = 5 reviews + product, 1,024 tokens. Pairs whose review side is truncated are scored a second time with the reviews in reverse order and the two scores are averaged | `ce_gate.py`, `ce_tta.py`, `cross_rerank.py` |
| 6 | Large listwise reranker on the top-20 | + 1.0 * z20(listwise); ModernBERT-large, 5 reviews (192 tokens each) + 20 candidates (256 tokens each) in one sequence | `listwise_rerank.py` |
| 7 | Share matching ("matched") | one constant is added to the products that have train reviews, inside the top-20, so that their share of the top-10 equals their share in the stage-4 ranking. Label-free. Reason: the validation answers are never train products, so validation cannot see that a text-only CE pushes train products down | `ce_gate.py final`, `time_profile.py` |
| 8 | Review-time profile step | a ridge model predicts, from catalog text, when a product is reviewed; products WITHOUT train reviews inside the top-20 get + 0.30 * (time score - date term) and are re-sorted among themselves; products with train reviews keep product and slot | `time_profile.py` |

| 9 | Review-metadata match | products WITH train reviews only. The query's five reviews are compared with the candidate's five train reviews on what is attached to a review besides its text: dates (all 25 review pairs, Laplace kernels of 0.25 / 1 / 3 years; distance of the median, first and last date of the two sets), helpful votes, star rating, verified-purchase flag, review length in characters. M = weighted sum of the ten features; the weights are fitted on train data only (3 + 2 splits of the train products' own reviews, 15 wrong products of the same leaf category, conditional logit). Over all 50 candidates (the 20 final positions, then the other 30 by stage-5 score) the train products are re-ordered among the positions that train products hold, by score + 1.5 * (M - date term of stage 4). Products without train reviews do not move, so the train-product share of the top-10 is unchanged. The words of a review are not read, no LLM | `meta_match.py` |
| 10 | Review-to-review CE | products WITH train reviews only. A ModernBERT-large cross-encoder reads the query's five reviews and the candidate's five train reviews in one sequence (192 tokens per review) and scores "reviews of one product or not" (r). It is trained without product labels: the five reviews of one instance are split 3 + 2, the two parts of one instance are the positive pair, parts of other instances of the same pool (4 of the 30 BM25-nearest, 1 random) are the negatives. Pools: the 18,000 split-train instances and the 19,858 test instances (the project description allows the reviews of `test_queries.json` in training; no test answer is known or used, and a test instance is never paired with a train product). Stages 9 and 10 act in one re-ordering of the train products among the positions they hold: score + 1.5 * (M - date term) + 0.75 * (r - median of r over the query's train candidates). Products without train reviews do not move | `r2r_ce.py`, `r2r_apply.py` |

One driver runs all of it: `v2/pod_test_large.sh` (stages `be predict seen gate lwl time seenrank`; a finished stage is skipped,
so a stopped run continues where it was).

### F1. Files

| Item | Where | Size |
|---|---|---|
| BE 1 `mbL5` (from `answerdotai/ModernBERT-large`): weights and embeddings | release `v1.0`: `dense_full_mbL5_model__*`, `dense_full_mbL5.npz` | 1.6 GB + 0.2 GB |
| BE 2 `mbmL5` (from `joe32140/ModernBERT-large-msmarco`): weights and embeddings | release `v1.0`: `dense_full_mbmL5_model__*`, `dense_full_mbmL5.npz` | 1.6 GB + 0.2 GB |
| Base CE `epoch_02` | release `v1.0`: `ce_epoch02.pt` | 0.6 GB |
| Large CE `ceLr` (from `answerdotai/ModernBERT-large`) | release `v1.0`: `ceLr__weights.pt` | 1.6 GB |
| Large listwise reranker `lwLn` (initialised from `ceLr`) | release `v1.0`: `lw_lwLn__weights.pt` | 1.6 GB |
| Review-to-review CE `r2rL` of stage 10 (from `answerdotai/ModernBERT-large`) | release `v1.0`: `r2r_r2rL__weights.pt` | 1.6 GB |
| Base-CE scores of the train candidates (read by `listwise_rerank.py`), BM25 lists of the train queries | release `v1.0`: `train_cross_top50.npz`, `bm25_topk.npz` | 0.1 GB |
| Fusion parameters (tuned on validation) | `v2/params/fuse_params_probe_x_mbL5_mbmL5_stage1.json`, `v2/params/fuse_params_final.json` (git) | KB |
| Weights of stage 9 (ten numbers, fitted on the 20,000 train products) | `v2/params/meta_match_w_plus.json` (git; `meta_match_w.json` = the earlier six-feature setting) | KB |
| sha256 of every released file and where it goes | `v2/params/final_weights.sha256` (git) | KB |
| Score files that the GPU stages of our test run wrote (stage-4 ranking, stage-5 and stage-6 scores, review-to-review scores), read by `v2/check_final.sh` | `v2/final_scores/` (git) | 61 MB |

In a release asset name `__` stands for `/` under `v2_outputs/` (`ceLr__weights.pt` -> `v2_outputs/ceLr/weights.pt`).
The embedding files hold the catalog, the 20,000 train queries and the 19,858 test queries.

Start checkpoints (both public, cited in the report): `answerdotai/ModernBERT-large` (masked-language-model
pre-training only) and `joe32140/ModernBERT-large-msmarco` (ModernBERT-large fine-tuned on MS MARCO; its model card
names the training set `sentence-transformers/msmarco-co-condenser-margin-mse-sym-mnrl-mean-v1`; no Amazon data).
The base CE and the GPT-4o mini usage are described in sections 4 and 5. Stages 5-10 use no LLM and no GPT output.
The code of stage 8 was drafted with ChatGPT as a coding assistant, then ported and validated here.

### F2. Environment

One CUDA GPU with 80 GB (NVIDIA H100) was used for training and for inference; smaller GPUs were not tested
(`SCORE_BS` sets the batch size of the CE scoring passes). The scripts load the tokenizer and the configuration of
`answerdotai/ModernBERT-base` and `answerdotai/ModernBERT-large` from the Hugging Face hub, so the machine needs
internet access (or a filled Hugging Face cache). `pip install -r requirements.txt` (pinned numpy / scipy / scikit-learn, see the determinism note in
section 3). `v2/pod_setup.sh` documents the setup of the rented machines (RunPod, PyTorch template) that were used.

### F3. Inference with the released weights (no training)

```bash
git clone https://github.com/KangSungmo/20262R0136DATA30400 && cd 20262R0136DATA30400
pip install -r requirements.txt
bash v2/fetch_final.sh                      # about 9.1 GB into v2_outputs/, sha256-checked -> FETCH_FINAL DONE
cd v2
W=$PWD/../run NO_PUSH=1 ARM=x_mbL5_mbmL5 ENS="mbL5 mbmL5" BE_TRAIN=none STAGES="be predict seen gate lwl time seenrank" \
  CE_GATE="ceLr:answerdotai/ModernBERT-large" GATE_W=1.0 GATE_TTA=1 \
  LW_LARGE="lwLn:answerdotai/ModernBERT-large:192:256:ceLr" LW_W="1.0" LW_PERMS=1 TIME_W=0.30 META_FEATS=plus META_LAM=1.5 \
  R2R="r2rL:answerdotai/ModernBERT-large:192" R2R_W=0.75 R2R_DEPTH=50 bash pod_test_large.sh
tail -f ../run/logs/test_large_x_mbL5_mbmL5.log     # last line: TEST_LARGE DONE
# -> v2_outputs/submission_x_mbL5_mbmL5_gate_ceLrtta_w1.0_lwLn_w1.0_time0.30_r2r0.75d50_metaplus1.5_matched.csv   (the submitted file)
```

`W` is a folder for logs, `NO_PUSH=1` turns off the uploads our own runs made to a private work release (no GitHub
token is needed). About 3 h on one H100: BM25 9 min (CPU), base CE on 993k pairs 45 min, date step 7 min,
large CE on 993k pairs 60 min + reverse-order pass on 200k pairs 15 min, listwise on the top-20 22 min, stages 8 and 9 about 1 min each (CPU), review-to-review CE on 325k pairs 22 min.
The other files written next to it (`..._raw.csv`, the files without `r2r0.75d50` / `metaplus1.5` / `time0.30` / `lwLn`) are the
same ranking with later stages left out; without `R2R=...` the last file is `..._metaplus1.5_matched.csv` (the earlier 0.89958 file),
with `META_LAM=1.0` alone `..._meta1.0_matched.csv` (the earlier 0.89596 file).

**Exact check without a GPU: `bash v2/check_final.sh`** (CPU, about 2 min, no weights, no download). It re-runs stages 7-10 on the
score files that the GPU stages of our test run wrote (`v2/final_scores/`) and compares the result with the sha256 of the submitted
file (`01da8744af001b4888dbb1ff99035edeb5d6fdda9a14e799a6cde7789c70c698`); on the way it reproduces the 0.88306 file (stages 1-8)
and the 0.89958 file (stages 1-9) byte for byte as well. Last line: `CHECK_FINAL OK`. A full re-run of the GPU stages gives scores
that differ in the last digits (bfloat16 arithmetic depends on how the pairs fall into batches; about 0.06 for the review-to-review
scores), so a few borderline products can differ from the submitted file; the stored score files are the exact record.
`SHARD=k/n` and `ROLE=helper` split the two CE passes over several machines (see the header of
the script); our run used two.

**A new query file** (same format as `test_queries.json`): add `QUERIES_FILE=/abs/path/queries.json ENCODE_QUERIES=1`.
The two saved BEs then encode the queries of that file (`dense_encode.py`) instead of taking the stored test
embeddings; every later stage reads the query file. Inverted softmax, the date steps and stage 7 use the whole query
file as their population, as described in section 2. Check of this path: re-encoding the first 60 test queries with
the released BE folders gives the stored embeddings up to arithmetic precision (cosine to the stored vector: mean
0.9999, lowest 0.9994 for `mbL5`; mean 1.0000, lowest 0.9999 for `mbmL5`; float32 on a CPU against bfloat16 on the
GPU), and a CPU rehearsal of the whole script with small models gives the same submission file with and without
`ENCODE_QUERIES=1`.

### F4. Training from scratch

Seeds are fixed (42); GPU kernels are not bit-deterministic, so retrained weights differ slightly (section 3).
All commands run from `v2/`; the 18,000 / 2,000 product-disjoint split is `data304_outputs/split.json`. The `pod_*.sh`
scripts start themselves in the background and write a log under `$W/logs/` (default `W=/workspace`; the header of each
script names its log and its last line). `pod_test_large.sh`, `pod_lw_lists.sh`, `pod_lw_large.sh` and `pod_gate.sh` run
without a GitHub token when `NO_PUSH=1` is set. `pod_be_probe.sh`, `pod_be_e2e.sh` and `pod_ce_new.sh` were written for
our rented machines: they expect a token (`GH_TOKEN`) and exchange intermediate files through a private work release.
They are kept as the exact record of how the released weights were trained; the python commands they run
(`dense_train.py`, `ce_retrain.py`, `cross_rerank.py`, `run_rehearsal.sh`) are in the scripts and in their logs.

| # | What | Command | H100 time |
|---|---|---|---|
| A1 | BM25 lists of the train queries (BE hard negatives) | `python bm25_retrieve.py` | CPU 10 min |
| A2 | Two BEs on all 20,000 train queries (stage `be` of the driver, `BE_TRAIN="mbL5 mbmL5"` instead of `none`): `dense_train.py --mode full --model <start checkpoint> --rr_weight 0.1 --bs 32 --epochs 3 --lr 2e-5 --hard_negs 1 --dlen 512` | `... BE_TRAIN="mbL5 mbmL5" STAGES="be" bash pod_test_large.sh` | 2 x 40 min |
| A3 | The same two BEs on the 18,000 split-train queries (validation, and candidates for A5) | `ARMS="mbL5 mbmL5" bash pod_be_probe.sh` | 2 x 30 min |
| A4 | Large CE `ceLr`: 1 epoch on the split-train lists (`train_cross_top50.npz`: the base CE's top-50 per query; 8 wrong candidates from its ranks 1-30 + 4 random), lr 1e-5, 1,024 tokens | `TAG=ceLr BACKBONE=answerdotai/ModernBERT-large EPOCHS=1 LR=1e-5 MICRO=2 ACCUM=2 bash pod_ce_new.sh` | 100 min |
| A5 | Training lists for the listwise model made by THIS pipeline: BM25 + BE pair top-50 of the 18,000 split-train queries, scored by `ceLr` | `STAGE=score SHARD=0/1 BUILD=1 bash pod_lw_lists.sh`, then (after `LW_LISTS score DONE` in its log) `STAGE=merge SHARDS=1 bash pod_lw_lists.sh` | 65 min |
| A6 | Large listwise reranker `lwLn`: 1 epoch, initialised from `ceLr`, the 10 best wrong candidates in every list | `STAGE=train TAG=lwLn RLEN=192 CLEN=256 INIT_CE=ceLr BACKBONE=answerdotai/ModernBERT-large EPOCHS=1 EVAL_EVERY=100000 LISTS=lwlists_x_mbL5_mbmL5_ceLr/train_lists.npz NEG_TOP=10 bash pod_lw_large.sh` | 75 min |
| A7 | Stage 8 has no stored weights: `time_profile.py` fits its ridge model at run time (CPU, 45 s) | | |
| A8 | Stage 9: ten weights in `v2/params/meta_match_w_plus.json`, refitted on the train products by (the stored numbers come back exactly) | `python meta_match.py fit --feats plus --out_w params/meta_match_w_plus.json` | CPU 1 min |
| A9 | Stage 10, review-to-review CE `r2rL`: 1 epoch (4,732 steps of 8 groups, each group = 1 positive + 5 negative pairs), lr 1e-5, 192 tokens per review, on the 18,000 split-train instances and the 19,858 test instances; the 2,000 validation instances are held out | `python r2r_ce.py train --tag r2rL --backbone answerdotai/ModernBERT-large --rev_len 192 --split val --pool_test 1 --n_hard 4 --n_rand 1 --epochs 1 --bs 8 --lr 1e-5` (as run on our machine: `TAG=r2rL bash pod_r2r.sh`) | 43 min |

The CEs and the listwise model are trained on the 18,000 split-train queries only (also for the test run); only the
BEs are retrained on all 20,000. The review-to-review CE sees the 18,000 split-train instances and the reviews of the test
instances (no labels of the test instances exist or are used). The base CE `epoch_02` is not retrainable from this repository alone (section 4a).

### F5. Validation (2,000 validation queries; their products are never seen in training)

```bash
ARM=x_mbL5_mbmL5 ENS="mbL5 mbmL5" bash pod_be_e2e.sh                         # stages 1-4 on the validation queries
ARM=x_mbL5_mbmL5 CE="ceLr:answerdotai/ModernBERT-large" TTA=1 GW="1.0" GATE_NAME=tta bash pod_gate.sh   # stage 5
STAGE=score TAG=lwLn RLEN=192 CLEN=256 INIT_CE=ceLr BACKBONE=answerdotai/ModernBERT-large ARM=x_mbL5_mbmL5 \
  GATE=ceLrtta_w1.0_m0 bash pod_lw_large.sh                                   # stage 6
P=../v2_outputs/pred_reh_x_mbL5_mbmL5_cut07
python time_profile.py --gate $P/gate_ceLrtta_w1.0_m0.npz --lw $P/gate_ceLrtta_w1.0_m0_lwLn.npz --share_target 0.3982 \
  --val 1 --gold $P/e2e_gold.npz --out_dump $P/final_dump_val.npz              # stages 7-8, prints R@10 before -> after
python meta_match.py apply --val 1 --gate $P/gate_ceLrtta_w1.0_m0.npz --dump $P/final_dump_val.npz --feats plus --lam 1.5 \
  --sim 6 --controls 1
                                                                               # stage 9 (weights fitted on the 18,000 only)
QUERIES=../v2_outputs/val_as_queries.json python r2r_ce.py score --tag r2rL --backbone answerdotai/ModernBERT-large --rev_len 192 \
  --dump $P/gate_ceLrtta_w1.0_m0.npz --out $P/r2r_r2rL_self.npz --modes sub --sub_k 4 --self_split 1
python r2r_apply.py sim --gate $P/gate_ceLrtta_w1.0_m0.npz --dump $P/final_dump_val.npz --self $P/r2r_r2rL_self.npz   # stage 10
```

| System (Recall@10, train-product share of the top-10 held at 0.3982) | validation | Kaggle public |
|---|---|---|
| Base pipeline (sections 0-6) + base listwise reranker | 0.7695 | 0.84751 |
| Stages 1-5 without the reverse-order pass | 0.8160 | 0.87793 |
| + stage 6 | 0.8240 | 0.88085 |
| + reverse-order pass in stage 5 | 0.8285 | 0.88216 |
| + stage 8 | 0.8335 | 0.88306 |
| + stage 9, six features, weight 1.0 | 0.8335 (cannot change, see below) | 0.89596 |
| + stage 9, ten features, weight 1.5 | 0.8335 (cannot change, see below) | 0.89958 |
| + stage 10 = submitted | 0.8335 (cannot change, see below) | 0.90341 |

Validation answers are never train products, while about half of the test answers are; a gain on validation therefore
shows up smaller on Kaggle, and the share matching of stage 7 cannot be validated with labels (the Kaggle files without
it scored 0.87662 and 0.87914 against 0.87793 and 0.88085 with it). No setting was chosen on Kaggle scores.

Stage 9 moves only products with train reviews, so validation Recall@10 cannot change (0.8335 -> 0.8335, identical
per query). Its evidence, all printed by the commands above and by
`python meta_match.py proxy --feats plus --w params/meta_match_w_plus.json --gate <test gate npz>`
(six-feature setting in brackets: the same commands without `--feats plus`, with `--lam 1.0`):
* Simulation on validation ("seen world"): the answer is treated as a train product that is known through 2 of its own
  5 reviews, the query keeps the other 3, every train candidate is known through 2 reviews: Recall@10 0.8513 -> 0.8970
  (per 2,000 queries 102 won, 11 lost; 6 random splits) [0.8887; 83 won, 8 lost]. Controls: metadata scores shuffled
  among the train candidates -20.1pt [-11.4pt]; answer known through another product's reviews -15.9pt [-10.7pt].
  The six-feature setting with the dates alone: +1.30pt.
* Label-free check on the test queries: for the 1,683 queries where the large CE is very sure and picks a train
  product, M alone ranks that product first among the (on average 16.7) train candidates in 0.642 of the queries
  [0.599]; the date term of stage 4 does so in 0.318 (pairwise order right 0.932 [0.920] against 0.785).
* On the test queries the step puts a product that was outside the top-10 into the top-10 of 67.8% of the queries
  [56.4%]; the first place changes in 8.7% [6.6%]; the train-product share of the top-10 stays 0.3935.
* The weights come from train data only (`fit`: right product first of 16 in 0.55 [0.52]). The six-feature setting
  (kernel widths and weight 1.0 set once, not searched) was submitted first: 0.89596. The ten-feature setting and its
  weight 1.5 were then chosen in the validation simulation above (better in all 6 splits, weights 1.5-2 on a plateau)
  and on the label-free check, before its file was uploaded; it scored 0.89958 and was kept. No weight was tuned on a
  Kaggle score.

Stage 10 moves only products with train reviews as well (validation 0.8335 -> 0.8335). Its evidence:
* Held-out check during training (`R2R_EVAL` lines of `r2r_ce.py train`): for the 2,000 validation instances, 3 reviews
  against the other 2 of the same instance and 15 nearest split-train instances as wrong candidates: the right one is
  first of 16 in 0.5075 (TF-IDF cosine on the same groups 0.220, chance 0.0625).
* Seen-world simulation on validation (`r2r_apply.py sim` above; the review-to-review term alone, 3 + 2 shape, first 20
  positions): Recall@10 0.8350 -> +1.65pt at weight 1.0 (55 won, 22 lost of 2,000); weights 0.5-1.5 give +1.3 to +1.7pt;
  2-fold check of the weight choice +0.9 / +2.4pt.
* Combined with stage 9 in one simulated world (analysis outside the driver, same splits): stage 9 alone +4.9pt, with the
  review-to-review term at weights 0.5-1.0 +5.2 to +5.5pt. The test scores use the 5 + 5 shape, whose scale is about 1.7
  times that of the 3 + 2 shape; the weight 0.75 and the depth 50 were fixed from this before the file was uploaded.
  One file with stage 10 was uploaded (0.90341); no weight was tuned on a Kaggle score.
* On the test queries the two stages together put a product from outside the top-10 into the top-10 of 68.8% of the
  queries; the first place changes in 10.0%; the train-product share of the top-10 stays 0.3935.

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

**4a. Original CE (`epoch_02`)** was trained by `DATA304_ModernBERT_Cross_Training_PairLoss.ipynb` (the notebooks of
this section are in `phase2_finetuned_rerank/base_ce_notebooks/`)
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

* One use in the pipeline: product aspect extraction from **catalog metadata** (title, store, features, description;
  truncated to 200/100/700/900 characters). No review text is ever sent.
* Model `gpt-4o-mini`, temperature 0, JSON output, at most 64 products per request.
* System prompt: `SYSTEM_PROMPT` in `phase2_finetuned_rerank/base_ce_notebooks/DATA304_ColBERT_MultiAspect.ipynb`
  (aspect extraction cell).
* Logs (gzipped): `data304_outputs/llm/llm_attempts.jsonl.gz` (one line per API call, written before the call),
  `llm_inputs.jsonl.gz` (request messages), `llm_outputs.jsonl.gz` (raw responses + token usage); result:
  `data304_outputs/metadata_aspects.json`.
* **785 API calls** in total (785 base requests, 0 retries; limit 1000), covering all 50,000 products;
  12,397,984 prompt + 4,501,432 completion tokens.
* `python v2/llm_audit.py` recomputes these numbers and checks that no request contains review text
  (only catalog fields; 3,000 random review snippets searched in all requests: 0 found).
* Not part of any pipeline stage: two pilots asked GPT-4o mini for extra product text from catalog metadata
  (`v2/gpt_pilot.py`, 10 calls; `v2/gpt_memo.py`, 74 calls; no review text; the prompts are in the two scripts). Both
  were measured on validation and dropped, and no output of them is used. With these 84 exploratory calls the project
  made 869 calls.

## 6. Validation numbers to expect

2k val queries (products unseen in training), inverted softmax over val + test queries:

| system | val R@10 |
|---|---|
| BM25 | 0.362 |
| BM25 + inverted softmax | 0.507 |
| BM25 + BE + inverted softmax (stage 1) | 0.674 |
| + CE on top-50 (final fusion) | **[PENDING]** |
| + review-date (era) rerank | **[PENDING]** |
