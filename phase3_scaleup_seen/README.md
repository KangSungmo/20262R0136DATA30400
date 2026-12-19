# Experiment Phase 3: Scaling up & exploiting seen products

Two changes on top of phase 2. The result is the submitted system. Kaggle public 0.84751 -> 0.90341 (+5.6 pt).

1. **Scaling up.** Two ModernBERT-large bi-encoders (BE) with 512-token inputs replace the base BE, a ModernBERT-large
   cross-encoder (CE) scores all 50 candidates, and a ModernBERT-large listwise reranker reads the top-20 together.
2. **Exploiting seen products.** A "seen" product has reviews in the train data. For such a candidate the query's five
   reviews can be compared with the product's own train reviews: first on what is attached to a review (dates, helpful
   votes, rating, verified flag, length), then on the review text itself.

| Row of the results table | Validation R@10 | Kaggle public | Pipeline stage (REPRODUCE.md F0) | Code (in [`v2/`](../v2)) |
|---|---|---|---|---|
| Two large BEs + large CE, no listwise step | 0.8210 | 0.87662 | 1-5 | `dense_train.py`, `be_concat.py`, `ce_gate.py`, `cross_rerank.py` |
| + Restore the share of seen items | 0.8160 | 0.87793 | 7 | `ce_gate.py final` |
| + Large listwise reranker before share adjustment | 0.8240 | 0.88085 | 6 | `lw_lists.py`, `listwise_rerank.py` |
| + Average review orders for truncated inputs | 0.8285 | 0.88216 | 5 | `ce_tta.py` |
| + Model the review dates of unseen products | 0.8335 | 0.88306 | 8 | `time_profile.py` |
| + Match ten metadata features of seen products | 0.8335 | 0.89958 | 9 | `meta_match.py` |
| + Compare review text for seen products (**submitted**) | 0.8335 | **0.90341** | 10 | `r2r_ce.py`, `r2r_apply.py` |

From the second row on, validation holds the share of seen products in the top-10 fixed. The last two rows cannot move
validation at all: no validation answer is a seen product. Their evidence (simulation on validation, label-free checks
on the test queries) is in [REPRODUCE.md](../REPRODUCE.md) section F5.

## Run it (from the repository root)

```bash
bash v2/check_final.sh     # CPU, about 2 min: re-runs stages 7-10 on the stored scores and compares the result
                           # with the sha256 of the submitted file; last line CHECK_FINAL OK
bash v2/fetch_final.sh     # 16 weight files, 9.1 GB, from GitHub release v1.0, sha256-checked; last line FETCH_FINAL DONE
```

* **Full inference** with the released weights (one H100, about 3 h): REPRODUCE.md section F3. One driver runs all ten
  stages: `v2/pod_test_large.sh`.
* **Training** of every model of this phase: REPRODUCE.md section F4.
* **Validation** numbers of the table: REPRODUCE.md section F5.

## Files of this phase

| What | Where |
|---|---|
| Driver of the test run | `v2/pod_test_large.sh` |
| Fusion parameters, weights of the metadata match, sha256 list of the released weights | `v2/params/` |
| Score files of our test run, read by `check_final.sh` | `v2/final_scores/` |
| Validation runs on a rented GPU: BE start checkpoints (`pod_be_probe.sh`), BE input length (`pod_be_xlen.sh`), whole pipeline on validation (`pod_be_e2e.sh`), large CE (`pod_gate.sh`), large listwise reranker (`pod_lw_large.sh`, `pod_lw_lists.sh`), review-to-review CE (`pod_r2r.sh`) | `v2/` |
| Tried and not adopted: 100 candidates instead of 50 (`pod_top100.sh`), large CE only at the end (`ce_end.py`, `pod_ce_valcheck.sh`) | `v2/` |
| Setup of a rented GPU and file transfer | `v2/pod_setup.sh`, `v2/pod_io.py`, `v2/pod_sync.py` |
