# Experiment Phase 1: Lexical & zero-shot baselines

Nothing is trained in this phase. It answers one question: how far does word overlap between the five reviews and the
product text go, and how much does one label-free correction across queries add? These are the first two rows of
the results table of the report (module A of its figure).

| Row of the results table | Validation R@10 | Kaggle public | Code |
|---|---|---|---|
| BM25 on all five reviews | 0.3615 | 0.376 | [`v2/bm25_retrieve.py`](../v2/bm25_retrieve.py) |
| + inverted softmax across queries | 0.507 | 0.527 | `inv_softmax` in [`v2/fuse.py`](../v2/fuse.py) |

* **BM25.** The five reviews are one query. A product is its title (twice) + store + features + description
  (`bm25s`, k1 1.2, b 0.75).
* **Inverted softmax.** Each score is z-scored inside its query. Then a product that many queries rank high (a generic
  "hub" product) is pushed down, and a product that one query likes far more than all others is pushed up:
  `s'(q, i) = z(q, i) - a * t * log sum_q' exp(z(q', i) / t)`. It needs no labels, only the whole query file.

What the later phases keep from here: the BM25 candidates (one of the candidate sources in phase 2 and phase 3) and the
inverted softmax, which is applied to every fused score.

## Run it (CPU only)

```bash
pip install -r requirements.txt          # from the repository root
cd v2
python bm25_retrieve.py                  # BM25 top-400 of every train and test query -> ../v2_outputs/bm25_topk.npz (about 10 min)
python fuse.py --mode val --params ../v2_outputs/fuse_params_bm25.json
#   prints:  bm25    raw 0.3615  inv-softmax 0.5250        (2,000 validation queries, all 50,000 products)
python fuse.py --mode test --params ../phase1_baselines/bm25_plain.json      --out ../v2_outputs/submission_bm25.csv
python fuse.py --mode test --params ../phase1_baselines/bm25_invsoftmax.json --out ../v2_outputs/submission_bm25_invsoftmax.csv
```

`bm25_plain.json` switches the inverted softmax off (`a` = 0); `bm25_invsoftmax.json` uses `a` = 0.8, `t` = 1.0.

Two notes on the numbers, so that nobody looks for a difference that is not there:

* Validation 0.507 is the BM25 score with inverted softmax inside the wider candidate set of phase 2 (BM25 and
  bi-encoder candidates together; the validation run of `fuse.py` with `--dense` prints it). On BM25's own top-200,
  the command above, the same step gives 0.525.
* The two Kaggle scores belong to files made on 2026-12-08 with the first script of the same two steps. The commands
  above were checked against them: the BM25 file has the same ten products for 98% of the test queries (9.97 of 10
  shared on average); the inverted-softmax file shares 8.8 of 10 products per query, because the first script used an
  earlier setting of that step. The files of the commands above were not uploaded to Kaggle.
