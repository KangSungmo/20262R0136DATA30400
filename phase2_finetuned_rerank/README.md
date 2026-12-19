# Experiment Phase 2: Fine-tuned retrieve-and-rerank

Models trained on the 18,000 split-train queries take over from word overlap. A fine-tuned bi-encoder (BE) finds the
candidates, a fine-tuned cross-encoder (CE) re-ranks them, and what a review carries besides its words (its date, and
the train reviews of a product) is added to the score. Kaggle public 0.527 -> 0.84751 (+32.0 pt). In
[REPRODUCE.md](../REPRODUCE.md) this is the "base pipeline" of sections 0-6.

| Row of the results table | Validation R@10 | Kaggle public | Code (in [`v2/`](../v2)) |
|---|---|---|---|
| + Dense retrieval (80% base BE, 20% BM25) | 0.6710 | 0.700 | `dense_train.py`, `dense_encode.py`, `fuse.py` |
| + Fine-tuned CE with ranking loss, linear fusion | 0.7310 | 0.7828 | training: `base_ce_notebooks/`; scoring: `cross_rerank.py`; fusion: `fuse.py` |
| + Review-date likelihood in the ranking score | - | 0.8194 | `era_rerank.py` |
| + BM25 against linked training reviews | - | 0.8298 | `rev_retrieve.py`, `fuse.py --known 1` |
| + Uncertainty in the predicted date | - | 0.8307 | `era_rerank.py --era_cal 1` |
| + Date-aware selection of 50 from 100 | - | 0.8364 | `era_rerank.py --cut_out ...` (step 3 of `predict.sh`) |
| + Base listwise reranker | 0.7695 | 0.84751 | `listwise_rerank.py` |

A dash is a result that the report does not list.

## Run it

* **One command, query file -> submission** (BM25 -> BE -> date-aware cut -> CE -> fusion -> date step):
  `v2/predict.sh`, described in [REPRODUCE.md](../REPRODUCE.md) section 2.
* **Training**: REPRODUCE.md section 3 (BE: `dense_train.py`) and section 4 (CE).
* **Released weights** (GitHub release `v1.0`): the base BE (`be_rr01_model.tar`, `be_rr01_doc_emb.npz`) and the base CE
  (`ce_epoch02.pt`). The weights of the base listwise reranker are not in the public release: phase 3 replaced that
  model by a larger one.

What phase 3 keeps from here: the base CE, the fusion with the seen-review feature and the date step, the date-aware
cut, and the code path of `predict.sh` (the driver of phase 3 calls it). Phase 3 replaces the base BE and the base
listwise reranker.

## Notebooks

The notebooks are the first version of this phase (a ColBERT retriever and the CE). They moved here from the
repository root; their content is unchanged.

**`base_ce_notebooks/`: used by the submitted system.** These four notebooks produced the base CE checkpoint `epoch_02`
that every later system, including the submitted one, still uses. Order:

1. `DATA304_ColBERT_MultiAspect.ipynb`: GPT-4o mini aspect labels from catalog metadata (REPRODUCE.md section 5;
   `SYSTEM_PROMPT` is in this notebook), ColBERT (DistilBERT) training
2. `DATA304_Additional_Training.ipynb`: ColBERT epochs 3-4
3. `DATA304_Additional_Training_Epoch_5_6.ipynb`: ColBERT epochs 5-6, FAISS token index
4. `DATA304_ModernBERT_Cross_Training_PairLoss.ipynb`: the CE (ModernBERT-base); the ColBERT epoch-5 index gives its
   hard negatives

Executed copies with cell outputs: [`data304_outputs/run_notebooks/`](../data304_outputs/run_notebooks). GPT-4o mini
request and response logs: [`data304_outputs/llm/`](../data304_outputs/llm).

**`exploration_notebooks/`: not used by the submitted system.** Nine notebooks of the same first version:

| Notebook | What it tried |
|---|---|
| `DATA304_Retrieval_Diagnostics.ipynb`, `DATA304_Checkpoint_Retrieval_Diagnostics.ipynb` | where the ColBERT retriever loses the answer (evaluation only) |
| `DATA304_CrossEncoder_BM25_Union_VAL.ipynb` | ColBERT and BM25 candidates together, CE and BM25 scores combined |
| `DATA304_CrossEncoder_Review_Split_VAL.ipynb` | reading the five reviews as 3 + 2 instead of all at once |
| `DATA304_CrossEncoder_Token_Length_VAL.ipynb` | input length of the CE |
| `DATA304_CrossEncoder_Hard_Negative_Training.ipynb`, `DATA304_CrossEncoder_ColBERT5_Hard4_Mixed4.ipynb` | CE epochs 3-4 on harder negatives (`epoch_02` was kept) |
| `DATA304_ColBERT_CrossAttention_Reranker_Training.ipynb`, `..._mod.ipynb` | a cross-attention scorer on the ColBERT tokens |

**Running a notebook.** The notebooks were written to run from the project folder: they read `catalog.json`,
`train_gold.json`, `test_queries.json` and `data304_outputs/` from the working directory, or from the SageMaker path in
their first code cell. Start the kernel in the repository root (or copy the notebook there), or set `PROJECT_DIR` /
`DATA_DIR` in the first code cell.

## Other experiments of this phase in `v2/` (not adopted)

| Scripts | What was tried |
|---|---|
| `attn_features.py`, `attn_rerank.py`, `attn_feat.py`, `run_attn.sh` | attention reranker on the candidate union |
| `moe_prep.py`, `moe_train.py`, `moe_valcv.py`, `run_moe.sh` | category experts and a top-10 boundary loss on frozen CE vectors |
| `ce_retrain.py`, `cross_blend.py`, `ce_soup.py`, `run_ce_retrain.sh` | CE trained further on its own mistakes, blends and weight averages (REPRODUCE.md section 4b) |
| `assign_lib.py`, `assign_sim_bm25.py`, `match_lib.py`, `run_assign_diag.sh` | hard one-to-one assignment instead of the inverted softmax |
| `pair_model.py`, `lw_pairhead.py` | pairwise comparison models on top of the CE and of the listwise reranker |
| `gpt_pilot.py`, `gpt_memo.py` | GPT-4o mini pilots on product metadata (no review text is sent) |
