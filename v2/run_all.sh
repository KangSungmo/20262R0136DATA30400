#!/usr/bin/env bash
# v2 pipeline. From the repo root on the SageMaker L4 instance:   bash v2/run_all.sh
# Each step skips itself if its output already exists, so the script can be re-run after a stop.
# Data JSONs are expected in the repo root (override with DATA_DIR=...).
set -euo pipefail
cd "$(dirname "$0")"
pip install -q bm25s PyStemmer "transformers>=4.48" scipy
O=../v2_outputs
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
MODEL=${MODEL:-answerdotai/ModernBERT-base}
CROSS_CKPT=${CROSS_CKPT:-}          # path to ModernBERT cross epoch_02.pt (auto-detected if empty)
TOPN=${TOPN:-50}                    # candidates per query sent to the cross-encoder

# 1) BM25 top-400 for every train/test query (CPU, ~10 min)
[ -f $O/bm25_topk.npz ] || python bm25_retrieve.py

# 2) Dense bi-encoder on the 18k split -> tune BM25+dense fusion on the 2k val split
[ -f $O/dense_val.npz ] || python dense_train.py --mode val --model "$MODEL" --tag val
python fuse.py --mode val --dense $O/dense_val.npz --params $O/fuse_params_stage1.json --save_cands $TOPN

# 3) Dense bi-encoder on all 20k -> stage-1 submission + test candidates for reranking
[ -f $O/dense_full.npz ] || python dense_train.py --mode full --model "$MODEL" --tag full
python fuse.py --mode test --dense $O/dense_full.npz --params $O/fuse_params_stage1.json \
  --out $O/submission_stage1.csv --save_cands $TOPN

# 4) ModernBERT cross-encoder (existing checkpoint) on val + test candidates
[ -f $O/val_cross.npz ]  || python cross_rerank.py --cands $O/val_cands.npz  --topn $TOPN ${CROSS_CKPT:+--ckpt $CROSS_CKPT}
[ -f $O/test_cross.npz ] || python cross_rerank.py --cands $O/test_cands.npz --topn $TOPN ${CROSS_CKPT:+--ckpt $CROSS_CKPT}

# 5) Final fusion BM25 + dense + cross, tuned on val, applied to test
python fuse.py --mode val  --dense $O/dense_val.npz  --cross $O/val_cross.npz $O/test_cross.npz --params $O/fuse_params_final.json
python fuse.py --mode test --dense $O/dense_full.npz --cross $O/test_cross.npz --params $O/fuse_params_final.json \
  --out $O/submission_final.csv
