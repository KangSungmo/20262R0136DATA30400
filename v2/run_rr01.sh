#!/usr/bin/env bash
# v2 pipeline with the rr01 dense model (dense_val_rr01: 18k split, review-review InfoNCE 0.1, weights saved)
# used for BOTH val tuning and test. Cross-encoder pairs already scored earlier are reused (--reuse).
#   bash v2/job.sh rr01 bash run_rr01.sh          (from the repo root; CROSS_CKPT=... if the ckpt is not auto-detected)
# Needs in v2_outputs/: dense_val_rr01.npz, bm25_topk.npz, val_cross.npz (or val_cross_top100.npz), test_cross.npz
set -euo pipefail
cd "$(dirname "$0")"
O=${OUT_DIR:-../v2_outputs}
D=$O/dense_val_rr01.npz
CK=${CROSS_CKPT:+--ckpt $CROSS_CKPT}
TOPN=${TOPN:-50}

# 1) BM25 + rr01 fusion tuned on val; top-N candidates for val and test
python fuse.py --mode val  --dense $D --params $O/fuse_params_rr01_stage1.json --save_cands $TOPN --cands_tag _rr01
python fuse.py --mode test --dense $D --params $O/fuse_params_rr01_stage1.json --save_cands $TOPN --cands_tag _rr01 \
  --out $O/submission_rr01_stage1.csv

# 2) cross-encoder on the new candidates; pairs scored before are copied
REUSE_V=$O/val_cross.npz; [ -f $O/val_cross_top100.npz ] && REUSE_V=$O/val_cross_top100.npz
[ -f $O/val_cross_rr01.npz ]  || python cross_rerank.py --cands $O/val_cands_rr01.npz  --topn $TOPN $CK \
  --reuse $REUSE_V --out $O/val_cross_rr01.npz
[ -f $O/test_cross_rr01.npz ] || python cross_rerank.py --cands $O/test_cands_rr01.npz --topn $TOPN $CK \
  --reuse $O/test_cross.npz --out $O/test_cross_rr01.npz

# 3) final fusion BM25 + rr01 + cross, tuned on val, applied to test
python fuse.py --mode val  --dense $D --cross $O/val_cross_rr01.npz $O/test_cross_rr01.npz \
  --params $O/fuse_params_final_rr01.json | tee $O/final_rr01_val.log
python fuse.py --mode test --dense $D --cross $O/test_cross_rr01.npz --params $O/fuse_params_final_rr01.json \
  --out $O/submission_final_rr01.csv
python -c "import json;p=json.load(open('$O/fuse_params_final_rr01.json'));print('FINAL_RR01 val R@10', p['val_recall10'], p['names'], p['w'], 'a', p['a'], 't', p['t'])"
wc -l $O/submission_final_rr01.csv
