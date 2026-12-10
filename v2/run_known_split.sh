#!/usr/bin/env bash
# CPU only. Tune the known-product features (BM25 review match to train reviews + review-date proximity) on val
# via a review split: 40% of val queries put 2 of their 5 reviews into the memory (like a train product), all val
# queries use their other 3 reviews for the known features. Base fuse (bm25/dense/cross, invs) unchanged.
#   cd v2 && nohup bash run_known_split.sh > ~/SageMaker/logs/known.log 2>&1 &
set -euo pipefail
cd "$(dirname "$0")"
O=${OUT_DIR:-../v2_outputs}
FUSE=${FUSE:-fuse_known.py}
ls -l $O/val_cross.npz $O/test_cross.npz $O/dense_val.npz $O/rev_topk.npz $FUSE
for P in ${SPLITS:-0.4}; do
  echo "== known_split $P $(date)"
  python $FUSE --mode val --dense $O/dense_val.npz --cross $O/val_cross.npz $O/test_cross.npz --funnel 0 \
    --known_split $P --w_rev_dense 0 --params $O/fuse_params_known_split$P.json
done
echo "KNOWN_SPLIT DONE $(date)"
