#!/usr/bin/env bash
# CPU only (~3 min). How much does the pipeline depend on the SIZE of the query batch?
# Inverted softmax normalises over all queries scored together. Val is normally scored together with the 19.9k
# test queries; here the 2k val queries are scored alone, as a small stand-alone grading file would be.
#   cd v2 && nohup bash run_alone_diag.sh > ~/SageMaker/logs/alone_diag.log 2>&1 &
set -euo pipefail
cd "$(dirname "$0")"
O=${OUT_DIR:-../v2_outputs}
FUSE=${FUSE:-fuse_bn.py}
echo "== A) val + test queries together, final params (reference, expect 0.731)"
python $FUSE --mode val --dense $O/dense_val.npz --cross $O/val_cross.npz $O/test_cross.npz --funnel 0 \
  --params $O/fuse_params_alone_scratch.json --bn_fixed $O/fuse_params_final.json | grep -E "^fixed|raw fused"
echo "== B) val queries ALONE, same final params"
python $FUSE --mode val --dense $O/dense_val.npz --cross $O/val_cross.npz --funnel 0 --val_alone 1 \
  --params $O/fuse_params_alone_scratch.json --bn_fixed $O/fuse_params_final.json --save_union $O/union_val_alone.npz | grep -E "^fixed|raw fused"
echo "== C) val queries ALONE, weights and (a, t) re-tuned for this batch size (2-fold CV = honest)"
python $FUSE --mode val --dense $O/dense_val.npz --cross $O/val_cross.npz --funnel 0 --val_alone 1 --cv 1 \
  --params $O/fuse_params_alone_scratch.json | grep -E "^BEST|^CV2|raw fused"
echo "== D) era rerank on top of B (val alone)"
python era_rerank.py --union $O/union_val_alone.npz --mode val --known_feat kde 2>&1 | grep -E "^ERA val"
echo "RUN_ALONE_DIAG DONE $(date)"
