#!/usr/bin/env bash
# CPU only. Does a (harder) global 1:1 assignment beat the current 1-step inverted softmax?
#  1) clean test-density sim: BM25 on all 20k train queries (strict 1:1, no trained model involved)
#  2) real pipeline on val (final fuse with main val_cross): Sinkhorn k, lock, Hungarian; test-side change sizes
#   cd v2 && nohup bash run_assign_diag.sh > ~/SageMaker/logs/assign.log 2>&1 &
set -euo pipefail
cd "$(dirname "$0")"
O=${OUT_DIR:-../v2_outputs}
FUSE=${FUSE:-fuse_asg.py}
ls -l $O/bm25_topk.npz $O/val_cross.npz $O/test_cross.npz $O/dense_val.npz $FUSE assign_lib.py
echo "== 1/2 BM25 20k simulation $(date)"
python assign_sim_bm25.py
echo "== 2/2 pipeline val $(date)"
python $FUSE --mode val --dense $O/dense_val.npz --cross $O/val_cross.npz $O/test_cross.npz --funnel 0 \
  --assign_diag 1 --params $O/fuse_params_assign_main.json
echo "ASSIGN_DIAG DONE $(date)"
