#!/usr/bin/env bash
# CPU only (~10 min). Does the SIZE of the inverted-softmax background matter, and is a 40k batch safe?
# Val 2k is scored with 0 / 2k / 5k / 10k / all 19.9k test rows as background (fixed final params),
# then with all test rows + 18k split-train queries (about 40k rows in total; train rows have no cross scores).
#   cd v2 && nohup bash run_bg_diag.sh > ~/SageMaker/logs/bg_diag.log 2>&1 &
set -euo pipefail
cd "$(dirname "$0")"
O=${OUT_DIR:-../v2_outputs}
FUSE=${FUSE:-fuse_bn.py}
run() {  # label, extra args
  local lab=$1; shift
  python $FUSE --mode val --dense $O/dense_val.npz --cross $O/val_cross.npz $O/test_cross.npz --funnel 0 \
    --params $O/fuse_params_bg_scratch.json --bn_fixed $O/fuse_params_final.json --save_union $O/union_val_bg.npz "$@" > $O/bg_diag_tmp.log 2>&1 \
    || { cat $O/bg_diag_tmp.log; exit 1; }
  echo "BG $lab | $(grep -E '^queries' $O/bg_diag_tmp.log) | $(grep -E '^fixed' $O/bg_diag_tmp.log)"
  echo "BG $lab | $(python era_rerank.py --union $O/union_val_bg.npz --mode val --known_feat kde 2>&1 | grep -E '^ERA val known')"
}
run "bg=0" --bg_n 0
for s in 0 1; do run "bg=2000 seed$s" --bg_n 2000 --bg_seed $s; done
for s in 0 1; do run "bg=5000 seed$s" --bg_n 5000 --bg_seed $s; done
for s in 0 1; do run "bg=10000 seed$s" --bg_n 10000 --bg_seed $s; done
run "bg=all test (reference, expect 0.731)"
run "bg=all test + 18k train (~40k rows)" --bg_train 100000
rm -f $O/bg_diag_tmp.log $O/fuse_params_bg_scratch.json
echo "RUN_BG_DIAG DONE $(date)"
