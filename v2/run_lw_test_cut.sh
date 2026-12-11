#!/usr/bin/env bash
# Listwise test run on one arm of the candidate-cut comparison (run_cutab.sh of branch claude/project-thread-2gdjz7).
#   ARM=A bash v2/job.sh lwtest bash run_lw_test_cut.sh      A = plain top-50 candidates, B = date-aware cut
#   PERMS=1 ...                                              one candidate order instead of two: about half the GPU time
# GPU about 1-1.5 h (PERMS=1: about 40 min). Log ~/SageMaker/logs/lwtest.log, ends RUN_LW_TEST DONE.
# Step 0 (CPU, ~2 min) re-makes the union file of that arm, which run_cutab.sh deleted to save disk; it must run in
# the same python as run_cutab.sh did (job.sh does that), otherwise the ranking is not reproduced exactly.
set -euo pipefail
cd "$(dirname "$0")"
O=${OUT_DIR:-../v2_outputs}
ARM=${ARM:?set ARM=A or ARM=B}
case $ARM in A) CE=$O/test_cross.npz;; B) CE=$O/cutab/test_cross_cut.npz;; *) echo "ARM must be A or B"; exit 1;; esac
DENSE_FULL=${DENSE_FULL:-$O/dense_full.npz}
U=$O/union_test_cutab_$ARM.npz
ls -l $CE $DENSE_FULL $O/fuse_params_final.json $O/rev_topk.npz fuse_cutab.py era_cutab.py $O/submission_cutab_${ARM}_r0.2.csv
[ -f $U ] || python fuse_cutab.py --mode test --dense $DENSE_FULL --cross $CE --params $O/fuse_params_final.json \
    --known 1 --w_rev 0.2 --w_rev_dense 0.0 --w_time 0 --w_near 0 --out $O/lwcut_tmp.csv --save_union $U 2>&1 | grep -E "known-review|saved union|Error|Traceback"
rm -f $O/lwcut_tmp.csv
UNION=$U BASE=$O/submission_cutab_${ARM}_r0.2.csv BASE_TAG=cut$ARM ERA=era_cutab.py \
  ERA_ARGS="--known 1 --known_feat median --lam 1.0 --lam_known 1.0 --era_cal 1" bash run_lw_test.sh
