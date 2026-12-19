#!/usr/bin/env bash
# CPU only (~20-25 min, may run while a GPU job is training). DIAGNOSTIC Kaggle submissions on top of the best
# file so far, submission_seen_r0.2_d0.0_era.csv (Kaggle 0.82979 = final + review<->train-review match w_rev 0.2
# + era rerank with known median dates, lam 1/1):
#   does the calibrated era for products WITHOUT known dates (era --era_cal 1: stacked estimate + a per-item
#   error scale instead of one scale for all) add anything on the test set?  Local val: 0.7685 -> 0.774.
#   cd v2 && nohup bash run_cal_diag.sh > ~/SageMaker/logs/cal_diag.log 2>&1 &
set -euo pipefail
cd "$(dirname "$0")"
O=${OUT_DIR:-../v2_outputs}
FUSE=${FUSE:-fuse_bn.py}
ERA=${ERA:-era_cal.py}
W=${W_REV:-0.2}
DENSE_FULL=${DENSE_FULL:-$(ls $O/dense_full.npz 2>/dev/null || find $HOME/SageMaker -name dense_full.npz -size +50M 2>/dev/null | head -1)}
[ -n "$DENSE_FULL" ] || { echo "dense_full.npz not found: set DENSE_FULL=/path/to/dense_full.npz"; exit 1; }
ls -l $O/bm25_topk.npz "$DENSE_FULL" $O/test_cross.npz $O/fuse_params_final.json $O/rev_topk.npz $FUSE $ERA
grep -q era_cal $ERA || { echo "$ERA has no --era_cal option: fetch v2/era_rerank.py of branch claude/project-thread-bpwns6 as $ERA"; exit 1; }
U=$O/union_test_seen_r${W}.npz
echo "== 1) base ranking with w_rev $W $(date)"
[ -f $U ] || python $FUSE --mode test --dense "$DENSE_FULL" --cross $O/test_cross.npz --params $O/fuse_params_final.json \
    --known 1 --w_rev $W --w_rev_dense 0.0 --w_time 0 --w_near 0 \
    --out $O/cal_tmp.csv --save_union $U 2>&1 | grep -E "known-review|saved union|Error|Traceback"
rm -f $O/cal_tmp.csv
era() {  # $1 known_feat, $2 era_cal 0/1, $3 output csv
  python $ERA --union $U --mode test --known 1 --known_feat $1 --lam 1.0 --lam_known 1.0 --era_cal $2 \
    --era_out $O/era_pred_cal$2 --out $3 2>&1 | grep -E "^ERA test|^ERA_CAL|^ERA model|wrote|Error|Traceback"
}
B=$O/submission_cal_base_r${W}_median.csv
echo "== 2) baseline re-made (must equal the 0.82979 file) $(date)"
era median 0 $B
if [ -f $O/submission_seen_r${W}_d0.0_era.csv ]; then
  cmp -s $O/submission_seen_r${W}_d0.0_era.csv $B && echo "CAL_REPRO OK: identical to submission_seen_r${W}_d0.0_era.csv" \
    || echo "CAL_REPRO DIFF: $(diff $O/submission_seen_r${W}_d0.0_era.csv $B | grep -c '^<') lines differ"
fi
cmpsub() {
  python - "$B" "$1" "$2" <<'PY'
import csv, sys
a = [r[1:] for r in csv.reader(open(sys.argv[1]))][1:]
b = [r[1:] for r in csv.reader(open(sys.argv[2]))][1:]
print('CAL %s vs baseline: top-1 changed %.3f | top-10 set changed %.3f of the queries' % (
    sys.argv[3], sum(x[0] != y[0] for x, y in zip(a, b)) / len(a), sum(set(x) != set(y) for x, y in zip(a, b)) / len(a)))
PY
}
echo "== 3) calibrated era, known dates as median $(date)"
era median 1 $O/submission_cal_r${W}_median_cal.csv; cmpsub $O/submission_cal_r${W}_median_cal.csv median+cal
echo "== 4) known dates as kde (all five dates), without and with the calibration $(date)"
era kde 0 $O/submission_cal_r${W}_kde.csv; cmpsub $O/submission_cal_r${W}_kde.csv kde
era kde 1 $O/submission_cal_r${W}_kde_cal.csv; cmpsub $O/submission_cal_r${W}_kde_cal.csv kde+cal
ls -l $O/submission_cal_r${W}_*.csv
echo "RUN_CAL_DIAG DONE $(date)"
