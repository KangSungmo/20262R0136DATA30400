#!/usr/bin/env bash
# CPU only, about 3 minutes, may run while a GPU job is running. DIAGNOSTIC, nothing here changes the main pipeline.
#   cd v2 && bash run_route_probe.sh 2>&1 | tee ~/SageMaker/logs/route_probe.log        ends RUN_ROUTE_PROBE DONE
# Re-makes the best ranking so far (review-match w_rev 0.2 + era median with per-item certainty, Kaggle 0.83059),
# dumps its top-50 and writes two Kaggle files (see route_probe.py): the 10 best train products of every query and
# the 10 best other products. Their two Kaggle scores added = the score with a perfect
# 'is the answer a train product?' switch.
set -euo pipefail
cd "$(dirname "$0")"
O=${OUT_DIR:-../v2_outputs}
ERA=${ERA:-era_cal.py}
U=${UNION:-$O/union_test_seen_r0.2.npz}
BASE=${BASE:-$O/submission_cal_r0.2_median_cal.csv}
ls -l $U $BASE $ERA route_probe.py
python $ERA --union $U --mode test --known 1 --known_feat median --lam 1.0 --lam_known 1.0 --era_cal 1 \
  --dump $O/era_dump_test_cal.npz --era_out $O/era_pred_route --out $O/route_base_check.csv 2>&1 | grep -E "^ERA test|wrote|Error|Traceback"
cmp -s $BASE $O/route_base_check.csv && echo "ROUTE_REPRO OK: the dumped ranking is the $(basename $BASE) ranking" \
  || { echo "ROUTE_REPRO DIFF: the dump is not the ranking of $BASE"; exit 1; }
python route_probe.py --dump $O/era_dump_test_cal.npz --out_prefix $O/submission_route --base $BASE
ls -l $O/submission_route_trainonly10.csv $O/submission_route_otheronly10.csv
echo "RUN_ROUTE_PROBE DONE $(date)"
