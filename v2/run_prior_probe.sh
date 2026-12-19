#!/usr/bin/env bash
# CPU only, about 3 minutes (seconds if run_route_probe.sh already made the dump), may run while a GPU job is running.
# DIAGNOSTIC, nothing here changes the main pipeline.
#   cd v2 && bash run_prior_probe.sh 2>&1 | tee ~/SageMaker/logs/prior_probe.log        ends RUN_PRIOR_PROBE DONE
# Train has 20, 35 or 190 products per category, test has about 40 queries in every category. prior_probe.py lowers the
# train products of the larger categories (lam * log(20 / n_c)) in the best ranking so far (Kaggle 0.83059) and writes
# submission_prior_lam0.5.csv and submission_prior_lam1.csv; it also prints how often train products of each
# category size are named as top-1.
set -euo pipefail
cd "$(dirname "$0")"
O=${OUT_DIR:-../v2_outputs}
ERA=${ERA:-era_cal.py}
U=${UNION:-$O/union_test_seen_r0.2.npz}
BASE=${BASE:-$O/submission_cal_r0.2_median_cal.csv}
DUMP=$O/era_dump_test_cal.npz
ls -l $U $BASE $ERA prior_probe.py
if [ ! -f $DUMP ]; then
  python $ERA --union $U --mode test --known 1 --known_feat median --lam 1.0 --lam_known 1.0 --era_cal 1 \
    --dump $DUMP --era_out $O/era_pred_route --out $O/route_base_check.csv 2>&1 | grep -E "^ERA test|wrote|Error|Traceback"
  cmp -s $BASE $O/route_base_check.csv && echo "PRIOR_REPRO OK: the dumped ranking is the $(basename $BASE) ranking" \
    || { echo "PRIOR_REPRO DIFF: the dump is not the ranking of $BASE"; rm -f $DUMP; exit 1; }
fi
python prior_probe.py --dump $DUMP --out_prefix $O/submission_prior --lams ${LAMS:-0.5 1.0}
ls -l $O/submission_prior_lam*.csv
echo "RUN_PRIOR_PROBE DONE $(date)"
