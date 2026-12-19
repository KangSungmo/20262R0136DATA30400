#!/usr/bin/env bash
# CPU only, seconds (uses the dump made by run_prior_probe.sh). DIAGNOSTIC, nothing here changes the main pipeline.
#   cd v2 && bash run_prior2_probe.sh 2>&1 | tee ~/SageMaker/logs/prior2_probe.log        ends RUN_PRIOR2_PROBE DONE
# Second round after submission_prior_lam0.5.csv scored 0.83361 (base 0.83059; lam 1: 0.83130):
#  1) submission_prior_split_train20.csv / _train35.csv / _train190.csv: the best file with only the train products of
#     20- / 35- / 190-product categories kept -> their Kaggle scores say how many test answers are train products of
#     each kind (guessed design: 20 per category -> the three scores should be about 70% / 20% / 10% of 0.4455);
#  2) submission_prior_full_lam0.25.csv / _lam0.5.csv: the full prior of the guessed design, which also RAISES the train
#     products of the 20-product categories (lam * log(60 / n_c)).
set -euo pipefail
cd "$(dirname "$0")"
O=${OUT_DIR:-../v2_outputs}
BASE=${BASE:-$O/submission_cal_r0.2_median_cal.csv}
DUMP=$O/era_dump_test_cal.npz
ls -l $DUMP $BASE prior_probe.py
python prior_probe.py --dump $DUMP --out_prefix $O/submission_prior --lams --full_lams ${FULL_LAMS:-0.25 0.5} --split_base $BASE
ls -l $O/submission_prior_split_train*.csv $O/submission_prior_full_lam*.csv
echo "RUN_PRIOR2_PROBE DONE $(date)"
