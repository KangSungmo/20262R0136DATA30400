#!/usr/bin/env bash
# CPU only, about 2 minutes, may run while a GPU job is running. DIAGNOSTIC, nothing here changes the main pipeline.
#   cd v2 && bash run_seen2_diag.sh 2>&1 | tee ~/SageMaker/logs/seen2_diag.log        ends RUN_SEEN2_DIAG DONE
# About 40% of the test answers are train products (products whose five train reviews we have). rr_detect.py answers:
#  1) how much of the Kaggle score of the best file comes from those answers: writes submission_split_trainonly.csv,
#     the best file with every product WITHOUT train reviews replaced by a filler -> upload it, its score is the part
#     of the best score that comes from train-product answers;
#  2) can the review vectors of the bi-encoder (rr01, trained to pull review groups of one product together) or BM25
#     tell that a query's answer is a train product and which one: RRDET lines + submission_rrdet_*.csv, the best file
#     with the confidently matched train product put into the top-10 where it was missing.
set -euo pipefail
cd "$(dirname "$0")"
O=${OUT_DIR:-../v2_outputs}
SUB=${SUB:-$O/submission_cal_r0.2_median_cal.csv}     # Kaggle 0.83059
DENSE=${DENSE:-$O/dense_val_rr01.npz}
ls -l $SUB $DENSE $O/rev_topk.npz rr_detect.py
python rr_detect.py --dense $DENSE --rev $O/rev_topk.npz --sub $SUB \
  --split_out $O/submission_split_trainonly.csv --out_prefix $O/submission_rrdet --n_files ${N_FILES:-1}
ls -l $O/submission_split_trainonly.csv $O/submission_rrdet_*.csv
echo "RUN_SEEN2_DIAG DONE $(date)"
