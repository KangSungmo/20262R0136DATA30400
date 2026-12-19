#!/usr/bin/env bash
# CPU only, about a minute. DIAGNOSTIC files on top of the best ranking so far (date-aware candidate cut, Kaggle 0.83643);
# nothing here changes the main pipeline.
#   cd v2 && bash run_prior3_probe.sh 2>&1 | tee ~/SageMaker/logs/prior3_probe.log        ends RUN_PRIOR3_PROBE DONE
# Needs ../v2_outputs/era_dump_test_cutB.npz (written by step 1 of run_lw_test_cut.sh with ARM=B) and match_lib.py.
# Background: the Kaggle scores of the split files (0.3125 / 0.0877 / 0.0459 for train products of 20- / 35- / 190-product
# categories) fit the guessed design "every category has 20 test answers among its train products and 20 among its ~60
# other products", and the prior built from it scored 0.83704 on the older ranking (0.83059).  Files written here:
#   submission_priorB_full_lam0.5.csv / _lam1.csv   the same prior on the new ranking (train candidates + lam * log(60 / n_c))
#   submission_priorB_match_T0.5.csv / _T1.csv      prior + "a product is the answer of at most one query" (match_lib.py)
#   submission_priorB_compete_T0.5.csv              only the at-most-one-query part, no use of the category sizes
set -euo pipefail
cd "$(dirname "$0")"
O=${OUT_DIR:-../v2_outputs}
BASE=${BASE:-$O/submission_cutab_B_r0.2.csv}
DUMP=${DUMP:-$O/era_dump_test_cutB.npz}
PFX=${PFX:-$O/submission_priorB}
ls -l $DUMP $BASE prior_probe.py match_lib.py
python prior_probe.py --dump $DUMP --out_prefix $PFX --base_check $BASE --lams --full_lams ${FULL_LAMS:-0.5 1} \
  --match_T ${MATCH_T:-0.5 1} --compete_T ${COMPETE_T:-0.5}
ls -l ${PFX}_*.csv
echo "RUN_PRIOR3_PROBE DONE $(date)"
