#!/usr/bin/env bash
# CPU only, about a minute. DIAGNOSTIC files on top of the best ranking so far: date-aware candidate cut + listwise
# re-ordering of the top-20 ("fit" combination, Kaggle 0.84520). Nothing here changes the main pipeline.
#   cd v2 && bash run_prior4_probe.sh 2>&1 | tee ~/SageMaker/logs/prior4_probe.log        ends RUN_PRIOR4_PROBE DONE
# Needs ../v2_outputs/era_dump_test_cutB.npz + lw1_test_scores_cutB.npz (both made by the lw1 test run), match_lib.py.
# 1) lw_combine.py re-makes submission_lw1_cutB_*.csv (must be identical) and saves the fit combination as a dump;
# 2) prior_probe.py adds the category-size prior (0.83059 -> 0.83704 on the older ranking) on top of it:
#    submission_prior_lw1fit_full_lam0.5.csv / _lam1.csv    train candidates + lam * log(60 / n_c)
#    submission_prior_lw1fit_match_T0.5.csv / _T1.csv     prior + "a product is the answer of at most one query"
set -euo pipefail
cd "$(dirname "$0")"
O=${OUT_DIR:-../v2_outputs}
TAG=${TAG:-lw1}; ARM=${ARM:-B}
BASE=$O/submission_${TAG}_cut${ARM}_fit.csv
DUMP=$O/era_dump_test_cut$ARM.npz; SC=$O/${TAG}_test_scores_cut$ARM.npz
FIT=$O/era_dump_test_cut${ARM}_${TAG}fit.npz
PFX=${PFX:-$O/submission_prior_${TAG}fit}
ls -l $DUMP $SC lw_combine.py prior_probe.py match_lib.py
mkdir -p $O/prior4_tmp
python lw_combine.py --dump $DUMP --scores $SC --prefix $O/prior4_tmp/check --dump_fit $FIT | grep -E "wrote $FIT|Error|Traceback" || true
if [ -f $BASE ]; then
  cmp -s $O/prior4_tmp/check_fit.csv $BASE && echo "PRIOR4_REPRO OK: the saved dump gives $(basename $BASE)" \
    || { echo "PRIOR4_REPRO DIFF: re-made fit file differs from $BASE"; exit 1; }
else
  # no reference file on this machine (e.g. a pod that re-scored the lists itself): keep the re-made fit file under its
  # own name; uploading it to Kaggle tells whether the re-scored lists still give about 0.8452
  BASE=$O/submission_${TAG}_cut${ARM}_fit_remade.csv; cp $O/prior4_tmp/check_fit.csv $BASE
  echo "PRIOR4_REPRO SKIPPED: no reference fit file here; re-made one written to $BASE (upload it to compare with 0.84520)"
fi
rm -rf $O/prior4_tmp
python prior_probe.py --dump $FIT --out_prefix $PFX --base_check $BASE --lams --full_lams ${FULL_LAMS:-0.5 1} \
  --match_T ${MATCH_T:-0.5 1}
ls -l ${PFX}_*.csv
echo "RUN_PRIOR4_PROBE DONE $(date)"
