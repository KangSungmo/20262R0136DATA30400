#!/usr/bin/env bash
# GPU ~1 h. DIAGNOSTIC: does the listwise reranker lw1 (reviews + top-20 candidates in one input) help on the TEST set?
# Base ranking = the best Kaggle file so far (final + review-match w_rev 0.2 + era median lam 1/1, 0.82979).
#   bash v2/job.sh lwtest bash run_lw_test.sh        log ~/SageMaker/logs/lwtest.log, ends RUN_LW_TEST DONE
#   TAG=lw2 LW_K=30 bash v2/job.sh lwtest bash run_lw_test.sh     another model / lists of 30 (about 1.4x the time)
# Another base ranking (e.g. the winner of the candidate-cut comparison):
#   UNION=<union npz of that ranking> BASE=<its submission csv> BASE_TAG=<short name> ERA_ARGS="<its era flags>" ...
#   (files then carry _<BASE_TAG>: era_dump_test_<BASE_TAG>.npz, <TAG>_test_scores_<BASE_TAG>.npz, submission_<TAG>_<BASE_TAG>_*.csv)
#   PERMS=1 halves the GPU time (one candidate order instead of two averaged).
#   DUMP_ONLY=1 stops after the CPU step (writes the dump of the base ranking; the scoring can then run on another machine).
# Resumable: listwise scoring continues from v2_outputs/<TAG>_test_scores*.partial.npz.
set -euo pipefail
cd "$(dirname "$0")"
O=${OUT_DIR:-../v2_outputs}
TAG=${TAG:-lw1}
K=${LW_K:-20}
SUF=$([ "$K" = 20 ] && echo "" || echo "_k$K")       # files of the default (20) keep their old names
BT=${BASE_TAG:-}
[ -z "$BT" ] || SUF="${SUF}_$BT"
DUMP=$O/era_dump_test$([ -z "$BT" ] && echo "" || echo "_$BT").npz
ERA_ARGS=${ERA_ARGS:---known 1 --known_feat median --lam 1.0 --lam_known 1.0}
SC=$O/${TAG}_test_scores$SUF.npz
ERA=${ERA:-era_cal.py}
U=${UNION:-$O/union_test_seen_r0.2.npz}
BASE=${BASE:-$O/submission_seen_r0.2_d0.0_era.csv}
ls -l $U $ERA listwise_rerank.py lw_combine.py
[ -f $SC ] || ls -l $O/lw_$TAG/weights.pt      # weights are needed only when the scores are not there yet (they may come from another machine)
grep -q score_dump listwise_rerank.py || { echo "listwise_rerank.py has no --score_dump: fetch it from branch claude/project-thread-bpwns6"; exit 1; }
echo "== 1/3 dump of the test ranking (CPU) $(date)"
[ -f $DUMP ] || python $ERA --union $U --mode test $ERA_ARGS \
    --dump $DUMP --era_out $O/era_pred_lwtest$BT --out $O/lwtest_base_check$BT.csv 2>&1 | grep -E "^ERA test|wrote|Error|Traceback"
if [ -f $O/lwtest_base_check$BT.csv ] && [ -f $BASE ]; then
  cmp -s $BASE $O/lwtest_base_check$BT.csv && echo "LW_TEST_REPRO OK: the dumped ranking is the $(basename $BASE) ranking" || { echo "LW_TEST_REPRO DIFF: the dump is not the ranking of $BASE"; exit 1; }
fi
if [ "${DUMP_ONLY:-0}" = 1 ]; then
  ls -l $DUMP; echo "RUN_LW_TEST DUMP_ONLY DONE $(date)"; exit 0      # CPU part only: the GPU scoring runs elsewhere
fi
echo "== 2/3 listwise scores for the top-$K of every test query (GPU) $(date)"
[ -f $SC ] || python listwise_rerank.py --tag $TAG --score_dump $DUMP --score_out $SC --score_k $K --eval_perms ${PERMS:-2} ${LW_ARGS:-}
echo "== 3/3 submissions $(date)"
python lw_combine.py --dump $DUMP --scores $SC --prefix $O/submission_${TAG}$SUF --base $BASE
ls -l $O/submission_${TAG}${SUF}_*.csv
echo "RUN_LW_TEST DONE $(date)"
