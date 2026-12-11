#!/usr/bin/env bash
# Continuation of the listwise reranker (reviews + candidate list in ONE input, candidates compared with each other).
# The first run (lw1) was one pass with lists of 20 candidates and its val score was still rising at the end. This run
# (lw2) starts from lw1's weights and trains one more pass over the 18k split-train queries, lists of 20 candidates,
# in a new query order with new negatives.
#   bash v2/job.sh lw2 bash run_lw2.sh                 log ~/SageMaker/logs/lw2.log, ends RUN_LW2 DONE
#   EPOCHS=0.5 bash v2/job.sh lw2 bash run_lw2.sh      half a pass (about half the time)
#   K_MIX=20,30 ...                                    lists of 20 and 30 candidates in turn (about 3 h for one pass)
#   TEST_AFTER=1 ...                                   then score the TEST lists and write Kaggle files (run_lw_test.sh)
#   STOP_PATIENCE=0 ...                                never stop early
# Does more training teach anything the rest of the pipeline does not already get right?  Every 750 steps a LW_TRACK
# line shows, on a prior that treats train products like all others: listwise alone, the share of queries listwise hits
# where the prior misses, and prior + listwise. Step 0 = lw1. After STOP_PATIENCE (2) evaluations in a row without
# progress over step 0 the training stops by itself (LW_STOP) and the model of that step is saved.
# GPU: about 2.3 h for one pass of lists of 20 (lw1's real time; read the ETA in the "LW step" lines), + 1-1.5 h with TEST_AFTER=1.
# Resumable: training restarts from v2_outputs/lw_<TAG>/last.pt (same command). Out of memory -> LW_ARGS="--max_cells 20".
# Nothing here changes the main pipeline.
set -euo pipefail
cd "$(dirname "$0")"
O=${OUT_DIR:-../v2_outputs}
TAG=${TAG:-lw2}
INIT=${INIT:-$O/lw_lw1/weights.pt}
K_MIX=${K_MIX:-20}
EPOCHS=${EPOCHS:-1.0}
LR=${LR:-1e-5}            # half of the first run's peak: this is a continuation, not a fresh start
HEAD_LR=${HEAD_LR:-5e-5}
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
ls -l $INIT $O/train_cross_top50.npz $O/era_dump_val.npz listwise_rerank.py
grep -q stop_patience listwise_rerank.py || { echo "listwise_rerank.py has no --stop_patience: fetch it from branch claude/project-thread-bpwns6"; exit 1; }
FREE=$(df -Pk $O | tail -1 | awk '{print int($4/1048576)}')
echo "free space under $O: ${FREE} GB (the run needs about 4.5 GB at its peak: checkpoint 1.7 GB twice while it is replaced + weights 0.6 GB)"
[ -f $O/lw_$TAG/weights.pt ] || [ "$FREE" -ge 5 ] || [ -f $O/lw_$TAG/last.pt ] || { echo "RUN_LW2: less than 5 GB free, stop and free space first"; exit 1; }
COMMON="--init $INIT --k_mix $K_MIX --seed 43 --lr $LR --head_lr $HEAD_LR ${LW_ARGS:-}"
if [ ! -f $O/lw_$TAG/weights.pt ] && [ ! -f $O/lw_$TAG/last.pt ]; then
  echo "== 1/2 smoke test, 64 queries (catches out-of-memory before the long run) $(date)"
  python listwise_rerank.py --tag ${TAG}_smoke --limit 64 --eval_every 8 --save_every 100 --eval_k 20 30 $COMMON 2>&1 | grep -E "LW (train|init|step)|LW_FINAL|Error|Traceback|out of memory" || true
  [ -f $O/lw_${TAG}_smoke/weights.pt ] || { echo "RUN_LW2: the smoke test did not finish (see the lines above)"; exit 1; }
  rm -rf $O/lw_${TAG}_smoke $O/lw_${TAG}_smoke_manifest.json
fi
echo "== 2/2 training + val evaluation (watch the ETA in the 'LW step' lines) $(date)"
[ -f $O/lw_$TAG/weights.pt ] || python listwise_rerank.py --tag $TAG --epochs $EPOCHS --eval_every ${EVAL_EVERY:-750} --eval_k 20 30 \
    --stop_patience ${STOP_PATIENCE:-2} $COMMON
echo "== val results (step 0 = the starting model lw1; LW_EVAL_NEUTRAL = on a prior that treats train products like all others)"
grep -E "LW_EVAL|LW_FINAL" $O/lw_$TAG/train.log | cut -c1-600 | tail -24
echo "== progress over the run (one line per evaluation)"
grep -E "LW_TRACK|LW_STOP" $O/lw_$TAG/train.log
if [ "${TEST_AFTER:-0}" = 1 ]; then
  K=$(python - <<PY
import json
m = json.load(open('$O/lw_${TAG}_manifest.json'))['val_neutral_gain']
print(30 if m.get('30', -1) > m.get('20', -1) + 0.002 else 20)
PY
)
  echo "== test scoring with lists of $K candidates (chosen from the val gain over the class-neutral prior) $(date)"
  TAG=$TAG LW_K=$K bash run_lw_test.sh
fi
echo "RUN_LW2 DONE $(date)"
