#!/usr/bin/env bash
# Listwise scores of the TEST lists on the pod (GPU part of run_lw_test_cut.sh); CPU parts stay on acct2.
# Needs v2_outputs/era_dump_test_cut<ARM>.npz in the draft release pod-io, pushed from acct2 (made there by step 1
# of run_lw_test_cut.sh, after the candidate-cut comparison) and lw_<TAG>/weights.pt on this pod.
#   . /workspace/pod_env.sh && read -s GH_TOKEN && export GH_TOKEN
#   ARM=A TAG=lw2 bash pod_score_test.sh            log /workspace/logs/pod_score.log, last line POD_SCORE DONE
#   LW_K=30 ...  lists of 30 (file gets _k30)   PERMS=1 ...  one candidate order (about half the time)   STOP=1 ...  stop the pod
# Result: v2_outputs/<TAG>_test_scores[_k30]_cut<ARM>.npz, pushed to pod-io (the name run_lw_test_cut.sh looks for).
# Resumable (listwise scoring continues from its .partial.npz).
set -uo pipefail
cd "$(dirname "$0")"
W=${W:-/workspace}; LOG=$W/logs/pod_score.log; mkdir -p $W/logs
if [ -z "${POD_INNER:-}" ]; then
  [ -n "${GH_TOKEN:-}" ] || { echo "GH_TOKEN is not set: read -s GH_TOKEN && export GH_TOKEN"; exit 1; }
  : "${ARM:?set ARM=A or ARM=B (the winner of the candidate-cut comparison)}"
  if pgrep -f "[l]istwise_rerank.py|[p]od_run_lw.sh|[p]od_score_test.sh" | grep -vq "^$$\$"; then
    echo "a GPU job is already running on this pod:"; pgrep -af "[l]istwise_rerank.py|[p]od_run_lw.sh|[p]od_score_test.sh"; exit 1; fi
  [ -f $LOG ] && mv $LOG $LOG.$(date +%m%d_%H%M%S)
  POD_INNER=1 setsid nohup bash "$0" > $LOG 2>&1 < /dev/null &
  sleep 1; echo "started (pid $!), log: $LOG"; echo "watch: tail -f $LOG     (Ctrl+C leaves the job running; done = POD_SCORE DONE)"
  exit 0
fi
O=${OUT_DIR:-../v2_outputs}
TAG=${TAG:-lw2}; K=${LW_K:-20}
SUF=$([ "$K" = 20 ] && echo "" || echo "_k$K")_cut$ARM
DUMP=era_dump_test_cut$ARM.npz
SC=$O/${TAG}_test_scores$SUF.npz
fail() { echo "POD_SCORE FAILED: $* $(date)"; exit 1; }
echo "pod_score_test | TAG $TAG ARM $ARM K $K | $(git log --oneline -1) | $(date)"
[ -f $O/lw_$TAG/weights.pt ] || python pod_io.py pull lw_$TAG/weights.pt || fail "no lw_$TAG/weights.pt"
python pod_io.py pull $DUMP || fail "$DUMP is not in pod-io yet (push it from acct2 first)"
[ -f $SC ] || python listwise_rerank.py --tag $TAG --score_dump $O/$DUMP --score_out $SC --score_k $K --eval_perms ${PERMS:-2} \
  || fail "listwise scoring"
python pod_io.py push $SC || fail "push of $(basename $SC)"
echo "POD_SCORE DONE $(date)"
if [ "${STOP:-0}" = 1 ]; then
  echo "stopping this pod"; runpodctl stop pod "$RUNPOD_POD_ID"
fi
