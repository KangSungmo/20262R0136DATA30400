#!/usr/bin/env bash
# Listwise continuation runs on the rented GPU pod, one after the other, each result pushed to the draft release pod-io.
#   . /workspace/pod_env.sh && read -s GH_TOKEN && export GH_TOKEN
#   bash pod_run_lw.sh                                  lists of 20 (TAG lw2)            log /workspace/logs/pod_lw.log
#   RUNS="lw2mix:20,30" bash pod_run_lw.sh              only the 20/30 mix (TAG lw2mix)
#   RUNS="lw2:20 lw2mix:20,30" bash pod_run_lw.sh       both, one after the other (never two GPU jobs at once)
#   STOP=1 ...                                          stop the pod when everything is done (billing of the GPU ends)
# Each run = run_lw2.sh (smoke test, one pass, LW_TRACK every 750 steps, stops by itself after 2 evaluations without
# progress) and then pushes lw_<TAG>/{weights.pt,train.log,track.json,val_scores_k*.npz} + lw_<TAG>_manifest.json.
# Resumable: the same command continues from lw_<TAG>/last.pt; a run whose weights.pt exists is only re-pushed.
# Last log line: POD_LW DONE (success) or POD_LW FAILED.
set -uo pipefail
cd "$(dirname "$0")"
W=${W:-/workspace}; LOG=$W/logs/pod_lw.log; mkdir -p $W/logs
if [ -z "${POD_INNER:-}" ]; then
  [ -n "${GH_TOKEN:-}" ] || { echo "GH_TOKEN is not set (needed to push the results): read -s GH_TOKEN && export GH_TOKEN"; exit 1; }
  if pgrep -f "[l]istwise_rerank.py|[p]od_run_lw.sh|[p]od_score_test.sh" | grep -vq "^$$\$"; then
    echo "a GPU job is already running on this pod:"; pgrep -af "[l]istwise_rerank.py|[p]od_run_lw.sh|[p]od_score_test.sh"; exit 1; fi
  [ -f $LOG ] && mv $LOG $LOG.$(date +%m%d_%H%M%S)      # never reuse a log that already has a DONE line
  POD_INNER=1 setsid nohup bash "$0" > $LOG 2>&1 < /dev/null &
  sleep 1; echo "started (pid $!), log: $LOG"; echo "watch: tail -f $LOG     (Ctrl+C leaves the job running; done = POD_LW DONE)"
  exit 0
fi
O=${OUT_DIR:-../v2_outputs}
echo "pod_run_lw | $(git log --oneline -1) | $(date)"
nvidia-smi --query-gpu=name,memory.used --format=csv,noheader
fail() { echo "POD_LW FAILED: $* $(date)"; exit 1; }
# 80 GB GPU: same 4 queries per AdamW step as lw1 (micro*accum = 4), but in ONE forward and without gradient
# checkpointing (recomputing activations only saves memory); larger val batches. Same optimisation, less time.
# The smoke test in run_lw2.sh catches out-of-memory. FAST=0 = the L4 settings.
MEM=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1)
if [ "${FAST:-1}" = 1 ] && [ "${MEM:-0}" -ge 70000 ]; then
  export LW_ARGS="${LW_ARGS:-} --no_grad_ckpt --micro 4 --accum 1 --max_cells 80 --eval_bs 16"
fi
echo "extra listwise args: ${LW_ARGS:-none}"
# RUNSPEC = runs separated by ';', each  TAG|K_MIX|INIT|LR|HEAD_LR|STOP_PATIENCE|extra listwise args  (empty field = default)
#   e.g. RUNSPEC="lwx|20|||1e-4|0|--cross_layers 2;lwr|20||||0|--loss_prior_w 1"
# RUNS (older form) = space-separated TAG:K_MIX
SPEC=${RUNSPEC:-$(for r in ${RUNS:-lw2:20}; do printf '%s|%s|||||;' "${r%%:*}" "${r#*:}"; done)}
IFS=';' read -ra RUNLIST <<< "$SPEC"
for run in "${RUNLIST[@]}"; do
  [ -n "${run// /}" ] || continue
  IFS='|' read -r TAG KM RINIT RLR RHLR RSP REXTRA <<< "$run"
  echo; echo "######## run $TAG (lists of ${KM:-20}; init ${RINIT:-lw1}; lr ${RLR:-default}/${RHLR:-default}; stop patience ${RSP:-2}; args ${REXTRA:-none}) $(date)"
  env TAG=$TAG K_MIX=${KM:-20} ${RINIT:+INIT=$RINIT} ${RLR:+LR=$RLR} ${RHLR:+HEAD_LR=$RHLR} ${RSP:+STOP_PATIENCE=$RSP} \
      LW_ARGS="${LW_ARGS:-} ${REXTRA:-}" bash run_lw2.sh || fail "run_lw2.sh for $TAG"
  [ -f $O/lw_$TAG/weights.pt ] || fail "no $O/lw_$TAG/weights.pt after the run"
  F="$O/lw_$TAG/weights.pt $O/lw_$TAG/train.log $O/lw_${TAG}_manifest.json $(ls $O/lw_$TAG/track.json $O/lw_$TAG/val_scores_k*.npz 2>/dev/null)"
  python pod_io.py push $F || fail "push of $TAG"
  echo "== $TAG pushed to the draft release pod-io $(date)"
done
echo "POD_LW DONE $(date)"
if [ "${STOP:-0}" = 1 ]; then
  echo "stopping this pod"; runpodctl stop pod "$RUNPOD_POD_ID"
fi
