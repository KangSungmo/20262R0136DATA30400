#!/usr/bin/env bash
# Per-review / per-sentence CE diagnostic on the rented GPU pod (val only, ~0.3-0.5 h GPU on an H100).
#   . /workspace/pod_env.sh && read -s GH_TOKEN && export GH_TOKEN
#   bash pod_crd.sh                 log /workspace/logs/pod_crd.log, last line POD_CRD DONE (or POD_CRD FAILED)
#   LIMIT=300 bash pod_crd.sh       pilot on the first 300 val queries (~5 min GPU), out dir ce_review_diag_n300
#   STOP=1 bash pod_crd.sh          stop the pod afterwards
# Needs in v2_outputs (pulled from the draft release pod-io when missing): era_dump_val.npz, cross_epoch02_weights.pt;
# optional lw_lwx/val_scores_k20.npz (adds the lwx base). Resumable: rerun the same command.
# Pushes ce_review_diag/{full,rev,sent}.npz + the log to pod-io.
set -uo pipefail
cd "$(dirname "$0")"
W=${W:-/workspace}; LOG=$W/logs/pod_crd.log; mkdir -p $W/logs
if [ -z "${POD_INNER:-}" ]; then
  [ -n "${GH_TOKEN:-}" ] || { echo "GH_TOKEN is not set: read -s GH_TOKEN && export GH_TOKEN"; exit 1; }
  if pgrep -f "[l]istwise_rerank.py|[p]od_run_lw.sh|[p]od_score_test.sh|[c]e_review_diag.py|[c]ross_rerank.py" | grep -vq "^$$\$"; then
    echo "a GPU job is already running on this pod:"; pgrep -af "[l]istwise_rerank.py|[p]od_run_lw.sh|[p]od_score_test.sh|[c]e_review_diag.py|[c]ross_rerank.py"; exit 1; fi
  [ -f $LOG ] && mv $LOG $LOG.$(date +%m%d_%H%M%S)
  POD_INNER=1 setsid nohup bash "$0" > $LOG 2>&1 < /dev/null &
  sleep 1; echo "started (pid $!), log: $LOG"; echo "watch: tail -f $LOG   (done = POD_CRD DONE)"; exit 0
fi
O=${OUT_DIR:-../v2_outputs}
fail() { echo "POD_CRD FAILED: $* $(date)"; exit 1; }
echo "pod_crd | $(git log --oneline -1) | $(date)"; nvidia-smi --query-gpu=name,memory.used --format=csv,noheader
S=${S:-/workspace/sm/20262R0136DATA30400/v2_outputs}     # work-backup restore (rr01 bi-encoder lives there)
for f in era_dump_val.npz cross_epoch02_weights.pt; do
  [ -f $O/$f ] || { [ -f $S/$f ] && ln -s $S/$f $O/$f; } || python pod_io.py pull $f || fail "no $f"; done
BE="--be_model $S/dense_val_rr01_model --be_doc $S/dense_val_rr01.npz"
ls -ld $S/dense_val_rr01_model $S/dense_val_rr01.npz || echo "no rr01 bi-encoder under $S: BE-pick variant will be skipped"
[ -f $O/lw_lwx/val_scores_k20.npz ] || python pod_io.py pull lw_lwx/val_scores_k20.npz || echo "no lwx val scores: lwx base skipped"
python ce_review_diag.py $BE --limit 8 --k 5 --out $O/ce_review_diag_smoke || fail "smoke test"
rm -rf $O/ce_review_diag_smoke
D=$O/ce_review_diag${LIMIT:+_n$LIMIT}
python ce_review_diag.py $BE ${LIMIT:+--limit $LIMIT} --out $D || fail "ce_review_diag.py"
cp $LOG $D/run.log
python pod_io.py push $D/full.npz $D/rev.npz $D/sent.npz $(ls $D/be_sent.npz 2>/dev/null) $D/run.log || fail "push"
echo "POD_CRD DONE $(date)"
if [ "${STOP:-0}" = 1 ]; then echo "stopping this pod"; runpodctl stop pod "$RUNPOD_POD_ID"; fi
