#!/usr/bin/env bash
# One-off queue on the pod (12-11): waits for the running listwise jobs to end, updates the checkout, CPU check of the new
# head, test scoring of lw2/lw2mix on arm B (if the dump is in pod-io), then the new runs of RUNSPEC_NEXT.
# Log /workspace/logs/after_mix.log, ends AFTER_MIX DONE.
. /workspace/pod_env.sh
echo "after_mix start $(date)"
until grep -qE "POD_LW (DONE|FAILED)" /workspace/logs/pod_lw.log; do sleep 20; done
while pgrep -f "[l]istwise_rerank.py|[p]od_run_lw.sh" >/dev/null; do sleep 10; done
echo "== update checkout $(date)"
cd /workspace/20262R0136DATA30400 && git fetch -q origin claude/project-thread-tbm4q6 && git checkout -q -B claude/project-thread-tbm4q6 FETCH_HEAD && git log --oneline -1
cd v2
echo "== CPU check of the cross-candidate head $(date)"
python tests/lw_head_check.py || { echo "AFTER_MIX FAILED: head check"; exit 1; }
echo "== CE epoch_02 weights for the fresh-start runs (v1.0 release, sha256 checked) $(date)"
[ -f ../v2_outputs/ce_epoch02.pt ] || TAG=v1.0 python pod_io.py pull ce_epoch02.pt || { echo "AFTER_MIX FAILED: ce_epoch02.pt"; exit 1; }
if python pod_io.py list 2>/dev/null | grep -q era_dump_test_cutB; then
  for T in lw2 lw2mix; do
    [ -f ../v2_outputs/lw_$T/weights.pt ] || continue
    echo "== test scoring $T on arm B $(date)"
    POD_INNER=1 ARM=B TAG=$T bash pod_score_test.sh 2>&1 | tail -4
  done
else
  echo "== era_dump_test_cutB not in pod-io yet: test scoring of lw2/lw2mix skipped for now"
fi
echo "== new runs $(date)"
POD_INNER=1 RUNSPEC="$RUNSPEC_NEXT" bash pod_run_lw.sh
echo "AFTER_MIX DONE $(date)"
