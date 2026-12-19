#!/usr/bin/env bash
# Pair-model retry on the pod (arms SC = CE epoch_02 init, 1 epoch; SR = raw ModernBERT-base init, 3 epochs): smoke -> per arm train + val + sync.
# Val only: no pick, no test scoring, and this script never stops or removes the pod.
# setsid nohup bash pod_pair_retry.sh > /workspace/logs/pair_retry.log 2>&1 < /dev/null &
# Token: /workspace/.gh_token. Ends with PAIR_RETRY DONE or PAIR_RETRY FAILED, then writes logs/pair_retry_summary.log and does a last sync.
set -uo pipefail
cd /workspace/20262R0136DATA30400/v2; source /workspace/venv/bin/activate; export HF_HOME=/workspace/hf
W=/workspace; O=../v2_outputs; INIT=${INIT:-$O/cross_epoch02_weights.pt}      # CE epoch_02 (v1.0 asset ce_epoch02.pt is the same file)
[ -f "$INIT" ] || { echo "PAIR_RETRY FAILED: no $INIT"; exit 1; }
export GH_TOKEN=$(cat $W/.gh_token)
sync() { python pod_sync.py > $W/logs/pair_retry_sync_$1.log 2>&1; tail -1 $W/logs/pair_retry_sync_$1.log; }
main() {
 echo "== smoke $(date)"
 rm -rf $O/pair_SC_smoke
 python pair_model.py --init $INIT --stage train --tag SC --limit 300 --suffix _smoke || return 1
 python pair_model.py --init $INIT --stage val --tag SC --limit 64 --suffix _smoke || return 1
 rm -rf $O/pair_SC_smoke
 echo "PAIR_SMOKE OK $(date)"
 for t in SC SR; do
  echo "== arm $t $(date)"
  python pair_model.py --init $INIT --stage train --tag $t || return 1
  python pair_model.py --init $INIT --stage val --tag $t || return 1
  sync $t
 done
}
main; RC=$?
[ $RC = 0 ] && echo "PAIR_RETRY DONE $(date)" || echo "PAIR_RETRY FAILED $(date)"
grep -h "PAIR_TOL\|PAIR_SUBSET\|PAIR_STATS\|PAIR_BALANCE\|PAIR_CKPT\|PAIR_QUICK\|PAIR_VAL\|PAIR FAILED" $W/logs/pair_retry.log > $W/logs/pair_retry_summary.log
cp $W/logs/pair_retry.log $W/logs/pair_retry_final.log
sync final
echo "PAIR_RETRY WRAPPED $(date)"
