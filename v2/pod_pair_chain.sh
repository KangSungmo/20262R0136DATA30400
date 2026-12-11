#!/usr/bin/env bash
# Overnight chain on the pod: smoke -> train + val per variant -> pick -> test scoring -> sync + check -> terminate the pod.
#   setsid nohup bash pod_pair_chain.sh > /workspace/logs/pair_chain.log 2>&1 < /dev/null &
# Variants: /workspace/pair_variants.txt (default "C B U"), re-read before each variant starts.
# /workspace/NO_TERMINATE present -> the pod is never removed by this script. Token: /workspace/.gh_token.
# Ends with PAIR_CHAIN DONE or PAIR_CHAIN FAILED; either way it goes on to the wrap-up.
set -uo pipefail
cd /workspace/20262R0136DATA30400/v2; source /workspace/venv/bin/activate; export HF_HOME=/workspace/hf
W=/workspace; O=../v2_outputs; S=/workspace/sm/20262R0136DATA30400/v2_outputs
export GH_TOKEN=$(cat $W/.gh_token)
[ -f $W/pair_variants.txt ] || echo "C B U" > $W/pair_variants.txt
TEST_ARGS="--test_dump ${TEST_DUMP:?} --test_lw ${TEST_LW:?} --test_base ${TEST_BASE:?}"
sync() { python pod_sync.py > $W/logs/pair_sync_$1.log 2>&1; tail -1 $W/logs/pair_sync_$1.log; }
main() {
  echo "== smoke $(date)"
  rm -rf $O/pair_C_smoke $O/submission_pairC_smoke_* $O/pair_pick_smoke.txt
  python pair_model.py --stage train --tag C --limit 64 --suffix _smoke || return 1
  python pair_model.py --stage val --tag C --limit 64 --suffix _smoke || return 1
  python pair_model.py --stage pick --tags C --suffix _smoke || return 1
  python pair_model.py --stage test --tag C --limit 32 --suffix _smoke $TEST_ARGS || return 1
  ls $O/submission_pairC_smoke_* || return 1
  rm -rf $O/pair_C_smoke $O/submission_pairC_smoke_* $O/pair_pick_smoke.txt
  echo "PAIR_SMOKE OK $(date)"
  DONE_V=""
  while true; do
    NEXT=""; for t in $(cat $W/pair_variants.txt); do case " $DONE_V " in *" $t "*) ;; *) NEXT=$t; break;; esac; done
    [ -z "$NEXT" ] && break
    echo "== variant $NEXT $(date)"
    python pair_model.py --stage train --tag $NEXT || return 1
    python pair_model.py --stage val --tag $NEXT || return 1
    DONE_V="$DONE_V $NEXT"; sync $NEXT
  done
  python pair_model.py --stage pick --tags "$(echo $DONE_V | tr ' ' ',')" || return 1
  for t in $(cat $O/pair_pick.txt); do
    echo "== test scoring $t $(date)"
    python pair_model.py --stage test --tag $t $TEST_ARGS || return 1
    sync test_$t
  done
}
main; RC=$?
[ $RC = 0 ] && echo "PAIR_CHAIN DONE $(date)" || echo "PAIR_CHAIN FAILED $(date)"
grep -h "PAIR_STATS\|PAIR_CKPT\|PAIR_QUICK\|PAIR_VAL\|PAIR_PICK\|PAIR_TEST\|PAIR FAILED" $W/logs/pair_chain.log > $W/logs/pair_summary.log
echo "== wrap-up $(date)"
pkill -f sync_loop.sh; sleep 2
while pgrep -f "python pod_sync.py" > /dev/null; do sleep 5; done
cp $W/logs/pair_chain.log $W/logs/pair_chain_final.log
python pod_sync.py > $W/logs/pair_sync_final.log 2>&1; tail -1 $W/logs/pair_sync_final.log
python $W/check_sync.py > $W/logs/pair_check.log 2>&1; CRC=$?; grep "synced OK\|MISSING\|above 2GB" $W/logs/pair_check.log
if [ $RC != 0 ]; then echo "failed run: waiting 60 min before the pod is removed (touch $W/NO_TERMINATE to keep it)"; sleep 3600; fi
if [ $CRC = 0 ] && grep -q "^MISSING/size mismatch: 0$" $W/logs/pair_check.log && grep -q "^above 2GB: 0$" $W/logs/pair_check.log && [ ! -f $W/NO_TERMINATE ]; then
  echo "PAIR_WRAPUP OK: backup verified, removing the pod $(date)"; sleep 5
  shred -u $W/.gh_token
  runpodctl remove pod "$RUNPOD_POD_ID" || { echo "remove failed, trying stop"; runpodctl stop pod "$RUNPOD_POD_ID"; }
else
  echo "PAIR_WRAPUP: pod NOT removed (check rc $CRC, NO_TERMINATE $( [ -f $W/NO_TERMINATE ] && echo yes || echo no )) $(date)"
fi
