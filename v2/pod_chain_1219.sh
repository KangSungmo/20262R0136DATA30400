#!/usr/bin/env bash
# 12-19 val experiments, one command per rented H100 (all VAL ONLY; nothing touches the test queries):
#   CHAIN=A bash pod_chain_1219.sh   large raw BE with products at 512 tokens (arm mbL5) -> whole pipeline -> large CE before lwx
#   CHAIN=B bash pod_chain_1219.sh   large CE before lwx on the existing arm mbL ; arm mbL re-encoded at 512 (no training) ;
#                                    large MS MARCO-start BE at 512 (arm mbmL5, for the two-BE sum)
#   CHAIN=C bash pod_chain_1219.sh   large CE trained from the raw MLM checkpoint (ceLr) -> before lwx on arm mbL
# log /workspace/logs/chain_<X>.log (one line per step; each step has its own log) ; last line "CHAIN <X> DONE".
set -uo pipefail
export PYTHONUNBUFFERED=1
cd "$(dirname "$0")"
W=${W:-/workspace}; mkdir -p $W/logs
: "${CHAIN:?set CHAIN=A|B|C}"
LOG=$W/logs/chain_$CHAIN.log
[ -n "${GH_TOKEN:-}" ] || export GH_TOKEN=$(cat $W/.gh_token 2>/dev/null || true)
if [ -z "${CHAIN_INNER:-}" ]; then
  [ -n "${GH_TOKEN:-}" ] || { echo "GH_TOKEN is not set"; exit 1; }
  export CHAIN
  CHAIN_INNER=1 setsid nohup bash "$0" > $LOG 2>&1 < /dev/null &
  sleep 1; echo "started (pid $!), log: $LOG     (done = CHAIN $CHAIN DONE)"
  exit 0
fi
V2=$(pwd); [ -f $W/pod_env.sh ] && . $W/pod_env.sh; cd $V2
export POD_INNER=1 OUT_DIR=${OUT_DIR:-$(cd ../v2_outputs 2>/dev/null && pwd || echo $V2/../v2_outputs)}
mkdir -p $OUT_DIR
CEL="ceL:joe32140/ModernBERT-large-msmarco"
step() { local n=$1; shift; echo "== $n start $(date)"; env "$@" > $W/logs/$n.log 2>&1; echo "== $n end $(date) | $(tail -1 $W/logs/$n.log | cut -c1-140)"; }
echo "pod_chain_1219 | chain $CHAIN | $(git log --oneline -1) | $(date)"
case $CHAIN in
  A) step be_probe_mbL5 ARMS=mbL5 bash pod_be_probe.sh
     step be_e2e_mbL5 ARM=mbL5 bash pod_be_e2e.sh
     step gate_mbL5_ceL ARM=mbL5 CE=$CEL bash pod_gate.sh ;;
  B) step gate_mbL_ceL ARM=mbL CE=$CEL bash pod_gate.sh
     step be_xlen_mbLi512 ARM=mbL DLEN=512 bash pod_be_xlen.sh
     step be_probe_mbmL5 ARMS=mbmL5 bash pod_be_probe.sh ;;
  C) step ce_new_ceLr TAG=ceLr BACKBONE=answerdotai/ModernBERT-large EPOCHS=1 LR=1e-5 MICRO=2 ACCUM=2 bash pod_ce_new.sh
     step gate_mbL_ceLr ARM=mbL CE=ceLr:answerdotai/ModernBERT-large bash pod_gate.sh ;;
  *) echo "unknown chain $CHAIN"; exit 1 ;;
esac
echo "CHAIN $CHAIN DONE $(date)"
