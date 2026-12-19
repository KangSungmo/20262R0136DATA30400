#!/usr/bin/env bash
# 12-19 val experiments, one command per rented H100 (all VAL ONLY; nothing touches the test queries):
#   CHAIN=A bash pod_chain_1219.sh   large raw BE with products at 512 tokens (arm mbL5) -> whole pipeline -> large CE before lwx
#   CHAIN=B bash pod_chain_1219.sh   large CE before lwx on the existing arm mbL ; large MS MARCO-start BE at 512 (arm mbmL5) ;
#                                    the two 512 BEs as one through the whole pipeline + large CE ; arm mbL re-encoded at 512
#   CHAIN=C bash pod_chain_1219.sh   large CE trained from the raw MLM checkpoint (ceLr) -> before lwx on arm mbL
#   CHAIN=T                          the whole pipeline at candidate width 100 on the arm of /workspace/best_arm (default mbL5)
#   CHAIN=A2 / CHAIN=C2              inference-only extras after A / C: review-order averaging of the large CE, 512-trained BE
#                                    at 256, both large CEs + their pair on the best arm (file /workspace/best_arm, default mbL5)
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
  A) step be_probe_mbL5 NO_ENS=1 ARMS=mbL5 bash pod_be_probe.sh
     step be_e2e_mbL5 ARM=mbL5 bash pod_be_e2e.sh
     step gate_mbL5_ceL ARM=mbL5 CE=$CEL bash pod_gate.sh ;;
  B) # the 50 candidates of arm mbL were scored by ceL last night (94% of the dump's 50, all of its top-20): no scoring here
     step gate_mbL_ceL ARM=mbL CE=$CEL CE_SCORES=$OUT_DIR/pred_reh_mbL_cut07/ceL_scores.npz bash pod_gate.sh
     step be_probe_mbmL5 NO_ENS=1 ARMS=mbmL5 bash pod_be_probe.sh
     # two BEs as one through the whole pipeline. Which two: file /workspace/ens_arms ("armA armB", or "none"); default the 512 pair
     E=$(cat $W/ens_arms 2> /dev/null || echo "mbL5 mbmL5")
     if [ "$E" != none ]; then
       X=x_$(echo $E | tr ' ' '_')
       step be_e2e_$X ARM=$X "ENS=$E" bash pod_be_e2e.sh
       step gate_${X}_ceL ARM=$X CE=$CEL bash pod_gate.sh
     fi
     step be_xlen_mbLi512 ARM=mbL DLEN=512 bash pod_be_xlen.sh ;;
  C) step ce_new_ceLr TAG=ceLr BACKBONE=answerdotai/ModernBERT-large EPOCHS=1 LR=1e-5 MICRO=2 ACCUM=2 bash pod_ce_new.sh
     step gate_mbL_ceLr ARM=mbL CE=ceLr:answerdotai/ModernBERT-large bash pod_gate.sh ;;
  # inference-only extras (no training), run after the chain of the same pod has ended:
  A2) # review-order averaging of the large CE on the 512 arm, then the 512-trained BE reading 256 tokens at inference
     step gate_mbL5_ceL_tta ARM=mbL5 CE=$CEL TTA=1 GATE_NAME=tta bash pod_gate.sh
     step be_xlen_mbL5i256 ARM=mbL5 DLEN=256 bash pod_be_xlen.sh ;;
  T) # the whole pipeline at candidate width 100 (cross-encoders read the stage-1 top-100 instead of the 50 after the cut)
     BEST=$(cat $W/best_arm 2> /dev/null || echo mbL5)
     step top100_$BEST ARM=$BEST CE=$CEL bash pod_top100.sh ;;
  C2) # both large CEs (MS MARCO start, raw MLM start) and their equal-weight pair on the SAME candidates of the best BE arm
     BEST=$(cat $W/best_arm 2> /dev/null || echo mbL5)
     step gate_${BEST}_pair ARM=$BEST CE=$CEL CE2=ceLr:answerdotai/ModernBERT-large TTA=${TTA:-0} TTA2=${TTA:-0} GATE_NAME=pair bash pod_gate.sh ;;
  *) echo "unknown chain $CHAIN"; exit 1 ;;
esac
echo "CHAIN $CHAIN DONE $(date)"
