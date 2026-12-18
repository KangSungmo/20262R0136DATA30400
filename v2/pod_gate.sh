#!/usr/bin/env bash
# VAL check: the larger cross-encoder (CE) BEFORE the listwise step (ce_gate.py) on the val ranking of a BE arm.
#   prior (after the date step, 50 candidates) + GW * sd * z50(CE)  ->  new top-20  ->  lwx again  ->  + 0.5 z20(lwx)
# For comparison the same log also holds the old way (ce_end.py: lwx + CE inside the old top-20).
#   ARM=mbL CE="ceL:joe32140/ModernBERT-large-msmarco" bash pod_gate.sh
#   CE_SCORES=<npz>   reuse scores of that CE on (most of) the 50 candidates instead of scoring them here
#   GW="0.75"         gate weights to try (one listwise run of ~4.5 min per weight and per GMS entry)
#   GMS="0"           0 = raw gate (default; the top-20 share of train products moves by < 0.2pt, and the eval holds the
#                     top-10 share anyway), 1 = hold the top-20 share at the gate too; "1 0" runs both
#   WAIT_CE_NEW=1     first wait until pod_ce_new.sh of the same tag has ended
# Needs pred_reh_<ARM>_cut07/{era_dump,lwx_scores,e2e_gold}.npz (pod_be_e2e.sh; pulled from pod-io if missing).
# log /workspace/logs/gate_<ARM>_<tag>.log ; lines CE_GATE_EVAL / CE_END_VAL ; last line "GATE DONE". Val only.
set -uo pipefail
export PYTHONUNBUFFERED=1
cd "$(dirname "$0")"
W=${W:-/workspace}; mkdir -p $W/logs
: "${ARM:?set ARM (BE arm whose val ranking is used)}"; : "${CE:?set CE=tag:backbone}"
TAG=${CE%%:*}; BACKBONE=${CE#*:}
LOG=$W/logs/gate_${ARM}_$TAG.log
[ -n "${GH_TOKEN:-}" ] || export GH_TOKEN=$(cat $W/.gh_token 2>/dev/null || true)
if [ -z "${POD_INNER:-}" ]; then
  [ -n "${GH_TOKEN:-}" ] || [ "${NO_PUSH:-0}" = 1 ] || { echo "GH_TOKEN is not set"; exit 1; }
  export ARM CE
  [ -f $LOG ] && mv $LOG $LOG.$(date +%m%d_%H%M%S)
  POD_INNER=1 setsid nohup bash "$0" > $LOG 2>&1 < /dev/null &
  sleep 1; echo "started (pid $!), log: $LOG     (done = GATE DONE)"
  exit 0
fi
V2=$(pwd); [ -f $W/pod_env.sh ] && . $W/pod_env.sh; cd $V2
O=${OUT_DIR:-$(cd ../v2_outputs && pwd)}; export OUT_DIR=$O
fail() { echo "GATE FAILED: $* $(date)"; exit 1; }
push() { [ "${NO_PUSH:-0}" = 1 ] && return 0; python pod_io.py push "$@" || echo "WARNING: push failed: $*"; }
echo "pod_gate | CE $TAG ($BACKBONE) before the listwise step, val ranking of BE arm $ARM | $(git log --oneline -1) | $(date)"
if [ "${WAIT_CE_NEW:-0}" = 1 ]; then
  until grep -qE "CE_NEW (DONE|FAILED)" $W/logs/ce_new_$TAG.log 2> /dev/null; do sleep 30; done
  grep -E "CE_NEW (DONE|FAILED)" $W/logs/ce_new_$TAG.log | tail -1
fi
B=$O/pred_reh_${ARM}_cut07; mkdir -p $B
for f in era_dump.npz lwx_scores.npz e2e_gold.npz; do
  [ -f $B/$f ] || python pod_io.py pull pred_reh_${ARM}_cut07/$f || fail "val file $f of arm $ARM (made by pod_be_e2e.sh)"
done
Q=$O/val_as_queries.json
[ -f $Q ] || python rehearse_val.py --make $Q || fail "val query file"
[ -f $O/lw_lwx/weights.pt ] || python pod_io.py pull lw_lwx/weights.pt || fail "lwx weights"
SC=${CE_SCORES:-$B/${TAG}_top50_scores.npz}
[ -f $SC ] || python pod_io.py pull ${SC#$O/} > /dev/null 2>&1 || true      # scored earlier (another pod / last night)?
[ -f $SC ] && echo "new-CE scores: $SC (reused)"
if [ ! -f $SC ]; then
  CK=$O/$TAG/weights.pt
  [ -f $CK ] || python pod_io.py pull $TAG/weights.pt || fail "no weights $CK"
  python ce_end.py cands --dump $B/era_dump.npz --k 50 --out $B/top50_cands.npz || fail "candidates file"
  QUERIES=$Q python cross_rerank.py --cands $B/top50_cands.npz --topn 50 --ckpt $CK --backbone $BACKBONE --max_len 1024 \
    --bs ${SCORE_BS:-32} --out $SC 2>&1 | grep --line-buffered -E "pairs to score|pairs/s|saved|Traceback|Error" | awk 'NR<3 || NR%40==0'
  [ -f $SC ] || fail "scoring the 50 candidates"
  push $SC
fi
echo "-- old way: lwx + CE inside the old top-20 (ce_end.py), share held / raw"
for MS in 1 0; do
  python ce_end.py combine --dump $B/era_dump.npz --lwx $B/lwx_scores.npz --ce $SC --w_ce 1.0 --match_share $MS --gold $B/e2e_gold.npz \
    | grep -E "^CE_END_VAL|share matched" || fail "ce_end"
done
for GWT in ${GW:-0.75}; do
  for MS in ${GMS:-0}; do
    N=gate_${TAG}_w${GWT}_m$MS
    echo "-- gate weight $GWT, $([ $MS = 1 ] && echo 'train-product share of the top-20 held' || echo 'raw') $(date)"
    python ce_gate.py gate --dump $B/era_dump.npz --ce $SC --w $GWT --match_share $MS --out $B/$N.npz | grep -E "^CE_GATE" || fail "gate"
    [ -f $B/${N}_lwx.npz ] || QUERIES=$Q python listwise_rerank.py --tag lwx --score_dump $B/$N.npz --score_out $B/${N}_lwx.npz \
      --score_k 20 --eval_perms 2 2>&1 | grep -E "^LW_SCORE wrote|Traceback|Error|assert" | tail -4
    [ -f $B/${N}_lwx.npz ] || fail "lwx scoring of the gated top-20"
    python ce_gate.py eval --dump $B/era_dump.npz --lwx $B/lwx_scores.npz --gated $B/$N.npz --glwx $B/${N}_lwx.npz --w_lw 0.3 0.5 0.7 1.0 \
      --match_share 1 --gold $B/e2e_gold.npz | grep -E "^CE_GATE_EVAL" || fail "gate eval"
    push $B/$N.npz $B/${N}_lwx.npz
  done
done
cp $LOG $O/gate_${ARM}_$TAG.log 2> /dev/null && push $O/gate_${ARM}_$TAG.log
echo "GATE DONE $(date)"
