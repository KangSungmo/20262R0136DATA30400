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
#   CE2="tag2:backbone2"   a second CE on the same 50 candidates: also evaluated alone and as the equal-weight pair
#                     (mean of the two z50 scores)
#   TTA=1             review-order averaging for CE (ce_tta.py): one more scoring pass over the pairs whose review side is
#                     truncated, reviews in reverse order; variant "<tag>tta". TTA2=1: the same for CE2 and the pair of both.
# Needs pred_reh_<ARM>_cut07/{era_dump,lwx_scores,e2e_gold}.npz (pod_be_e2e.sh; pulled from pod-io if missing).
# log /workspace/logs/gate_<ARM>_<tag>.log ; lines CE_GATE_EVAL / CE_END_VAL ; last line "GATE DONE". Val only.
set -uo pipefail
export PYTHONUNBUFFERED=1
cd "$(dirname "$0")"
W=${W:-/workspace}; mkdir -p $W/logs
: "${ARM:?set ARM (BE arm whose val ranking is used)}"; : "${CE:?set CE=tag:backbone}"
TAG=${CE%%:*}; BACKBONE=${CE#*:}
LOG=$W/logs/gate_${ARM}_$TAG${GATE_NAME:+_$GATE_NAME}.log
[ -n "${GH_TOKEN:-}" ] || export GH_TOKEN=$(cat $W/.gh_token 2>/dev/null || true)
if [ -z "${POD_INNER:-}" ]; then
  [ -n "${GH_TOKEN:-}" ] || [ "${NO_PUSH:-0}" = 1 ] || { echo "GH_TOKEN is not set"; exit 1; }
  export ARM CE CE2=${CE2:-} TTA=${TTA:-0} TTA2=${TTA2:-0} GATE_NAME=${GATE_NAME:-}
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
# listwise_rerank.py checks its default --init file even when it only scores
[ -f $O/cross_epoch02_weights.pt ] || python pod_fetch_backup.py cross_epoch02_weights.pt || fail "cross-encoder weights (needed by listwise_rerank.py)"
# scores of one CE on the dump's 50 candidates: file argument, else pod-io, else scored here (and pushed)
score_ce() {   # tag backbone file
  local T=$1 BB=$2 F=$3
  [ -f $F ] || python pod_io.py pull ${F#$O/} > /dev/null 2>&1 || true      # scored earlier (another pod / last night)?
  if [ -f $F ]; then echo "CE scores of $T: $F (reused)"; return 0; fi
  local CK=$O/$T/weights.pt
  [ -f $CK ] || python pod_io.py pull $T/weights.pt || fail "no weights $CK"
  [ -f $B/top50_cands.npz ] || python ce_end.py cands --dump $B/era_dump.npz --k 50 --out $B/top50_cands.npz || fail "candidates file"
  QUERIES=$Q python cross_rerank.py --cands $B/top50_cands.npz --topn 50 --ckpt $CK --backbone $BB --max_len 1024 \
    --bs ${SCORE_BS:-32} --out $F 2>&1 | grep --line-buffered -E "pairs to score|pairs/s|saved|Traceback|Error" | awk 'NR<3 || NR%40==0'
  [ -f $F ] || fail "scoring the 50 candidates with $T"
  push $F
}
# review-order averaging (ce_tta.py): second pass with the reviews reversed, only pairs whose review side is truncated
tta_ce() {     # tag backbone forward-file out-file
  local T=$1 BB=$2 F=$3 OUTF=$4 RV=$B/${1}_top50_rev.npz
  [ -f $OUTF ] || python pod_io.py pull ${OUTF#$O/} > /dev/null 2>&1 || true
  [ -f $OUTF ] && { echo "review-order averaged scores of $T: $OUTF (reused)"; return 0; }
  python - <<PY || fail "forward scores of $T do not cover the dump's candidates exactly (review-order pass needs the same list)"
import numpy as np
a = np.load("$F"); b = np.load("$B/top50_cands.npz") if __import__('os').path.exists("$B/top50_cands.npz") else None
assert b is not None and (a['cands'] == b['cands']).all() and a['done'].all()
PY
  local CK=$O/$T/weights.pt
  [ -f $CK ] || python pod_io.py pull $T/weights.pt || fail "no weights $CK"
  [ -f $RV ] || QUERIES=$Q python cross_rerank.py --cands $B/top50_cands.npz --topn 50 --ckpt $CK --backbone $BB --max_len 1024 \
    --bs ${SCORE_BS:-32} --rev_reviews 1 --only_trunc 1 --out $RV 2>&1 \
    | grep --line-buffered -E "only_trunc|pairs to score|pairs/s|saved|Traceback|Error" | awk 'NR<4 || NR%40==0'
  [ -f $RV ] || fail "reverse-order scoring with $T"
  python ce_tta.py --fwd $F --rev $RV --out $OUTF --gold $B/e2e_gold.npz | grep -E "^CE_TTA" || fail "ce_tta"
  push $RV $OUTF
}
SC=${CE_SCORES:-$B/${TAG}_top50_scores.npz}
if [ "${TTA:-0}" = 1 ] && [ -n "${CE_SCORES:-}" ]; then SC=$B/${TAG}_top50_scores.npz; fi   # the review-order pass needs exact coverage
[ -f $B/top50_cands.npz ] || python ce_end.py cands --dump $B/era_dump.npz --k 50 --out $B/top50_cands.npz || fail "candidates file"
score_ce $TAG $BACKBONE $SC
VARIANTS=("$TAG|$SC")
if [ "${TTA:-0}" = 1 ]; then
  tta_ce $TAG $BACKBONE $SC $B/${TAG}tta_top50_scores.npz
  VARIANTS+=("${TAG}tta|$B/${TAG}tta_top50_scores.npz")
fi
if [ -n "${CE2:-}" ]; then      # a second CE on the same candidates, and the equal-weight pair
  TAG2=${CE2%%:*}; BB2=${CE2#*:}; SC2=$B/${TAG2}_top50_scores.npz
  score_ce $TAG2 $BB2 $SC2
  VARIANTS+=("$TAG2|$SC2" "${TAG}_and_${TAG2}|$SC $SC2")
  if [ "${TTA:-0}" = 1 ] && [ "${TTA2:-0}" = 1 ]; then
    tta_ce $TAG2 $BB2 $SC2 $B/${TAG2}tta_top50_scores.npz
    VARIANTS+=("${TAG}tta_and_${TAG2}tta|$B/${TAG}tta_top50_scores.npz $B/${TAG2}tta_top50_scores.npz")
  fi
fi
echo "-- old way: lwx + CE inside the old top-20 (ce_end.py), share held / raw"
for V in "${VARIANTS[@]}"; do
  VN=${V%%|*}; VF=${V#*|}
  case "$VF" in *" "*) continue;; esac          # ce_end.py takes one CE file
  for MS in 1 0; do
    python ce_end.py combine --dump $B/era_dump.npz --lwx $B/lwx_scores.npz --ce $VF --w_ce 1.0 --match_share $MS --gold $B/e2e_gold.npz \
      | grep -E "^CE_END_VAL|share matched" | sed "s/^/[$VN] /" || fail "ce_end $VN"
  done
done
for V in "${VARIANTS[@]}"; do
  VN=${V%%|*}; VF=${V#*|}
  for GWT in ${GW:-0.75}; do
    for MS in ${GMS:-0}; do
      N=gate_${VN}_w${GWT}_m$MS
      echo "-- [$VN] gate weight $GWT, $([ $MS = 1 ] && echo 'train-product share of the top-20 held' || echo 'raw') $(date)"
      python ce_gate.py gate --dump $B/era_dump.npz --ce $VF --w $GWT --match_share $MS --out $B/$N.npz | grep -E "^CE_GATE" | sed "s/^/[$VN] /" || fail "gate"
      [ -f $B/${N}_lwx.npz ] || python pod_io.py pull ${B#$O/}/${N}_lwx.npz > /dev/null 2>&1 || true
      [ -f $B/${N}_lwx.npz ] || QUERIES=$Q python listwise_rerank.py --tag lwx --score_dump $B/$N.npz --score_out $B/${N}_lwx.npz \
        --score_k 20 --eval_perms 2 2>&1 | grep -E "^LW_SCORE wrote|Traceback|Error|assert" | tail -4
      [ -f $B/${N}_lwx.npz ] || fail "lwx scoring of the gated top-20"
      python ce_gate.py eval --dump $B/era_dump.npz --lwx $B/lwx_scores.npz --gated $B/$N.npz --glwx $B/${N}_lwx.npz --w_lw 0.3 0.5 0.7 1.0 \
        --match_share 1 --gold $B/e2e_gold.npz | grep -E "^CE_GATE_EVAL" | sed "s/^/[$VN] /" || fail "gate eval"
      push $B/$N.npz $B/${N}_lwx.npz
    done
  done
done
cp $LOG $O/$(basename $LOG) 2> /dev/null && push $O/$(basename $LOG)
echo "GATE DONE $(date)"
