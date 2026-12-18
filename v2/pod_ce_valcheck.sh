#!/usr/bin/env bash
# VAL check of a new cross-encoder (CE) used at the END of the large-BE pipeline (ce_end.py): the CE scores the top-20 of
# the val ranking of a BE arm (files of pod_be_e2e.sh, taken from pod-io), then
#     final = prior + 0.5 z(lwx) + W z20(CE)      -> lines CE_END_VAL with R@1 / R@10, raw and with the train-product share held.
#   TAG=ceLr BACKBONE=answerdotai/ModernBERT-large ARM=mbL bash pod_ce_valcheck.sh
#   WAIT_CE_NEW=1 ...    first wait until pod_ce_new.sh of the same TAG has ended (its log says CE_NEW DONE)
#   W_LIST="0.5 1.0 1.5"  weights of the CE term (default 1.0)      EP=1  use <TAG>/weights_ep1.pt instead of weights.pt
# Reference on arm mbL (raw ModernBERT-large BE, val 2,000 queries): lwx only .7925 ; + the large CE that starts from
# joe32140/ModernBERT-large-msmarco (ceL): raw .8070, share held .8045.
# log /workspace/logs/ce_valcheck_<TAG>.log ; last line "CE_VALCHECK DONE". Val only: nothing here touches the test queries.
set -uo pipefail
export PYTHONUNBUFFERED=1
cd "$(dirname "$0")"
W=${W:-/workspace}; mkdir -p $W/logs
: "${TAG:?set TAG (CE weights: v2_outputs/<TAG>/weights.pt, or the same name in pod-io)}"; : "${BACKBONE:?set BACKBONE (HF model name of the CE)}"
ARM=${ARM:-mbL}
LOG=$W/logs/ce_valcheck_$TAG.log
[ -n "${GH_TOKEN:-}" ] || export GH_TOKEN=$(cat $W/.gh_token 2>/dev/null || true)
if [ -z "${POD_INNER:-}" ]; then
  [ -n "${GH_TOKEN:-}" ] || [ "${NO_PUSH:-0}" = 1 ] || { echo "GH_TOKEN is not set: read -s GH_TOKEN && export GH_TOKEN"; exit 1; }
  export TAG BACKBONE ARM
  [ -f $LOG ] && mv $LOG $LOG.$(date +%m%d_%H%M%S)
  POD_INNER=1 setsid nohup bash "$0" > $LOG 2>&1 < /dev/null &
  sleep 1; echo "started (pid $!), log: $LOG"; echo "watch: tail -f $LOG     (done = CE_VALCHECK DONE)"
  exit 0
fi
V2=$(pwd); [ -f $W/pod_env.sh ] && . $W/pod_env.sh; cd $V2
O=${OUT_DIR:-$(cd ../v2_outputs && pwd)}; export OUT_DIR=$O
fail() { echo "CE_VALCHECK FAILED: $* $(date)"; exit 1; }
echo "pod_ce_valcheck | CE $TAG ($BACKBONE) on the val ranking of BE arm $ARM | $(git log --oneline -1) | $(date)"
if [ "${WAIT_CE_NEW:-0}" = 1 ]; then
  echo "waiting for pod_ce_new.sh of $TAG"
  until grep -qE "CE_NEW (DONE|FAILED)" $W/logs/ce_new_$TAG.log 2> /dev/null; do sleep 30; done
  grep -E "CE_NEW (DONE|FAILED)" $W/logs/ce_new_$TAG.log | tail -1
fi
B=$O/pred_reh_${ARM}_cut07; mkdir -p $B
for f in era_dump.npz lwx_scores.npz e2e_gold.npz; do
  [ -f $B/$f ] || python pod_io.py pull pred_reh_${ARM}_cut07/$f || fail "val file $f of arm $ARM (made by pod_be_e2e.sh)"
done
Q=$O/val_as_queries.json
[ -f $Q ] || python rehearse_val.py --make $Q || fail "val query file"
CK=$O/$TAG/weights${EP:+_ep$EP}.pt
[ -f $CK ] || python pod_io.py pull $TAG/weights${EP:+_ep$EP}.pt || fail "no weights $CK"
python ce_end.py cands --dump $B/era_dump.npz --out $B/top20_cands.npz || fail "top-20 candidates file"
SC=$B/${TAG}${EP:+_ep$EP}_top20_scores.npz
[ -f $SC ] || QUERIES=$Q python cross_rerank.py --cands $B/top20_cands.npz --topn 20 --ckpt $CK --backbone $BACKBONE --max_len 1024 \
  --bs ${SCORE_BS:-32} --out $SC 2>&1 | grep --line-buffered -E "pairs to score|pairs/s|saved|Traceback|Error" | awk 'NR<3 || NR%20==0'
[ -f $SC ] || fail "scoring"
for WC in ${W_LIST:-1.0}; do
  for MS in 1 0; do
    echo "-- weight $WC, $([ $MS = 1 ] && echo 'train-product share held' || echo 'raw sum')"
    python ce_end.py combine --dump $B/era_dump.npz --lwx $B/lwx_scores.npz --ce $SC --w_ce $WC --match_share $MS --gold $B/e2e_gold.npz \
      | grep -E "^CE_END" | grep -v "CE_END DONE" || fail "combination"
  done
done
[ "${NO_PUSH:-0}" = 1 ] || python pod_io.py push $SC || echo "WARNING: push of $SC failed"
cp $LOG $O/ce_valcheck_$TAG.log 2> /dev/null && { [ "${NO_PUSH:-0}" = 1 ] || python pod_io.py push $O/ce_valcheck_$TAG.log || true; }
echo "CE_VALCHECK DONE $(date)"
