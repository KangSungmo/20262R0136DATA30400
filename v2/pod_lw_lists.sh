#!/usr/bin/env bash
# Training lists for the listwise reranker made by the NEW pipeline, so that it trains on the kind of wrong candidates it meets
# at prediction time: for the 18,000 split-train queries, the TOPN candidates of BM25 + the bi-encoder (BE) arm (train_union.py
# with the arm's stage-1 weights), scored by the large cross-encoder (CE). listwise_rerank.py takes its negatives from the
# best-scored wrong candidates of these lists (lw_lists.py mix: CE order).
#   STAGE=score SHARD=0/2 BUILD=1 bash pod_lw_lists.sh   candidates (BUILD=1: built here and pushed; else pulled, waits for them)
#                                                        + CE scores of this machine's share of the pairs, pushed
#   STAGE=merge SHARDS=2 bash pod_lw_lists.sh            waits for every share in pod-io, merges, writes + pushes train_lists.npz
#   ARM=x_mbL5_mbmL5  ENS="mbL5 mbmL5" (the two BEs of a pair arm; "" for a single BE)  CE=ceLr  BACKBONE=answerdotai/ModernBERT-large
# files: v2_outputs/lwlists_<ARM>_<CE>/{cands.npz, cross_shard<k>of<n>.npz, cross.npz, train_lists.npz}
# log /workspace/logs/lw_lists_<STAGE>.log ; last line "LW_LISTS <STAGE> DONE". The BE and the CE saw these queries in training.
set -uo pipefail
export PYTHONUNBUFFERED=1
cd "$(dirname "$0")"
W=${W:-/workspace}; mkdir -p $W/logs
STAGE=${STAGE:-score}; ARM=${ARM:-x_mbL5_mbmL5}; ENS=${ENS-mbL5 mbmL5}; CE=${CE:-ceLr}; BACKBONE=${BACKBONE:-answerdotai/ModernBERT-large}
SHARD=${SHARD:-0/1}; SHARDS=${SHARDS:-2}; TOPN=${TOPN:-50}; NAME=${NAME:-lwlists_${ARM}_$CE}
LOG=$W/logs/lw_lists_$STAGE.log
[ -n "${GH_TOKEN:-}" ] || export GH_TOKEN=$(cat $W/.gh_token 2>/dev/null || true)
if [ -z "${POD_INNER:-}" ]; then
  [ -n "${GH_TOKEN:-}" ] || [ "${NO_PUSH:-0}" = 1 ] || { echo "GH_TOKEN is not set"; exit 1; }
  export STAGE ARM ENS CE BACKBONE SHARD SHARDS TOPN NAME BUILD=${BUILD:-0} W_BASE=${W_BASE:-0}
  [ -f $LOG ] && mv $LOG $LOG.$(date +%m%d_%H%M%S)
  POD_INNER=1 setsid nohup bash "$0" > $LOG 2>&1 < /dev/null &
  sleep 1; echo "started (pid $!), log: $LOG     (done = LW_LISTS $STAGE DONE)"
  exit 0
fi
V2=$(pwd); [ -f $W/pod_env.sh ] && . $W/pod_env.sh; cd $V2
O=${OUT_DIR:-$(cd ../v2_outputs && pwd)}; export OUT_DIR=$O
fail() { echo "LW_LISTS FAILED: $* $(date)"; exit 1; }
push() { [ "${NO_PUSH:-0}" = 1 ] && return 0; python pod_io.py push "$@" || echo "WARNING: push failed: $*"; }
D=$O/$NAME; mkdir -p $D
echo "pod_lw_lists | $STAGE | arm $ARM | CE $CE ($BACKBONE) | top $TOPN | shard $SHARD | $(git log --oneline -1) | $(date)"
cands() {
  [ -f $D/cands.npz ] && return 0
  python pod_io.py pull $NAME/cands.npz && return 0
  if [ "${BUILD:-0}" != 1 ]; then
    until python pod_io.py pull $NAME/cands.npz; do echo "waiting for $NAME/cands.npz in pod-io"; sleep 30; done; return 0
  fi
  local DD=$O/dense_probe_$ARM.npz S1=$O/fuse_params_probe_${ARM}_stage1.json
  if [ ! -f $DD ]; then
    if [ -n "$ENS" ]; then
      set -- $ENS
      for a in $1 $2; do [ -f $O/dense_probe_$a.npz ] || python pod_io.py pull dense_probe_$a.npz || fail "embeddings of the BE $a"; done
      python be_concat.py --a $O/dense_probe_$1.npz --b $O/dense_probe_$2.npz --wa ${3:-0.5} --wb ${4:-0.5} --out $DD || fail "be_concat"
    else
      python pod_io.py pull dense_probe_$ARM.npz || fail "embeddings of the BE $ARM"
    fi
  fi
  [ -f $O/bm25_topk.npz ] || python pod_fetch_backup.py bm25_topk.npz || fail "bm25_topk.npz"
  [ -f $S1 ] || python pod_io.py pull $(basename $S1) || fail "stage-1 weights of $ARM ($(basename $S1))"
  read WB A T <<< "$(python -c "import json; j = json.load(open('$S1')); print(j['w'][0], j['a'], j['t'])")"
  echo "stage-1 weights of $ARM: BM25 $WB, a $A, t $T"
  python train_union.py --dense $DD --out $D/union_train.npz --w_bm25 $WB --a $A --t $T || fail "candidate union"
  local OLD=""; [ -f $O/train_cross_top50.npz ] && OLD="--old $O/train_cross_top50.npz"
  python lw_lists.py cut --union $D/union_train.npz $OLD --topn $TOPN --out $D/cands.npz || fail "top-$TOPN cut"
  push $D/cands.npz
}
case $STAGE in
  score)
    cands
    [ -f $O/$CE/weights.pt ] || python pod_io.py pull $CE/weights.pt || fail "weights of the CE $CE"
    K=${SHARD%/*}; N=${SHARD#*/}
    if [ "$N" = 1 ]; then OUTF=$D/cross.npz; SH=""; else OUTF=$D/cross_shard${K}of${N}.npz; SH="--shard $SHARD"; fi
    [ -f $OUTF ] || python cross_rerank.py --cands $D/cands.npz --topn $TOPN --ckpt $O/$CE/weights.pt --backbone $BACKBONE --max_len 1024 \
      --bs ${SCORE_BS:-32} --out $D/cross.npz $SH 2>&1 | grep --line-buffered -E "pairs to score|shard|pairs/s|saved|Traceback|Error" | awk 'NR<4 || NR%40==0'
    [ -f $OUTF ] || fail "scoring"
    push $OUTF ;;
  merge)
    cands
    if [ ! -f $D/cross.npz ]; then
      PARTS=""
      for k in $(seq 0 $((SHARDS - 1))); do
        f=cross_shard${k}of${SHARDS}.npz
        until [ -f $D/$f ] || python pod_io.py pull $NAME/$f; do echo "waiting for $NAME/$f in pod-io"; sleep 30; done
        PARTS="$PARTS $D/$f"
      done
      python cross_merge.py --out $D/cross.npz $PARTS || fail "merge"
    fi
    python lw_lists.py mix --cands $D/cands.npz --ce $D/cross.npz --w_base ${W_BASE:-0} --out $D/train_lists.npz || fail "train lists"
    push $D/train_lists.npz ;;
  *) fail "unknown STAGE $STAGE" ;;
esac
echo "LW_LISTS $STAGE DONE $(date)"
