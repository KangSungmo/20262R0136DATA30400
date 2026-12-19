#!/usr/bin/env bash
# VAL: a LARGE listwise reranker. Same structure and training lists as lwx (5 reviews + 20 candidates in ONE sequence,
# candidate order shuffled every step, no rank input, 2 cross-candidate layers), but the encoder is ModernBERT-large,
# started from the large cross-encoder (CE) checkpoint, optionally with longer inputs.
#   STAGE=probe bash pod_lw_large.sh                 timing only: 64 queries = 16 AdamW steps ("LW step ... s/step")
#   STAGE=train EPOCHS=1 bash pod_lw_large.sh        training (resumable, last.pt every 300 steps), val lines LW_EVAL
#   STAGE=score ARM=mbL bash pod_lw_large.sh         scores the top-20 AFTER the large-CE gate of the arm's val ranking
#                                                    (pred_reh_<ARM>_cut07/gate_<GATE>.npz), then gate + w * z20(listwise)
#   TAG=lwL  INIT_CE=ceL  BACKBONE=joe32140/ModernBERT-large-msmarco  RLEN=128  CLEN=128  LR=1e-5  MICRO=2  ACCUM=2
#   LISTS=lwlists_<arm>_<ce>/train_lists.npz   training lists made by the new pipeline (pod_lw_lists.sh) instead of the old ones
#   NEG_TOP=10                                 the 10 best wrong candidates are in every training list (default 0: uniform sampling)
# log /workspace/logs/lw_large_<TAG>_<STAGE>.log ; last line "LW_LARGE <STAGE> DONE". Val only.
set -uo pipefail
export PYTHONUNBUFFERED=1
cd "$(dirname "$0")"
W=${W:-/workspace}; mkdir -p $W/logs
STAGE=${STAGE:-probe}; TAG=${TAG:-lwL}; INIT_CE=${INIT_CE:-ceL}; BACKBONE=${BACKBONE:-joe32140/ModernBERT-large-msmarco}
RLEN=${RLEN:-128}; CLEN=${CLEN:-128}; LR=${LR:-1e-5}; MICRO=${MICRO:-2}; ACCUM=${ACCUM:-2}; EPOCHS=${EPOCHS:-1}
LOG=$W/logs/lw_large_${TAG}_$STAGE.log
[ -n "${GH_TOKEN:-}" ] || export GH_TOKEN=$(cat $W/.gh_token 2>/dev/null || true)
if [ -z "${POD_INNER:-}" ]; then
  [ -n "${GH_TOKEN:-}" ] || [ "${NO_PUSH:-0}" = 1 ] || { echo "GH_TOKEN is not set"; exit 1; }
  export STAGE TAG INIT_CE BACKBONE RLEN CLEN LR MICRO ACCUM EPOCHS ARM=${ARM:-} GATE=${GATE:-} LISTS=${LISTS:-} NEG_TOP=${NEG_TOP:-0}
  [ -f $LOG ] && mv $LOG $LOG.$(date +%m%d_%H%M%S)
  POD_INNER=1 setsid nohup bash "$0" > $LOG 2>&1 < /dev/null &
  sleep 1; echo "started (pid $!), log: $LOG     (done = LW_LARGE $STAGE DONE)"
  exit 0
fi
V2=$(pwd); [ -f $W/pod_env.sh ] && . $W/pod_env.sh; cd $V2
O=${OUT_DIR:-$(cd ../v2_outputs && pwd)}; export OUT_DIR=$O
fail() { echo "LW_LARGE FAILED: $* $(date)"; exit 1; }
push() { [ "${NO_PUSH:-0}" = 1 ] && return 0; python pod_io.py push "$@" || echo "WARNING: push failed: $*"; }
echo "pod_lw_large | $STAGE | tag $TAG | $BACKBONE from $INIT_CE | review $RLEN / candidate $CLEN tokens | $(git log --oneline -1) | $(date)"
nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader 2> /dev/null || true
for f in train_cross_top50.npz era_dump_val.npz; do
  [ -f $O/$f ] || python pod_io.py pull $f || python pod_fetch_backup.py $f || fail "missing $f"
done
[ -f $O/$INIT_CE/weights.pt ] || python pod_io.py pull $INIT_CE/weights.pt || fail "weights of the CE $INIT_CE"
ARCH="--backbone $BACKBONE --init $O/$INIT_CE/weights.pt --rev_len $RLEN --cand_len $CLEN --k 20 --cross_layers 2"
TRAIN="$ARCH --lr $LR --head_lr 1e-4 --micro $MICRO --accum $ACCUM --eval_k 20 --eval_perms 1 --eval_bs ${EVAL_BS:-4}"
if [ -n "${LISTS:-}" ]; then
  [ -f $O/$LISTS ] || python pod_io.py pull $LISTS || fail "training lists $LISTS"
  TRAIN="$TRAIN --train_lists $O/$LISTS"
fi
[ "${NEG_TOP:-0}" = 0 ] || TRAIN="$TRAIN --neg_top $NEG_TOP"
echo "training lists: ${LISTS:-train_cross_top50.npz (old pipeline)} | fixed top negatives: ${NEG_TOP:-0}"
case $STAGE in
  probe)
    python listwise_rerank.py --tag ${TAG}_probe --limit ${LIMIT:-64} --epochs 1 --eval_every 100000 --save_every 100000 $TRAIN 2>&1 \
      | grep -E "LW (train|init|step)|LW_EVAL|LW_FINAL|Error|Traceback|out of memory" | cut -c1-400
    nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader 2> /dev/null || true
    rm -rf $O/lw_${TAG}_probe ;;
  train)
    [ -f $O/lw_$TAG/weights.pt ] || python listwise_rerank.py --tag $TAG --epochs $EPOCHS --eval_every ${EVAL_EVERY:-1500} --save_every 300 $TRAIN 2>&1 \
      | grep --line-buffered -E "LW (train|init)|LW step [0-9]*00/|LW_EVAL|LW_FINAL|Error|Traceback|out of memory" | cut -c1-500
    [ -f $O/lw_$TAG/weights.pt ] || fail "no weights after the training"
    push $O/lw_$TAG/weights.pt $O/lw_$TAG/train.log ;;
  score)
    : "${ARM:?set ARM}"; G=${GATE:-ceL_w0.75_m0}; B=$O/pred_reh_${ARM}_cut07; mkdir -p $B
    for f in era_dump.npz e2e_gold.npz gate_$G.npz; do [ -f $B/$f ] || python pod_io.py pull pred_reh_${ARM}_cut07/$f || fail "missing $f of arm $ARM"; done
    [ -f $O/lw_$TAG/weights.pt ] || python pod_io.py pull lw_$TAG/weights.pt || fail "weights of $TAG"
    Q=$O/val_as_queries.json; [ -f $Q ] || python rehearse_val.py --make $Q || fail "val query file"
    OUTF=$B/gate_${G}_$TAG.npz
    [ -f $OUTF ] || QUERIES=$Q python listwise_rerank.py --tag $TAG $ARCH --score_dump $B/gate_$G.npz --score_out $OUTF --score_k 20 \
      --eval_perms 2 2>&1 | grep -E "^LW_SCORE (wrote|check)|Traceback|Error|assert" | tail -4
    [ -f $OUTF ] || fail "scoring the gated top-20"
    push $OUTF
    for WL in ${W_LW:-0.1 0.25 0.5 1.0}; do
      python ce_gate.py final --dump $B/era_dump.npz --gated $B/gate_$G.npz --glwx $OUTF --w_lw $WL --gold $B/e2e_gold.npz \
        --out $B/sub_gate_${G}_${TAG}_w$WL.csv | grep -E "^CE_GATE_FINAL" | sed "s/^/[$TAG w $WL] /" || fail "combination"
    done ;;
  *) fail "unknown STAGE $STAGE" ;;
esac
cp $LOG $O/$(basename $LOG) 2> /dev/null && push $O/$(basename $LOG)
echo "LW_LARGE $STAGE DONE $(date)"
