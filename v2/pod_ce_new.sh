#!/usr/bin/env bash
# A NEW cross-encoder (CE) trained from pretrained weights on the existing train lists (train_cross_top50.npz: the current
# CE's top-50 per split-train query), then scored on the final val candidates (2k queries x 50, probe_inputs/val_cands_final.npz).
# After every epoch: weights -> val scores -> pushed to pod-io as <TAG>_val_scores_ep<e>.npz (the combination with the
# current pipeline is measured on CPU from that file). Test scoring only with TEST=1 (after the val check says go).
#   . /workspace/pod_env.sh && read -s GH_TOKEN && export GH_TOKEN
#   TAG=ceLm BACKBONE=joe32140/ModernBERT-large-msmarco bash pod_ce_new.sh
#   TAG=ceL  BACKBONE=answerdotai/ModernBERT-large      bash pod_ce_new.sh
#   TEST=1 TAG=ceLm BACKBONE=... bash pod_ce_new.sh        (after training: scores probe_inputs/test_cands_top30.npz)
#   BOOST=2 TAG=ceLm_w2 BACKBONE=... bash pod_ce_new.sh   (2x loss weight on the queries the current CE gets wrong)
# Negatives: 8 from the current CE's ranks 1-30 (gold and near-duplicate titles removed) + 4 random.
# Env: BOOST (1 = off)  EPOCHS (2)  LR (1.5e-5)  MICRO (2 queries per forward)  ACCUM (2)  MAXLEN (1024)  TOPN_TEST (30)  SCORE_BS (64)
# log /workspace/logs/ce_new_<TAG>.log ; lines CE_NEW_VAL <TAG> ep<e> ... ; last line "CE_NEW DONE".  Resumable.
set -uo pipefail
export PYTHONUNBUFFERED=1
cd "$(dirname "$0")"
W=${W:-/workspace}; mkdir -p $W/logs
: "${TAG:?set TAG (name of this run)}"; : "${BACKBONE:?set BACKBONE (HF model name)}"
LOG=$W/logs/ce_new_$TAG.log
if [ -z "${POD_INNER:-}" ]; then
  [ -n "${GH_TOKEN:-}" ] || { echo "GH_TOKEN is not set: read -s GH_TOKEN && export GH_TOKEN"; exit 1; }
  [ -f $LOG ] && mv $LOG $LOG.$(date +%m%d_%H%M%S)
  POD_INNER=1 setsid nohup bash "$0" > $LOG 2>&1 < /dev/null &
  sleep 1; echo "started (pid $!), log: $LOG"; echo "watch: tail -f $LOG     (Ctrl+C leaves the job running; done = CE_NEW DONE)"
  exit 0
fi
O=${OUT_DIR:-../v2_outputs}
EPOCHS=${EPOCHS:-2}; LR=${LR:-1.5e-5}; BOOST=${BOOST:-1.0}; MICRO=${MICRO:-2}; ACCUM=${ACCUM:-2}; MAXLEN=${MAXLEN:-1024}
G=13   # gold + 8 hard + 4 random
fail() { echo "CE_NEW FAILED: $* $(date)"; exit 1; }
echo "pod_ce_new | TAG $TAG | $BACKBONE | epochs $EPOCHS lr $LR boost $BOOST | $(git log --oneline -1) | $(date)"
nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader
[ -f $O/train_cross_top50.npz ] || python pod_io.py pull train_cross_top50.npz || fail "train_cross_top50.npz"
if [ "${TEST:-0}" != 1 ]; then
  # true rank of the golds the retriever missed, under the CURRENT cross-encoder (used only by the weighted run, made in both)
  GS=$O/ce0_gold_scores.npz
  if [ ! -f $GS ]; then
    [ -f $O/cross_epoch02_weights.pt ] || python pod_fetch_backup.py cross_epoch02_weights.pt || fail "current cross-encoder weights"
    python ce_gold_cands.py --out $O/ce0_gold_cands.npz || fail "gold candidate file"
    python cross_rerank.py --cands $O/ce0_gold_cands.npz --topn 2 --ckpt $O/cross_epoch02_weights.pt --max_len 1024 --bs 64 \
      --out $GS 2>&1 | tail -2
    [ -f $GS ] || fail "scoring the missed golds with the current cross-encoder"
  fi
  for E in $(seq 1 $EPOCHS); do
    VS=$O/${TAG}_val_scores_ep$E.npz
    [ -f $VS ] && { echo "epoch $E already scored"; continue; }
    python ce_retrain.py --ckpt none --backbone $BACKBONE --tag $TAG --aspect_w 0 --lr $LR --epochs $E \
      --hard_lo 1 --hard_hi 30 --n_hard 8 --n_rand 4 --micro $MICRO --accum $ACCUM --pair_bs $((MICRO * G)) \
      --max_len $MAXLEN --warmup_frac 0.06 --boost_w $BOOST --gold_scores $GS --save_every 500 2>&1 \
      | grep --line-buffered -vE "^step [0-9]*[^0]0/|^step [0-9]*50/" || fail "training epoch $E"
    [ -f $O/$TAG/weights.pt ] || fail "no weights after epoch $E"
    python cross_rerank.py --cands probe_inputs/val_cands_final.npz --topn 50 --ckpt $O/$TAG/weights.pt --backbone $BACKBONE \
      --max_len $MAXLEN --bs ${SCORE_BS:-64} --out $VS 2>&1 | tail -3 || fail "val scoring epoch $E"
    python ce_val_eval.py $VS "CE_NEW_VAL $TAG ep$E" || fail "val eval"
    python pod_io.py push $VS || fail "push $VS"
    cp $O/$TAG/weights.pt $O/$TAG/weights_ep$E.pt
  done
  python pod_io.py push $O/$TAG/weights.pt $O/$TAG/train.log || echo "WARNING: weights not pushed"
else
  K=${TOPN_TEST:-30}; CK=$O/$TAG/weights${EP_USE:+_ep$EP_USE}.pt
  [ -f $CK ] || python pod_io.py pull $TAG/weights.pt || fail "no $CK"
  TS=$O/${TAG}_test_scores_top$K.npz
  [ -f $TS ] || python cross_rerank.py --cands probe_inputs/test_cands_top30.npz --topn $K --ckpt $CK --backbone $BACKBONE \
      --max_len $MAXLEN --bs ${SCORE_BS:-64} --out $TS 2>&1 | grep -E "pairs to score|pairs/s|saved" | awk 'NR<3 || NR%20==0' || fail "test scoring"
  [ -f $TS ] || fail "no $TS"
  python pod_io.py push $TS || fail "push $TS"
fi
echo "CE_NEW DONE $(date)"
