#!/usr/bin/env bash
# Review<->review cross-encoder (r2r_ce.py) on a GPU pod: train, then score the train-product candidates of the val and test
# rankings (the rankings after the large-CE gate). Nothing of the main pipeline is changed; outputs are new files only.
#   TAG=r2rL bash pod_r2r.sh                         all stages: train -> val -> proxy -> test_full -> test_sub
#   STAGES="val proxy" TAG=r2rL bash pod_r2r.sh      only some stages (weights are pulled if they are not on the pod)
#   BACKBONE=answerdotai/ModernBERT-large RLEN=192 EPOCHS=1 LR=1e-5 BS=8 NHARD=4 NRAND=1 POOL_TEST=1 SUB_K=4 SUB_TOPN=30
#   ARM=x_mbL5_mbmL5  GATE=ceLr_w1.0_m0 (val dump pred_reh_<ARM>_cut07/gate_<GATE>.npz)  TGATE=ceLr_w1.0 (test dump pred_test_<ARM>/gate_<TGATE>.npz)
# stages  train      18k split-train bags + the test-query bags (label-free 3 + 2 splits), val bags held out (R2R_EVAL lines)
#         val        val queries x split-train candidates, both scoring shapes ('full' 5 + 5 in one sequence, 'sub' mean of 3 + 2 parts)
#         proxy      the test queries listed in params/r2r_proxy_rows.npy (large CE sure of its top-1), both shapes
#         test_full  every test query, every train-product candidate of the 50, shape 'full'
#         test_sub   every test query, train-product candidates among the SUB_TOPN best, shape 'sub'
# log     /workspace/logs/r2r_<TAG>.log   done = "POD_R2R DONE"
#         progress: grep -E "R2R (train|plan|step)|R2R_EVAL|R2R_SCORE|R2R score|STOP|FAILED|Traceback|WARNING" <log> | tail
#         the training log is also pushed to the draft release every 3 minutes (r2r_<TAG>/train.log)
# stop by hand (normal end)   touch $OUT_DIR/r2r_<TAG>/STOP      training ends after the current step, weights are saved and pushed,
#                                                                the scoring stages still run
#                             touch $OUT_DIR/r2r_<TAG>/NOSCORE   the scoring stages that have not started are skipped
#                             touch $OUT_DIR/r2r_<TAG>/NOSUB     only the last stage (test_sub) is skipped
set -uo pipefail
export PYTHONUNBUFFERED=1
cd "$(dirname "$0")"
W=${W:-/workspace}; mkdir -p $W/logs
TAG=${TAG:-r2rL}; BACKBONE=${BACKBONE:-answerdotai/ModernBERT-large}; RLEN=${RLEN:-192}; EPOCHS=${EPOCHS:-1}; LR=${LR:-1e-5}
BS=${BS:-8}; NHARD=${NHARD:-4}; NRAND=${NRAND:-1}; POOL_TEST=${POOL_TEST:-1}; SUB_K=${SUB_K:-4}; SUB_TOPN=${SUB_TOPN:-30}
ARM=${ARM:-x_mbL5_mbmL5}; GATE=${GATE:-ceLr_w1.0_m0}; TGATE=${TGATE:-ceLr_w1.0}
STAGES=${STAGES:-"train val proxy test_full test_sub"}
LOG=$W/logs/r2r_$TAG.log
[ -n "${GH_TOKEN:-}" ] || export GH_TOKEN=$(cat $W/.gh_token 2>/dev/null || true)
if [ -z "${POD_INNER:-}" ]; then
  [ -n "${GH_TOKEN:-}" ] || [ "${NO_PUSH:-0}" = 1 ] || { echo "GH_TOKEN is not set"; exit 1; }
  export TAG BACKBONE RLEN EPOCHS LR BS NHARD NRAND POOL_TEST SUB_K SUB_TOPN ARM GATE TGATE STAGES
  [ -f $LOG ] && mv $LOG $LOG.$(date +%m%d_%H%M%S)
  POD_INNER=1 setsid nohup bash "$0" > $LOG 2>&1 < /dev/null &
  sleep 1; echo "started (pid $!), log: $LOG     (done = POD_R2R DONE)"
  exit 0
fi
V2=$(pwd); [ -f $W/pod_env.sh ] && . $W/pod_env.sh; cd $V2
O=${OUT_DIR:-$(cd ../v2_outputs && pwd)}; export OUT_DIR=$O
R=$O/r2r_$TAG; mkdir -p $R
fail() { echo "POD_R2R FAILED: $* $(date)"; touch $R/.train_over; exit 1; }
push() { [ "${NO_PUSH:-0}" = 1 ] && return 0; python pod_io.py push "$@" > /dev/null 2>&1 && echo "pushed: $*" || echo "WARNING: push failed: $*"; }
echo "pod_r2r | $TAG | $BACKBONE | review $RLEN tokens | epochs $EPOCHS lr $LR | groups 1+$NHARD+$NRAND x $BS | stages: $STAGES | $(git log --oneline -1) | $(date)"
nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader 2> /dev/null || true
VB=$O/pred_reh_${ARM}_cut07; TB=$O/pred_test_$ARM; mkdir -p $VB $TB
[ -f $VB/gate_$GATE.npz ] || python pod_io.py pull pred_reh_${ARM}_cut07/gate_$GATE.npz || fail "val ranking gate_$GATE.npz"
[ -f $TB/gate_$TGATE.npz ] || python pod_io.py pull pred_test_$ARM/gate_$TGATE.npz || fail "test ranking gate_$TGATE.npz"
Q=$O/val_as_queries.json; [ -f $Q ] || python rehearse_val.py --make $Q || fail "val query file"
ARCH="--tag $TAG --backbone $BACKBONE --rev_len $RLEN"
PAT="^R2R|^nearest bags|^resumed|^init from|STOP|Error|Traceback|out of memory|assert"
for ST in $STAGES; do
  if [ $ST != train ]; then
    [ -f $R/NOSCORE ] && { echo "NOSCORE file found: stage $ST skipped"; continue; }
    [ -f $R/weights.pt ] || python pod_io.py pull r2r_$TAG/weights.pt || fail "weights of $TAG"
  fi
  echo "== stage $ST $(date)"
  case $ST in
    train)
      rm -f $R/.train_over
      ( while [ ! -f $R/.train_over ]; do sleep 180; [ -f $R/train.log ] && python pod_io.py push $R/train.log > /dev/null 2>&1; done ) &
      [ -f $R/weights.pt ] || python r2r_ce.py train $ARCH --split val --pool_test $POOL_TEST --n_hard $NHARD --n_rand $NRAND --epochs $EPOCHS \
        --bs $BS --lr $LR ${TRAIN_ARGS:-} 2>&1 | grep --line-buffered -E "$PAT" | cut -c1-400
      touch $R/.train_over
      [ -f $R/weights.pt ] || fail "no weights after the training"
      push $R/train.log
      ( push $R/weights.pt ) &                     # 1.6 GB: uploaded while the scoring stages run
      ;;
    val)
      OUTF=$VB/r2r_$TAG.npz
      [ -f $OUTF ] || QUERIES=$Q python r2r_ce.py score $ARCH --dump $VB/gate_$GATE.npz --out $OUTF --modes full,sub --sub_k $SUB_K --self_split 1 2>&1 \
        | grep --line-buffered -E "$PAT" | cut -c1-400
      [ -f $OUTF ] || fail "val scores"; push $OUTF ;;
    proxy)
      OUTF=$TB/r2r_${TAG}_proxy.npz
      [ -f $OUTF ] || python r2r_ce.py score $ARCH --dump $TB/gate_$TGATE.npz --out $OUTF --modes full,sub --sub_k $SUB_K \
        --rows params/r2r_proxy_rows.npy 2>&1 | grep --line-buffered -E "$PAT" | cut -c1-400
      [ -f $OUTF ] || fail "proxy scores"; push $OUTF ;;
    test_full)
      OUTF=$TB/r2r_${TAG}_full.npz
      [ -f $OUTF ] || python r2r_ce.py score $ARCH --dump $TB/gate_$TGATE.npz --out $OUTF --modes full 2>&1 \
        | grep --line-buffered -E "$PAT" | cut -c1-400
      [ -f $OUTF ] || fail "test scores (full)"; push $OUTF ;;
    test_sub)
      [ -f $R/NOSUB ] && { echo "NOSUB file found: stage test_sub skipped"; continue; }
      OUTF=$TB/r2r_${TAG}_sub$SUB_TOPN.npz
      [ -f $OUTF ] || python r2r_ce.py score $ARCH --dump $TB/gate_$TGATE.npz --out $OUTF --modes sub --sub_k $SUB_K --topn $SUB_TOPN 2>&1 \
        | grep --line-buffered -E "$PAT" | cut -c1-400
      [ -f $OUTF ] || fail "test scores (sub)"; push $OUTF ;;
    *) fail "unknown stage $ST" ;;
  esac
done
wait
[ -f $R/score.log ] && push $R/score.log
cp $LOG $O/$(basename $LOG) 2> /dev/null && push $O/$(basename $LOG)
echo "POD_R2R DONE $(date)"
