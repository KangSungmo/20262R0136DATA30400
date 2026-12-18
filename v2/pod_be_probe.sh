#!/usr/bin/env bash
# Bi-encoder (BE) starting-weights probe on a rented H100. VAL ONLY (trains on the 18k split-train queries, measures on
# the 2k val queries). Question: does a retrieval-pretrained start beat the raw ModernBERT-base start of the current BE
# (rr01: BE alone val R@10 .599, BM25 + BE stage 1 .6735, gold in top-50 .8895)?
#   . /workspace/pod_env.sh && read -s GH_TOKEN && export GH_TOKEN
#   ARMS="mbm ctr" bash pod_be_probe.sh
# log /workspace/logs/be_probe_<first arm>.log ; one BE_PROBE_RESULT block per arm ; last line "BE_PROBE ALL DONE".
# Arms (model | batch | epochs | lr | BM25 hard negatives per query); all use the rr01 recipe otherwise (--rr_weight 0.1):
#   mbm   joe32140/ModernBERT-base-msmarco   32  3 3e-5 1   same backbone as now + MS MARCO retrieval training (init effect)
#   ctr   facebook/contriever-msmarco        32  3 3e-5 1   the course's own P4 reference retriever
#   mbmL  joe32140/ModernBERT-large-msmarco  32  3 2e-5 1   larger backbone + MS MARCO retrieval training
#   mbL   answerdotai/ModernBERT-large       32  3 2e-5 1   control for mbmL: raw MLM start, so size and MS MARCO start are told apart
#   mbL5  answerdotai/ModernBERT-large       32  3 2e-5 1   mbL with --dlen 512 (product text limit; everything else the same)
#   mbmB  joe32140/ModernBERT-base-msmarco  128  8 5e-5 2   init + bigger batch / longer training
#   ctrB  facebook/contriever-msmarco       128  8 5e-5 2
#   mbB   answerdotai/ModernBERT-base       128  8 5e-5 2   control: bigger batch / longer training only (raw start)
#   mbmLH / mbmLD  large MS MARCO start + pipeline hard negatives (H) / + KL to the cross-encoder scores (D); mbmH / mbmD = base size
# Each arm pushes dense_probe_<arm>.npz (doc/train/test embeddings) and its model folder to the draft release pod-io.
set -uo pipefail
export PYTHONUNBUFFERED=1
cd "$(dirname "$0")"
W=${W:-/workspace}; mkdir -p $W/logs
[ -n "${GH_TOKEN:-}" ] || export GH_TOKEN=$(cat $W/.gh_token 2>/dev/null || true)
ARMS=${ARMS:-"mbm ctr"}
LOG=$W/logs/be_probe_$(echo $ARMS | cut -d' ' -f1).log
if [ -z "${POD_INNER:-}" ]; then
  [ -n "${GH_TOKEN:-}" ] || { echo "GH_TOKEN is not set: read -s GH_TOKEN && export GH_TOKEN"; exit 1; }
  [ -f $LOG ] && mv $LOG $LOG.$(date +%m%d_%H%M%S)
  POD_INNER=1 setsid nohup bash "$0" > $LOG 2>&1 < /dev/null &
  sleep 1; echo "started (pid $!), log: $LOG"; echo "watch: tail -f $LOG     (Ctrl+C leaves the job running; done = BE_PROBE ALL DONE)"
  exit 0
fi
O=${OUT_DIR:-../v2_outputs}
fail() { echo "BE_PROBE FAILED: $* $(date)"; exit 1; }
arm() { case "$1" in
  mbm)  echo "joe32140/ModernBERT-base-msmarco 32 3 3e-5 1";;
  ctr)  echo "facebook/contriever-msmarco 32 3 3e-5 1";;
  mbmL) echo "joe32140/ModernBERT-large-msmarco 32 3 2e-5 1";;
  mbL)  echo "answerdotai/ModernBERT-large 32 3 2e-5 1";;           # control for mbmL: same size and recipe, raw MLM start (no MS MARCO)
  mbL5) echo "answerdotai/ModernBERT-large 32 3 2e-5 1 --dlen 512";;   # mbL with the product text limit 256 -> 512 tokens (60% -> 14% of products cut)
  mbmL5) echo "joe32140/ModernBERT-large-msmarco 32 3 2e-5 1 --dlen 512";;   # mbmL with the product text limit 512 (second start for the two-BE sum)
  mbmB) echo "joe32140/ModernBERT-base-msmarco 128 8 5e-5 2";;
  ctrB) echo "facebook/contriever-msmarco 128 8 5e-5 2";;
  mbB)  echo "answerdotai/ModernBERT-base 128 8 5e-5 2";;
  mbm0)  echo "joe32140/ModernBERT-base-msmarco 32 0 3e-5 1";;      # epoch 0: the checkpoint as it is, no training on our data
  ctr0)  echo "facebook/contriever-msmarco 32 0 3e-5 1";;
  mbmL0) echo "joe32140/ModernBERT-large-msmarco 32 0 2e-5 1";;
  mb0)   echo "answerdotai/ModernBERT-base 32 0 3e-5 1";;
  # loss experiments on the large MS MARCO start (compare with mbmL): 3 hard negatives per query from the pipeline's
  # stage-1 top-50 of each train query instead of 1 BM25 negative (H), and H + KL to the cross-encoder scores (D)
  mbmLH) echo "joe32140/ModernBERT-large-msmarco 32 3 2e-5 3 --hard_file $O/train_cross_top50.npz";;
  mbmLD) echo "joe32140/ModernBERT-large-msmarco 32 3 2e-5 3 --hard_file $O/train_cross_top50.npz --distill_w 1.0";;
  mbmH)  echo "joe32140/ModernBERT-base-msmarco 32 3 3e-5 3 --hard_file $O/train_cross_top50.npz";;
  mbmD)  echo "joe32140/ModernBERT-base-msmarco 32 3 3e-5 3 --hard_file $O/train_cross_top50.npz --distill_w 1.0";;
  *) return 1;; esac; }
echo "pod_be_probe | arms: $ARMS | $(git log --oneline -1) | $(date)"
nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader
python pod_fetch_backup.py bm25_topk.npz dense_val_rr01.npz || fail "inputs from work-backup"
summ() { grep -E "inv-softmax|candidate recall|^BEST|^FUNNEL" "$1" | cut -c1-330; }
# NO_ENS=1: skip the rr01 reference and the "BM25 + rr01 + this BE" fusion (two CPU fusions less; the numbers are known)
if [ "${NO_ENS:-0}" != 1 ]; then
  if [ ! -f $O/probe_ref_rr01.log ]; then
    python fuse.py --mode val --dense $O/dense_val_rr01.npz --params $O/fuse_params_probe_ref_rr01.json > $O/probe_ref_rr01.log 2>&1 \
      || { tail -5 $O/probe_ref_rr01.log; fail "reference fuse (rr01)"; }
  fi
  echo "BE_PROBE_REFERENCE rr01 (current BE, raw ModernBERT-base start)"; summ $O/probe_ref_rr01.log
fi
for A in $ARMS; do
  SPEC=$(arm $A) || fail "unknown arm $A"
  set -- $SPEC; M=$1; BS=$2; EP=$3; LR=$4; HN=$5; shift 5; EXTRA="$*"
  T=probe_$A
  echo "== arm $A: $M bs $BS epochs $EP lr $LR hard $HN $EXTRA | $(date)"
  if [ ! -f $O/dense_$T.npz ]; then
    case "$EXTRA" in *train_cross_top50*) [ -f $O/train_cross_top50.npz ] || python pod_io.py pull train_cross_top50.npz || fail "train_cross_top50.npz";; esac
    python dense_train.py --mode val --model $M --rr_weight 0.1 --tag $T --bs $BS --epochs $EP --lr $LR --hard_negs $HN $EXTRA \
      2>&1 | grep --line-buffered -vE "^ep [0-9]+ step [0-9]*[1-9]0/" || true
    [ -f $O/dense_$T.npz ] || fail "training arm $A (no $O/dense_$T.npz)"
    python pod_io.py push $O/dense_$T.npz || echo "WARNING: early push of the embeddings of $A failed"   # other pods wait for this file
  fi
  python fuse.py --mode val --dense $O/dense_$T.npz --params $O/fuse_params_${T}_stage1.json > $O/${T}_alone.log 2>&1 \
    || { tail -5 $O/${T}_alone.log; fail "fuse alone $A"; }
  echo "BE_PROBE_RESULT $A ($M) | BM25 + this BE:"; summ $O/${T}_alone.log
  if [ "${NO_ENS:-0}" != 1 ]; then
    python fuse.py --mode val --dense $O/dense_val_rr01.npz $O/dense_$T.npz --params $O/fuse_params_${T}_ens.json > $O/${T}_ens.log 2>&1 \
      || { tail -5 $O/${T}_ens.log; fail "fuse ensemble $A"; }
    echo "BE_PROBE_RESULT $A | BM25 + rr01 + this BE:"; summ $O/${T}_ens.log
  fi
  python pod_io.py push $O/dense_$T.npz $O/${T}_alone.log $(ls $O/${T}_ens.log 2> /dev/null) || fail "push embeddings $A"
  python pod_io.py push $O/dense_${T}_model/* || echo "WARNING: model folder of $A not pushed (embeddings are)"
  echo "== arm $A done | $(date)"
done
echo "BE_PROBE ALL DONE $(date)"
