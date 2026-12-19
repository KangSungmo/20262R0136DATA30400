#!/usr/bin/env bash
# TEST run of the pipeline with a LARGE bi-encoder (BE) and, optionally, a large cross-encoder (CE) term at the very end.
# Nothing starts this script by itself: a final test run happens only on Alex's explicit go.
#   ARM=mbL bash pod_test_large.sh                                               large BE only
#   ARM=mbL CE_END="ceL:joe32140/ModernBERT-large-msmarco" bash pod_test_large.sh   + large CE term at the end
#   CE_END="tagA:backboneA tagB:backboneB"   several CE weights (pod-io: <tag>/weights.pt), one pair of files for each
# Everything except the BE and the CE term is the recipe of the current best file (Kaggle .84751): BM25 + BE stage 1
# (fusion weights tuned on val for this arm), date-aware cut to 50, cross-encoder epoch_02, final fusion with the
# seen-review feature (w_rev 0.2), date step (median + era_cal), lwx listwise reranker on the top-20 (w 0.5).
# Stages (STAGES="be predict seen lwx ce"; a finished stage is skipped, so a stopped run continues where it was):
#   be       the BE is trained again on ALL 20k train queries with the recipe of the val arm (dense_train.py --mode full)
#            -> dense_full_<ARM>.npz + dense_full_<ARM>_model/ (pushed to pod-io). BM25 of the test queries and the
#            review-match file are made on the CPU at the same time.
#   predict  predict.sh on the test queries: stage-1 fusion, cut, cross-encoder epoch_02 on 50 candidates per query
#   seen     final fusion with the seen-review feature, date step with a dump of the ranking
#   lwx      lwx on the top-20 -> submission_<ARM>_lwx.csv                      (large BE, otherwise the current recipe)
#   ce       every CE in CE_END scores the top-20 -> submission_<ARM>_lwx_<tag>_matched.csv (train-product share of the
#            top-10 held, see ce_end.py) and ..._raw.csv
# Code: everything runs from this checkout. (Until 12-19 predict.sh, fuse.py and era_rerank.py were taken from a second worktree of
# branch claude/project-thread-2gdjz7; that branch is merged here and the three files are byte-identical to the ones the final
# test run used. PRED_TREE=<other checkout> still selects another tree for these three files.)
# Outside a rented pod: W=<work folder for logs> NO_PUSH=1 (no GitHub token needed), weights from `bash fetch_final.sh`.
# Arms: mbL = answerdotai/ModernBERT-large (raw start; val stage 1 .725, whole pipeline .7925)
#       mbmL = joe32140/ModernBERT-large-msmarco (val stage 1 .7295, whole pipeline .7885)
#       mbL5 / mbmL5 = the same two with the product text limit 512 tokens
# Env: QUERIES_FILE (default test_queries.json)  W_CE (1.0)  NO_PUSH=1 (no upload)  FORCE=1 (start although a GPU job runs)
#      ENCODE_QUERIES=1  with a NEW query file: its queries are encoded by the saved BE(s) (v2_outputs/dense_full_<arm>_model);
#                        without it the stored embeddings of test_queries.json are used (the first rows, for a shorter file)
#      BE_SPEC="model bs epochs lr hard_negs" + EXTRA_TRAIN + BACKBONE (cross-encoder backbone) are for smoke tests only.
#
# Added 12-19 (all optional; without them the script does what it did before):
#   ENS="armA armB [wa wb]"   TWO BEs used as one (be_concat.py: wa*cosA + wb*cosB). ARM is then the name of the pair, the
#            one used on val (x_<armA>_<armB>: its stage-1 weights fuse_params_probe_<ARM>_stage1.json are in pod-io).
#            BE_TRAIN="armA" = the members this pod trains (default: all); the others are awaited from pod-io.
#   stage gate (STAGES="be predict seen gate"): the large CE(s) BEFORE the top-20 (ce_gate.py), over all 50 candidates:
#            CE_GATE="tag:backbone [tag2:backbone2]" (two = mean of their z-scores)   GATE_W (0.75)
#            GATE_TTA=1  one more pass with the reviews reversed on the pairs whose review side is truncated (ce_tta.py)
#            GATE_LWX=1  lwx again on the new top-20 (default 0 = no listwise step in this file)
#            -> submission_<ARM>_<gate name>_matched.csv (train-product share of the top-10 held at the level of the
#               ranking before the large CE; reference prior + lwx when the stage lwx ran, else the prior) and ..._raw.csv
#   SHARD=k/n   the cross-encoder passes (epoch_02 on 50, large CE on 50) are split over n pods; this pod scores part k.
#            ROLE=main (default): makes the candidates, pushes them, scores its part, collects the other parts from
#            pod-io (a part that has not arrived SHARD_WAIT (20) minutes after its own part is done is scored here), merges.
#            ROLE=helper: trains its BE_TRAIN members (if any), then only waits for the candidate files in pod-io,
#            scores its parts and pushes them. Example, two pods, two BEs, large CE over 50:
#              pod 1: ARM=x_mbL5_mbmL5 ENS="mbL5 mbmL5" BE_TRAIN=mbL5 SHARD=0/2 STAGES="be predict seen gate" CE_GATE="ceL:joe32140/ModernBERT-large-msmarco" bash pod_test_large.sh
#              pod 2: ROLE=helper ARM=x_mbL5_mbmL5 ENS="mbL5 mbmL5" BE_TRAIN=mbmL5 SHARD=1/2 STAGES="be predict gate" CE_GATE="ceL:joe32140/ModernBERT-large-msmarco" bash pod_test_large.sh
#   stage lwl (run it after the gate, e.g. STAGES="lwl" on any pod: the gate files come from pod-io): a LARGE listwise
#            reranker (pod_lw_large.sh) on the top-20 AFTER the gate.  LW_LARGE="tag:backbone:rev_len:cand_len:init_ce"
#            (pod-io: lw_<tag>/weights.pt, <init_ce>/weights.pt)   LW_W="0.1 0.25" (one pair of files per weight)   LW_PERMS (2)
#            -> submission_<ARM>_<gate name>_<tag>_w<W>_matched.csv / _raw.csv   (gate + W * sd * z20(listwise))
#   stage time (after lwl, CPU only, ~1 min; STAGES="time" with the same CE_GATE / GATE_TTA / LW_LARGE / LW_W settings):
#            review-time profile step (time_profile.py): products without a train review inside the final top-20 are
#            re-sorted with  + TIME_W (0.30) * (time-profile score - date term); train products keep their slots.
#            -> submission_<ARM>_<gate name>_<tag>_w<W>_time<TIME_W>_matched.csv / _raw.csv
#   stage seenrank (after time, STAGES="time seenrank" or at the end of a full run): products WITH train reviews are
#            re-ordered inside the positions they hold; products without train reviews do not move.
#            THE SUBMITTED FILE (Kaggle public 0.90341) = both terms:
#              META_FEATS=plus META_LAM=1.5 R2R="r2rL:answerdotai/ModernBERT-large:192" R2R_W=0.75 R2R_DEPTH=50
#              -> submission_<ARM>_<gate name>_<tag>_w<W>_time<TIME_W>_r2r0.75d50_metaplus1.5_matched.csv
#            META_LAM=<lam>  review-metadata match (meta_match.py, CPU).  META_FEATS=plus (ten features, weights
#                          params/meta_match_w_plus.json) or base (default; six features, params/meta_match_w.json).
#                          Without R2R: plus + 1.5 -> ..._metaplus1.5_matched.csv (0.89958), base + 1.0 -> ..._meta1.0_matched.csv (0.89596)
#            R2R="tag:backbone:rev_len" [R2R_W 1.0, R2R_DEPTH 20]  review<->review cross-encoder (weights r2r_<tag>/weights.pt;
#                          r2r_ce.py score on the GPU unless pred_test_<ARM>/r2r_<tag>_full.npz is already there; r2r_apply.py)
# log /workspace/logs/test_large_<ARM>.log ; result lines TEST_LARGE_RESULT ... ; last line "TEST_LARGE DONE".
set -uo pipefail
export PYTHONUNBUFFERED=1
cd "$(dirname "$0")"
W=${W:-/workspace}; mkdir -p $W/logs
: "${ARM:?set ARM=mbL (raw ModernBERT-large) or ARM=mbmL}"
LOG=$W/logs/test_large_$ARM.log
[ -n "${GH_TOKEN:-}" ] || export GH_TOKEN=$(cat $W/.gh_token 2>/dev/null || true)
if [ -z "${POD_INNER:-}" ]; then
  [ -n "${GH_TOKEN:-}" ] || [ "${NO_PUSH:-0}" = 1 ] || { echo "GH_TOKEN is not set: read -s GH_TOKEN && export GH_TOKEN"; exit 1; }
  if [ "${FORCE:-0}" != 1 ] && pgrep -f "[d]ense_train.py|[c]ross_rerank.py|[l]istwise_rerank.py|[c]e_retrain.py" > /dev/null; then
    echo "a GPU job is already running on this pod (FORCE=1 starts anyway):"; pgrep -af "[d]ense_train.py|[c]ross_rerank.py|[l]istwise_rerank.py|[c]e_retrain.py"; exit 1; fi
  export ARM ENS=${ENS:-} BE_TRAIN=${BE_TRAIN:-} ROLE=${ROLE:-main} SHARD=${SHARD:-0/1} CE_GATE=${CE_GATE:-} CE_END=${CE_END:-} STAGES="${STAGES:-be predict seen lwx ce}"
  export LW_LARGE=${LW_LARGE:-} LW_W="${LW_W:-0.1 0.25}"
  [ -f $LOG ] && cp $LOG $LOG.$(date +%m%d_%H%M%S)
  POD_INNER=1 setsid nohup bash "$0" >> $LOG 2>&1 < /dev/null &
  sleep 1; echo "started (pid $!), log: $LOG"; echo "watch: tail -f $LOG     (Ctrl+C leaves the job running; done = TEST_LARGE DONE)"
  exit 0
fi
V2=$(pwd); [ -f $W/pod_env.sh ] && . $W/pod_env.sh; cd $V2      # pod_env.sh changes directory: come back to this checkout
R=$(cd .. && pwd); O=${OUT_DIR:-$(cd ../v2_outputs && pwd)}; export OUT_DIR=$O
Q=${QUERIES_FILE:-$R/test_queries.json}
STAGES=" ${STAGES:-be predict seen lwx ce} "
T=full_$ARM; P=$O/pred_test_$ARM; PRD=${PRED_TREE:-$R}; S1=$O/fuse_params_probe_${ARM}_stage1.json; CE0=$O/cross_epoch02_weights.pt
fail() { echo "TEST_LARGE FAILED: $* $(date)"; exit 1; }
has() { case "$STAGES" in *" $1 "*) return 0;; *) return 1;; esac; }
push() { [ "${NO_PUSH:-0}" = 1 ] && return 0; python pod_io.py push "$@" || echo "WARNING: push failed: $*"; }
ROLE=${ROLE:-main}; SHARD=${SHARD:-0/1}; SK=${SHARD%%/*}; SN=${SHARD##*/}
[ "$ROLE" = main ] || [ "$ROLE" = helper ] || fail "ROLE is main or helper"
case "$SK$SN" in *[!0-9]*) fail "SHARD=k/n, got $SHARD";; esac; [ "$SK" -lt "$SN" ] || fail "SHARD=k/n with k < n, got $SHARD"
spec_of() {    # arm -> SPEC "model bs epochs lr hard_negs" and XT (more dense_train.py flags)
  XT=""
  case "$1" in
    mbL)   SPEC="answerdotai/ModernBERT-large 32 3 2e-5 1";;
    mbL5)  SPEC="answerdotai/ModernBERT-large 32 3 2e-5 1"; XT="--dlen 512";;       # product text limit 512 tokens
    mbmL)  SPEC="joe32140/ModernBERT-large-msmarco 32 3 2e-5 1";;
    mbmL5) SPEC="joe32140/ModernBERT-large-msmarco 32 3 2e-5 1"; XT="--dlen 512";;
    *)     SPEC="";;
  esac
  SPEC=${BE_SPEC:-$SPEC}; [ -n "$SPEC" ] || fail "unknown BE arm $1"
}
if [ -n "${ENS:-}" ]; then set -- $ENS; MEMBERS="$1 $2"; WA=${3:-0.5}; WB=${4:-0.5}; else MEMBERS=$ARM; fi
BE_TRAIN=${BE_TRAIN:-$MEMBERS}; [ "$BE_TRAIN" = none ] && BE_TRAIN=""
for m in $MEMBERS; do spec_of $m; done
echo "pod_test_large | arm $ARM (BE: $MEMBERS${ENS:+, weights $WA/$WB}; trained here: ${BE_TRAIN:-none}) | role $ROLE, part $SHARD | CE before the top-20: ${CE_GATE:-none} | CE at the end: ${CE_END:-none} | stages:$STAGES| queries $Q | $(git log --oneline -1) | $(date)"
command -v nvidia-smi > /dev/null && nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader
df -h $O | tail -1
mkdir -p $P
if [ "$ROLE" = main ]; then
  if [ ! -d $PRD/v2 ]; then                       # only with PRED_TREE=<folder that does not exist yet>
    git -C $R fetch -q origin claude/project-thread-2gdjz7 && git -C $R worktree add -f --detach $PRD FETCH_HEAD > /dev/null || fail "worktree of the predict.sh branch"
  fi
  echo "pipeline code (predict.sh, fuse.py, era_rerank.py): $(git -C $PRD log --oneline -1)"
  grep -q "ROOT_O=\${ROOT_O" $PRD/v2/predict.sh && grep -q "known_feat median" $PRD/v2/predict.sh || fail "$PRD/v2/predict.sh is not the current version (median date match, ROOT_O)"
fi
# wait_io <path under OUT_DIR>: the file of another pod, awaited in pod-io
wait_io() {
  local n=0
  until [ -f $O/$1 ] || python pod_io.py pull $1 > /dev/null 2>&1; do
    [ $((n % 10)) = 0 ] && echo "waiting for $1 in pod-io $(date)"; n=$((n + 1)); sleep ${IO_SLEEP:-30}
  done
  echo "have $1 $(date)"
}
# score_sharded <out.npz> <cross_rerank.py arguments>: one cross-encoder pass, split over SN pods (see SHARD / ROLE above)
score_sharded() {
  local OUTF=$1; shift
  [ -f $OUTF ] && { echo "scores $OUTF: already there"; return 0; }
  local FLT="only_trunc|pairs to score|pairs left|pairs/s|saved|Traceback|Error|assert"
  if [ "$SN" = 1 ]; then
    QUERIES=$Q python cross_rerank.py "$@" --out $OUTF 2>&1 | grep --line-buffered -E "$FLT" | awk 'NR<5 || NR%40==0'
    [ -f $OUTF ] || fail "scoring ($OUTF)"
    push $OUTF; return 0
  fi
  local BASE=${OUTF%.npz} j f T_END
  f=${BASE}_shard${SK}of${SN}.npz
  [ -f $f ] || QUERIES=$Q python cross_rerank.py "$@" --shard $SK/$SN --out $OUTF 2>&1 | grep --line-buffered -E "$FLT" | awk 'NR<6 || NR%40==0'
  [ -f $f ] || fail "scoring part $SK/$SN ($f)"
  push $f
  [ "$ROLE" = helper ] && return 0
  T_END=$(( $(date +%s) + ${SHARD_WAIT:-20} * 60 ))
  for j in $(seq 0 $((SN - 1))); do
    f=${BASE}_shard${j}of${SN}.npz
    until [ -f $f ]; do
      [ "${NO_PUSH:-0}" = 1 ] || python pod_io.py pull ${f#$O/} > /dev/null 2>&1 || true
      [ -f $f ] && break
      if [ $(date +%s) -ge $T_END ]; then
        echo "part $j/$SN has not arrived from the other pod: scored here $(date)"
        QUERIES=$Q python cross_rerank.py "$@" --shard $j/$SN --out $OUTF 2>&1 | grep --line-buffered -E "$FLT" | awk 'NR<6 || NR%40==0'
        [ -f $f ] || fail "scoring part $j/$SN ($f)"
      else sleep ${IO_SLEEP:-30}; fi
    done
  done
  python cross_merge.py --partial ${MERGE_PARTIAL:-0} --out $OUTF $(for j in $(seq 0 $((SN - 1))); do echo ${BASE}_shard${j}of${SN}.npz; done) || fail "merge of the parts of $OUTF"
  push $OUTF
}

# ---- inputs (each is fetched only when it is not there) ----
[ -f "$Q" ] || fail "query file $Q"
[ -f $O/bm25_topk.npz ] || python pod_fetch_backup.py bm25_topk.npz || fail "bm25_topk.npz (BM25 lists of the train queries, for the BE negatives)"
[ -f $CE0 ] || python pod_fetch_backup.py cross_epoch02_weights.pt || fail "cross-encoder epoch_02 weights"
if [ "$ROLE" = main ]; then
  [ -f $O/fuse_params_final.json ] || cp params/fuse_params_final.json $O/ || fail "final fusion weights"
  [ -f $S1 ] || cp params/fuse_params_probe_${ARM}_stage1.json $O/ 2> /dev/null || python pod_io.py pull fuse_params_probe_${ARM}_stage1.json || fail "stage-1 fusion weights of arm $ARM (made on val by pod_be_probe.sh / pod_be_e2e.sh)"
  if has lwx || { has gate && [ "${GATE_LWX:-0}" = 1 ]; }; then [ -f $O/lw_lwx/weights.pt ] || python pod_io.py pull lw_lwx/weights.pt || fail "lwx weights"; fi
fi
if has gate; then
  for SPECC in ${CE_GATE:-}; do
    TG=${SPECC%%:*}; [ "$TG" != "$SPECC" ] || fail "CE_GATE entries are tag:backbone, got $SPECC"
    [ -f $O/$TG/weights.pt ] || python pod_io.py pull $TG/weights.pt || fail "weights of the CE $TG"
  done
fi
if has ce; then
  for SPECC in ${CE_END:-}; do
    TG=${SPECC%%:*}; [ "$TG" != "$SPECC" ] || fail "CE_END entries are tag:backbone, got $SPECC"
    [ -f $O/$TG/weights.pt ] || python pod_io.py pull $TG/weights.pt || fail "weights of the CE $TG"
  done
fi

# ---- be: BM25 + review-match on the CPU in the background, BE training on the GPU ----
train_be() {   # arm: dense_full_<arm>.npz (+ model folder), trained here unless a finished file is in pod-io
  local a=$1 TA=full_$1
  [ -f $O/dense_$TA.npz ] && { echo "BE $a: $O/dense_$TA.npz is there"; return 0; }
  if [ "${NO_PUSH:-0}" != 1 ] && python pod_io.py pull dense_$TA.npz > /dev/null 2>&1; then echo "BE $a: finished embeddings taken from pod-io"; return 0; fi
  spec_of $a; set -- $SPEC
  echo "== be: training $1 ($a) on all train queries (bs $2, $3 epochs, lr $4, $5 BM25 hard negative${XT:+, $XT}) $(date)"
  python dense_train.py --mode full --model $1 --rr_weight 0.1 --tag $TA --bs $2 --epochs $3 --lr $4 --hard_negs $5 $XT ${EXTRA_TRAIN:-} \
    2>&1 | grep --line-buffered -vE "^ep [0-9]+ step [0-9]*[1-9]0/" || true
  [ -f $O/dense_$TA.npz ] || fail "BE training (no $O/dense_$TA.npz)"
  push $O/dense_$TA.npz
  push $O/dense_${TA}_model/*
}
if has be; then
  if [ "$ROLE" = main ]; then
    [ -f $P/bm25_topk.npz ] || ( cd $PRD/v2 && QUERIES=$Q OUT_DIR=$P BM25_SPLITS=test nice python bm25_retrieve.py > $P/bm25.log 2>&1 || rm -f $P/bm25_topk.npz ) &
    [ -f $P/rev_topk.npz ] || ( cd $PRD/v2 && QUERIES=$Q OUT_DIR=$P nice python rev_retrieve.py > $P/rev.log 2>&1 || rm -f $P/rev_topk.npz ) &
  fi
  for m in $BE_TRAIN; do
    case " $MEMBERS " in *" $m "*) train_be $m;; *) fail "BE_TRAIN member $m is not one of: $MEMBERS";; esac
  done
  if [ "$ROLE" = main ]; then
    for m in $MEMBERS; do [ -f $O/dense_full_$m.npz ] || wait_io dense_full_$m.npz; done       # trained on another pod
    if [ -n "${ENS:-}" ] && [ ! -f $O/dense_$T.npz ]; then
      set -- $MEMBERS
      python be_concat.py --a $O/dense_full_$1.npz --b $O/dense_full_$2.npz --wa $WA --wb $WB --out $O/dense_$T.npz || fail "be_concat"
    fi
  fi
  wait
  echo "== be done $(date)"
fi
if [ "$ROLE" = main ]; then
[ -f $O/dense_$T.npz ] || fail "no BE embeddings $O/dense_$T.npz: run the stage be first"
DM=$O/dense_${T}_model; [ -d $DM ] || DM=$O        # the embeddings below are used as they are; the folder only has to exist
python - <<PY || fail "the BE file does not fit the query file"
import json, numpy as np
d = np.load("$O/dense_$T.npz"); n = len(json.load(open("$Q")))
print('BE file:', {k: d[k].shape for k in d.files}, '| queries', n)
assert ("${ENCODE_QUERIES:-0}" == "1" or d['test_emb'].shape[0] >= n) and d['train_emb'].shape[0] == 20000 and d['doc_emb'].shape[0] == 50000
PY
if [ "${ENCODE_QUERIES:-0}" = 1 ] && [ ! -e $P/dense.npz ]; then
  # a NEW query file: the saved BE(s) encode its queries here (dense_encode.py; catalog embeddings from the stored files)
  for m in $MEMBERS; do
    [ -d $O/dense_full_${m}_model ] || fail "ENCODE_QUERIES=1 needs the saved BE $O/dense_full_${m}_model"
    [ -f $P/dense_$m.npz ] || QUERIES=$Q python dense_encode.py --model_dir $O/dense_full_${m}_model --doc_from $O/dense_full_$m.npz \
      --out $P/dense_$m.npz 2>&1 | grep -vE "it/s\]|s/it\]|^\s*$" || true
    [ -f $P/dense_$m.npz ] || fail "query embeddings of the BE $m"
  done
  if [ -n "${ENS:-}" ]; then
    set -- $MEMBERS
    python be_concat.py --a $P/dense_$1.npz --b $P/dense_$2.npz --wa $WA --wb $WB --out $P/dense.npz || fail "be_concat (query file)"
  else
    mv $P/dense_$MEMBERS.npz $P/dense.npz
  fi
fi
# otherwise the embeddings written at the end of the training are used for every step (as with the submitted file)
[ -e $P/dense.npz ] || ln -s $O/dense_$T.npz $P/dense.npz
fi

# ---- predict: stage 1, cut, cross-encoder epoch_02 (predict.sh also writes its own file without the seen-review feature) ----
run_predict() {   # script name inside the predict.sh branch
  QUERIES=$Q ROOT_O=$O NAME=test_$ARM DENSE_MODEL=$DM DENSE_DOC=$O/dense_$T.npz STAGE1_PARAMS=$S1 CROSS_CKPT=$CE0 \
    bash $PRD/v2/$1 2>&1 | grep --line-buffered -vE "it/s\]|s/it\]|^\s*$" || true
}
if has predict; then
  echo "== predict $(date)"
  if [ "$ROLE" = main ] && [ "$SN" != 1 ] && [ ! -f $P/test_cross.npz ]; then
    # the candidates first (steps 1-3 of predict.sh, unchanged code), so that the other pods can start their part
    sed '/^echo "== 4\/6 /i [ -f "$P/test_cands.npz" ] \&\& { echo "PREDICT stopped after the candidates $(date)"; exit 0; }' $PRD/v2/predict.sh > $PRD/v2/predict_cands.sh
    [ "$(grep -c "stopped after the candidates" $PRD/v2/predict_cands.sh)" = 1 ] || fail "could not make predict_cands.sh"
    [ -f $P/test_cands.npz ] || run_predict predict_cands.sh
    [ -f $P/test_cands.npz ] || fail "candidates (no $P/test_cands.npz)"
    push $P/test_cands.npz
  fi
  [ "$ROLE" = helper ] && wait_io pred_test_$ARM/test_cands.npz
  if [ "$SN" != 1 ]; then
    echo "== cross-encoder epoch_02 on the candidates, part $SHARD $(date)"
    score_sharded $P/test_cross.npz --cands $P/test_cands.npz --topn 50 --ckpt $CE0 ${BACKBONE:+--backbone $BACKBONE}
  fi
  if [ "$ROLE" = main ]; then
    run_predict predict.sh
    [ -f $P/test_cross.npz ] && [ -f $P/submission.csv ] || fail "predict.sh (no $P/test_cross.npz or submission.csv)"
    push $P/test_cands.npz $P/test_cross.npz
  fi
fi

# ---- seen: final fusion with the seen-review feature + date step (dump of the ranking for the listwise step) ----
if has seen && [ "$ROLE" = main ]; then
  echo "== seen-review fusion + date step $(date)"
  [ -f $P/test_cross.npz ] || fail "no $P/test_cross.npz: run the stage predict first"
  cd $PRD/v2
  [ -f $P/rev_topk.npz ] || QUERIES=$Q OUT_DIR=$P python rev_retrieve.py || fail "review-match file"
  if [ ! -f $P/union_seen.npz ]; then
    QUERIES=$Q OUT_DIR=$P python fuse.py --mode test --dense $P/dense.npz --cross $P/test_cross.npz --params $O/fuse_params_final.json \
      --known 1 --w_rev 0.2 --w_rev_dense 0.0 --w_time 0 --w_near 0 --out $P/submission_seen_noera.csv --save_union $P/union_seen.tmp.npz 2>&1 \
      | grep -E "known-review|saved union|queries|Error|Traceback"
    [ -f $P/union_seen.tmp.npz ] || fail "final fusion with the seen-review feature"
    mv $P/union_seen.tmp.npz $P/union_seen.npz
  fi
  if [ ! -f $P/era_dump.npz ]; then
    QUERIES=$Q OUT_DIR=$P python era_rerank.py --union $P/union_seen.npz --mode test --queries $Q --known 1 --known_feat median --lam 1.0 \
      --lam_known 1.0 --era_cal 1 --era_out $P/era_seen --dump $P/era_dump.tmp.npz --out $P/submission_seen.csv 2>&1 \
      | tee $P/era_seen.log | grep -E "^ERA|wrote|queries from|Traceback|Error"
    [ -f $P/era_dump.tmp.npz ] || fail "date step"
    mv $P/era_dump.tmp.npz $P/era_dump.npz
  fi
  cd $V2
  push $P/era_dump.npz $P/submission_seen.csv
fi

# ---- lwx: listwise reranker on the top-20 ----
if has lwx && [ "$ROLE" = main ]; then
  echo "== lwx on the top-20 $(date)"
  [ -f $P/era_dump.npz ] || python pod_io.py pull pred_test_$ARM/era_dump.npz || fail "no $P/era_dump.npz: run the stage seen first"
  [ -f $O/train_cross_top50.npz ] || python pod_io.py pull train_cross_top50.npz || fail "train_cross_top50.npz (listwise_rerank.py reads it at start, also when it only scores)"
  [ -f $P/lwx_scores.npz ] || QUERIES=$Q python listwise_rerank.py --tag lwx --score_dump $P/era_dump.npz --score_out $P/lwx_scores.npz \
    --score_k 20 --eval_perms 2 2>&1 | grep --line-buffered -E "^LW|Traceback|Error|assert" | awk 'NR<4 || NR%25==0'
  [ -f $P/lwx_scores.npz ] || fail "lwx scoring"
  QUERIES=$Q python lw_combine.py --dump $P/era_dump.npz --scores $P/lwx_scores.npz --prefix $P/submission_lwx --base $P/submission_seen.csv \
    | grep -E "LW_COMBINE" || fail "lw_combine"
  cp $P/submission_lwx_w0.5.csv $O/submission_${ARM}_lwx.csv || fail "no $P/submission_lwx_w0.5.csv"
  echo "TEST_LARGE_RESULT large BE ($ARM) + current recipe: $O/submission_${ARM}_lwx.csv ($(wc -l < $O/submission_${ARM}_lwx.csv) lines)"
  push $P/lwx_scores.npz $O/submission_${ARM}_lwx.csv
fi

# ---- ce: large cross-encoder(s) on the top-20, added at the end ----
if has ce && [ -n "${CE_END:-}" ] && [ "$ROLE" = main ]; then
  # on a second pod: the ranking (and, when it is there, the lwx scores) of the first pod come from pod-io
  [ -f $P/era_dump.npz ] || python pod_io.py pull pred_test_$ARM/era_dump.npz || fail "no $P/era_dump.npz: run the stage seen first"
  [ -f $P/lwx_scores.npz ] || python pod_io.py pull pred_test_$ARM/lwx_scores.npz || echo "no lwx scores yet: the CE scores are made and pushed, the files are written when the stage ce runs again"
  QUERIES=$Q python ce_end.py cands --dump $P/era_dump.npz --out $P/top20_cands.npz || fail "top-20 candidates file"
  for SPECC in $CE_END; do
    TG=${SPECC%%:*}; BB=${SPECC#*:}; SC=$P/${TG}_top20_scores.npz
    echo "== CE $TG ($BB) on the top-20 $(date)"
    [ -f $SC ] || QUERIES=$Q python cross_rerank.py --cands $P/top20_cands.npz --topn 20 --ckpt $O/$TG/weights.pt --backbone $BB \
      --max_len 1024 --bs ${SCORE_BS:-32} --out $SC 2>&1 | grep --line-buffered -E "pairs to score|pairs/s|saved|Traceback|Error" | awk 'NR<3 || NR%40==0'
    [ -f $SC ] || fail "scoring with the CE $TG"
    push $SC
    [ -f $P/lwx_scores.npz ] || continue
    for MS in 1 0; do
      NM=$O/submission_${ARM}_lwx_${TG}_$([ $MS = 1 ] && echo matched || echo raw).csv
      QUERIES=$Q python ce_end.py combine --dump $P/era_dump.npz --lwx $P/lwx_scores.npz --ce $SC --w_ce ${W_CE:-1.0} --match_share $MS --out $NM \
        | grep -E "^CE_END" || fail "combination with the CE $TG"
      echo "TEST_LARGE_RESULT large BE ($ARM) + CE $TG at the end, $([ $MS = 1 ] && echo 'train-product share held' || echo 'raw sum'): $NM ($(wc -l < $NM) lines)"
      push $NM
    done
  done
fi

# ---- gate: large cross-encoder(s) over all 50 candidates BEFORE the top-20 is chosen (ce_gate.py) ----
if has gate && [ -n "${CE_GATE:-}" ]; then
  echo "== gate: large CE over the 50 candidates $(date)"
  if [ "$ROLE" = helper ]; then wait_io pred_test_$ARM/era_dump.npz
  else [ -f $P/era_dump.npz ] || python pod_io.py pull pred_test_$ARM/era_dump.npz || fail "no $P/era_dump.npz: run the stage seen first"; fi
  [ -f $P/top50_cands.npz ] || QUERIES=$Q python ce_end.py cands --dump $P/era_dump.npz --k 50 --out $P/top50_cands.npz || fail "candidates file of the 50"
  GF=""; GNAME=""
  for SPECC in $CE_GATE; do
    TG=${SPECC%%:*}; BB=${SPECC#*:}; SC=$P/${TG}_top50_scores.npz
    echo "-- CE $TG ($BB) on the 50 candidates, part $SHARD $(date)"
    score_sharded $SC --cands $P/top50_cands.npz --topn 50 --ckpt $O/$TG/weights.pt --backbone $BB --max_len 1024 --bs ${SCORE_BS:-32}
    if [ "${GATE_TTA:-0}" = 1 ]; then
      echo "-- CE $TG, reviews in reverse order, only the pairs with a truncated review side $(date)"
      MERGE_PARTIAL=1 score_sharded $P/${TG}_top50_rev.npz --cands $P/top50_cands.npz --topn 50 --ckpt $O/$TG/weights.pt --backbone $BB --max_len 1024 \
        --bs ${SCORE_BS:-32} --rev_reviews 1 --only_trunc 1
      if [ "$ROLE" = main ]; then
        python ce_tta.py --fwd $SC --rev $P/${TG}_top50_rev.npz --out $P/${TG}tta_top50_scores.npz | grep -E "^CE_TTA" || fail "ce_tta $TG"
        push $P/${TG}tta_top50_scores.npz
      fi
      SC=$P/${TG}tta_top50_scores.npz; TG=${TG}tta
    fi
    GF="$GF $SC"; GNAME=${GNAME:+${GNAME}_and_}$TG
  done
  if [ "$ROLE" = main ]; then
    GN=gate_${GNAME}_w${GATE_W:-0.75}
    python ce_gate.py gate --dump $P/era_dump.npz --ce $GF --w ${GATE_W:-0.75} --match_share 0 --out $P/$GN.npz | grep -E "^CE_GATE" || fail "gate"
    GL=""
    if [ "${GATE_LWX:-0}" = 1 ]; then
      [ -f $P/${GN}_lwx.npz ] || QUERIES=$Q python listwise_rerank.py --tag lwx --score_dump $P/$GN.npz --score_out $P/${GN}_lwx.npz \
        --score_k 20 --eval_perms 2 2>&1 | grep --line-buffered -E "^LW|Traceback|Error|assert" | awk 'NR<4 || NR%25==0'
      [ -f $P/${GN}_lwx.npz ] || fail "lwx scoring of the new top-20"
      GL="--glwx $P/${GN}_lwx.npz --w_lw 0.5"; GN=${GN}_lwx; push $P/${GN}.npz
    fi
    REFL=""; [ -f $P/lwx_scores.npz ] && REFL="--lwx $P/lwx_scores.npz"        # reference share: prior + lwx if that stage ran
    for MS in 1 0; do
      NM=$O/submission_${ARM}_${GN}_$([ $MS = 1 ] && echo matched || echo raw).csv
      QUERIES=$Q python ce_gate.py final --dump $P/era_dump.npz --gated $P/${GN%_lwx}.npz $GL $REFL --match_share $MS ${GOLD:+--gold $GOLD} --out $NM \
        | grep -E "^CE_GATE" || fail "final file of the gate ($NM)"
      echo "TEST_LARGE_RESULT BE $ARM + large CE before the top-20 ($GNAME$([ -n "$GL" ] && echo ', lwx on the new top-20')), $([ $MS = 1 ] && echo 'train-product share held' || echo 'raw'): $NM ($(wc -l < $NM) lines)"
      push $NM
    done
    push $P/${GN%_lwx}.npz
  fi
fi

# ---- lwl: a large listwise reranker on the top-20 AFTER the gate (extra files next to the gate-only ones) ----
if has lwl && [ -n "${LW_LARGE:-}" ] && [ "$ROLE" = main ]; then
  IFS=: read LT LB LRV LCD LIN <<< "$LW_LARGE"
  [ -n "${LIN:-}" ] || fail "LW_LARGE=tag:backbone:rev_len:cand_len:init_ce, got $LW_LARGE"
  GNAME=""; for SPECC in ${CE_GATE:-}; do TG=${SPECC%%:*}; [ "${GATE_TTA:-0}" = 1 ] && TG=${TG}tta; GNAME=${GNAME:+${GNAME}_and_}$TG; done
  GN=gate_${GNAME}_w${GATE_W:-0.75}; LF=$P/${GN}_$LT.npz
  echo "== lwl: large listwise $LT ($LB, $LRV/$LCD tokens) on the top-20 of $GN $(date)"
  for f in era_dump.npz $GN.npz; do [ -f $P/$f ] || python pod_io.py pull pred_test_$ARM/$f || fail "no $P/$f: run the stage gate first"; done
  for f in lw_$LT/weights.pt $LIN/weights.pt; do [ -f $O/$f ] || python pod_io.py pull $f || fail "weights $f"; done
  [ -f $O/train_cross_top50.npz ] || python pod_io.py pull train_cross_top50.npz || fail "train_cross_top50.npz (listwise_rerank.py reads it at start, also when it only scores)"
  [ -f $LF ] || QUERIES=$Q python listwise_rerank.py --tag $LT --backbone $LB --init $O/$LIN/weights.pt --rev_len $LRV --cand_len $LCD --k 20 \
    --cross_layers 2 --score_dump $P/$GN.npz --score_out $LF --score_k 20 --eval_perms ${LW_PERMS:-2} 2>&1 \
    | grep --line-buffered -E "^LW|Traceback|Error|assert" | awk 'NR<4 || NR%25==0'
  [ -f $LF ] || fail "large listwise scoring of the gated top-20"
  push $LF
  REFL=""; [ -f $P/lwx_scores.npz ] && REFL="--lwx $P/lwx_scores.npz"
  for WL in ${LW_W:-0.1 0.25}; do
    for MS in 1 0; do
      NM=$O/submission_${ARM}_${GN}_${LT}_w${WL}_$([ $MS = 1 ] && echo matched || echo raw).csv
      QUERIES=$Q python ce_gate.py final --dump $P/era_dump.npz --gated $P/$GN.npz --glwx $LF --w_lw $WL $REFL --match_share $MS ${GOLD:+--gold $GOLD} --out $NM \
        | grep -E "^CE_GATE" || fail "final file with the large listwise ($NM)"
      echo "TEST_LARGE_RESULT BE $ARM + large CE before the top-20 ($GNAME) + large listwise $LT (w $WL), $([ $MS = 1 ] && echo 'train-product share held' || echo 'raw'): $NM ($(wc -l < $NM) lines)"
      push $NM
    done
  done
fi

# ---- time: review-time profile step on the final top-20 (after the large listwise; CPU) ----
if has time && [ -n "${LW_LARGE:-}" ] && [ "$ROLE" = main ]; then
  IFS=: read LT LB LRV LCD LIN <<< "$LW_LARGE"
  GNAME=""; for SPECC in ${CE_GATE:-}; do TG=${SPECC%%:*}; [ "${GATE_TTA:-0}" = 1 ] && TG=${TG}tta; GNAME=${GNAME:+${GNAME}_and_}$TG; done
  GN=gate_${GNAME}_w${GATE_W:-0.75}; LF=$P/${GN}_$LT.npz; TW=${TIME_W:-0.30}
  echo "== time: review-time profile step (weight $TW) after $GN + $LT $(date)"
  for f in era_dump.npz $GN.npz ${GN}_$LT.npz; do [ -f $P/$f ] || python pod_io.py pull pred_test_$ARM/$f || fail "no $P/$f: run the stages gate and lwl first"; done
  for WL in ${LW_W:-0.1 0.25}; do
    for MS in 1 0; do
      NM=$O/submission_${ARM}_${GN}_${LT}_w${WL}_time${TW}_$([ $MS = 1 ] && echo matched || echo raw).csv
      QUERIES=$Q python time_profile.py --gate $P/$GN.npz --lw $LF --w_lw $WL $([ $MS = 1 ] && echo "--ref_dump $P/era_dump.npz --out_dump $P/${GN}_${LT}_w${WL}_time${TW}.npz" || echo "--const 0") \
        --weight $TW --out $NM | grep -E "^TIME_PROFILE" || fail "time-profile step ($NM)"
      echo "TEST_LARGE_RESULT ... + large listwise $LT (w $WL) + time profile ($TW), $([ $MS = 1 ] && echo 'train-product share held' || echo 'raw'): $NM ($(wc -l < $NM) lines)"
      push $NM
    done
  done
fi

# ---- seenrank: products WITH train reviews are re-ordered inside the positions they hold (after the time step) ----
# R2R="tag:backbone:rev_len" (review<->review cross-encoder r2r_ce.py, weight R2R_W, first R2R_DEPTH positions) and / or
# META_LAM=<lam> (review-metadata match meta_match.py: dates of all review pairs, helpful votes, rating, verified flag; META_FEATS=plus adds length + 3 date distances).
# Products without train reviews do not move, so the train-product share of the top-10 stays as it is.
if has seenrank && [ -n "${LW_LARGE:-}" ] && [ "$ROLE" = main ]; then
  IFS=: read LT LB LRV LCD LIN <<< "$LW_LARGE"
  GNAME=""; for SPECC in ${CE_GATE:-}; do TG=${SPECC%%:*}; [ "${GATE_TTA:-0}" = 1 ] && TG=${TG}tta; GNAME=${GNAME:+${GNAME}_and_}$TG; done
  GN=gate_${GNAME}_w${GATE_W:-0.75}; TW=${TIME_W:-0.30}; RW=${R2R_W:-1.0}; RD=${R2R_DEPTH:-20}; ML=${META_LAM:-}
  MF=${META_FEATS:-base}; MW=params/meta_match_w.json; MTAG=meta$ML
  case $MF in base) ;; plus) MW=params/meta_match_w_plus.json; MTAG=metaplus$ML ;; *) fail "META_FEATS must be base or plus" ;; esac
  MDESC=none; [ -n "$ML" ] && MDESC="$MF features, lam $ML"
  [ -n "${R2R:-}" ] || [ -n "$ML" ] || fail "stage seenrank needs R2R=tag:backbone:rev_len and / or META_LAM=<lam>"
  echo "== seenrank: train products re-ordered inside their positions (review<->review CE: ${R2R:-none}${R2R:+, w $RW, depth $RD}; metadata match: $MDESC) $(date)"
  [ -f $P/$GN.npz ] || python pod_io.py pull pred_test_$ARM/$GN.npz || fail "no $P/$GN.npz: run the stage gate first"
  RF=""
  if [ -n "${R2R:-}" ]; then
    IFS=: read RT RB RRV <<< "$R2R"; RRV=${RRV:-192}; RF=$P/r2r_${RT}_full.npz
    if [ ! -f $RF ]; then
      [ -f $O/r2r_$RT/weights.pt ] || python pod_io.py pull r2r_$RT/weights.pt || fail "weights of the review<->review CE $RT"
      QUERIES=$Q python r2r_ce.py score --tag $RT --backbone $RB --rev_len $RRV --dump $P/$GN.npz --out $RF --modes full 2>&1 \
        | grep --line-buffered -E "^R2R|Error|Traceback|out of memory|assert" | cut -c1-400
    else echo "review<->review scores: $RF is there, not scored again"; fi
    [ -f $RF ] || fail "review<->review scores ($RF)"
    push $RF
  fi
  for WL in ${LW_W:-0.1 0.25}; do
    TD=$P/${GN}_${LT}_w${WL}_time${TW}.npz; [ -f $TD ] || fail "no $TD: run the stage time first"
    BASE=$O/submission_${ARM}_${GN}_${LT}_w${WL}_time${TW}; MD=""
    if [ -n "$ML" ]; then
      MD=$P/${GN}_${LT}_w${WL}_time${TW}_$MTAG.npz
      QUERIES=$Q python meta_match.py apply --gate $P/$GN.npz --dump $TD --feats $MF --w $MW --lam $ML --out_dump $MD \
        $([ -z "$RF" ] && echo "--out ${BASE}_${MTAG}_matched.csv") | grep -E "^META_MATCH" || fail "metadata-match step"
      [ -f $MD ] || fail "metadata-match step (no $MD)"
      NM=${BASE}_${MTAG}_matched.csv
    fi
    if [ -n "$RF" ]; then
      NM=${BASE}_r2r${RW}d${RD}${ML:+_$MTAG}_matched.csv
      QUERIES=$Q python r2r_apply.py apply --gate $P/$GN.npz --dump $TD --r2r $RF --field full --w $RW --depth $RD ${MD:+--meta $MD --lam $ML} --out $NM \
        | grep -E "^R2R_APPLY" || fail "review<->review step ($NM)"
    fi
    [ -f $NM ] || fail "no $NM"
    echo "TEST_LARGE_RESULT ... + time profile ($TW) + train products re-ordered (review<->review CE ${R2R:-none}${R2R:+, w $RW, depth $RD}; metadata match $MDESC): $NM ($(wc -l < $NM) lines)"
    push $NM
  done
fi

# ---- how different are the files from each other (no labels): shared items in the top-10, same top-1 ----
python - <<PY
import csv, glob, os
rd = lambda f: {r[0]: r[1:] for r in list(csv.reader(open(f)))[1:]}
fs = sorted(glob.glob("$O/submission_${ARM}_*.csv")) + [f for f in ("$P/submission.csv", "${REF_SUB:-$O/submission_ref_best.csv}") if os.path.exists(f)]
S = {f: rd(f) for f in fs}
for i, a in enumerate(fs):
    for b in fs[i + 1:]:
        k = [q for q in S[a] if q in S[b]]
        print(f'TEST_LARGE_COMPARE {os.path.basename(a)} vs {os.path.basename(b)}: queries {len(k)} | shared items in the top-10 '
              f'{sum(len(set(S[a][q]) & set(S[b][q])) for q in k) / max(1, len(k)):.2f} | same top-1 {sum(S[a][q][0] == S[b][q][0] for q in k) / max(1, len(k)):.3f}')
PY
cp $LOG $O/test_large_$ARM.log 2> /dev/null && push $O/test_large_$ARM.log
echo "TEST_LARGE DONE $(date)"
