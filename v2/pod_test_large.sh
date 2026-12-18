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
# Code: predict.sh, fuse.py and era_rerank.py are taken from branch claude/project-thread-2gdjz7 (worktree /workspace/pred),
# exactly as in the val run of the same pipeline (pod_be_e2e.sh); the listwise and CE-at-the-end steps are from this branch.
# Arms: mbL = answerdotai/ModernBERT-large (raw start; val stage 1 .725, whole pipeline .7925)
#       mbmL = joe32140/ModernBERT-large-msmarco (val stage 1 .7295, whole pipeline .7885)
# Env: QUERIES_FILE (default test_queries.json)  W_CE (1.0)  NO_PUSH=1 (no upload)  FORCE=1 (start although a GPU job runs)
#      BE_SPEC="model bs epochs lr hard_negs" + EXTRA_TRAIN + BACKBONE (cross-encoder backbone) are for smoke tests only.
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
  export ARM
  [ -f $LOG ] && cp $LOG $LOG.$(date +%m%d_%H%M%S)
  POD_INNER=1 setsid nohup bash "$0" >> $LOG 2>&1 < /dev/null &
  sleep 1; echo "started (pid $!), log: $LOG"; echo "watch: tail -f $LOG     (Ctrl+C leaves the job running; done = TEST_LARGE DONE)"
  exit 0
fi
V2=$(pwd); [ -f $W/pod_env.sh ] && . $W/pod_env.sh; cd $V2      # pod_env.sh changes directory: come back to this checkout
R=$(cd .. && pwd); O=${OUT_DIR:-$(cd ../v2_outputs && pwd)}; export OUT_DIR=$O
Q=${QUERIES_FILE:-$R/test_queries.json}
STAGES=" ${STAGES:-be predict seen lwx ce} "
T=full_$ARM; P=$O/pred_test_$ARM; PRD=${PRED_TREE:-$W/pred}; S1=$O/fuse_params_probe_${ARM}_stage1.json; CE0=$O/cross_epoch02_weights.pt
fail() { echo "TEST_LARGE FAILED: $* $(date)"; exit 1; }
has() { case "$STAGES" in *" $1 "*) return 0;; *) return 1;; esac; }
push() { [ "${NO_PUSH:-0}" = 1 ] && return 0; python pod_io.py push "$@" || echo "WARNING: push failed: $*"; }
case "$ARM" in
  mbL)  SPEC="answerdotai/ModernBERT-large 32 3 2e-5 1";;
  mbL5) SPEC="answerdotai/ModernBERT-large 32 3 2e-5 1"; EXTRA_TRAIN="${EXTRA_TRAIN:-} --dlen 512";;   # product text limit 512 tokens
  mbmL5) SPEC="joe32140/ModernBERT-large-msmarco 32 3 2e-5 1"; EXTRA_TRAIN="${EXTRA_TRAIN:-} --dlen 512";;
  mbmL) SPEC="joe32140/ModernBERT-large-msmarco 32 3 2e-5 1";;
  *)    SPEC="";;
esac
SPEC=${BE_SPEC:-$SPEC}; [ -n "$SPEC" ] || fail "unknown arm $ARM"
set -- $SPEC; M=$1; BS=$2; EP=$3; LR=$4; HN=$5
echo "pod_test_large | arm $ARM ($M) | CE at the end: ${CE_END:-none} | stages:$STAGES| queries $Q | $(git log --oneline -1) | $(date)"
command -v nvidia-smi > /dev/null && nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader
df -h $O | tail -1
mkdir -p $P
if [ ! -d $PRD/v2 ]; then
  git -C $R fetch -q origin claude/project-thread-2gdjz7 && git -C $R worktree add -f --detach $PRD FETCH_HEAD > /dev/null || fail "worktree of the predict.sh branch"
fi
echo "pipeline code (predict.sh, fuse.py, era_rerank.py): $(git -C $PRD log --oneline -1)"
grep -q "ROOT_O=\${ROOT_O" $PRD/v2/predict.sh && grep -q "known_feat median" $PRD/v2/predict.sh || fail "$PRD/v2/predict.sh is not the current version (median date match, ROOT_O)"

# ---- inputs (each is fetched only when it is not there) ----
[ -f "$Q" ] || fail "query file $Q"
[ -f $O/bm25_topk.npz ] || python pod_fetch_backup.py bm25_topk.npz || fail "bm25_topk.npz (BM25 lists of the train queries, for the BE negatives)"
[ -f $CE0 ] || python pod_fetch_backup.py cross_epoch02_weights.pt || fail "cross-encoder epoch_02 weights"
[ -f $O/fuse_params_final.json ] || cp params/fuse_params_final.json $O/ || fail "final fusion weights"
[ -f $S1 ] || python pod_io.py pull fuse_params_probe_${ARM}_stage1.json || fail "stage-1 fusion weights of arm $ARM (made on val by pod_be_probe.sh)"
if has lwx; then [ -f $O/lw_lwx/weights.pt ] || python pod_io.py pull lw_lwx/weights.pt || fail "lwx weights"; fi
if has ce; then
  for SPECC in ${CE_END:-}; do
    TG=${SPECC%%:*}; [ "$TG" != "$SPECC" ] || fail "CE_END entries are tag:backbone, got $SPECC"
    [ -f $O/$TG/weights.pt ] || python pod_io.py pull $TG/weights.pt || fail "weights of the CE $TG"
  done
fi

# ---- be: BM25 + review-match on the CPU in the background, BE training on the GPU ----
if has be; then
  [ -f $P/bm25_topk.npz ] || ( cd $PRD/v2 && QUERIES=$Q OUT_DIR=$P BM25_SPLITS=test nice python bm25_retrieve.py > $P/bm25.log 2>&1 || rm -f $P/bm25_topk.npz ) &
  [ -f $P/rev_topk.npz ] || ( cd $PRD/v2 && QUERIES=$Q OUT_DIR=$P nice python rev_retrieve.py > $P/rev.log 2>&1 || rm -f $P/rev_topk.npz ) &
  if [ ! -f $O/dense_$T.npz ]; then
    echo "== be: training $M on all train queries (bs $BS, $EP epochs, lr $LR, $HN BM25 hard negative) $(date)"
    python dense_train.py --mode full --model $M --rr_weight 0.1 --tag $T --bs $BS --epochs $EP --lr $LR --hard_negs $HN ${EXTRA_TRAIN:-} \
      2>&1 | grep --line-buffered -vE "^ep [0-9]+ step [0-9]*[1-9]0/" || true
    [ -f $O/dense_$T.npz ] || fail "BE training (no $O/dense_$T.npz)"
    push $O/dense_$T.npz
    push $O/dense_${T}_model/*
  fi
  wait
  echo "== be done $(date)"
fi
[ -f $O/dense_$T.npz ] && [ -d $O/dense_${T}_model ] || fail "no trained BE ($O/dense_$T.npz and its model folder): run the stage be first"
python - <<PY || fail "the BE file does not fit the query file"
import json, numpy as np
d = np.load("$O/dense_$T.npz"); n = len(json.load(open("$Q")))
print('BE file:', {k: d[k].shape for k in d.files}, '| queries', n)
assert d['test_emb'].shape[0] >= n and d['train_emb'].shape[0] == 20000 and d['doc_emb'].shape[0] == 50000
PY
# the embeddings written at the end of the training are used for every step (as with the current best file)
[ -e $P/dense.npz ] || ln -s $O/dense_$T.npz $P/dense.npz

# ---- predict: stage 1, cut, cross-encoder epoch_02 (predict.sh also writes its own file without the seen-review feature) ----
if has predict; then
  echo "== predict $(date)"
  QUERIES=$Q ROOT_O=$O NAME=test_$ARM DENSE_MODEL=$O/dense_${T}_model DENSE_DOC=$O/dense_$T.npz STAGE1_PARAMS=$S1 CROSS_CKPT=$CE0 \
    bash $PRD/v2/predict.sh 2>&1 | grep --line-buffered -vE "it/s\]|s/it\]|^\s*$" || true
  [ -f $P/test_cross.npz ] && [ -f $P/submission.csv ] || fail "predict.sh (no $P/test_cross.npz or submission.csv)"
  push $P/test_cands.npz $P/test_cross.npz
fi

# ---- seen: final fusion with the seen-review feature + date step (dump of the ranking for the listwise step) ----
if has seen; then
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
if has lwx; then
  echo "== lwx on the top-20 $(date)"
  [ -f $P/era_dump.npz ] || python pod_io.py pull pred_test_$ARM/era_dump.npz || fail "no $P/era_dump.npz: run the stage seen first"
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
if has ce && [ -n "${CE_END:-}" ]; then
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

# ---- how different are the files from each other (no labels): shared items in the top-10, same top-1 ----
python - <<PY
import csv, glob, os
rd = lambda f: {r[0]: r[1:] for r in list(csv.reader(open(f)))[1:]}
fs = sorted(glob.glob("$O/submission_${ARM}_lwx*.csv")) + [f for f in ("$P/submission.csv", "${REF_SUB:-$O/submission_ref_best.csv}") if os.path.exists(f)]
S = {f: rd(f) for f in fs}
for i, a in enumerate(fs):
    for b in fs[i + 1:]:
        k = [q for q in S[a] if q in S[b]]
        print(f'TEST_LARGE_COMPARE {os.path.basename(a)} vs {os.path.basename(b)}: queries {len(k)} | shared items in the top-10 '
              f'{sum(len(set(S[a][q]) & set(S[b][q])) for q in k) / max(1, len(k)):.2f} | same top-1 {sum(S[a][q][0] == S[b][q][0] for q in k) / max(1, len(k)):.3f}')
PY
cp $LOG $O/test_large_$ARM.log 2> /dev/null && push $O/test_large_$ARM.log
echo "TEST_LARGE DONE $(date)"
