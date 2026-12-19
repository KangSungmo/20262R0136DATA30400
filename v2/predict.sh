#!/usr/bin/env bash
# One command: query file -> submission. Runs the whole trained pipeline on ANY query file
# (same format as test_queries.json): BM25 -> bi-encoder (saved weights) -> fusion + inverted softmax -> top-50
# -> cross-encoder -> final fusion -> review-date (era) rerank. Nothing is trained here except the tiny
# CPU era model (TF-IDF ridge on train review dates, ~1 min).
#
#   QUERIES=/abs/path/queries.json NAME=myrun CROSS_CKPT=/abs/path/cross_weights.pt bash v2/job.sh pred_myrun bash predict.sh
#
# Required env:  QUERIES, CROSS_CKPT
# Optional env:  CUT_ERA (known|kde|pred), CUT_FEAT (median|kde), CUT_CAL (1|0)   LAM_CUT (0.7; era-aware choice of the cross-encoder candidates inside the stage-1 top-100, 0 = plain
#                top-N)   HOLDOUT_VAL (1 only when the query file is the val split)   CROSS_REUSE (earlier cross npz
#                of the SAME query file: pairs scored there are copied)
#                NAME (default: query file name)   DENSE_MODEL (saved bi-encoder dir)   DENSE_DOC (npz with that
#                model's doc_emb; empty = encode the catalog)   STAGE1_PARAMS / FINAL_PARAMS (fusion weights tuned
#                on val)   TOPN (50)   ERA_ARGS   BACKBONE (cross-encoder backbone)
# Output dir: v2_outputs/pred_<NAME>/ ; final file: submission.csv (stage files are kept; finished steps are skipped).
# GPU: bi-encoder ~1 min per 2k queries, cross-encoder ~15 min per 1k queries on an L4.
set -euo pipefail
cd "$(dirname "$0")"
ROOT_O=${ROOT_O:-$(cd ../v2_outputs && pwd)}   # ROOT_O=/abs/dir overrides where v2_outputs lives
: "${QUERIES:?set QUERIES=/abs/path/to/queries.json}"
: "${CROSS_CKPT:?set CROSS_CKPT=/abs/path/to/cross weights}"
NAME=${NAME:-$(basename "$QUERIES" .json)}
DENSE_MODEL=${DENSE_MODEL:-$ROOT_O/dense_val_rr01_model}
DENSE_DOC=${DENSE_DOC-$ROOT_O/dense_val_rr01.npz}
STAGE1_PARAMS=${STAGE1_PARAMS:-$ROOT_O/fuse_params_rr01_stage1.json}
FINAL_PARAMS=${FINAL_PARAMS:-$ROOT_O/fuse_params_final.json}
TOPN=${TOPN:-50}
ERA_ARGS=${ERA_ARGS:---known 1 --known_feat median --lam 1.0 --lam_known 1.0 --era_cal 1}
LAM_CUT=${LAM_CUT:-0.7}
# date match used by the candidate cut = the one of the final date step (median of the known train-review dates,
# calibrated estimate for the rest). Kaggle A/B 12-11: +0.57pt (with seen-review feature) / +0.99pt (without).
CUT_ERA=${CUT_ERA:-known}; CUT_FEAT=${CUT_FEAT:-median}; CUT_CAL=${CUT_CAL:-1}
POOL=${POOL:-100}
HOLD=""; [ "${HOLDOUT_VAL:-0}" = 1 ] && HOLD="--holdout_val 1"
P=$ROOT_O/pred_$NAME
mkdir -p "$P"
export QUERIES OUT_DIR="$P"
echo "PREDICT $NAME | queries $QUERIES | out $P | $(date)"
ls -ld "$QUERIES" "$CROSS_CKPT" "$DENSE_MODEL" "$STAGE1_PARAMS" "$FINAL_PARAMS" ${DENSE_DOC:+"$DENSE_DOC"}
python - <<PY
import json
q = json.load(open("$QUERIES"))
assert isinstance(q, list) and q and all('query_id' in x and len(x['reviews']) >= 1 for x in q), 'unexpected query file format'
print('queries', len(q), 'reviews per query', sorted({len(x['reviews']) for x in q})[:5])
PY

echo "== 1/6 BM25 $(date)"
[ -f "$P/bm25_topk.npz" ] || BM25_SPLITS=test python bm25_retrieve.py
echo "== 2/6 bi-encoder embeddings $(date)"
[ -f "$P/dense.npz" ] || python dense_encode.py --model_dir "$DENSE_MODEL" ${DENSE_DOC:+--doc_from "$DENSE_DOC"} --out "$P/dense.npz"
echo "== 3/6 stage-1 fusion + inverted softmax -> top-$TOPN candidates (era-aware cut lam $LAM_CUT) $(date)"
if [ ! -f "$P/test_cands.npz" ]; then
  python fuse.py --mode test --dense "$P/dense.npz" --params "$STAGE1_PARAMS" \
    --save_cands $TOPN --save_union "$P/union_stage1.npz" --out "$P/submission_stage1.csv"
  if [ "$LAM_CUT" != 0 ]; then
    mv "$P/test_cands.npz" "$P/test_cands_plain.npz"
    python era_rerank.py --union "$P/union_stage1.npz" --mode test --queries "$QUERIES" --known 1 --known_feat $CUT_FEAT --era_cal $CUT_CAL $HOLD \
      --cut_out "$P/test_cands_tmp.npz" --pool $POOL --topk $TOPN --lam_cut $LAM_CUT --cut_era $CUT_ERA --era_out "$P/era_cut" 2>&1 | tee "$P/era_cut.log" | grep -E "^ERA|wrote|queries from|Traceback|Error"
    mv "$P/test_cands_tmp.npz" "$P/test_cands.npz"
  fi
fi
echo "== 4/6 cross-encoder on the candidates $(date)"
[ -f "$P/test_cross.npz" ] || python cross_rerank.py --cands "$P/test_cands.npz" --topn $TOPN --ckpt "$CROSS_CKPT" \
  ${BACKBONE:+--backbone "$BACKBONE"} ${CROSS_REUSE:+--reuse "$CROSS_REUSE"} --out "$P/test_cross.npz"
echo "== 5/6 final fusion $(date)"
python fuse.py --mode test --dense "$P/dense.npz" --cross "$P/test_cross.npz" --params "$FINAL_PARAMS" \
  --out "$P/submission_noera.csv" --save_union "$P/union_final.npz"
echo "== 6/6 review-date rerank $(date)"
python era_rerank.py --union "$P/union_final.npz" --mode test --queries "$QUERIES" $ERA_ARGS $HOLD \
  --era_out "$P/era" --out "$P/submission.csv" 2>&1 | tee "$P/era_rerank.log" | grep -E "^ERA|wrote|queries from|Traceback|Error"
wc -l "$P/submission.csv"
echo "PREDICT DONE $NAME -> $P/submission.csv $(date)"
