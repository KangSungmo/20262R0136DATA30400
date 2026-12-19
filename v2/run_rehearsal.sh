#!/usr/bin/env bash
# GPU (~30 min on an L4). Rehearsal of the grading situation: the 2k val queries are written as an unlabeled,
# stand-alone query file and pushed through predict.sh exactly as a new query file would be. Then it is scored.
# Two runs: LAM_CUT=0 (plain stage-1 top-50) and LAM_CUT=0.7 (era-aware cut); the second reuses the cross scores
# of the first, so only the ~20% new pairs are scored.
#   CROSS_CKPT=/abs/path/cross_weights.pt bash v2/job.sh rehearsal bash run_rehearsal.sh      (from the repo root)
# Nothing here has seen the val products: bi-encoder rr01 and the cross-encoder were trained on the 18k split,
# and the era step runs with --holdout_val 1.
set -euo pipefail
cd "$(dirname "$0")"
O=${ROOT_O:-$(cd ../v2_outputs && pwd)}; export ROOT_O=$O OUT_DIR=$O
: "${CROSS_CKPT:?set CROSS_CKPT=/abs/path/to/cross weights}"
TAG=${TAG:-reh}
STAGE1_PARAMS=${STAGE1_PARAMS:-$O/fuse_params_rr01_stage1.json}
FINAL_PARAMS=${FINAL_PARAMS:-$O/fuse_params_final.json}
if [ ! -f "$STAGE1_PARAMS" ]; then
  echo "== stage-1 weights for rr01 (tuned on val, CPU)"
  python fuse.py --mode val --dense $O/dense_val_rr01.npz --params "$STAGE1_PARAMS" --funnel 0 | grep -E "^BEST"
fi
echo "stage-1 params: $(tr -d '\n ' < "$STAGE1_PARAMS")"; echo "final params: $(tr -d '\n ' < "$FINAL_PARAMS")"
Q=$O/val_as_queries.json
python rehearse_val.py --make "$Q"
export CROSS_CKPT STAGE1_PARAMS FINAL_PARAMS HOLDOUT_VAL=1
A=$O/pred_${TAG}_cut0; B=$O/pred_${TAG}_cut07
echo "===== run A: plain stage-1 top-50 (LAM_CUT=0)"
QUERIES=$Q NAME=${TAG}_cut0 LAM_CUT=0 bash predict.sh
echo "===== run B: era-aware cut (LAM_CUT=0.7), BM25/bi-encoder files and cross scores of run A reused"
mkdir -p "$B"; for f in bm25_topk.npz dense.npz; do [ -f "$B/$f" ] || cp "$A/$f" "$B/$f"; done
QUERIES=$Q NAME=${TAG}_cut07 LAM_CUT=0.7 CROSS_REUSE=$A/test_cross.npz bash predict.sh
echo "===== scores (val 2k as an unseen stand-alone file; reference: joint-with-test val was 0.731 / +era 0.7675 with dense_val)"
python rehearse_val.py --score $A/submission_stage1.csv $A/submission_noera.csv $A/submission.csv \
  $B/submission_noera.csv $B/submission.csv
echo "RUN_REHEARSAL DONE $(date)"
