#!/usr/bin/env bash
# CPU only (~15 min). Diagnostic Kaggle submissions: final pipeline + review-date ("era") rerank of the top-50.
#   cd v2 && nohup bash run_era_diag.sh > ~/SageMaker/logs/era_diag.log 2>&1 &
# Writes v2_outputs/submission_final_era_known.csv (train products use actual review dates)
#    and v2_outputs/submission_final_era_pred.csv  (every product uses the predicted era).
set -euo pipefail
cd "$(dirname "$0")"
O=${OUT_DIR:-../v2_outputs}
FUSE=${FUSE:-fuse_bn.py}
DENSE_FULL=${DENSE_FULL:-$(ls $O/dense_full.npz 2>/dev/null || find $HOME/SageMaker -name dense_full.npz -size +50M 2>/dev/null | head -1)}
[ -n "$DENSE_FULL" ] || { echo "dense_full.npz not found: set DENSE_FULL=/path/to/dense_full.npz"; exit 1; }
python -c "import sklearn, scipy; print('sklearn', sklearn.__version__)" || pip install -q scikit-learn scipy
ls -l $O/bm25_topk.npz $O/dense_val.npz "$DENSE_FULL" $O/val_cross.npz $O/test_cross.npz $O/fuse_params_final.json $FUSE era_rerank.py
echo "== 1) val union (fixed final params) $(date)"
python $FUSE --mode val --dense $O/dense_val.npz --cross $O/val_cross.npz $O/test_cross.npz --funnel 0 \
  --params $O/fuse_params_bn_scratch.json --bn_fixed $O/fuse_params_final.json --save_union $O/union_val_final.npz | grep -E "^BEST|saved union"
echo "== 2) test union = the 0.78275 submission, re-made $(date)"
python $FUSE --mode test --dense "$DENSE_FULL" --cross $O/test_cross.npz --params $O/fuse_params_final.json \
  --out $O/submission_final_repro.csv --save_union $O/union_test_final.npz | tail -2
if [ -f $O/submission_final.csv ]; then cmp -s $O/submission_final.csv $O/submission_final_repro.csv && echo "REPRO OK: identical to submission_final.csv" || echo "REPRO DIFF: lines that differ: $(diff $O/submission_final.csv $O/submission_final_repro.csv | grep -c '^<')"; fi
echo "== 3) era rerank, val check $(date)"
python era_rerank.py --union $O/union_val_final.npz --mode val 2>&1 | grep -E "^ERA|top-"
echo "== 4) era rerank, test submissions $(date)"
python era_rerank.py --union $O/union_test_final.npz --mode test --known 1 --lam 0.7 --out $O/submission_final_era_known.csv 2>&1 | grep -E "^ERA|wrote"
python era_rerank.py --union $O/union_test_final.npz --mode test --known 0 --lam 0.7 --out $O/submission_final_era_pred.csv 2>&1 | grep -E "^ERA|wrote"
ls -l $O/submission_final_era_known.csv $O/submission_final_era_pred.csv
echo "RUN_ERA_DIAG DONE $(date)"
