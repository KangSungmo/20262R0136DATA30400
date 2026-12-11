#!/usr/bin/env bash
# CPU only (~20-30 min, may run while a GPU job is training). DIAGNOSTIC Kaggle submissions: does review<->train-review
# matching for the products we already have train reviews of (about 40% of the test answers) still add anything
# on top of the era rerank?  Baseline = submission_final_era_known_l10.csv (Kaggle 0.81941).
#   cd v2 && nohup bash run_seen_diag.sh > ~/SageMaker/logs/seen_diag.log 2>&1 &
# Date features of fuse.py --known stay OFF (w_time 0, w_near 0): the era rerank already uses the dates.
set -euo pipefail
cd "$(dirname "$0")"
O=${OUT_DIR:-../v2_outputs}
FUSE=${FUSE:-fuse_bn.py}
ERA=${ERA:-era_lw.py}
DENSE_FULL=${DENSE_FULL:-$(ls $O/dense_full.npz 2>/dev/null || find $HOME/SageMaker -name dense_full.npz -size +50M 2>/dev/null | head -1)}
[ -n "$DENSE_FULL" ] || { echo "dense_full.npz not found: set DENSE_FULL=/path/to/dense_full.npz"; exit 1; }
ls -l $O/bm25_topk.npz "$DENSE_FULL" $O/test_cross.npz $O/fuse_params_final.json $O/rev_topk.npz $O/union_test_final.npz $FUSE $ERA
era() {  # $1 union, $2 output csv
  python $ERA --union $1 --mode test --known 1 --known_feat median --lam 1.0 --lam_known 1.0 --out $2 2>&1 | grep -E "^ERA test|wrote|Error|Traceback"
}
echo "== 0) baseline re-made (must equal the 0.81941 file) $(date)"
era $O/union_test_final.npz $O/submission_seen_base_era.csv
if [ -f $O/submission_final_era_known_l10.csv ]; then
  cmp -s $O/submission_final_era_known_l10.csv $O/submission_seen_base_era.csv && echo "SEEN_REPRO OK: identical to submission_final_era_known_l10.csv" \
    || echo "SEEN_REPRO DIFF: $(diff $O/submission_final_era_known_l10.csv $O/submission_seen_base_era.csv | grep -c '^<') lines differ"
fi
# CFGS="0.2,0.0 0.1,0.0" picks other (w_rev,w_rev_dense) pairs
for cfg in ${CFGS:-0.5,0.0 0.5,0.3 1.0,0.5}; do
  set -- ${cfg//,/ }; tag=r$1_d$2
  echo "== w_rev $1, w_rev_dense $2 $(date)"
  python $FUSE --mode test --dense "$DENSE_FULL" --cross $O/test_cross.npz --params $O/fuse_params_final.json \
    --known 1 --w_rev $1 --w_rev_dense $2 --w_time 0 --w_near 0 \
    --out $O/seen_tmp_$tag.csv --save_union $O/union_test_seen_$tag.npz 2>&1 | grep -E "known-review|saved union|Error|Traceback"
  era $O/union_test_seen_$tag.npz $O/submission_seen_${tag}_era.csv
  python - <<PY
import csv
a = [r[1:] for r in csv.reader(open('$O/submission_seen_base_era.csv'))][1:]
b = [r[1:] for r in csv.reader(open('$O/submission_seen_${tag}_era.csv'))][1:]
print('SEEN $tag: top-1 changed %.3f | top-10 set changed %.3f of the queries' % (
    sum(x[0] != y[0] for x, y in zip(a, b)) / len(a), sum(set(x) != set(y) for x, y in zip(a, b)) / len(a)))
PY
  rm -f $O/seen_tmp_$tag.csv $O/union_test_seen_$tag.npz
done
ls -l $O/submission_seen_*_era.csv
echo "RUN_SEEN_DIAG DONE $(date)"
