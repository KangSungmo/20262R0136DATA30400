#!/usr/bin/env bash
# acct2, CPU ~5 min: arm-B Kaggle file with the soup CE (soup_e_r1) in place of epoch_02. Everything else as the .83643
# file (run_cutab.sh arm B, w_rev 0.2): fuse_params_final.json, seen-review feature 0.2, median + era_cal date step.
#   cd v2 && python3 pod_io.py pull cutab/test_cross_cut_soup.npz      (scores made on the pod)
#   bash v2/job.sh soupb bash run_soup_b.sh        log ~/SageMaker/logs/soupb.log, ends RUN_SOUP_B DONE
# Step 1 re-makes the B file from the epoch_02 scores and must equal submission_cutab_B_r0.2.csv (same python, same code),
# otherwise it stops: then a difference in the soup file could come from the environment instead of the CE.
set -euo pipefail
cd "$(dirname "$0")"
O=${OUT_DIR:-../v2_outputs}; D=$O/cutab
DENSE_FULL=${DENSE_FULL:-$O/dense_full.npz}
SOUP=${SOUP:-$D/test_cross_cut_soup.npz}
PYC=${PY_CPU:-python}        # same python as run_cutab.sh used (PY_CPU=... if it was given one)
ls -l $SOUP $D/test_cross_cut.npz $DENSE_FULL $O/fuse_params_final.json $O/rev_topk.npz fuse_cutab.py era_cutab.py $O/submission_cutab_B_r0.2.csv
make() {  # $1 = name, $2 = CE score file
  [ -f $O/submission_$1.csv ] && { echo "have submission_$1.csv"; return; }
  $PYC fuse_cutab.py --mode test --dense $DENSE_FULL --cross $2 --params $O/fuse_params_final.json --known 1 --w_rev 0.2 \
    --w_rev_dense 0.0 --w_time 0 --w_near 0 --out $D/noera_$1.csv --save_union $D/union_$1.npz > $D/fuse_$1.log 2>&1 || { tail -30 $D/fuse_$1.log; exit 1; }
  grep -E "known-review|cross coverage" $D/fuse_$1.log || true
  $PYC era_cutab.py --union $D/union_$1.npz --mode test --known 1 --known_feat median --lam 1.0 --lam_known 1.0 --era_cal 1 \
    --era_out $D/era_$1 --out $D/tmp_$1.csv > $D/era_$1.log 2>&1 || { tail -30 $D/era_$1.log; exit 1; }
  mv $D/tmp_$1.csv $O/submission_$1.csv; rm -f $D/union_$1.npz
}
echo "== 1/3 re-make the B file with the epoch_02 scores (must equal the .83643 file) $(date)"
make soupchk_B_e02 $D/test_cross_cut.npz
cmp -s $O/submission_soupchk_B_e02.csv $O/submission_cutab_B_r0.2.csv && echo "SOUP_REPRO OK" \
  || { echo "SOUP_REPRO DIFF: $(diff $O/submission_soupchk_B_e02.csv $O/submission_cutab_B_r0.2.csv | grep -c '^<') lines differ"; exit 1; }
echo "== 2/3 the same with the soup CE $(date)"
make soup_B_r0.2 $SOUP
echo "== 3/3 how much changed (no labels) $(date)"
$PYC - "$O" <<'PY'
import csv, sys
from common import load_all
cat, train, test = load_all(); seen = {q['item_id'] for q in train}; O = sys.argv[1]
rd = lambda f: [r[1:] for r in csv.reader(open(f))][1:]
a, b = rd(f'{O}/submission_cutab_B_r0.2.csv'), rd(f'{O}/submission_soup_B_r0.2.csv')
sh = lambda s: (sum(x[0] in seen for x in s) / len(s), sum(i in seen for x in s for i in x) / (10 * len(s)))
print('SOUP_B: top-1 changed %.3f | top-10 set changed %.3f of the queries | train-product share top-1/top-10: epoch_02 %.3f/%.3f  soup %.3f/%.3f' % (
    sum(x[0] != y[0] for x, y in zip(a, b)) / len(a), sum(set(x) != set(y) for x, y in zip(a, b)) / len(a), *sh(a), *sh(b)))
PY
ls -l $O/submission_soup_B_r0.2.csv
echo "RUN_SOUP_B DONE $(date)"
