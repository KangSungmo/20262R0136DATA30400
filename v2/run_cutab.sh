#!/usr/bin/env bash
# Kaggle A/B of ONE change: which 50 candidates the cross-encoder (CE) scores for each test query.
#   A = plain: the 50 best of the stage-1 ranking (BM25 + bi-encoder + inverted softmax). This is how every
#       submission so far was made; A with w_rev 0.2 must re-create the current best file (Kaggle 0.83059).
#   B = date-aware cut: take the 100 best of stage 1, add LAM_CUT * (review-date match) to the z-scored stage-1
#       score, keep the 50 best. The date match is the SAME one the final date step uses (median of the known
#       train-review dates for train products, calibrated text estimate for the rest).
# Everything else is identical in A and B: bi-encoder dense_full, CE epoch_02, fuse_params_final.json,
# final date step (median + --era_cal 1), with (w_rev 0.2) and without the seen-review feature.
# GPU: only the pairs that B adds are scored (the old CE scores are reused): about 1 - 1.5 h.
#   CROSS_CKPT=/abs/path/cross_epoch02_weights.pt bash v2/job.sh cutab bash run_cutab.sh
# Resumable: finished steps are skipped; the CE step continues from its partial file.
set -euo pipefail
cd "$(dirname "$0")"
O=${OUT_DIR:-../v2_outputs}
D=$O/cutab; mkdir -p "$D"
FUSE=${FUSE:-fuse_cutab.py}
ERA=${ERA:-era_cutab.py}
LAM_CUT=${LAM_CUT:-0.7}; POOL=${POOL:-100}; TOPN=${TOPN:-50}
CUT_FEAT=${CUT_FEAT:-median}; CUT_CAL=${CUT_CAL:-1}       # date match used for the cut
W=${W_REV:-0.2}
REPRO_MIN=${REPRO_MIN:-0.99}
# python for the CPU steps (fusion, date model). job.sh puts the torch python first on PATH; the best file was made with
# the terminal's default python, and another scikit-learn/numpy build gives a slightly different date model, so pass
# PY_CPU=$(which python) from the terminal to re-create the best file exactly.
PYC=${PY_CPU:-python}
: "${CROSS_CKPT:?set CROSS_CKPT=/abs/path/to/cross_epoch02_weights.pt}"
DENSE_FULL=${DENSE_FULL:-$(ls $O/dense_full.npz 2>/dev/null || find $HOME/SageMaker -name dense_full.npz -size +50M 2>/dev/null | head -1 || true)}
[ -n "$DENSE_FULL" ] || { echo "CUTAB_FAIL dense_full.npz not found: set DENSE_FULL=/path/to/dense_full.npz"; exit 1; }
S1=${STAGE1_PARAMS:-$(ls $O/fuse_params_stage1.json $HOME/SageMaker/era_cut_in/v2_outputs/fuse_params_stage1.json 2>/dev/null | head -1 || true)}
[ -n "$S1" ] || { echo "CUTAB_FAIL fuse_params_stage1.json not found: set STAGE1_PARAMS=/path/to/fuse_params_stage1.json"; exit 1; }
BEST=${BEST:-$O/submission_cal_r${W}_median_cal.csv}      # the Kaggle 0.83059 file
ls -l $O/bm25_topk.npz "$DENSE_FULL" $O/test_cross.npz $O/fuse_params_final.json "$S1" $O/rev_topk.npz "$CROSS_CKPT" $FUSE $ERA cross_rerank.py
grep -q "'known'" $ERA && grep -q era_cal $ERA || { echo "CUTAB_FAIL $ERA is not the era_rerank.py of branch claude/project-thread-2gdjz7"; exit 1; }
echo "python for CPU steps: $PYC | $($PYC -c "import sklearn, numpy, scipy; print('sklearn', sklearn.__version__, 'numpy', numpy.__version__, 'scipy', scipy.__version__)")"
echo "stage-1 params: $(tr -d '\n' < "$S1")"
echo "free disk: $(df -h "$O" | tail -1)"

final() {  # $1 = A|B, $2 = CE score file, $3 = w_rev (0 = seen-review feature off)
  local out=$O/submission_cutab_$1_r$3.csv u=$D/union_$1_r$3.npz
  [ -f "$out" ] && { echo "have $out"; return; }
  local kn=""; [ "$3" != 0 ] && kn="--known 1 --w_rev $3 --w_rev_dense 0.0 --w_time 0 --w_near 0"
  $PYC $FUSE --mode test --dense "$DENSE_FULL" --cross "$2" --params $O/fuse_params_final.json $kn \
    --out $D/noera_$1_r$3.csv --save_union $u > $D/fuse_$1_r$3.log 2>&1 || { tail -30 $D/fuse_$1_r$3.log; exit 1; }
  grep -E "known-review|cross coverage|saved union" $D/fuse_$1_r$3.log || true
  $PYC $ERA --union $u --mode test --known 1 --known_feat median --lam 1.0 --lam_known 1.0 --era_cal 1 \
    --era_out $D/era_$1_r$3 --out $D/tmp_$1_r$3.csv > $D/era_$1_r$3.log 2>&1 || { tail -30 $D/era_$1_r$3.log; exit 1; }
  grep -E "^ERA test|wrote" $D/era_$1_r$3.log || true
  mv $D/tmp_$1_r$3.csv "$out"; rm -f $u
}

echo "== 1/6 stage-1 ranking of the test queries (CPU) $(date)"
if [ ! -f $D/union_stage1.npz ] || [ ! -f $O/test_cands_cutab_plain.npz ]; then
  $PYC $FUSE --mode test --dense "$DENSE_FULL" --params "$S1" --save_cands $TOPN --cands_tag _cutab_plain \
    --save_union $D/union_stage1.tmp.npz --out $D/submission_stage1.csv > $D/fuse_stage1.log 2>&1 || { tail -30 $D/fuse_stage1.log; exit 1; }
  mv $D/union_stage1.tmp.npz $D/union_stage1.npz
fi
$PYC - $O/test_cands_cutab_plain.npz $O/test_cross.npz $REPRO_MIN <<'PY'
import sys, numpy as np
a, b = np.load(sys.argv[1]), np.load(sys.argv[2])
assert (a['qidx'] == b['qidx']).all(), 'query order differs'
same = np.mean([set(x) == set(y) for x, y in zip(a['cands'].tolist(), b['cands'].tolist())])
print('CUTAB_REPRO1 plain top-50 re-made here == the candidates the old CE run scored: %.4f of the queries' % same)
if same < float(sys.argv[3]):
    print('CUTAB_FAIL the stage-1 ranking is not the one the old run used (wrong stage-1 params or bi-encoder file?)'); sys.exit(1)
PY

echo "== 2/6 A = plain candidates, old CE scores (CPU; must re-create the current best file) $(date)"
final A $O/test_cross.npz $W
if [ -f "$BEST" ]; then
  cmp -s "$BEST" $O/submission_cutab_A_r$W.csv && echo "CUTAB_REPRO2 OK: A is identical to $(basename "$BEST")" \
    || { echo "CUTAB_REPRO2 DIFF: $(diff "$BEST" $O/submission_cutab_A_r$W.csv | grep -c '^<') lines differ from $(basename "$BEST")"; [ "${ALLOW_DIFF:-0}" = 1 ] || { echo "CUTAB_FAIL A does not re-create the best file (ALLOW_DIFF=1 to go on anyway)"; exit 1; }; }
else
  echo "CUTAB_REPRO2 SKIPPED: $BEST not found"
fi
final A $O/test_cross.npz 0

echo "== 3/6 date-aware cut: $POOL -> $TOPN, lam_cut $LAM_CUT, date match $CUT_FEAT (era_cal $CUT_CAL) (CPU) $(date)"
if [ ! -f $D/test_cands_cut.npz ]; then
  $PYC $ERA --union $D/union_stage1.npz --mode test --known 1 --known_feat $CUT_FEAT --era_cal $CUT_CAL \
    --cut_out $D/test_cands_cut.tmp.npz --pool $POOL --topk $TOPN --lam_cut $LAM_CUT --cut_era known --era_out $D/era_cut > $D/era_cut.log 2>&1 \
    || { tail -30 $D/era_cut.log; exit 1; }
  mv $D/test_cands_cut.tmp.npz $D/test_cands_cut.npz
fi
grep -E "^ERA_CUT" $D/era_cut.log || true

echo "== 4/6 CE on the candidates that are new in B (GPU) $(date)"
[ -f $D/test_cross_cut.npz ] || python cross_rerank.py --cands $D/test_cands_cut.npz --topn $TOPN --ckpt "$CROSS_CKPT" \
  ${BACKBONE:+--backbone "$BACKBONE"} --reuse $O/test_cross.npz --out $D/test_cross_cut.npz

echo "== 5/6 B = date-aware candidates (CPU) $(date)"
final B $D/test_cross_cut.npz $W
final B $D/test_cross_cut.npz 0

echo "== 6/6 how much changed (no labels needed) $(date)"
$PYC - "$O" "$W" <<'PY'
import csv, sys
from common import load_all
cat, train, test = load_all()
seen = {q['item_id'] for q in train}
O, W = sys.argv[1], sys.argv[2]
rd = lambda f: [r[1:] for r in csv.reader(open(f))][1:]
for w in (W, '0'):
    a, b = rd(f'{O}/submission_cutab_A_r{w}.csv'), rd(f'{O}/submission_cutab_B_r{w}.csv')
    sh = lambda s: (sum(x[0] in seen for x in s) / len(s), sum(i in seen for x in s for i in x) / (10 * len(s)))
    print('CUTAB w_rev %s: top-1 changed %.3f | top-10 set changed %.3f of the queries | train-product share top-1/top-10: A %.3f/%.3f  B %.3f/%.3f' % (
        w, sum(x[0] != y[0] for x, y in zip(a, b)) / len(a), sum(set(x) != set(y) for x, y in zip(a, b)) / len(a), *sh(a), *sh(b)))
PY
wc -l $O/submission_cutab_*.csv
echo "RUN_CUTAB DONE $(date)"
