#!/usr/bin/env bash
# CPU only. Is the old+new CE blend (.7365 vs main .731) real, or selection on val?
#   2-fold CV of the whole weight/(a,t) search + paired bootstrap vs main; finer w; new CE on top-30 only.
#   cd v2 && nohup bash run_blend_check.sh > ~/SageMaker/logs/blend_check.log 2>&1 &
set -euo pipefail
cd "$(dirname "$0")"
O=${OUT_DIR:-../v2_outputs}
FUSE=${FUSE:-fuse_chk.py}
ls -l $O/val_cross.npz $O/val_cross_ce_r1.npz $O/test_cross.npz $O/dense_val.npz $FUSE
python cross_blend.py --w 0.4 0.5 0.6
python cross_blend.py --w 0.5 --new_topk 30 --out_prefix $O/val_cross_blend_k30
for T in main blend_w40 blend_w50 blend_w60 blend_k30_w50; do
  X=$O/val_cross_$T.npz; [ $T = main ] && X=$O/val_cross.npz
  echo "== $T $(date)"
  python $FUSE --mode val --dense $O/dense_val.npz --cross $X $O/test_cross.npz --funnel 0 --cv 1 \
    --params $O/fuse_params_chk_$T.json --hits_out $O/hits_$T.json > $O/fuse_chk_$T.log 2>&1
  grep -E "^BEST|^CV" $O/fuse_chk_$T.log
done
echo "== paired vs main (in_sample = tuned on all val; cv = 2-fold held-out)"
python hits_compare.py $O/hits_main.json $O/hits_blend_w40.json $O/hits_blend_w50.json $O/hits_blend_w60.json $O/hits_blend_k30_w50.json
echo "BLEND_CHECK DONE $(date)"
