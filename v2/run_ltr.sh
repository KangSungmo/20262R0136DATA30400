#!/usr/bin/env bash
# LTR (LightGBM lambdarank) on the final fused ranking, CPU only (~15-25 min).
#   bash v2/job.sh ltr bash run_ltr.sh
# Needs in v2_outputs/: bm25_topk.npz, dense_val.npz, dense_full.npz, val_cross.npz, test_cross.npz,
# fuse_params_final.json (the submitted final: w bm25 .1 dense .6 cross .3). moe_gate.npz is made if missing.
set -euo pipefail
cd "$(dirname "$0")"
O=${OUT_DIR:-../v2_outputs}
TEST_DENSE=${TEST_DENSE:-$O/dense_full.npz}
python -c "import lightgbm, sklearn" 2>/dev/null || python -m pip install -q lightgbm scikit-learn
ls -l $O/bm25_topk.npz $O/dense_val.npz $TEST_DENSE $O/val_cross.npz $O/test_cross.npz $O/fuse_params_final.json
[ -f $O/moe_gate.npz ] || python moe_prep.py --skip_cands 1

echo "== 1/3 val features: same grid as the final fuse (writes its own params file) $(date)"
[ -f $O/val_ltr_feats.npz ] || python fuse.py --mode val --dense $O/dense_val.npz --cross $O/val_cross.npz $O/test_cross.npz \
  --params $O/fuse_params_ltrdump.json --dump_feats $O/val_ltr_feats.npz --funnel 0 | tail -3
echo "== 2/3 test features: the submitted final ranking (fuse_params_final.json) $(date)"
[ -f $O/test_ltr_feats.npz ] || python fuse.py --mode test --dense $TEST_DENSE --cross $O/test_cross.npz \
  --params $O/fuse_params_final.json --dump_feats $O/test_ltr_feats.npz --out $O/submission_final_ltrcheck.csv | tail -2
[ -f $O/submission_final.csv ] && { diff -q <(sort $O/submission_final.csv) <(sort $O/submission_final_ltrcheck.csv) \
  && echo "CHECK OK: test features come from exactly the submitted final ranking" || echo "CHECK WARNING: differs from submission_final.csv"; }
echo "== 3/3 LTR, 5-fold on val $(date)"
python ltr.py --tag ltr
echo "LTR ALL DONE $(date)"
