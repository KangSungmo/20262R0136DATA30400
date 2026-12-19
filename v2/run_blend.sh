#!/usr/bin/env bash
# CPU only (no GPU). Blend old CE + ce_r1 scores on val, then the usual val fuse per weight.
#   bash v2/run_blend.sh > ~/SageMaker/logs/blend.log 2>&1
set -euo pipefail
cd "$(dirname "$0")"
O=${OUT_DIR:-../v2_outputs}
ls -l $O/val_cross.npz $O/val_cross_ce_r1.npz $O/test_cross.npz $O/dense_val.npz $O/bm25_topk.npz
echo "== blend $(date)"
python cross_blend.py --w 0.3 0.5 0.7
for W in 30 50 70; do
  echo "== fuse val w=$W $(date)"
  python fuse.py --mode val --dense $O/dense_val.npz --cross $O/val_cross_blend_w$W.npz $O/test_cross.npz \
    --params $O/fuse_params_final_blend_w$W.json > $O/fuse_blend_w$W.log 2>&1
  python -c "import json;p=json.load(open('$O/fuse_params_final_blend_w$W.json'));print('BLEND w=$W final fused val R@10', p['val_recall10'], '(main 0.731, ce_r1 0.7265)', p['w'], 'a', p['a'], 't', p['t'])"
done
echo "BLEND DONE $(date)"
