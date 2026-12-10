#!/usr/bin/env bash
# Category agreement as a 4th fused signal next to BM25 / dense / cross (CPU, ~10 min). Run after run_ltr.sh.
#   bash v2/job.sh catfuse bash run_catfuse.sh
set -euo pipefail
cd "$(dirname "$0")"
O=${OUT_DIR:-../v2_outputs}
python cat_feat.py
# val: same grid as the final fuse plus the category weight (compare with the main final 0.731)
python fuse.py --mode val --dense $O/dense_val.npz --cross $O/val_cross.npz $O/test_cross.npz \
  --attn $O/val_cat.npz $O/test_cat.npz --params $O/fuse_params_final_cat.json --funnel 0 | tail -4
python -c "import json;p=json.load(open('$O/fuse_params_final_cat.json'));print('CATFUSE val R@10', p['val_recall10'], p['names'], p['w'], 'a', p['a'], 't', p['t'], '| main 0.731')"
python fuse.py --mode test --dense $O/dense_full.npz --cross $O/test_cross.npz --attn $O/test_cat.npz \
  --params $O/fuse_params_final_cat.json --out $O/submission_final_cat.csv | tail -1
wc -l $O/submission_final_cat.csv
echo "CATFUSE DONE"
