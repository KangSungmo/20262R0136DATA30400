#!/usr/bin/env bash
# Train-contamination check for the heads on frozen cross-encoder vectors (moe_valcv.py), ~30-60 min GPU, no new vectors.
#   bash v2/job.sh valcv bash run_valcv.sh
# Needs (from the MoE run): v2_outputs/train_cross_top50.npz(+_vecs.npy), val_cross_vec.npz(+_vecs.npy),
# cross_epoch02_weights.pt, dense_val.npz, bm25_topk.npz, test_cross.npz
set -euo pipefail
cd "$(dirname "$0")"
O=${OUT_DIR:-../v2_outputs}
K=${K:-50}
python -c "import sklearn" 2>/dev/null || python -m pip install -q scikit-learn
ls -l $O/train_cross_top$K.npz $O/train_cross_top${K}_vecs.npy $O/val_cross_vec.npz $O/val_cross_vec_vecs.npy \
  $O/cross_epoch02_weights.pt $O/dense_val.npz $O/test_cross.npz
echo "== 1/2 diagnostics + 5-fold OOF heads $(date)"
python moe_valcv.py --train $O/train_cross_top$K.npz --val $O/val_cross_vec.npz --ckpt $O/cross_epoch02_weights.pt \
  --tag valcv ${VALCV_ARGS:-}
echo "== 2/2 final fusion on val with each OOF head score in place of the cross score $(date)"
for f in $O/val_cv_*_ep*.npz; do
  b=$(basename $f .npz)
  python fuse.py --mode val --dense $O/dense_val.npz --cross $f $O/test_cross.npz \
    --params $O/fuse_params_final_$b.json > $O/fuse_$b.log 2>&1 || echo "fuse failed for $b (see $O/fuse_$b.log)"
done
echo "== RESULTS (main final val R@10 = 0.731, CE alone = 0.7005)"
grep -E "^\[A|^\[B|VALCV" $O/valcv/valcv.log | tail -20
for f in $O/fuse_params_final_val_cv_*.json; do
  python -c "import json;p=json.load(open('$f'));print('VALCV_FINAL', '$(basename $f .json)'.replace('fuse_params_final_val_cv_',''), 'val R@10', p['val_recall10'], p['w'])"
done
echo "VALCV DONE $(date)"
