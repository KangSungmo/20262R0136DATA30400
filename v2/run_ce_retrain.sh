#!/usr/bin/env bash
# CE retrain on its own v2 mistakes (ce_retrain.py), then the val gate. acct2, one GPU job at a time.
#   bash v2/job.sh ce_r1 bash run_ce_retrain.sh                 # smoke (2 min) -> train (~2.5-3.5 h) -> val rescoring (~20 min) -> gate
#   STEP=test bash v2/job.sh ce_r1_test bash run_ce_retrain.sh  # ONLY if the gate passed: test rescoring (~4.7 h) -> submission
# Resumable: training restarts from v2_outputs/<TAG>/last.pt; cross_rerank.py resumes from its .partial.npz.
set -euo pipefail
cd "$(dirname "$0")"
O=${OUT_DIR:-../v2_outputs}
TAG=${TAG:-ce_r1}
STEP=${STEP:-train}
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
ls -l $O/cross_epoch02_weights.pt $O/train_cross_top50.npz $O/val_cross.npz $O/test_cross.npz $O/dense_val.npz $O/bm25_topk.npz
df -h $O | tail -1
if [ "$STEP" = train ]; then
  echo "== 1/4 smoke test: 16 queries, separate folder $(date)"
  [ -f $O/${TAG}_smoke/weights.pt ] || python ce_retrain.py --ckpt $O/cross_epoch02_weights.pt --tag ${TAG}_smoke --limit 16 --save_every 2 ${CE_ARGS:-}
  echo "== 2/4 training (watch the ETA line) $(date)"
  [ -f $O/$TAG/weights.pt ] || python ce_retrain.py --ckpt $O/cross_epoch02_weights.pt --tag $TAG ${CE_ARGS:-}
  echo "== 3/4 val rescoring: same 2k x top-50 lists as val_cross.npz $(date)"
  [ -f $O/val_cross_$TAG.npz ] || python cross_rerank.py --cands $O/val_cross.npz --topn 50 --ckpt $O/$TAG/weights.pt --out $O/val_cross_$TAG.npz
  echo "== 4/4 gate $(date)"
  python - <<PY
import numpy as np, json
from common import load_all
cat, train, _ = load_all(); ix = {c['item_id']: i for i, c in enumerate(cat)}
def r10(path):
    z = np.load(path); g = np.array([ix[train[q]['item_id']] for q in z['qidx']])
    top = np.take_along_axis(z['cands'], np.argsort(-z['scores'], 1)[:, :10], 1)
    return (top == g[:, None]).any(1)
a, b = r10('$O/val_cross.npz'), r10('$O/val_cross_$TAG.npz')
print(f'GATE CE alone val R@10: old {a.mean():.4f} -> new {b.mean():.4f} ({b.mean() - a.mean():+.4f}) | won {int((b & ~a).sum())} lost {int((a & ~b).sum())}')
PY
  python fuse.py --mode val --dense $O/dense_val.npz --cross $O/val_cross_$TAG.npz $O/test_cross.npz \
    --params $O/fuse_params_final_$TAG.json > $O/fuse_$TAG.log 2>&1
  python -c "import json;p=json.load(open('$O/fuse_params_final_$TAG.json'));print('GATE final fused val R@10', p['val_recall10'], '(main 0.731)', p['names'], p['w'], 'a', p['a'], 't', p['t'])"
  echo "CE_R1 TRAIN+VAL DONE $(date)"
elif [ "$STEP" = test ]; then
  ls -l $O/$TAG/weights.pt $O/fuse_params_final_$TAG.json $O/dense_full.npz
  echo "== test rescoring: same test top-50 lists as test_cross.npz (~4.7 h) $(date)"
  [ -f $O/test_cross_$TAG.npz ] || python cross_rerank.py --cands $O/test_cross.npz --topn 50 --ckpt $O/$TAG/weights.pt --out $O/test_cross_$TAG.npz
  python fuse.py --mode test --dense $O/dense_full.npz --cross $O/test_cross_$TAG.npz --params $O/fuse_params_final_$TAG.json \
    --out $O/submission_final_$TAG.csv
  wc -l $O/submission_final_$TAG.csv
  echo "CE_R1 TEST DONE $(date)"
fi
