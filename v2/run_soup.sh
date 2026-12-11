#!/usr/bin/env bash
# GPU (~25 min per soup). One CE with averaged WEIGHTS instead of two CEs with averaged SCORES (1x rerank cost).
#   bash v2/job.sh soup bash run_soup.sh        (log ~/SageMaker/logs/soup.log, ends RUN_SOUP DONE)
# SOUPS="name:ckptA,ckptB[,ckptC]:wA,wB[,wC] ..." overrides the default list. Resumable (finished files are skipped).
set -euo pipefail
cd "$(dirname "$0")"
O=${OUT_DIR:-../v2_outputs}
E=$O/cross_epoch02_weights.pt; R1=$O/ce_r1/weights.pt; R2=$O/ce_r2/weights.pt
SOUPS=${SOUPS:-"soup_e_r1:$E,$R1:0.5,0.5 soup_e_r1_r2:$E,$R1,$R2:0.34,0.33,0.33"}
ls -l $E $R1 $R2 $O/val_cross.npz $O/test_cross.npz $O/dense_val.npz ce_soup.py cross_rerank.py
df -h $O | tail -1
for S in $SOUPS; do
  IFS=: read -r NAME CK W <<< "$S"
  echo "== $NAME $(date)"
  [ -f $O/$NAME/weights.pt ] || python ce_soup.py --ckpts ${CK//,/ } --w ${W//,/ } --out $O/$NAME/weights.pt
  [ -f $O/val_cross_$NAME.npz ] || python cross_rerank.py --cands $O/val_cross.npz --topn 50 --ckpt $O/$NAME/weights.pt --out $O/val_cross_$NAME.npz
  python - <<PY
import numpy as np
from common import load_all
cat, train, _ = load_all(); ix = {c['item_id']: i for i, c in enumerate(cat)}
def r10(path):
    z = np.load(path); g = np.array([ix[train[q]['item_id']] for q in z['qidx']])
    top = np.take_along_axis(z['cands'], np.argsort(-z['scores'], 1)[:, :10], 1)
    return (top == g[:, None]).any(1)
a, b = r10('$O/val_cross.npz'), r10('$O/val_cross_$NAME.npz')
print(f'SOUP $NAME CE alone val R@10: old {a.mean():.4f} -> soup {b.mean():.4f} ({b.mean() - a.mean():+.4f}) | won {int((b & ~a).sum())} lost {int((a & ~b).sum())}   (score blend old+ce_r1 was .7155)')
PY
done
echo "RUN_SOUP DONE $(date)"
