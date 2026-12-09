"""CPU, seconds: is a top-K (fused order) training list deep enough for the CE's own top-10 boundary? Uses val_cross.npz
(val top-50 in FUSED order + CE scores). Prints the CE recall@k inside the 50 and where the CE's top-10 comes from.
  python moe_check.py   ->  pick K for run_moe.sh (K=30 if the 'from fused 31-50' shares are small, else K=50)"""
import os, numpy as np
from common import load_all, OUT_DIR
cat, train, test = load_all()
ii = {c['item_id']: i for i, c in enumerate(cat)}
z = np.load(os.path.join(OUT_DIR, 'val_cross.npz'))
C, S = z['cands'], z['scores']
gold = np.array([ii[train[i]['item_id']] for i in z['qidx']])
y = C == gold[:, None]
has = y.any(1)
frank = np.where(has, y.argmax(1), 999)                      # gold's FUSED rank inside the list (0-based)
order = np.argsort(-S, 1)
crank = np.where(has, np.take_along_axis(y, order, 1).argmax(1), 999)  # gold's CE rank
print('val queries', len(C), '| gold in fused top-50 %.4f' % has.mean())
for k in (10, 20, 30, 50):
    print('  gold in top-%d: fused order %.4f | CE order %.4f' % (k, (frank < k).mean(), (crank < k).mean()))
top10 = order[:, :10]                                          # fused positions of the CE's top-10
print('CE top-10 slots filled by fused ranks 31-50: %.4f' % (top10 >= 30).mean())
neg10 = np.array([[j for j in order[r] if not y[r, j]][9] for r in range(len(C))])
print("the negative at CE place 10 comes from fused 31-50: %.4f" % (neg10 >= 30).mean())
b = has & (crank >= 10) & (crank < 30)
print('golds at CE rank 11-30 (boundary-teaching): %.4f, of these with fused rank > 30: %.4f'
      % (b.mean(), (frank[b] >= 30).mean() if b.any() else 0))
