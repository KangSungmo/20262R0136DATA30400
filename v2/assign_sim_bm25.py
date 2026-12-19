"""Clean, test-density simulation of global assignment: BM25 (no training -> no contamination) on ALL 20k train
queries, which are strictly 1:1 (20k distinct products), i.e. the same density as the ~19.9k test queries.
Compares raw / inverted softmax (1 column step, current) / Sinkhorn k steps / lock / Hungarian.
  python assign_sim_bm25.py      (CPU, minutes; needs ../v2_outputs/bm25_topk.npz)"""
import os, numpy as np
from common import load_all, OUT_DIR
import assign_lib as A

cat, train, _ = load_all(); N = len(cat)
ix = {c['item_id']: i for i, c in enumerate(cat)}
z = np.load(os.path.join(OUT_DIR, 'bm25_topk.npz'))
C, S = z['train_idx'].astype(np.int64), z['train_score'].astype(np.float64)
gold = np.array([ix[q['item_id']] for q in train])
assert len(set(gold.tolist())) == len(gold), 'train golds are not 1:1'
valid = C >= 0
X = np.log1p(np.maximum(S, 0))
m = X.mean(1, keepdims=True); sd = X.std(1, keepdims=True)
Z = (X - m) / (sd + 1e-9)
rows = np.arange(len(C))
print(f'queries {len(C)} | gold in BM25 top-{C.shape[1]} {np.mean((C == gold[:, None]).any(1)):.4f}')
A.report('raw BM25', Z, C, valid, gold, rows, N, frac_grid=())
best = (0, None)
for a in (0.4, 0.6, 0.8, 1.0):
    for t in (0.5, 0.7, 1.0):
        for k in (1, 2, 3, 5):
            h = A.top10_hits(A.sinkhorn(Z, C, valid, N, a, t, k), C, valid, gold, rows).mean()
            print(f'  sinkhorn a {a} t {t} k {k}: R@10 {h:.4f}')
            if k == 1 and h > best[0]:
                best = (h, (a, t))
a, t = best[1]
print(f'best 1-step (current inv-softmax) a {a} t {t}: {best[0]:.4f}')
A.report(f'inv-softmax a {a} t {t}', A.sinkhorn(Z, C, valid, N, a, t, 1), C, valid, gold, rows, N)
print('ASSIGN_SIM_BM25 DONE')
