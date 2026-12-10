"""What did the raw3 / raw9 LTR trees learn, in fusion-weight terms?  (CPU, ~1 min)
 1) gain share per signal (bm25 / dense / cross) of a tree refit on all val
 2) linear surrogate: per query, regress the tree's out-of-fold score on the 3 z-scores (query-demeaned)
    -> implied weights, normalised to sum 1 (compare with final .1/.6/.3)
 3) fair linear reference without inverted softmax: grid search of w over the 3 z-scores on val (in-sample)
  python ltr_explain.py
"""
import itertools, os, re
import numpy as np, lightgbm as lgb
from common import OUT_DIR

z = np.load(os.path.join(OUT_DIR, 'val_ltr_feats.npz'))
names = [re.sub(r'^dense_.*?\.npz', 'dense', str(n)) for n in z['names']]
X = z['X'].astype(np.float32)
y = (z['cands'] == z['gold'][:, None]).astype(np.int32)
n, k, F = X.shape
SIG = ('bm25', 'dense', 'cross')
hit10 = lambda S: (np.take_along_axis(y, np.argsort(-S, 1)[:, :10], 1).sum(1) > 0).mean()
print('final order R@10 %.4f' % hit10(X[..., names.index('final')]))

PARAMS = dict(learning_rate=0.03, num_leaves=15, min_data_in_leaf=100, feature_fraction=0.8, bagging_fraction=0.8,
              bagging_freq=1, lambda_l2=1.0, metric='ndcg', eval_at=[10], lambdarank_truncation_level=20,
              verbose=-1, seed=42, num_threads=os.cpu_count(), objective='lambdarank')
Z = X[..., [names.index(s) for s in SIG]]                      # (n, k, 3) raw z-scores
for tag, feats, rounds in (('raw3', [s for s in SIG], 92), ('raw9', [s + v for s in SIG for v in ('', '_invs', '_rank')], 73)):
    fe = [names.index(f) for f in feats]
    bst = lgb.train(PARAMS, lgb.Dataset(X[..., fe].reshape(-1, len(fe)), y.reshape(-1), group=[k] * n), rounds)
    g = dict(zip(feats, bst.feature_importance('gain')))
    tot = sum(g.values())
    share = {s: round(sum(v for f, v in g.items() if f.startswith(s)) / tot, 3) for s in SIG}
    print(f'[{tag}] gain share per signal {share}')
    p = os.path.join(OUT_DIR, 'ltr', f'val_oof_lambdarank_{tag}.npy')
    if os.path.exists(p):
        S = np.load(p)
        A = (Z - Z.mean(1, keepdims=True)).reshape(-1, 3); b = (S - S.mean(1, keepdims=True)).reshape(-1)
        top = (np.argsort(np.argsort(-S, 1), 1) < 30).reshape(-1)   # where the ranking matters
        for lab, m in (('all 100', slice(None)), ('tree top-30', top)):
            w, *_ = np.linalg.lstsq(A[m], b[m], rcond=None)
            r2 = 1 - ((A[m] @ w - b[m]) ** 2).sum() / (b[m] ** 2).sum()
            print(f'[{tag}] linear surrogate ({lab}): weights {dict(zip(SIG, np.round(w / w.sum(), 3)))} R^2 {r2:.3f}'
                  f' | surrogate R@10 {hit10((Z * w).sum(-1)):.4f} | tree OOF R@10 {hit10(S):.4f}')

best = max(((hit10((Z * np.array(w)).sum(-1)), w) for w in itertools.product(np.arange(0, 1.01, 0.05), repeat=3)
            if abs(sum(w) - 1) < 1e-6), key=lambda t: t[0])
print('linear on raw z-scores, NO inv-softmax (in-sample grid): R@10 %.4f w %s' % (best[0], dict(zip(SIG, np.round(best[1], 2)))))
print('linear with final weights .1/.6/.3, no invs: R@10 %.4f' % hit10((Z * np.array([.1, .6, .3])).sum(-1)))
print('EXPLAIN DONE')
