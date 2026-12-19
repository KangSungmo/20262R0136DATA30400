"""Quick read of a new cross-encoder's val scores (cross_rerank.py output on probe_inputs/val_cands_final.npz, whose
candidates are sorted by the current pipeline's score before the listwise step: that order alone gives R@10 .745;
with the listwise reranker the pipeline is at .771).  python ce_val_eval.py <scores.npz> "<label>" """
import sys, numpy as np
from common import load_all
z = np.load(sys.argv[1]); label = sys.argv[2] if len(sys.argv) > 2 else 'CE_VAL'
cat, train, _ = load_all()
idx = {c['item_id']: i for i, c in enumerate(cat)}
gold = np.array([idx[train[i]['item_id']] for i in z['qidx']])
C, S = z['cands'], z['scores']
isg = C == gold[:, None]
inl = isg.any(1)
rank_new = (S > np.where(isg, S, -np.inf).max(1, keepdims=True)).sum(1)
pos = np.where(inl, isg.argmax(1), 10 ** 6)
zs = (S - S.mean(1, keepdims=True)) / (S.std(1, keepdims=True) + 1e-6)
prior = -np.arange(C.shape[1])[None, :] * (3.0 / C.shape[1])          # crude stand-in for the pipeline order
out = [f'{label} | gold in the {C.shape[1]} candidates {inl.mean():.4f} | pipeline order R@10 {(pos < 10).mean():.4f} R@1 {(pos < 1).mean():.4f}',
       f'{label} | new CE alone R@10 {(inl & (rank_new < 10)).mean():.4f} R@1 {(inl & (rank_new < 1)).mean():.4f}']
for w in (0.25, 0.5, 1.0):
    f = prior + w * zs
    r = (f > np.where(isg, f, -np.inf).max(1, keepdims=True)).sum(1)
    out.append(f'{label} | order + {w} z(new CE): R@10 {(inl & (r < 10)).mean():.4f}')
print('\n'.join(out), flush=True)
