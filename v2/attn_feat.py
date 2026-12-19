"""Turn the attention reranker's scores into a fusion feature file (same layout as cross_rerank.py output:
split, qidx, cands, scores), so fuse.py --attn can add it as a 4th signal next to BM25 / dense / cross.
  python attn_feat.py --union ../v2_outputs/union_val.npz --scores ../v2_outputs/attn_a3/val_scores.npz --out ../v2_outputs/val_attn_a3.npz
The score is g, the learned correction on top of the fused base score (val: out-of-fold; test: mean of folds)."""
import argparse, numpy as np
p = argparse.ArgumentParser()
p.add_argument('--union', required=True)
p.add_argument('--scores', required=True)
p.add_argument('--out', required=True)
a = p.parse_args()
u, s = np.load(a.union), np.load(a.scores)
n = len(s['topk'])
assert n <= len(u['qidx']), (n, len(u['qidx']))
np.savez(a.out, split=u['split'][:n], qidx=u['qidx'][:n], cands=s['topk'], scores=s['g'].astype(np.float32))
print('saved', a.out, s['topk'].shape)
