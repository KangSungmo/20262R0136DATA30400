"""Category agreement as one more fused signal (CPU, seconds): for every candidate in the dumped top-100
(val_ltr_feats.npz / test_ltr_feats.npz), score = P(query group) . P(product group)
(query probs: moe_gate.npz; product probs: item_cat.npz from ltr.py, out-of-fold for the 20k gold products).
Output has the cross_rerank.py layout (split, qidx, cands, scores) so fuse.py --attn can use it as a 4th signal.
  python cat_feat.py
"""
import os, numpy as np
from common import OUT_DIR
G = np.load(os.path.join(OUT_DIR, 'moe_gate.npz'))
Pi = np.load(os.path.join(OUT_DIR, 'item_cat.npz'))['P']
for name, Pq_all in (('val', G['train_P']), ('test', G['test_P'])):
    z = np.load(os.path.join(OUT_DIR, f'{name}_ltr_feats.npz'))
    Pq = Pq_all[z['qidx']]
    s = (Pq[:, None, :] * Pi[z['cands']]).sum(-1).astype(np.float32)
    out = os.path.join(OUT_DIR, f'{name}_cat.npz')
    np.savez(out, split=z['split'], qidx=z['qidx'], cands=z['cands'], scores=s)
    print('saved', out, s.shape, 'mean %.3f' % s.mean())
