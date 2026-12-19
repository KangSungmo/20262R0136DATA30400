"""Review-order test-time averaging for a cross-encoder (no training).

The CE input is [five reviews joined] + [product] cut at 1024 tokens with longest_first, so on long inputs the LAST
reviews are cut. A second pass with the reviews in reverse order (cross_rerank.py --rev_reviews 1 --only_trunc 1) shows
the model the other reviews; this script averages the two raw scores on the pairs that have both.

  python ce_tta.py --fwd <scores, normal order> --rev <scores, reverse order, only truncated pairs> --out <averaged scores>
"""
import argparse
import numpy as np

p = argparse.ArgumentParser()
p.add_argument('--fwd', required=True); p.add_argument('--rev', required=True); p.add_argument('--out', required=True)
p.add_argument('--gold', default='', help='optional e2e_gold.npz: prints R@10 of each score alone on its own candidates')
a = p.parse_args()
F, R = np.load(a.fwd), np.load(a.rev)
assert (F['qidx'] == R['qidx']).all() and (F['cands'] == R['cands']).all(), 'the two files are not from the same candidate list'
both = F['done'] & R['done']
S = np.where(both, (F['scores'].astype(np.float64) + R['scores']) / 2, F['scores']).astype(np.float32)
d = (R['scores'] - F['scores'])[both]
print(f'CE_TTA pairs with a second (reverse-order) score: {int(both.sum())} of {both.size} ({both.mean():.3f}) | queries touched '
      f'{int(both.any(1).sum())} of {len(both)} | reverse - forward score: mean {d.mean():+.3f} sd {d.std():.3f} '
      f'(sd of the forward scores {F["scores"][F["done"]].std():.3f})')
if a.gold:
    g = np.load(a.gold)['gold']
    for name, X in (('forward', F['scores']), ('averaged', S)):
        X = np.where(F['done'], X, -1e9); o = np.argsort(-X, 1, kind='stable'); T = np.take_along_axis(F['cands'], o, 1)
        t = both.any(1); h = (T[:, :10] == g[:, None]).any(1)
        print(f'CE_TTA {name}: CE alone on these candidates R@1 {(T[:, 0] == g).mean():.4f} R@10 {h.mean():.4f} '
              f'| touched queries R@10 {h[t].mean():.4f} (n {int(t.sum())}) | untouched {h[~t].mean():.4f}')
np.savez(a.out, split=F['split'], qidx=F['qidx'], cands=F['cands'], scores=S, done=F['done'], averaged=both)
print('CE_TTA wrote', a.out)
