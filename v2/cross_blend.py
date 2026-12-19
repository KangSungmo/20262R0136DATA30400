"""Blend two cross-encoder score files on the SAME candidate lists into one cross signal.

Why: old CE (epoch_02) and retrained CE (ce_r1) win/lose on different val queries
(won 88 / lost 78). Averaging per-query z-scores can cancel each one's mistakes.
fuse.py merges all --cross files into ONE dict, so two CE versions cannot be two
features there; this writes one pre-averaged npz in the cross_rerank.py format.

  s_blend(q,i) = (1-w) * z_old(q,i) + w * z_new(q,i)   (z = per-query z-score over its list)

Prints CE-alone val R@10 / mean gold rank for each w, and old/new score correlation.
"""
import argparse, os
import numpy as np
from common import load_all, OUT_DIR

p = argparse.ArgumentParser()
p.add_argument('--old', default=os.path.join(OUT_DIR, 'val_cross.npz'))
p.add_argument('--new', default=os.path.join(OUT_DIR, 'val_cross_ce_r1.npz'))
p.add_argument('--w', type=float, nargs='+', default=[0.3, 0.5, 0.7], help='weight on the NEW CE')
p.add_argument('--new_topk', type=int, default=0,
               help='>0: simulate scoring only the first K list positions (fused order) with the new CE: '
                    'z_new over those K, positions >= K keep z_old')
p.add_argument('--out_prefix', default=os.path.join(OUT_DIR, 'val_cross_blend'))
args = p.parse_args()

A, B = np.load(args.old), np.load(args.new)
for k in ('split', 'qidx', 'cands'):
    if not np.array_equal(A[k], B[k]):
        raise SystemExit(f'{k} differs between {args.old} and {args.new}: blend needs identical lists')
for name, z in (('old', A), ('new', B)):
    if 'done' in z.files and not np.asarray(z['done']).all():
        raise SystemExit(f'{name} file is not fully scored (done flag false somewhere)')
cands = A['cands']
valid = cands >= 0


def rowz(S):
    S = np.where(valid, S, np.nan).astype(np.float64)
    m = np.nanmean(S, 1, keepdims=True); sd = np.nanstd(S, 1, keepdims=True)
    return np.where(valid, (S - m) / (sd + 1e-9), -1e9)


Zo, Zn = rowz(A['scores']), rowz(B['scores'])
if args.new_topk:
    K = args.new_topk
    pos = np.arange(cands.shape[1])[None, :] < K
    Sk = np.where(pos & valid, B['scores'], np.nan).astype(np.float64)
    mk = np.nanmean(Sk, 1, keepdims=True); sk = np.nanstd(Sk, 1, keepdims=True)
    Zn = np.where(pos & valid, (Sk - mk) / (sk + 1e-9), Zo)  # beyond K: no new score -> old z only
    print(f'new CE only on the first {K} positions; the rest keep the old CE z-score')
cat, train, _ = load_all(); ix = {c['item_id']: i for i, c in enumerate(cat)}
is_val = np.array([str(s) == 'train' for s in A['split']])
gold = np.array([ix[train[int(q)]['item_id']] if v else -2 for q, v in zip(A['qidx'], is_val)])
inl = (cands == gold[:, None]).any(1) & is_val
print('rows', len(cands), 'val rows', int(is_val.sum()), 'gold in list', int(inl.sum()))
m = valid
print('per-query z corr old vs new (all rows): %.4f' % np.corrcoef(Zo[m], Zn[m])[0, 1])
HAS_VAL = bool(is_val.any())  # test files: no labels, only write the blend


def report(Z, tag):
    if not HAS_VAL:
        return np.zeros(len(Z), bool)
    order = np.argsort(-Z, 1)
    rank = np.argmax(np.take_along_axis(cands, order, 1) == gold[:, None], 1) + 1
    hit = inl & (rank <= 10)
    print(f'{tag:12s} CE-alone val R@10 {hit[is_val].mean():.4f} | mean gold rank (in-list) {rank[inl].mean():.3f}')
    return hit


h_old = report(Zo, 'old')
h_new = report(Zn, 'new')
for w in args.w:
    Z = (1 - w) * Zo + w * Zn
    h = report(Z, f'blend w={w:g}')
    if HAS_VAL:
        print(f'   vs old: won {int((h & ~h_old).sum())} lost {int((h_old & ~h).sum())}')
    out = f'{args.out_prefix}_w{int(round(w * 100)):02d}.npz'
    np.savez(out, split=A['split'], qidx=A['qidx'], cands=cands,
             scores=np.where(valid, Z, -1e9).astype(np.float32), done=np.ones(len(cands), bool))
    print('   wrote', out)
