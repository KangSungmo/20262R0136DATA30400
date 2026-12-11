"""Kaggle diagnostic files from the listwise scores of the TEST top-20 (listwise_rerank.py --score_dump ... of a test dump).
Only the order inside each query's top-20 changes; nothing below rank 20 can enter the top-10.

  python lw_combine.py --dump ../v2_outputs/era_dump_test.npz --scores ../v2_outputs/lw1_test_scores.npz --prefix ../v2_outputs/submission_lw1
writes  <prefix>_w0.csv   (no listwise term: must reproduce the ranking the dump came from)
        <prefix>_w0.3.csv, <prefix>_w0.5.csv   prior + w * z(listwise)
        <prefix>_fit.csv   weights fitted on val: Z + 1.26 * era + 0.5 * z(listwise)
"""
import argparse, csv, os
import numpy as np
from common import load_all

p = argparse.ArgumentParser()
p.add_argument('--dump', required=True)
p.add_argument('--scores', required=True)
p.add_argument('--prefix', required=True)
p.add_argument('--base', default='', help='submission csv the w0 file must be identical to (optional check)')
p.add_argument('--dump_fit', default='', help='also save the "fit" combination as a dump (cands = the top-20, score = combined score, qidx) '
               'that prior_probe.py can read')
args = p.parse_args()
cat, _, test = load_all()
D = np.load(args.dump); S = np.load(args.scores)
assert all(str(x) == 'test' for x in D['split']) and (D['qidx'] == S['qidx']).all()
o = np.argsort(-D['score'], 1)
C = np.take_along_axis(D['cands'], o, 1); P = np.take_along_axis(D['score'], o, 1).astype(np.float64)
Z = np.take_along_axis(D['Z'], o, 1).astype(np.float64)
K = S['cands'].shape[1]
assert (C[:, :K] == S['cands']).all(), 'the scores file was made from a different ranking'
lw = S['listwise'].astype(np.float64)
z = (lw - lw.mean(1, keepdims=True)) / (lw.std(1, keepdims=True) + 1e-9)
era = P[:, :K] - Z[:, :K]
ids = [c['item_id'] for c in cat]


def write(tag, score):
    top = np.take_along_axis(C[:, :K], np.argsort(-score, 1, kind='stable')[:, :10], 1)
    out = f'{args.prefix}_{tag}.csv'
    with open(out, 'w', newline='') as f:
        w = csv.writer(f); w.writerow(['query_id'] + [f'item_id_{k}' for k in range(1, 11)])
        for qi, row in zip(D['qidx'], top):
            assert len(set(row.tolist())) == 10
            w.writerow([test[qi]['query_id']] + [ids[k] for k in row])
    return top, out


t0, f0 = write('w0', P[:, :K])
if args.base and os.path.exists(args.base):
    same = open(args.base).read() == open(f0).read()
    print('LW_COMBINE_REPRO OK: w0 file identical to ' + args.base if same else 'LW_COMBINE_REPRO DIFF: w0 file differs from ' + args.base)
kn = np.take_along_axis(D['known'], o, 1)[:, :K]
for tag, sc in (('w0.3', P[:, :K] + 0.3 * z), ('w0.5', P[:, :K] + 0.5 * z), ('fit', Z[:, :K] + 1.26 * era + 0.5 * z)):
    t, f = write(tag, sc)
    a1 = np.argmax(sc, 1)
    print(f'LW_COMBINE {tag}: top-1 changed {np.mean(t[:, 0] != t0[:, 0]):.3f} | top-10 set changed {np.mean([set(a) != set(b) for a, b in zip(t.tolist(), t0.tolist())]):.3f} '
          f'of the queries | top-1 is a train product {kn[np.arange(len(kn)), a1].mean():.3f} (before {kn[:, 0].mean():.3f}) | '
          f'train products in the top-10 {np.take_along_axis(kn, np.argsort(-sc, 1, kind="stable")[:, :10], 1).mean():.3f} (before {kn[:, :10].mean():.3f}) | wrote {f}')
if args.dump_fit:
    np.savez(args.dump_fit, cands=C[:, :K], score=Z[:, :K] + 1.26 * era + 0.5 * z, qidx=D['qidx'])
    print('LW_COMBINE wrote', args.dump_fit, '(the fit combination as a dump of the top-%d)' % K)
print('listwise alone: top-1 equals current top-1 in %.3f of the queries' % np.mean(np.argmax(lw, 1) == 0))
print('LW_COMBINE DONE')
