"""A second, larger cross-encoder (CE) added at the very END of the pipeline, after the date step and the lwx listwise step:

    final score = prior + W_LW * z20(listwise) + W_CE * z20(new CE)      on the top-20 of the date-step ranking

(z20 = z-score inside the query's 20 candidates.) Only the order inside each query's top-20 changes; nothing below rank 20
can enter the top-10. Val 12-19 (large BE, 2,000 val queries): lwx only .7925 -> + large CE .8070 raw, .8045 with the
train-product share held (--match_share 1).

  python ce_end.py cands   --dump <era_dump.npz> --out <top20_cands.npz> [--k 20]
        candidates file for cross_rerank.py (keys split, qidx, cands): the top-K of the dumped ranking, in rank order
  python ce_end.py combine --dump <era_dump.npz> --lwx <lwx_scores.npz> --ce <cross_rerank.py scores npz> [more files]
        [--w_lw 0.5] [--w_ce 1.0 ...] [--match_share 1] [--gold <e2e_gold.npz>] [--out <submission.csv>]

--match_share 1: a constant is added to the products that appear in train so that their share of the top-10 is the same
as WITHOUT the new CE term. Reason: the new CEs push train products down a little (val: top-10 share .40 -> .38). On val
that looks like a gain (no val answer is a train product), but many test answers are train products. The constant is
found from the ranking itself; no labels are used. --match_share 0 = the raw sum.
The query file is the one in the QUERIES environment variable (default test_queries.json), as everywhere in v2/.
"""
import argparse, csv
import numpy as np


def z(a):
    return (a - a.mean(1, keepdims=True)) / (a.std(1, keepdims=True) + 1e-9)


def ranked(D):
    """Candidates, prior scores and train-product flags of the dump in rank order (same call as lw_combine.py)."""
    o = np.argsort(-D['score'], 1)
    return (np.take_along_axis(D['cands'], o, 1), np.take_along_axis(D['score'], o, 1).astype(np.float64),
            np.take_along_axis(D['known'], o, 1).astype(bool))


p = argparse.ArgumentParser()
p.add_argument('cmd', choices=['cands', 'combine'])
p.add_argument('--dump', required=True, help='era_rerank.py --dump file of the ranking before the listwise step')
p.add_argument('--k', type=int, default=20)
p.add_argument('--lwx', default='', help='listwise_rerank.py --score_out file made from the same dump')
p.add_argument('--ce', nargs='*', default=[], help='cross_rerank.py score files of the new CE(s) on the top-K candidates')
p.add_argument('--w_lw', type=float, default=0.5)
p.add_argument('--w_ce', type=float, nargs='*', default=[1.0], help='one weight per --ce file (a single value is used for all)')
p.add_argument('--match_share', type=int, default=1)
p.add_argument('--gold', default='', help='val only: npz with gold (catalog index per dump row) -> prints R@1 / R@10')
p.add_argument('--out', default='', help='cands: candidates npz; combine: submission csv')
args = p.parse_args()

D = np.load(args.dump)
C, Pr, kn = ranked(D)

if args.cmd == 'cands':
    assert args.out, '--out is needed'
    np.savez(args.out, split=D['split'], qidx=D['qidx'], cands=C[:, :args.k].astype(np.int32))
    print(f'CE_END cands: {C.shape[0]} queries x {args.k} = {C.shape[0] * args.k} pairs -> {args.out}')
    raise SystemExit(0)

assert args.lwx and args.ce, 'combine needs --lwx and at least one --ce file'
S = np.load(args.lwx)
K = S['cands'].shape[1]
assert (D['qidx'] == S['qidx']).all() and (C[:, :K] == S['cands']).all(), 'the listwise scores were made from a different ranking'
Ck, knk = C[:, :K], kn[:, :K]
base = Pr[:, :K] + args.w_lw * z(S['listwise'].astype(np.float64))
w_ce = args.w_ce if len(args.w_ce) == len(args.ce) else [args.w_ce[0]] * len(args.ce)
F = base.copy()
for f, w in zip(args.ce, w_ce):
    X = np.load(f)
    assert (X['qidx'] == D['qidx']).all(), f'{f}: query order differs from the dump'
    ce = np.full(Ck.shape, np.nan)
    for i in range(Ck.shape[0]):
        m = {int(c): float(s) for c, s, d in zip(X['cands'][i], X['scores'][i], X['done'][i]) if d}
        ce[i] = [m.get(int(c), np.nan) for c in Ck[i]]
    miss = int(np.isnan(ce).sum())
    print(f'CE_END {f}: weight {w} | top-{K} candidates without a score: {miss} of {ce.size}')
    assert miss <= 0.001 * ce.size, 'too many candidates without a new-CE score: the score file is from another ranking'
    ce = np.where(np.isnan(ce), np.nanmin(ce, 1, keepdims=True), ce)     # an unscored candidate gets the row minimum
    F += w * z(ce)


def top10(score):
    o = np.argsort(-score, 1, kind='stable')[:, :10]
    return np.take_along_axis(Ck, o, 1), np.take_along_axis(knk, o, 1)


T0, k0 = top10(base)
T1, k1 = top10(F)
print(f'CE_END train products in the top-10: {k0.mean():.4f} without the new CE -> {k1.mean():.4f} with it (top-1: {k0[:, 0].mean():.4f} -> {k1[:, 0].mean():.4f})')
c = 0.0
if args.match_share:
    lo, hi = -5.0, 5.0        # the share never falls when the constant grows: bisection for the smallest constant that restores it
    for _ in range(50):
        mid = (lo + hi) / 2
        if top10(F + mid * knk)[1].mean() < k0.mean():
            lo = mid
        else:
            hi = mid
    c = hi
    F = F + c * knk
    T1, k1 = top10(F)
    print(f'CE_END share matched: {c:+.4f} added to train products -> top-10 share {k1.mean():.4f} (top-1 {k1[:, 0].mean():.4f})')
print(f'CE_END changes vs the ranking without the new CE: top-1 {np.mean(T1[:, 0] != T0[:, 0]):.3f} of the queries | '
      f'top-10 set {np.mean([set(a) != set(b) for a, b in zip(T1.tolist(), T0.tolist())]):.3f}')
if args.gold:
    gold = np.load(args.gold)['gold']
    h0, h1 = (T0 == gold[:, None]).any(1), (T1 == gold[:, None]).any(1)
    d = h1.astype(float) - h0
    rng = np.random.default_rng(0)
    bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(4000)]
    print(f'CE_END_VAL without the new CE: R@1 {(T0[:, 0] == gold).mean():.4f} R@10 {h0.mean():.4f} | with: R@1 {(T1[:, 0] == gold).mean():.4f} '
          f'R@10 {h1.mean():.4f} | {d.mean() * 100:+.2f}pt CI95 [{np.percentile(bs, 2.5) * 100:+.2f}, {np.percentile(bs, 97.5) * 100:+.2f}] '
          f'won {int((h1 & ~h0).sum())} lost {int((~h1 & h0).sum())}')
if args.out:
    from common import load_all
    cat, _, test = load_all()
    ids = [x['item_id'] for x in cat]
    assert all(str(s) == 'test' for s in D['split']), 'the dump is not of a query file'
    with open(args.out, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['query_id'] + [f'item_id_{k}' for k in range(1, 11)])
        for qi, row in zip(D['qidx'], T1):
            assert len(set(row.tolist())) == 10
            w.writerow([test[qi]['query_id']] + [ids[k] for k in row])
    print(f'CE_END wrote {args.out} ({len(D["qidx"])} queries; weights lwx {args.w_lw}, new CE {w_ce}, constant for train products {c:+.4f})')
print('CE_END DONE')
