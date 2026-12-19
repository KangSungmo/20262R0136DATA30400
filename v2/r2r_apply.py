"""Review<->review step (after the time-profile step): put the scores of the review<->review cross-encoder (r2r_ce.py)
into the final ranking.

What the score is.  For a product that appears in train we hold five of its reviews.  r2r_ce.py reads the five query
reviews and those five train reviews together and says how much the two groups look like reviews of ONE product.
A product without a train review has no such score, so this step can only say something about train products.

How it is used (the "fixed positions" rule).  Take the delivered ranking: the 20 final positions, then the other 30
candidates by large-cross-encoder score.  Products WITHOUT a train review do not move at all.  The positions held by train
products stay train positions; inside the first --depth positions the train products are re-ordered among them by

    score + w * (r - median of r over the query's train candidates)          [+ lam * (M - date_term) with --meta]

(r = review<->review score; a train product without a score counts as the median.  Inside the 20 the score is the final
score, outside the 20 the large-cross-encoder score: the same convention as meta_match.py.)
Consequences by construction: the number of train products in the top-10 is unchanged, and a query whose answer has no
train review keeps its result exactly.  Validation Recall@10 (answers are never train products) therefore cannot move;
the labelled evidence is the simulation below.

  python r2r_apply.py apply --gate <gate npz> --dump <time_profile.py --out_dump npz> --r2r <r2r_ce.py score npz>
                            [--field full|sub] [--w 1.0] [--depth 20] [--meta <meta_match.py --out_dump npz> --lam 1.0]
                            --out submission.csv [--val 1]
  python r2r_apply.py sim   --gate <val gate npz> --dump <val --out_dump npz> --self <r2r_ce.py score --self_split 1 npz>
      "seen world" on validation: the answer is treated as a train product that is known through the 2 (or 3) reviews of
      its own query that the query side does not use (self_k); every other train candidate is scored against the same
      query part (sub_k).  Prints Recall@10 before / after for a range of weights and a 2-fold check of the weight choice.

CPU only, numpy, a few seconds.  The weight (--w 1.0) and the depth (20) were fixed on the validation simulation before
any test file was made; no Kaggle score entered.
"""
import os
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'BLIS_NUM_THREADS'):
    os.environ.setdefault(_v, '1')
import argparse, csv
import numpy as np
from common import load_all, load_split

p = argparse.ArgumentParser()
p.add_argument('mode', choices=['apply', 'sim'])
p.add_argument('--gate', required=True); p.add_argument('--dump', required=True)
p.add_argument('--r2r', default=''); p.add_argument('--field', default='full'); p.add_argument('--self', dest='self_', default='')
p.add_argument('--w', type=float, default=1.0); p.add_argument('--depth', type=int, default=20)
p.add_argument('--meta', default=''); p.add_argument('--lam', type=float, default=1.0)
p.add_argument('--out', default=''); p.add_argument('--out_dump', default=''); p.add_argument('--val', type=int, default=0)
args = p.parse_args()


def delivered(G, D):
    """the delivered ranking over all 50 candidates: gate-file column of every position, train flag, comparable score"""
    c = G['cands']; n, m = c.shape; k = D['item'].shape[1]; gs = G['score'].astype(np.float64); kn = G['known'].astype(bool)
    sc = D['score'].astype(np.float64); seen = D['seen'].astype(bool); ts = sc + float(D['weight']) * D['time_delta']
    col = np.zeros((n, m), np.int64); base = np.zeros((n, m)); sn = np.zeros((n, m), bool)
    for i in range(n):
        o = np.argsort(-sc[i], kind='stable'); u = np.where(~seen[i, o])[0]; out = o.copy()
        out[u] = o[u][np.argsort(-ts[i, o[u]], kind='stable')]         # products without a train review: time-profile order
        ix = {int(v): j for j, v in enumerate(c[i])}; c20 = np.array([ix[int(v)] for v in D['item'][i, out]])
        in20 = np.zeros(m, bool); in20[c20] = True
        rest = np.array([j for j in np.argsort(-gs[i], kind='stable') if not in20[j]], np.int64)
        col[i, :k] = c20; col[i, k:] = rest; sn[i, :k] = seen[i, out]; sn[i, k:] = kn[i, rest]
        base[i, :k] = D['score_raw'][i, out]; base[i, k:] = gs[i, rest]
    assert (np.take_along_axis(c, col[:, :10], 1) == D['top10']).all(), 'cannot rebuild the top-10 of --dump'
    assert (np.take_along_axis(kn, col, 1) == sn).all(), 'train-product flags of --gate and --dump differ'
    return col, sn, base


def reorder(sn, new, depth):
    """positions after re-ordering the train products among the train positions inside the first `depth`"""
    n, m = sn.shape; res = np.tile(np.arange(m), (n, 1))
    for i in range(n):
        pos = np.where(sn[i, :depth])[0]
        if len(pos) > 1:
            res[i, pos] = pos[np.argsort(-new[i, pos], kind='stable')]
    return res


def term(r, ok):
    """score minus the median over the query's scored train candidates; 0 where there is no score"""
    with np.errstate(all='ignore'):
        med = np.nanmedian(np.where(ok, r, np.nan), 1, keepdims=True)
    return np.where(ok, r - med, 0.0)


G = np.load(args.gate); D = np.load(args.dump); C = G['cands']; N = len(C)
assert (G['qidx'] == np.arange(N)).all() and (D['qidx'] == G['qidx']).all(), '--gate and --dump are not the same queries'
col, sn, base = delivered(G, D); item = np.take_along_axis(C, col, 1)
cat, train, test = load_all(); ids = [x['item_id'] for x in cat]
if args.val or args.mode == 'sim':
    _, va = load_split(); qs = [q for q in train if q['query_id'] in va]
    cid = {x: i for i, x in enumerate(ids)}; gold = np.array([cid[q['item_id']] for q in qs])
else:
    qs = test
assert len(qs) == N, 'the gate file does not match the query file'

if args.mode == 'sim':
    Z = np.load(args.self_); assert (Z['cands'] == C).all(), '--self was not scored on the candidates of --gate'
    has = (item == gold[:, None]).any(1); gp = np.where(has, (item == gold[:, None]).argmax(1), -1); rows = np.where(has)[0]
    SKc, SELF = Z['sub_k'], Z['self_k']; K = SKc.shape[2]; f = np.isfinite(SKc)
    SK = np.stack([np.take_along_axis(SKc[:, :, k], col, 1) for k in range(K)], 2)
    top = np.mean([(SELF[:, k] > np.nanmax(np.where(f[:, :, k], SKc[:, :, k], -1e9), 1)).mean() for k in range(K)])
    print(f'R2R_SIM {N} val queries | answer among the 50 {has.mean():.4f} | Recall@10 of the pipeline {np.mean(has & (gp < 10)):.4f}')
    print(f'R2R_SIM true pair (the query\'s own split): mean {SELF.mean():+.2f} sd {SELF.std():.2f} | wrong pairs: mean {SKc[f].mean():+.2f} sd {SKc[f].std():.2f} | '
          f'true pair above all {f[:, :, 0].sum(1).mean():.1f} wrong train candidates {top:.3f}')

    def run(w):
        res = []
        for k in range(K):                                              # one world per split
            r = SK[:, :, k].copy(); s = sn.copy(); r[rows, gp[rows]] = SELF[rows, k]; s[rows, gp[rows]] = True
            o = reorder(s, base + w * term(r, np.isfinite(r) & s), args.depth); rk = np.argsort(o, 1)
            res.append(np.where(has, rk[np.arange(N), np.maximum(gp, 0)], 99))
        return res
    b0 = run(0.0); half = np.random.default_rng(0).random(N) < .5; tab = {}
    print(f'R2R_SIM depth {args.depth} | seen world before the step: Recall@10 {np.mean([(b < 10).mean() for b in b0]):.4f}, first place {np.mean([(b == 0).mean() for b in b0]):.4f}')
    for w in (0.1, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 5.0):
        res = run(w); gain = lambda m: np.mean([(a[m] < 10).mean() - (b[m] < 10).mean() for a, b in zip(res, b0)])
        won = np.mean([((a < 10) & (b >= 10)).sum() for a, b in zip(res, b0)]); lost = np.mean([((a >= 10) & (b < 10)).sum() for a, b in zip(res, b0)])
        tab[w] = (gain(half), gain(~half))
        print(f'R2R_SIM   w {w:<5g} Recall@10 {100 * gain(np.ones(N, bool)):+.2f}pt (won {won:.0f} lost {lost:.0f} of {N}) | first place '
              f'{100 * np.mean([(a == 0).mean() - (b == 0).mean() for a, b in zip(res, b0)]):+.2f}pt')
    wa = max(tab, key=lambda k: tab[k][0]); wb = max(tab, key=lambda k: tab[k][1])
    print(f'R2R_SIM 2-fold: weight chosen on half A = {wa:g} -> gain on half B {100 * tab[wa][1]:+.2f}pt; chosen on B = {wb:g} -> gain on A {100 * tab[wb][0]:+.2f}pt')
    raise SystemExit

Z = np.load(args.r2r); assert (Z['cands'] == C).all(), '--r2r was not scored on the candidates of --gate'
R = np.take_along_axis(Z[args.field].astype(np.float64), col, 1); ok = np.isfinite(R) & sn
new = base + args.w * term(R, ok)
if args.meta:
    M = np.load(args.meta)['meta'].astype(np.float64); assert M.shape == C.shape
    new = new + args.lam * np.where(sn, np.take_along_axis(M - G['L_mix'].astype(np.float64), col, 1), 0.0)
o = reorder(sn, new, args.depth); top0 = item[:, :10]; top = np.take_along_axis(item, o[:, :10], 1)
assert (np.where(sn[:, :10], -1, top0) == np.where(sn[:, :10], -1, top)).all(), 'a product without train reviews moved'
assert all(len(set(r)) == 10 for r in top.tolist())
chg = np.array([len(set(a) - set(b)) for a, b in zip(top.tolist(), top0.tolist())]); src = o[:, :10]
miss = sn[:, :args.depth] & ~np.isfinite(R[:, :args.depth])
print(f'R2R_APPLY field {args.field} w {args.w} depth {args.depth}' + (f' + metadata match lam {args.lam}' if args.meta else '') + f' | {N} queries | '
      f'train products in the top-10 {sn[:, :10].mean():.4f} (unchanged) | without a score inside the depth {int(miss.sum())} of {int(sn[:, :args.depth].sum())} | '
      f'queries with a new product in the top-10 {int((chg > 0).sum())} ({(chg > 0).mean():.3f}), products {int(chg.sum())} '
      f'(from positions 11-20: {int(((src >= 10) & (src < 20)).sum())}, from 21-50: {int((src >= 20).sum())}) | first place changed {np.mean(top[:, 0] != top0[:, 0]):.3f}')
if args.val:
    hit = lambda t: (t == gold[:, None]).any(1)
    print(f'R2R_APPLY val (answers are never train products) Recall@10 {hit(top0).mean():.4f} -> {hit(top).mean():.4f} (identical by construction: {bool((hit(top0) == hit(top)).all())})')
if args.out_dump:
    np.savez(args.out_dump, qidx=G['qidx'], top10=top, top10_before=top0, w=args.w, depth=args.depth, field=args.field)
if args.out:
    with open(args.out, 'w', newline='') as f:
        wr = csv.writer(f); wr.writerow(['query_id'] + [f'item_id_{i}' for i in range(1, 11)])
        for i, q in enumerate(qs):
            wr.writerow([q['query_id']] + [ids[int(x)] for x in top[i]])
    print('R2R_APPLY wrote', args.out, N, 'queries')
