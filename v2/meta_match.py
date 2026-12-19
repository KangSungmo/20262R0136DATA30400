"""Review-metadata match step (after the time-profile step): do the NUMBERS attached to the five query reviews look like
the numbers attached to a train product's five train reviews?

For a product that appears in train we hold five of its reviews.  Besides the text, every review carries a date, a
helpful-vote count, a star rating and a verified-purchase flag.  Reviews of one product share these: they fall into the
product's sales period, a popular product collects more helpful votes, a flawed one more low ratings.  The pipeline uses
only ONE number of this so far (the distance between the two median dates).  Here every query review is compared with
all five train reviews of the candidate:

    date      mean over the query reviews of  log( mean over the train reviews of a Laplace kernel ), widths 0.25 / 1 / 3 years
    helpful   the same on log(1 + helpful votes), width 0.5
    rating    smoothed share of the product's train reviews with that star rating (prior weight 2)
    verified  smoothed share with that verified-purchase flag (prior weight 2)

    M(query, product) = sum of weight_k * feature_k

--feats plus adds four features of the same kind: review length (log characters, kernel width 0.7) and three whole-bag
distances between the query's and the product's review dates (median, first, last).  plus + lam 1.5 was chosen in the
seen-world simulation (+0.8pt over base + lam 1.0, better in every split) and on the label-free check of mode proxy; the
weights are again fitted on train data only (ridge 0.01; all ten weights positive).

Weights: fitted on TRAIN DATA ONLY (mode fit).  A train product's five reviews are split 3 + 2 (and 2 + 3): one part plays
the query, the other part the "known reviews"; the wrong candidates are 15 other train products of the same leaf category,
known through as many reviews.  A conditional logit (softmax inside the group of 16) gives the six weights.  No test data,
no validation labels, no Kaggle score enters.  Kernel widths and prior weights were set once, not searched.

Step (mode apply): only products with train reviews are touched, and only among themselves.  In the delivered ranking
(the 20 final positions, then the other 30 candidates by gate score) the positions held by train products stay train
positions; the train products are re-ordered inside them by

    score + lam * (M - date_term)          (date_term = the median-date term already inside the score, L_mix; lam 1.0)

Products without a train review do not move at all.  So the train-product share of the top-10 is unchanged, and a query
whose answer has no train review keeps its result exactly: validation Recall@10 (answers are never train products) cannot
change.  The effect exists only for answers that are train products; mode apply --val 1 therefore adds a simulation
("seen world": the val answer is treated as a train product known through 2 of its own reviews, the query keeps the other 3).

  python meta_match.py fit   [--val 1] --out_w params/meta_match_w.json
  python meta_match.py apply --gate <gate npz> --dump <time_profile.py --out_dump npz> --out sub.csv           (test)
  python meta_match.py apply --val 1 --gate ... --dump ... [--sim 6] [--controls 1]                              (val numbers)
  python meta_match.py proxy --gate <gate npz>      (label-free check on the query file: among the queries where the large
                                                     cross-encoder is very sure and picks a train product, how often does M
                                                     alone rank that product first among the train candidates)
CPU only, numpy + scipy, about one minute.  No review text, no LLM.
"""
import os
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'BLIS_NUM_THREADS'):
    os.environ.setdefault(_v, '1')
import argparse, collections, csv, json
import numpy as np
from scipy.optimize import minimize
from common import ROOT, load_all, load_split

BASE = ('date_0.25y', 'date_1y', 'date_3y', 'helpful', 'rating', 'verified')
PLUS = BASE + ('length', 'date_median', 'date_first', 'date_last')
DATE_BW, HELP_BW, ALPHA, NEG, SEED = (0.25, 1.0, 3.0), 0.5, 2.0, 15, 11

p = argparse.ArgumentParser()
p.add_argument('mode', choices=['fit', 'apply', 'proxy'])
p.add_argument('--val', type=int, default=0); p.add_argument('--gate', default=''); p.add_argument('--dump', default='')
p.add_argument('--w', default='', help='weights json of mode fit (default: fit now on the train products)')
p.add_argument('--feats', default='base', choices=['base', 'plus'], help='base = the six features above; plus = + the four additions listed in the docstring')
p.add_argument('--out_w', default=''); p.add_argument('--lam', type=float, default=1.0); p.add_argument('--depth', type=int, default=50)
p.add_argument('--out', default=''); p.add_argument('--out_dump', default='')
p.add_argument('--sim', type=int, default=6, help='--val 1: number of random 3 + 2 splits of the seen-world simulation (0 = off)')
p.add_argument('--controls', type=int, default=0); p.add_argument('--gate_w', type=float, default=1.0); p.add_argument('--margin', type=float, default=2.0)
args = p.parse_args()
FEATS = BASE if args.feats == 'base' else PLUS; L2 = 1e-3 if args.feats == 'base' else 1e-2
PARAMS = os.path.join(ROOT, 'v2', 'params', 'meta_match_w.json' if args.feats == 'base' else 'meta_match_w_plus.json')


def bags(qs):
    g = lambda k: np.array([[float(r[k]) for r in q['reviews']] for q in qs])
    b = {'ts': g('timestamp') / 86400000 / 365.25 + 1970, 'hv': np.log1p(g('helpful_vote')), 'rt': g('rating'), 'vp': g('verified_purchase'),
         'ln': np.log(np.array([[max(1, len(r['text'])) for r in q['reviews']] for q in qs], dtype=float))}
    assert b['ts'].shape[1] == 5, 'every query must have five reviews'
    return b


def take(b, idx):
    return {k: np.take_along_axis(v, idx, 1) for k, v in b.items()}


def kde(K, Q, bw):
    """K (n, c, k) values of the candidate's known reviews, Q (n, q) values of the query reviews -> (n, c)"""
    out = np.zeros(K.shape[:2])
    for i in range(0, len(K), 512):
        d = np.abs(K[i:i + 512, :, :, None] - Q[i:i + 512, None, None, :])
        out[i:i + 512] = np.log((np.exp(-d / bw) / (2 * bw)).mean(2) + 1e-12).mean(2)
    return out


def share(K, Q, vals, p0):
    out = np.zeros(K.shape[:2])
    for v, pv in zip(vals, p0):
        out += (Q == v).mean(1)[:, None] * np.log(((K == v).sum(2) + ALPHA * pv) / (K.shape[2] + ALPHA))
    return out


def features(tri, Q, K, p0):
    """tri (n, c): row of every candidate in the known table K; Q: the query reviews -> (n, c, 6)"""
    X = [kde(K['ts'][tri], Q['ts'], bw) for bw in DATE_BW]
    X.append(kde(K['hv'][tri], Q['hv'], HELP_BW))
    X.append(share(K['rt'][tri], Q['rt'], (1, 2, 3, 4, 5), p0['rt']))
    X.append(share(K['vp'][tri], Q['vp'], (0, 1), p0['vp']))
    if FEATS is PLUS:
        t = K['ts'][tri]; bag = lambda f: -np.abs(f(t, 2) - f(Q['ts'], 1)[:, None])
        X += [kde(K['ln'][tri], Q['ln'], 0.7), bag(np.median), bag(np.min), bag(np.max)]
    return np.stack(X, 2)


def priors(B):
    return {'rt': [float((B['rt'] == v).mean()) for v in (1, 2, 3, 4, 5)], 'vp': [float((B['vp'] == v).mean()) for v in (0, 1)]}


def clogit(X, l2=None):
    """conditional logit, the right candidate is column 0"""
    n = len(X); l2 = L2 if l2 is None else l2

    def nll(w):
        s = X @ w; m = s.max(1, keepdims=True); lse = m[:, 0] + np.log(np.exp(s - m).sum(1))
        pr = np.exp(s - lse[:, None])
        return (lse - s[:, 0]).mean() + l2 * w @ w, ((pr[:, :, None] * X).sum(1) - X[:, 0]).mean(0) + 2 * l2 * w
    return minimize(nll, np.zeros(X.shape[2]), jac=True, method='L-BFGS-B').x


def fit_weights(B, cats):
    """train only: 3 + 2 and 2 + 3 splits of every train product's reviews, 15 wrong products of the same leaf category"""
    n = len(cats); by = collections.defaultdict(list); p0 = priors(B); ws, info = [], []
    for j, c in enumerate(cats):
        by[c].append(j)
    for nq in (3, 2):
        rng = np.random.default_rng(SEED + nq); cand = np.zeros((n, NEG + 1), int)
        for j in range(n):
            pool = np.array(by[cats[j]]); pool = pool[pool != j]
            if len(pool) == 0:
                pool = np.delete(np.arange(n), j)
            cand[j] = np.r_[j, rng.choice(pool, NEG, replace=len(pool) < NEG)]
        perm = np.argsort(rng.random((n, 5)), 1); other = np.argsort(rng.random((n, 5)), 1)[:, :5 - nq]
        Q = take(B, perm[:, :nq])
        K = {k: np.concatenate([np.take_along_axis(v, other, 1), np.take_along_axis(v, perm[:, nq:], 1)]) for k, v in B.items()}
        tri = cand.copy(); tri[:, 0] = n + np.arange(n)                       # column 0 = the product's own held-out reviews
        X = features(tri, Q, K, p0); half = rng.random(n) < .5
        s = X[~half] @ clogit(X[half]); r = (s[:, 1:] > s[:, :1]).sum(1)      # honest half: fit on one, read on the other
        info.append(f'{nq} + {5 - nq}: right product first of 16 in {np.mean(r == 0):.3f}, in the first 3 in {np.mean(r < 3):.3f}')
        ws.append(clogit(X))
    return np.mean(ws, 0), info


def get_weights(B, cats):
    if args.w:
        d = json.load(open(args.w)); assert tuple(d['features']) == FEATS
        return np.array(d['weights'], float)
    w, info = fit_weights(B, cats)
    print(f'META_MATCH weights fitted on {len(cats)} train products (' + ' | '.join(info) + '): ' + ', '.join(f'{k} {v:.3f}' for k, v in zip(FEATS, w)), flush=True)
    return w


def final50(G, D):
    """the delivered ranking over all 50 candidates as columns of the gate file, and one comparable score per column"""
    c = G['cands']; n = len(c); ar = np.arange(n)[:, None]; kn = G['known'].astype(bool); gs = G['score'].astype(np.float64)
    const = float(D['const']); item = D['item']; sc = D['score'].astype(np.float64)
    o = np.argsort(-sc, 1, kind='stable'); it = np.take_along_axis(item, o, 1); sn = np.take_along_axis(D['seen'].astype(bool), o, 1)
    ts = np.take_along_axis(sc + float(D['weight']) * D['time_delta'], o, 1); out = it.copy()
    for i in range(n):                                    # products without a train review: re-sorted among their slots (time step)
        u = np.where(~sn[i])[0]
        out[i, u] = it[i, u][np.argsort(-ts[i, u], kind='stable')]
    assert (out[:, :10] == D['top10']).all(), 'cannot rebuild the top-10 of --dump'
    col = np.zeros((n, item.shape[1]), int); colf = np.zeros_like(col)
    for i in range(n):
        ix = {v: j for j, v in enumerate(c[i].tolist())}
        col[i] = [ix[v] for v in out[i].tolist()]; colf[i] = [ix[v] for v in item[i].tolist()]
    inn = np.zeros(c.shape, bool); inn[ar, col] = True
    rest = np.argsort(-np.where(inn, -np.inf, gs + const * kn), 1, kind='stable')[:, :c.shape[1] - item.shape[1]]
    base = gs + const * kn; base[ar, colf] = sc           # the 20: final score (with the listwise); the others: gate score
    td = np.zeros(c.shape); td[ar, colf] = float(D['weight']) * D['time_delta']
    return np.concatenate([col, rest], 1), base, td


def reorder(order, tnew, kn, depth):
    """train products are re-ordered inside the positions that train products hold; nothing else moves"""
    new = order.copy()
    for i in range(len(order)):
        od = order[i, :depth]; t = np.where(kn[i, od])[0]
        new[i, t] = od[t][np.argsort(-tnew[i, od[t]], kind='stable')]
    return new


cat, train, test = load_all()
cid = {x['item_id']: i for i, x in enumerate(cat)}
if args.val:
    _, va = load_split(); fit = [q for q in train if q['query_id'] not in va]; qs = [q for q in train if q['query_id'] in va]
else:
    fit = train; qs = test
products = np.array([cid[q['item_id']] for q in fit]); KB = bags(fit); cats = [q.get('category_path', '') for q in fit]
row = -np.ones(len(cat), int); row[products] = np.arange(len(products)); P0 = priors(KB)

if args.mode == 'fit':
    w, info = fit_weights(KB, cats)
    print(f'META_MATCH weights fitted on {len(cats)} train products (' + ' | '.join(info) + ')')
    out = args.out_w or PARAMS
    json.dump({'features': FEATS, 'feats': args.feats, 'weights': [float(x) for x in w], 'fitted_on': f'{len(cats)} train products', 'date_bw': DATE_BW,
               'helpful_bw': HELP_BW, 'alpha': ALPHA, 'l2': L2, 'negatives': NEG, 'seed': SEED}, open(out, 'w'), indent=1)
    print('META_MATCH wrote', out, dict(zip(FEATS, np.round(w, 4)))); raise SystemExit

G = np.load(args.gate); N = len(G['cands']); assert (G['qidx'] == np.arange(N)).all() and len(qs) == N, 'the gate file does not match the query file'
C = G['cands']; kn = G['known'].astype(bool); Lm = G['L_mix'].astype(np.float64); ar = np.arange(N)
assert ((row[C] >= 0) == kn).all(), 'train-product flags of the gate file do not match the train products used here'
QB = bags(qs); W = get_weights(KB, cats); tri = np.maximum(row[C], 0)
M = features(tri, QB, KB, P0) @ W                                              # (N, 50); meaningful on train products only

if args.mode == 'proxy':
    zc = (G['score'] - G['prior0']) / (G['prior0'].std(1, keepdims=True) * args.gate_w)       # z of the large cross-encoder
    o = np.argsort(-zc, 1); pick = o[:, 0]; sure = (zc[ar, o[:, 0]] - zc[ar, o[:, 1]] > args.margin) & kn[ar, pick]
    print(f'META_MATCH proxy: {int(sure.sum())} queries where the large cross-encoder is sure (margin > {args.margin}) and picks a train product')
    for nm, S in (('current date term (median distance)', Lm), ('metadata match M', M)):
        s = np.where(kn, S, -np.inf)[sure]; g = S[sure, pick[sure]]; nk = kn[sure].sum(1) - 1; ok = nk >= 3
        r = (s > g[:, None]).sum(1); auc = 1 - (r + .5 * ((s == g[:, None]).sum(1) - 1)) / np.maximum(nk, 1)
        print(f'  {nm:38s} picked product first among the train candidates {np.mean(r[ok] == 0):.3f}, in the first 3 {np.mean(r[ok] < 3):.3f}, '
              f'pairwise order right {auc[ok].mean():.3f}  ({nk[ok].mean():.1f} other train candidates)')
    raise SystemExit

D = np.load(args.dump); order, base, td = final50(G, D)
new = reorder(order, base + args.lam * (M - Lm), kn, args.depth)
top0 = np.take_along_axis(C, order[:, :10], 1); top = np.take_along_axis(C, new[:, :10], 1)
k0 = np.take_along_axis(kn, order, 1); k1 = np.take_along_axis(kn, new, 1)
assert (k0 == k1).all() and (np.where(k0, -1, np.take_along_axis(C, order, 1)) == np.where(k1, -1, np.take_along_axis(C, new, 1))).all()
chg = np.array([len(set(a) - set(b)) for a, b in zip(top.tolist(), top0.tolist())])
was = np.zeros(C.shape, int); was[ar[:, None], order] = np.arange(C.shape[1])[None, :]              # old position of every column
src = np.take_along_axis(was, new[:, :10], 1); ent = (src >= 10) & k1[:, :10]
print(f'META_MATCH feats {args.feats} lam {args.lam} depth {args.depth} | {N} queries | train products in the top-10 {k1[:, :10].mean():.4f} (unchanged) | '
      f'queries with a new product in the top-10 {int((chg > 0).sum())} ({(chg > 0).mean():.3f}), products {int(chg.sum())} '
      f'(from positions 11-20: {int((ent & (src < 20)).sum())}, from 21-50: {int((ent & (src >= 20)).sum())}) | first place changed {np.mean(top[:, 0] != top0[:, 0]):.3f}')

if args.val:
    gold = np.array([cid[q['item_id']] for q in qs]); hit = lambda t: (t == gold[:, None]).any(1)
    print(f'META_MATCH val (answers are never train products) R@10 {hit(top0).mean():.4f} -> {hit(top).mean():.4f} (identical by construction: {bool((hit(top0) == hit(top)).all())})')
    has = (C == gold[:, None]).any(1); gcol = np.where(has, (C == gold[:, None]).argmax(1), 0); h = np.where(has)[0]
    a_, b_ = np.linalg.lstsq(np.c_[np.ones(kn.sum()), np.abs(np.median(KB['ts'][tri], 2) - np.median(QB['ts'], 1)[:, None])[kn]], Lm[kn], rcond=None)[0]
    VB = bags(qs); const = float(D['const']); Lp = G['L_pred'].astype(np.float64)

    def world(seed, mode='true', w=W):
        """seen world: the val answer is a train product known through 2 of its reviews; every train candidate through 2 random reviews"""
        rng = np.random.default_rng(seed); perm = np.argsort(rng.random((N, 5)), 1)
        other = np.argsort(rng.random((len(products), 5)), 1)[:, :2]
        own = VB if mode != 'wrong_reviews' else {k: v[rng.permutation(N)] for k, v in VB.items()}
        Q = take(VB, perm[:, :3])
        K = {k: np.concatenate([np.take_along_axis(KB[k], other, 1), np.take_along_axis(own[k], perm[:, 3:], 1)]) for k in KB}
        t2 = tri.copy(); k2 = kn.copy(); t2[h, gcol[h]] = len(products) + h; k2[h, gcol[h]] = True
        Lmed = a_ + b_ * np.abs(np.median(K['ts'][t2], 2) - np.median(Q['ts'], 1)[:, None])
        b0 = np.where(kn, base + (Lmed - Lm), base + td)
        b0[h, gcol[h]] = base[h, gcol[h]] - Lp[h, gcol[h]] + Lmed[h, gcol[h]] + const
        r0 = np.argsort(-b0, 1, kind='stable'); m = features(t2, Q, K, P0) @ w
        if mode == 'shuffled':
            for i in range(N):
                t = np.where(k2[i])[0]; m[i, t] = m[i, rng.permutation(t)]
        r1 = reorder(r0, b0 + args.lam * (m - Lmed), k2, args.depth)
        pos = lambda r: np.where(has, (r == gcol[:, None]).argmax(1), 99)
        return pos(r0), pos(r1)

    def line(nm, **kw):
        r = [world(s, **kw) for s in range(args.sim)]; a = np.concatenate([x for x, _ in r]); b = np.concatenate([y for _, y in r])
        print(f'META_MATCH seen-world simulation, {nm}: R@10 {np.mean(a < 10):.4f} -> {np.mean(b < 10):.4f} ({100 * (np.mean(b < 10) - np.mean(a < 10)):+.2f}pt; '
              f'per {N} queries won {((a >= 10) & (b < 10)).sum() / args.sim:.1f}, lost {((a < 10) & (b >= 10)).sum() / args.sim:.1f})')
        return a, b
    if args.sim:
        a, b = line(f'{args.sim} random 3 + 2 splits')
        print('META_MATCH   by the answer\'s position before the step: ' + ' | '.join(
            f'{lo + 1}-{hi}: {np.mean((a >= lo) & (a < hi)):.3f} of queries, in the top-10 after {np.mean(b[(a >= lo) & (a < hi)] < 10):.2f}'
            for lo, hi in ((0, 7), (7, 10), (10, 15), (15, 20), (20, 50))))
        if args.controls:
            if args.feats == 'base':
                wd = W.copy(); wd[3:] = 0
                line('dates only (same weights)', w=wd)
            line('CONTROL metadata scores shuffled among the train candidates', mode='shuffled')
            line('CONTROL answer known through another product\'s reviews', mode='wrong_reviews')

if args.out_dump:
    np.savez(args.out_dump, qidx=G['qidx'], top10=top, top10_before=top0, order=new, order_before=order, meta=M.astype(np.float32),
             weights=W, lam=args.lam, depth=args.depth)
if args.out:
    ids = [x['item_id'] for x in cat]
    with open(args.out, 'w', newline='') as f:
        wr = csv.writer(f); wr.writerow(['query_id'] + [f'item_id_{i}' for i in range(1, 11)])
        for i, q in enumerate(qs):
            wr.writerow([q['query_id']] + [ids[int(x)] for x in top[i]])
    print('META_MATCH wrote', args.out, N, 'queries')
