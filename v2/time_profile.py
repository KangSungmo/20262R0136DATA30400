"""Review-time profile step (after the large listwise): does the WHOLE time pattern of the five query reviews fit a product?

The date step of the pipeline compares one number per product (the estimated review year) with the median review date.
Two products with the same median can still differ: one collects reviews over ten years, the other within one year.
Here a ridge regression on catalog text predicts 19 time features of a product's five reviews (mean, median, first, last
year, log range, and 14 soft year bins of the median); the prediction errors on held-out train products give one shared
error covariance, and  T(query, product) = Gaussian log density of the query's observed time features under the product's
prediction (up to a query constant).  Products WITHOUT a train review inside the final top-20 get
        score + weight * (T - date_term)            (date_term = the date term already inside the prior, L_mix)
and are re-sorted among themselves; products that appear in train keep their ids AND their slots, so the train-product
share of the top-10 does not move (no val artefact from demoting train products).  No review text, no LLM, CPU only.

The model is fitted on the train products only: val (--val 1) = the 18,000 products of the split-train queries (the val
golds are held out), test = all 20,000.   weight 0.30 was fixed on older val files before it was tried on this pipeline.

  python time_profile.py --gate <gate npz> --lw <listwise scores npz> --ref_dump <era dump> --out sub.csv        (test)
  python time_profile.py --val 1 --gate ... --lw ... --share_target 0.3982 --gold e2e_gold.npz                 (val numbers)
--lw may be omitted (gate only).  The train-product constant of the first ranking: --ref_dump (share of the ranking
before the gate, as ce_gate.py final --match_share 1), --share_target, or --const (0 = raw).
The ridge / scoring code follows the experiment script DATA304_time_profile.py (drafted with ChatGPT, checked on val).
"""
import os
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'BLIS_NUM_THREADS'):
    os.environ.setdefault(_v, '1')          # the conjugate-gradient sums then do not depend on the thread count
import argparse, csv, re, sys
import numpy as np
from scipy import sparse as sp
from scipy.special import ndtr
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler, normalize
from common import load_all, load_split

p = argparse.ArgumentParser()
p.add_argument('--gate', required=True); p.add_argument('--lw', default=''); p.add_argument('--w_lw', type=float, default=1.0)
p.add_argument('--share_target', type=float, default=-1.0); p.add_argument('--ref_dump', default=''); p.add_argument('--const', type=float, default=0.0)
p.add_argument('--weight', type=float, default=0.30); p.add_argument('--val', type=int, default=0); p.add_argument('--gold', default='')
p.add_argument('--out', default=''); p.add_argument('--out_top10', default='')
p.add_argument('--out_dump', default='', help='npz with the 20 products of every query, their scores and the final top-10')
args = p.parse_args()
F = np.float32; SEED = 3; K = 20
z = lambda a: (a - a.mean(1, keepdims=True)) / (a.std(1, keepdims=True) + 1e-9)


def share_const(score, kn, k, target):
    top = lambda s: np.take_along_axis(kn, np.argsort(-s, 1, kind='stable')[:, :k], 1).mean()
    if top(score) >= target:
        return 0.0
    lo, hi = 0.0, 5.0
    for _ in range(50):
        mid = (lo + hi) / 2
        if top(score + mid * kn) < target:
            lo = mid
        else:
            hi = mid
    return hi


def targets(t):
    y = t / 86400000 / 365.25 + 1970
    median = np.median(y, axis=1)
    f = np.column_stack([y.mean(1), median, y.min(1), y.max(1), np.log(.1 + np.ptp(y, axis=1))])
    return np.hstack([f, ndtr((median[:, None] - np.arange(2010., 2024.)) / .6)])


def design(catalog):
    clean = lambda x: str(x or '')
    text = [' '.join(clean(r.get(k)) for k in ('title', 'store', 'features', 'description')) for r in catalog]
    names = [' '.join(clean(r.get(k)) for k in ('title', 'store')) for r in catalog]
    stores = [clean(v.get('store')).lower().strip() for v in catalog]
    dic = {v: i for i, v in enumerate(sorted(set(stores)))}
    n = len(catalog)
    store = sp.csr_matrix((np.ones(n, dtype=F), (np.arange(n), [dic[s] for s in stores])))
    word = TfidfVectorizer(sublinear_tf=True, ngram_range=(1, 2), min_df=7, max_features=150000, dtype=F).fit_transform(text)
    char = TfidfVectorizer(analyzer='char', lowercase=False, ngram_range=(2, 4), min_df=10, max_features=80000, dtype=F).fit_transform(names)
    patterns = [re.compile(q) for q in (r'[a-z]', r'[A-Z]', r'[0-9]', r'[^\x00-\x7F]', r'\|', r',', r'\-', r'[\[\](){}]', r'[.!?]',
                                        r'[\u2600-\U0001faff]', r'\s', r'\n')]
    style = []
    for r in catalog:
        row = []
        for k in ('title', 'features', 'store', 'description'):
            s = clean(r.get(k))
            row.extend([np.log1p(len(s)), len(s) == 0, len(s) >= 180, len(s) >= 197])
            row.extend(np.log1p([len(q.findall(s)) for q in patterns]))
        style.append(row)
    zs = StandardScaler().fit_transform(np.asarray(style, dtype=F)).clip(-4, 4)
    return sp.hstack([word, .7 * char, .65 * store, .5 * normalize(sp.csr_matrix(zs))], format='csr', dtype=F)


def ridge(xall, products, y, train, predict):
    """multi-output ridge in the dual (conjugate gradient, no dense n x n kernel)"""
    x = xall[products[train]]; xt = x.T.tocsr()
    r = y[train].copy(); pp, zz = r.copy(), np.zeros_like(r); n = (r * r).sum(0)
    for _ in range(30):
        ap = x @ (xt @ pp) + 3 * pp
        a = n / np.maximum((ap * pp).sum(0), 1e-18)
        zz += pp * a; r -= ap * a
        n2 = (r * r).sum(0)
        if n2.max() < .03:
            break
        pp = r + pp * (n2 / np.maximum(n, 1e-18)); n = n2
    return xall[predict] @ (xt @ zz)


def time_score(features, products, tfit, teval, item):
    raw = targets(tfit); scaler = StandardScaler().fit(raw)
    y = scaler.transform(raw).astype(F); yq = scaler.transform(targets(teval)).astype(F)
    learn, cal = next(KFold(n_splits=4, random_state=SEED, shuffle=True).split(y))      # scale + error covariance on held-out train products
    pr = ridge(features, products, y, learn, products[cal]); k = y.shape[1]
    d = np.linalg.solve(pr.T @ pr / len(pr) + .005 * np.eye(k), pr.T @ y[cal] / len(pr))
    e = y[cal] - pr @ d
    precision = np.linalg.inv(np.cov(e.T) + .035 * np.eye(k))
    pred = ridge(features, products, y, np.arange(len(y)), np.arange(features.shape[0])) @ d
    out = np.zeros(item.shape)
    for i in range(0, len(item), 512):
        sl = slice(i, i + 512); mu = pred[item[sl]]
        out[sl] = np.einsum('nci,ij,ncj->nc', mu, precision, yq[sl, None, :] - .5 * mu)
    return out


def rank(score, seen, delta, weight):
    """train products keep their slot; the other slots take the best products without a train review of the 20"""
    base = np.broadcast_to(np.arange(10), (len(score), 10))
    cold = np.argsort(np.where(seen, np.inf, -(score + weight * delta)), kind='stable', axis=1)
    pos = np.maximum(0, np.cumsum(~seen[:, :10], axis=1) - 1)
    ix = np.where(seen[:, :10], base, np.take_along_axis(cold, pos, 1))
    assert np.array_equal(np.take_along_axis(seen, ix, 1), seen[:, :10]) and np.all(np.diff(np.sort(ix, axis=1), axis=1) > 0)
    return ix


cat, train, test = load_all()
G = np.load(args.gate); N = len(G['cands']); assert (G['qidx'] == np.arange(N)).all(), 'gate rows must follow the query file order'
o = np.argsort(-G['score'], 1, kind='stable'); tk = lambda k: np.take_along_axis(G[k], o, 1)
C, P, kn, Lm = tk('cands')[:, :K], tk('score').astype(np.float64)[:, :K], tk('known').astype(bool)[:, :K], tk('L_mix').astype(np.float64)[:, :K]
S = P.copy()
if args.lw:
    L = np.load(args.lw); assert (L['cands'] == C).all(), '--lw was not made from --gate'
    S = S + args.w_lw * z(L['listwise'].astype(np.float64))
c = args.const
if args.ref_dump:
    R = np.load(args.ref_dump); ro = np.argsort(-R['score'], 1, kind='stable')
    args.share_target = float(np.take_along_axis(R['known'], ro, 1)[:, :10].astype(bool).mean())
if args.share_target >= 0:
    c = share_const(S, kn, 10, args.share_target)
S = S + c * kn
o2 = np.argsort(-S, 1, kind='stable'); srt = lambda a: np.take_along_axis(a, o2, 1)
item, score, seen, date = srt(C), srt(S), srt(kn), srt(Lm)                               # the 20 in the order of the first ranking
tms = lambda q: [float(r['timestamp']) for r in q['reviews']]
cid = {x['item_id']: i for i, x in enumerate(cat)}
if args.val:
    _, va = load_split(); fit = [q for q in train if q['query_id'] not in va]; qs = [q for q in train if q['query_id'] in va]
else:
    fit = train; qs = test
assert len(qs) == N, 'the gate file does not match the query file'
products = np.array([cid[q['item_id']] for q in fit]); tfit = np.array([tms(q) for q in fit]); teval = np.array([tms(q) for q in qs])
assert tfit.shape[1] == 5 and teval.shape[1] == 5
known = np.zeros(len(cat), bool); known[products] = True
assert (known[item] == seen).all(), 'train-product flags of the gate file do not match the products the time model is fitted on'
print(f'TIME_PROFILE fitting on {len(products)} train products | {N} queries | constant on train products {c:+.4f} | weight {args.weight}', flush=True)
T = time_score(design(cat), products, tfit, teval, item)
delta = np.where(seen, 0., T - date)
ix = rank(score, seen, delta, args.weight); top = np.take_along_axis(item, ix, 1)
msg = (f'TIME_PROFILE train products in the top-10 {seen[:, :10].mean():.4f} (unchanged) | queries with a changed top-10 '
       f'{int((ix >= 10).any(1).sum())} ({(ix >= 10).any(1).mean():.3f}), slots {int((ix >= 10).sum())}')
if args.gold:
    gold = np.load(args.gold)['gold']; hit = lambda t: (t == gold[:, None]).any(1); a = hit(item[:, :10]); b = hit(top)
    msg += f' | R@10 {a.mean():.4f} -> {b.mean():.4f} (won {int((b & ~a).sum())} lost {int((a & ~b).sum())})'
    for wv in (0.1, 0.2, 0.3, 0.5):
        h = hit(np.take_along_axis(item, rank(score, seen, delta, wv), 1)); msg += f' | w {wv}: {h.mean():.4f} ({int((h & ~a).sum())}/{int((a & ~h).sum())})'
print(msg)
if args.out_top10:
    np.savez(args.out_top10, top10=top, qidx=G['qidx'])
if args.out_dump:                                 # item / score / seen / time_delta: the 20 in the order of the first ranking
    np.savez(args.out_dump, qidx=G['qidx'], item=item, score=score, score_raw=score - c * seen, seen=seen, const=c,
             time_delta=delta, weight=args.weight, top10=top, top10_pos=ix)
if args.out:
    ids = [x['item_id'] for x in cat]
    with open(args.out, 'w', newline='') as f:
        wr = csv.writer(f); wr.writerow(['query_id'] + [f'item_id_{i}' for i in range(1, 11)])
        for i, q in enumerate(qs):
            wr.writerow([q['query_id']] + [ids[int(x)] for x in top[i]])
    print('TIME_PROFILE wrote', args.out, N, 'queries')
