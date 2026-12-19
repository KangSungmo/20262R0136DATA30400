"""Did ce_r1 push items down BECAUSE they were trained as negatives, or just because they are popular?
CPU, minutes. Same val top-50 lists as ce_r1_compare.py. Per val NEGATIVE pair, centred change
    D = (new - mean_q new) - (old - mean_q old)      (>0: rose relative to its own list)
Item-level quantities (from the 18k split-train side):
    EXPO   # train queries whose v2 top-50 contains the item (as a negative)  -> "popularity / exposure"
    ELIG   # train queries where it sat in the hard POOL (CE neg ranks 3-15 after near-dup removal)
    TCOUNT # times actually sampled as a hard negative (negs.npz)
Hard negatives were drawn 10 of ~13 pool slots at random, so given ELIG, TCOUNT is partly LUCK:
    LUCK = TCOUNT - p * ELIG   (p = overall sampling rate)
A1  table: mean D by EXPO bin x TCOUNT bin  (does TCOUNT still matter at equal exposure?)
A2  natural experiment: within ELIG strata, slope of D on LUCK (causal per extra training use), item bootstrap
A3  OLS with controls (old centred score -> regression to the mean, fused-rank band, train-gold, store size)
A4  profile of the items that fell / rose most (store, exposure, counts, title length)
  python ce_r1_deconf.py --old ../v2_outputs/val_cross.npz --new ../v2_outputs/val_cross_ce_r1.npz \
     --negs ../v2_outputs/ce_r1/negs.npz --train_cross ../v2_outputs/train_cross_top50.npz
"""
import argparse, json, os, re
from collections import Counter
import numpy as np
from common import load_all, ROOT

p = argparse.ArgumentParser()
p.add_argument('--old', required=True)
p.add_argument('--new', required=True)
p.add_argument('--negs', required=True)
p.add_argument('--train_cross', required=True)
p.add_argument('--hard_lo', type=int, default=3)
p.add_argument('--hard_hi', type=int, default=15)
p.add_argument('--n_hard', type=int, default=10)
p.add_argument('--dup_jacc', type=float, default=0.8)
p.add_argument('--boot', type=int, default=300)
args = p.parse_args()
rng = np.random.default_rng(0)

cat, train, _ = load_all()
N = len(cat)
ix = {c['item_id']: i for i, c in enumerate(cat)}
split = json.load(open(os.path.join(ROOT, 'data304_outputs', 'split.json')))
q2r = {r['query_id']: i for i, r in enumerate(train)}
TGOLD = np.zeros(N, bool)
TGOLD[[ix[train[q2r[q]]['item_id']] for q in split['train_query_ids']]] = True
norm_title = lambda t: ' '.join(re.findall(r'[a-z0-9]+', (t or '').lower()))  # same as ce_retrain.py
TITLES = [norm_title(c.get('title')) for c in cat]
TOK = [set(t.split()) for t in TITLES]

# ---- train side: exposure, pool eligibility (replays ce_retrain.py's pool, variant A), sampled counts
zt = np.load(args.train_cross)
zn = np.load(args.negs)
assert np.array_equal(zt['qidx'], zn['qidx']), 'negs.npz and train_cross rows differ'
HARD = zn['groups'][:, 1:1 + args.n_hard]
EXPO = np.zeros(N, np.int64); ELIG = np.zeros(N, np.int64)
in_pool = 0
for r, q in enumerate(zt['qidx']):
    g = ix[train[int(q)]['item_id']]
    Cr, Sr = zt['cands'][r], zt['scores'][r]
    neg = [int(d) for d in Cr[np.argsort(-Sr, kind='stable')] if d != g]
    EXPO[neg] += 1
    ok = [d for d in neg if not (TITLES[d] == TITLES[g] or
                                 len(TOK[d] & TOK[g]) / max(1, len(TOK[d] | TOK[g])) >= args.dup_jacc)]
    pool = ok[args.hard_lo - 1:args.hard_hi]
    ELIG[pool] += 1
    in_pool += len(set(HARD[r].tolist()) & set(pool))
TCOUNT = np.bincount(HARD.ravel(), minlength=N)
pr = in_pool / max(1, ELIG.sum())
print(f'train queries {len(zt["qidx"])} | hard picks inside replayed pool {in_pool / HARD.size:.4f} (should be ~1) | '
      f'sampling rate p = {pr:.3f}')
print(f'corr over items with EXPO>0: EXPO~ELIG {np.corrcoef(EXPO[EXPO > 0], ELIG[EXPO > 0])[0, 1]:.3f} '
      f'ELIG~TCOUNT {np.corrcoef(ELIG[EXPO > 0], TCOUNT[EXPO > 0])[0, 1]:.3f}')

# ---- val side
zo, zw = np.load(args.old), np.load(args.new)
assert np.array_equal(zo['cands'], zw['cands']) and np.array_equal(zo['qidx'], zw['qidx']), 'lists differ'
C, So, Sn = zo['cands'], zo['scores'].astype(np.float64), zw['scores'].astype(np.float64)
gold = np.array([ix[train[int(q)]['item_id']] for q in zo['qidx']])
Y = C == gold[:, None]
D = (Sn - Sn.mean(1, keepdims=True)) - (So - So.mean(1, keepdims=True))
Oc = (So - So.mean(1, keepdims=True)) / (So.std(1, keepdims=True) + 1e-9)  # old standing within its list
K = np.broadcast_to(np.arange(C.shape[1]), C.shape)
m = ~Y
it, d, oc, k = C[m], D[m], Oc[m], K[m]
print(f'val negative pairs {m.sum()} | items {len(np.unique(it))} | mean D {d.mean():+.3f} | gold mean D {D[Y].mean():+.3f}')
store = [(c.get('store') or '').strip().lower() for c in cat]
SC = Counter(store)
STORE_N = np.array([SC[s] if s else 1 for s in store])
TLEN = np.array([len(TOK[i]) for i in range(N)])


def binlab(x, edges):
    return np.searchsorted(edges, x, side='right') - 1


# A1
eb = [0, 1, 3, 6, 11, 21, 41]; en = ['0', '1-2', '3-5', '6-10', '11-20', '21-40', '41+']
tb = [0, 1, 2, 4, 8]; tn = ['0', '1', '2-3', '4-7', '8+']
ei, ti = binlab(EXPO[it], eb), binlab(TCOUNT[it], tb)
print('\n== A1 mean D by train exposure (rows) x times trained as hard neg (cols)  [n pairs]')
print('  %-8s' % 'EXPO' + ''.join(f'{t:>18}' for t in tn))
for a, na in enumerate(en):
    cells = []
    for b in range(len(tn)):
        mm = (ei == a) & (ti == b)
        cells.append(f'{d[mm].mean():+.3f} [{mm.sum():5d}]' if mm.sum() >= 30 else '.')
    print('  %-8s' % na + ''.join(f'{c:>18}' for c in cells))

# A2 natural experiment: within ELIG strata, D ~ LUCK
LUCK = TCOUNT - pr * ELIG
el = ELIG[it]
strata = [(1, 2), (2, 3), (3, 4), (4, 6), (6, 10), (10, 10**9)]


def strat_slope(idx):
    num = den = 0.0
    for a, b in strata:
        s = idx[(el[idx] >= a) & (el[idx] < b)]
        if len(s) < 20:
            continue
        x = LUCK[it[s]] - LUCK[it[s]].mean(); y = d[s] - d[s].mean()
        num += (x * y).sum(); den += (x * x).sum()
    return num / den if den else np.nan


allidx = np.arange(len(d))
sl = strat_slope(allidx)
items_u, inv = np.unique(it, return_inverse=True)
by_item = [[] for _ in items_u]
for j, u in enumerate(inv):
    by_item[u].append(j)
by_item = [np.array(b) for b in by_item]
bs = []
for _ in range(args.boot):
    pick = rng.integers(len(by_item), size=len(by_item))
    bs.append(strat_slope(np.concatenate([by_item[u] for u in pick])))
lo, hi = np.nanpercentile(bs, [2.5, 97.5])
print(f'\n== A2 natural experiment (ELIG>=1, pairs {np.sum(el >= 1)}): extra hard-neg use beyond expectation '
      f'(LUCK) -> D slope {sl:+.4f} per use, CI95 [{lo:+.4f}, {hi:+.4f}]')
for a, b in strata:
    s = (el >= a) & (el < b)
    if s.sum() >= 20:
        x = LUCK[it[s]]
        print(f'   ELIG {a}-{b - 1 if b < 10**9 else "+"}: pairs {s.sum():6d} | D lucky(LUCK>0) {d[s & (LUCK[it] > 0)].mean():+.3f} '
              f'vs unlucky(LUCK<=0) {d[s & (LUCK[it] <= 0)].mean():+.3f} | sd LUCK {x.std():.2f}')

# A3 OLS
X = np.column_stack([
    np.ones(len(d)), np.log1p(TCOUNT[it]), np.log1p(EXPO[it]), oc,
    (k >= 10), (k >= 20), (k >= 30), TGOLD[it].astype(float), np.log1p(STORE_N[it]), TLEN[it] / 10])
names = ['const', 'log1p(TCOUNT)', 'log1p(EXPO)', 'old z in list', 'fused rank>10', '>20', '>30',
         'train gold', 'log1p(store size)', 'title len/10']
beta = np.linalg.lstsq(X, d, rcond=None)[0]
bb = []
for _ in range(min(args.boot, 200)):
    pick = np.concatenate([by_item[u] for u in rng.integers(len(by_item), size=len(by_item))])
    bb.append(np.linalg.lstsq(X[pick], d[pick], rcond=None)[0])
bb = np.array(bb)
print('\n== A3 OLS on negative pairs: D ~ ...  (item-bootstrap CI95)')
for j, n in enumerate(names):
    print(f'   {n:20s} {beta[j]:+.4f}  [{np.percentile(bb[:, j], 2.5):+.4f}, {np.percentile(bb[:, j], 97.5):+.4f}]')
X2 = np.delete(X, 1, 1)
b2 = np.linalg.lstsq(X2, d, rcond=None)[0]
r2 = lambda Xm, b: 1 - ((d - Xm @ b) ** 2).mean() / d.var()
print(f'   R2 full {r2(X, beta):.4f} | without TCOUNT {r2(X2, b2):.4f} | EXPO coef without TCOUNT {b2[1]:+.4f}')

# A4 profiles
cnt = np.bincount(inv); avg = np.bincount(inv, weights=d) / cnt
ok = cnt >= 3
q = np.quantile(avg[ok], [0.05, 0.95])
groups = [('FELL most (bottom 5%)', ok & (avg <= q[0])), ('middle', ok & (avg > q[0]) & (avg < q[1])),
          ('ROSE most (top 5%)', ok & (avg >= q[1]))]
print('\n== A4 item profiles (items with >=3 val appearances as negative): medians / shares')
print(f'   {"group":22s} {"items":>6} {"EXPO":>6} {"ELIG":>6} {"TCOUNT":>7} {"val n":>6} {"store sz":>9} '
      f'{"title len":>9} {"tgold":>6} {"old z":>6} {"fused rk":>8}')
for n, gm in groups:
    ii = items_u[gm]
    ozm = np.bincount(inv, weights=oc)[gm] / cnt[gm]; km = np.bincount(inv, weights=k)[gm] / cnt[gm]
    print(f'   {n:22s} {gm.sum():6d} {np.median(EXPO[ii]):6.0f} {np.median(ELIG[ii]):6.0f} {np.median(TCOUNT[ii]):7.0f} '
          f'{np.median(cnt[gm]):6.0f} {np.median(STORE_N[ii]):9.0f} {np.median(TLEN[ii]):9.0f} {TGOLD[ii].mean():6.2f} '
          f'{np.median(ozm):+6.2f} {np.median(km) + 1:8.1f}')
for n, gm in groups[::2]:
    top = Counter(store[i] for i in items_u[gm] if store[i]).most_common(8)
    print(f'   top stores, {n}: ' + ', '.join(f'{s} ({c})' for s, c in top))
print('CE_R1_DECONF DONE')
