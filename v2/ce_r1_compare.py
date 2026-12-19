"""Why did the CE retrain (ce_r1) not move val R@10? Old vs new CE scores on the SAME val top-50 lists. CPU, minutes.
  1) gold-rank transition: old CE rank band -> new band (which queries won / lost, from where)
  2) P(negative beats gold) before/after, by negative type and v2 fused-rank band:
       trained   item used as a hard negative in ce_r1 (negs.npz, any train query)
       tgold     train gold item (the retrain pushed many of these down)
       other     everything else
  3) in queries that LOST (gold left the top-10): what kind of negative newly entered the top-10
  4) item-level rises/falls: per-query-centred score change (new - old) per pair, gold vs negatives, by how often
     the item was trained as a hard negative, and the products that rose / fell most (with titles)
  writes ../v2_outputs/ce_r1_pairs.csv.gz (one row per val pair) for further analysis
  python ce_r1_compare.py --old ../v2_outputs/val_cross.npz --new ../v2_outputs/val_cross_ce_r1.npz \
      --negs ../v2_outputs/ce_r1/negs.npz
"""
import argparse, json, os
import numpy as np
from common import load_all, ROOT, OUT_DIR

p = argparse.ArgumentParser()
p.add_argument('--old', required=True)
p.add_argument('--new', required=True)
p.add_argument('--negs', required=True)
args = p.parse_args()
cat, train, _ = load_all()
ix = {c['item_id']: i for i, c in enumerate(cat)}
split = json.load(open(os.path.join(ROOT, 'data304_outputs', 'split.json')))
q2r = {r['query_id']: i for i, r in enumerate(train)}
TGOLD = {ix[train[q2r[q]]['item_id']] for q in split['train_query_ids']}
zn = np.load(args.negs)
HARD = zn['groups'][:, 1:-2].ravel()  # hard part of each group (last 2 = random)
TRAINED = set(HARD.tolist())
TCOUNT = np.bincount(HARD, minlength=len(cat))  # how many train groups used the item as a hard negative
zo, zw = np.load(args.old), np.load(args.new)
assert (zo['cands'] == zw['cands']).all() and (zo['qidx'] == zw['qidx']).all(), 'lists differ'
C, So, Sn = zo['cands'], zo['scores'].astype(np.float32), zw['scores'].astype(np.float32)
g = np.array([ix[train[q]['item_id']] for q in zo['qidx']])
Y = C == g[:, None]
has = Y.any(1)
print(f'val queries {len(C)} | gold in list {has.mean():.4f} | trained-neg items {len(TRAINED)} | train gold items {len(TGOLD)}')


def rank(S):
    gs = np.where(has, np.where(Y, S, -np.inf).max(1), np.inf)
    return np.where(has, (S > gs[:, None]).sum(1), 999)


ro, rn = rank(So), rank(Sn)
bands = [(0, 10, '1-10'), (10, 20, '11-20'), (20, 30, '21-30'), (30, 50, '31-50'), (999, 1000, 'not in list')]
lab = lambda r: next(n for a, b, n in bands if a <= r < b)
print(f'\nCE R@10 old {np.mean(ro < 10):.4f} new {np.mean(rn < 10):.4f} | won {int(((rn < 10) & (ro >= 10)).sum())} '
      f'lost {int(((ro < 10) & (rn >= 10)).sum())} | mean gold rank (in list) old {ro[has].mean() + 1:.2f} new {rn[has].mean() + 1:.2f}')
print('gold-rank transition (rows old band, cols new band):')
names = [n for *_, n in bands]
print('  %-12s' % '' + ''.join(f'{n:>12}' for n in names))
for a, b, n in bands:
    m = (ro >= a) & (ro < b)
    print('  %-12s' % n + ''.join(f'{int((m & (rn >= a2) & (rn < b2)).sum()):>12}' for a2, b2, _ in bands))
moved = has & (ro != rn)
print(f'gold rank moved up in {int((has & (rn < ro)).sum())} queries, down in {int((has & (rn > ro)).sum())}, '
      f'same in {int((has & (rn == ro)).sum())}')

kind = np.full(C.shape, 2, np.int8)  # 0 trained, 1 tgold (not trained), 2 other
kind[np.isin(C, list(TGOLD))] = 1
kind[np.isin(C, list(TRAINED))] = 0
kind[Y] = -1
rows = np.where(has)[0]
fb = [(0, 5), (5, 10), (10, 20), (20, 30), (30, 50)]
kn = {0: 'trained', 1: 'tgold', 2: 'other'}
print('\nP(negative beats gold) old -> new, by v2 fused-rank band of the negative  [n]')
print('  band   ' + ''.join(f'{kn[t]:>26}' for t in (0, 1, 2)))
for a, b in fb:
    cells = []
    for t in (0, 1, 2):
        m = kind[rows, a:b] == t
        wo = (So[rows, a:b] > np.where(Y, So, -np.inf).max(1)[rows, None])[m]
        wn = (Sn[rows, a:b] > np.where(Y, Sn, -np.inf).max(1)[rows, None])[m]
        cells.append(f'{wo.mean():.3f}->{wn.mean():.3f} [{int(m.sum()):6d}]' if m.sum() else 'n/a')
    print(f'  {a + 1:2d}-{b:<3d}  ' + ''.join(f'{c:>26}' for c in cells))

lost = np.where((ro < 10) & (rn >= 10))[0]
won = np.where((rn < 10) & (ro >= 10))[0]
for name, R, S_old, S_new in (('LOST', lost, So, Sn), ('WON', won, Sn, So)):
    cnt = {0: 0, 1: 0, 2: 0}
    for r in R:
        top_new = set(np.argsort(-S_new[r])[:10].tolist()); top_old = set(np.argsort(-S_old[r])[:10].tolist())
        for j in top_new - top_old:
            if not Y[r, j]:
                cnt[int(kind[r, j])] += 1
    tot = max(1, sum(cnt.values()))
    what = 'negatives that newly entered the top-10' if name == 'LOST' else 'negatives that dropped out of the top-10'
    print(f'{name} queries {len(R)}: {what}: ' + ' | '.join(f'{kn[t]} {cnt[t] / tot:.2f}' for t in (0, 1, 2)) + f' (n={tot})')
base = kind[rows, :10]
print('  (share of each kind among fused top-10 negatives overall: ' +
      ' | '.join(f'{kn[t]} {(base == t).mean():.2f}' for t in (0, 1, 2)) + ')')
# ---- 4) item-level rises / falls
D = (Sn - Sn.mean(1, keepdims=True)) - (So - So.mean(1, keepdims=True))  # centred per query: removes global shifts
print('\n==== item-level score change (new - old, centred per query; >0 = rose relative to its list)')
print(f'  gold pairs: mean {D[Y].mean():+.3f} | negatives: mean {D[~Y].mean():+.3f} | '
      f'gold rose vs its list in {np.mean(D[Y] > 0):.3f} of queries')
tc = TCOUNT[C]
for lo, hi, n in ((0, 1, 'never trained'), (1, 2, 'trained 1x'), (2, 4, 'trained 2-3x'), (4, 10**9, 'trained 4x+')):
    m = (~Y) & (tc >= lo) & (tc < hi)
    if m.any():
        print(f'  negatives {n:<14} n {int(m.sum()):6d} | mean change {D[m].mean():+.3f}')
for t in (1, 2):
    m = kind == t
    print(f'  negatives {kn[t]:<14} n {int(m.sum()):6d} | mean change {D[m].mean():+.3f}')
# per item, aggregated over its appearances in val lists (as negative)
items, inv = np.unique(C[~Y], return_inverse=True)
dsum = np.bincount(inv, weights=D[~Y]); cnt = np.bincount(inv)
avg = dsum / cnt
ok = cnt >= 3
order = np.argsort(avg)
title = lambda i: (cat[i].get('title') or '')[:70]
print('  items that FELL most as negatives (>=3 appearances): change | n | trained-as-neg count | tgold | title')
for j in [k for k in order if ok[k]][:12]:
    i = items[j]; print(f'    {avg[j]:+.2f} | {cnt[j]:3d} | {TCOUNT[i]:3d} | {int(i in TGOLD)} | {title(i)}')
print('  items that ROSE most as negatives:')
for j in [k for k in order[::-1] if ok[k]][:12]:
    i = items[j]; print(f'    {avg[j]:+.2f} | {cnt[j]:3d} | {TCOUNT[i]:3d} | {int(i in TGOLD)} | {title(i)}')
gi = np.where(has)[0]
gd = D[Y]
print('  golds that FELL most (query rank old->new): change | title')
gl = np.argsort(gd)[:8]
for k in gl:
    r = gi[k]; print(f'    {gd[k]:+.2f} | rank {ro[r] + 1}->{rn[r] + 1} | {title(g[r])}')
import csv, gzip
out = os.path.join(OUT_DIR, 'ce_r1_pairs.csv.gz')
with gzip.open(out, 'wt', newline='') as f:
    w = csv.writer(f)
    w.writerow(['qidx', 'item', 'fused_rank', 'is_gold', 'kind', 'trained_count', 'old', 'new', 'centred_change'])
    for r in range(len(C)):
        for k in range(C.shape[1]):
            w.writerow([int(zo['qidx'][r]), cat[C[r, k]]['item_id'], k + 1, int(Y[r, k]),
                        'gold' if Y[r, k] else kn[int(kind[r, k])], int(TCOUNT[C[r, k]]),
                        f'{So[r, k]:.4f}', f'{Sn[r, k]:.4f}', f'{D[r, k]:.4f}'])
print('saved', out)
print('CE_R1_COMPARE DONE')
