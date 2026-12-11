"""DIAGNOSTIC (CPU, seconds). Does the way train and test were sampled give a usable prior?
Facts found locally: train_gold has 500 leaf categories with exactly 20 (350 categories), 35 (100) or 190 (50) train
products, while the test queries are spread about evenly, about 40 per category (review-text classifier, corrected
for its confusion: 42 / 37 / 33 per category).  So a train product of a 190-product category can be a test answer far
less often than a train product of a 20-product category.  This script
  1) prints, for a ranking, how often train products of each category size are named as top-1 by the test queries,
  2) writes Kaggle files in which every TRAIN candidate gets  lam * log(20 / n_c)  added (n_c = number of train
     products in its category: 0 for the 20-product categories, negative for the larger ones); other candidates
     are not touched.
Input: an era_rerank.py --dump of the test ranking (top-50 per query with final scores).
Nothing here changes the main pipeline."""
import argparse, collections, csv, numpy as np
from common import load_all

p = argparse.ArgumentParser()
p.add_argument('--dump', required=True)
p.add_argument('--out_prefix', required=True)
p.add_argument('--lams', type=float, nargs='*', default=[0.5, 1.0])
p.add_argument('--full_lams', type=float, nargs='*', default=[], help='files <prefix>_full_lam<x>.csv: every TRAIN candidate gets '
               'lam * log(60 / n_c) (+1.10 lam for 20-categories, +0.54 lam for 35, -1.15 lam for 190): the prior of the guessed design '
               '(every category has 20 test answers among its n_c train products and 20 among its ~60 other products)')
p.add_argument('--split_base', default='', help='submission csv: write <prefix>_split_train<size>.csv copies in which only the train '
               'products of <size>-categories are kept (all other slots get fillers) -> Kaggle score = hits on answers of that kind')
args = p.parse_args()
cat, train, test = load_all()
ids = [c['item_id'] for c in cat]; item_index = {x: i for i, x in enumerate(ids)}
cnt = collections.Counter(q['category_path'] for q in train)
n_c = np.zeros(len(cat)); is_tr = np.zeros(len(cat), bool)
for q in train:
    i = item_index[q['item_id']]; n_c[i] = cnt[q['category_path']]; is_tr[i] = True
print('PRIOR train products per category size:', sorted(collections.Counter(n_c[is_tr].astype(int).tolist()).items()))
D = np.load(args.dump)
C, S = D['cands'], D['score'].astype(np.float64)
assert len(C) == len(test) and (D['qidx'] == np.arange(len(test))).all(), 'the dump is not a dump of the test queries in file order'
delta = np.where(is_tr[C], np.log(20.0 / np.maximum(n_c[C], 1.0)), 0.0)


def top10(Sc):
    return np.take_along_axis(C, np.argsort(-Sc, 1, kind='stable')[:, :10], 1)


def describe(name, T):
    t1 = T[:, 0]
    claims = np.bincount(t1, minlength=len(cat))
    parts = [f'other products {np.mean(~is_tr[t1]):.3f}']
    line2 = []
    for s in sorted(set(n_c[is_tr].astype(int).tolist())):
        m = is_tr & (n_c == s)
        parts.append(f'train products of {s}-categories {np.mean(m[t1]):.3f}')
        line2.append(f'{s}-categories: {int(m.sum())} products, named by >=1 query {np.mean(claims[m] > 0):.3f}, by >=2 {np.mean(claims[m] > 1):.3f}, '
                     f'namings per product {claims[m].mean():.3f}')
    o = ~is_tr
    line2.append(f'other products: {int(o.sum())}, named by >=1 query {np.mean(claims[o] > 0):.3f}, by >=2 {np.mean(claims[o] > 1):.3f}, namings per product {claims[o].mean():.3f}')
    print(f'PRIOR {name}: top-1 is ... ' + ' | '.join(parts) + f' | train share of the top-10 {is_tr[T].mean():.3f}')
    for l in line2:
        print(f'PRIOR {name}:   ' + l)


def write(out, T):
    with open(out, 'w', newline='') as f:
        w = csv.writer(f); w.writerow(['query_id'] + [f'item_id_{k}' for k in range(1, 11)])
        for q, r in zip(test, T):
            assert len(set(r.tolist())) == 10
            w.writerow([q['query_id']] + [ids[k] for k in r])
    print('PRIOR wrote', out)


base = top10(S)
describe('base ranking', base)
if args.split_base:
    rows = list(csv.reader(open(args.split_base)))[1:]
    B = np.array([[item_index[x] for x in r[1:11]] for r in rows])
    assert len(B) == len(test)
    fill = np.argsort(np.bincount(np.concatenate([C.ravel(), B.ravel()]), minlength=len(cat)), kind='stable')[:30]   # least used products
    for size in sorted(set(n_c[is_tr].astype(int).tolist())):
        keep = is_tr[B] & (n_c[B] == size)
        T = B.copy()
        for r in range(len(T)):
            f_ = [x for x in fill.tolist() if x not in T[r][keep[r]]]
            T[r, ~keep[r]] = f_[:int((~keep[r]).sum())]
        print(f'PRIOR split: train products of {size}-categories hold {keep.mean():.3f} of the top-10 slots of {args.split_base}')
        write(f'{args.out_prefix}_split_train{size}.csv', T)
full_delta = np.where(is_tr[C], np.log(60.0 / np.maximum(n_c[C], 1.0)), 0.0)
for lam in args.full_lams:
    T = top10(S + lam * full_delta)
    describe(f'full lam {lam:g}', T)
    print(f'PRIOR full lam {lam:g}: top-1 changed in {np.mean(T[:, 0] != base[:, 0]):.3f}, top-10 set changed in '
          f'{np.mean([set(a) != set(b) for a, b in zip(T.tolist(), base.tolist())]):.3f} of the queries')
    write(f'{args.out_prefix}_full_lam{lam:g}.csv', T)
for lam in args.lams:
    T = top10(S + lam * delta)
    describe(f'lam {lam:g}', T)
    print(f'PRIOR lam {lam:g}: top-1 changed in {np.mean(T[:, 0] != base[:, 0]):.3f}, top-10 set changed in '
          f'{np.mean([set(a) != set(b) for a, b in zip(T.tolist(), base.tolist())]):.3f} of the queries')
    write(f'{args.out_prefix}_lam{lam:g}.csv', T)
print('PRIOR DONE')
