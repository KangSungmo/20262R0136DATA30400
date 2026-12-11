"""DIAGNOSTIC (CPU, seconds). What would the score be if we KNEW, for every query, whether its answer is a train
product (a product with train reviews) or not?  From an era_rerank.py --dump of a test ranking (top-50 per query with
final scores) it writes two Kaggle files:
  <prefix>_trainonly10.csv : the 10 best TRAIN products of every query      -> Kaggle score A
  <prefix>_otheronly10.csv : the 10 best products WITHOUT train reviews      -> Kaggle score B
A = hits on train-product answers when only train products compete (now: the score of the split file made by
rr_detect.py --split_out), B = hits on the other answers when train products are out of the way.
A + B = the score of this ranking with a perfect 'is the answer a train product?' switch.
Rows with fewer than 10 products of a kind inside the dump are padded with the products the ranking uses least.
Nothing here changes the main pipeline."""
import argparse, csv, numpy as np
from common import load_all

p = argparse.ArgumentParser()
p.add_argument('--dump', required=True)
p.add_argument('--out_prefix', required=True)
p.add_argument('--base', default='', help='submission csv the dump must reproduce (top-10 sets compared)')
args = p.parse_args()
cat, train, test = load_all()
ids = [c['item_id'] for c in cat]; item_index = {x: i for i, x in enumerate(ids)}
is_tr = np.zeros(len(cat), bool); is_tr[[item_index[q['item_id']] for q in train]] = True
D = np.load(args.dump)
C, S = D['cands'], D['score'].astype(np.float64)
assert len(C) == len(test) and (D['qidx'] == np.arange(len(test))).all(), 'the dump is not a dump of the test queries in file order'
o = np.argsort(-S, 1, kind='stable'); C = np.take_along_axis(C, o, 1)
if args.base:
    rows = list(csv.reader(open(args.base)))[1:]
    same = np.mean([set(r[1:11]) == {ids[k] for k in c[:10]} for r, c in zip(rows, C)])
    print(f'ROUTE check: top-10 of the dump equals {args.base} in {same:.4f} of the rows')
    assert same > 0.999, 'the dump is not the ranking of --base'
kn = is_tr[C]
print(f'ROUTE dump {C.shape}: train-product share of top-1 {kn[:, 0].mean():.3f}, of the top-10 {kn[:, :10].mean():.3f}, of all {C.shape[1]} {kn.mean():.3f}')
fill = np.argsort(np.bincount(C.ravel(), minlength=len(cat)), kind='stable')[:30]   # the products the ranking uses least
for name, mask in (('trainonly10', kn), ('otheronly10', ~kn)):
    short = 0
    with open(f'{args.out_prefix}_{name}.csv', 'w', newline='') as f:
        w = csv.writer(f); w.writerow(['query_id'] + [f'item_id_{k}' for k in range(1, 11)])
        for q, c, m in zip(test, C, mask):
            row = c[m][:10].tolist()
            short += len(row) < 10
            row += [x for x in fill.tolist() if x not in row][:10 - len(row)]
            assert len(set(row)) == 10
            w.writerow([q['query_id']] + [ids[k] for k in row])
    print(f'ROUTE wrote {args.out_prefix}_{name}.csv ({short} of {len(C)} rows had fewer than 10 such products in the dump and were padded)')
print('ROUTE DONE')
