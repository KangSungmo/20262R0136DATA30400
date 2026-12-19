"""CPU, seconds. Label-free read of the cut A/B: who left / entered the CE candidates, split by the size of the
train product's category in train_gold (20 / 35 / 190 products per category), and A-vs-B overlap of the submissions.
  python cutab_stats.py            (from v2/, after run_cutab.sh)"""
import csv, os, collections
import numpy as np
from common import load_all, OUT_DIR
cat, train, test = load_all()
idx = {c['item_id']: i for i, c in enumerate(cat)}
n_c = collections.Counter(q['category_path'] for q in train)
size = np.zeros(len(cat), int)                       # 0 = not a train product, else its category's train count
for q in train:
    size[idx[q['item_id']]] = n_c[q['category_path']]
grp = lambda s: np.where(s == 0, 0, np.where(s <= 25, 1, np.where(s <= 60, 2, 3)))
names = ['not a train product', 'train, small category (~20)', 'train, mid category (~35)', 'train, big category (~190)']
print('STATS train products per category-size group:', {names[k]: int((grp(size) == k).sum()) for k in range(4)})
P = np.load(os.path.join(OUT_DIR, 'test_cands_cutab_plain.npz'))['cands']; C = np.load(os.path.join(OUT_DIR, 'cutab', 'test_cands_cut.npz'))['cands']
gp, gc = grp(size[P]), grp(size[C])
out_ = [[x for x in set(a) - set(b)] for a, b in zip(P.tolist(), C.tolist())]
in_ = [[x for x in set(b) - set(a)] for a, b in zip(P.tolist(), C.tolist())]
go = grp(size[np.array([x for r in out_ for x in r])]); gi = grp(size[np.array([x for r in in_ for x in r])])
for k in range(4):
    print('STATS candidates %-30s plain %.3f -> cut %.3f | of the removed %.3f | of the added %.3f' % (
        names[k], (gp == k).mean(), (gc == k).mean(), (go == k).mean(), (gi == k).mean()))
rd = lambda f: [r[1:] for r in csv.reader(open(os.path.join(OUT_DIR, f)))][1:]
for w in ('0.2', '0'):
    a, b = rd(f'submission_cutab_A_r{w}.csv'), rd(f'submission_cutab_B_r{w}.csv')
    A = grp(size[np.array([[idx[i] for i in r] for r in a])]); B = grp(size[np.array([[idx[i] for i in r] for r in b])])
    print('STATS w_rev %s: top-1 changed %.3f | top-10 set changed %.3f | mean shared %.2f of 10 | B top-10 items that were NOT among the plain candidates %.3f' % (
        w, np.mean([x[0] != y[0] for x, y in zip(a, b)]), np.mean([set(x) != set(y) for x, y in zip(a, b)]),
        np.mean([len(set(x) & set(y)) for x, y in zip(a, b)]),
        np.mean([idx[i] not in set(p) for r, p in zip(b, P.tolist()) for i in r])))
    for k in range(4):
        print('STATS w_rev %s top-10 share %-30s A %.3f  B %.3f | top-1 share A %.3f  B %.3f' % (
            w, names[k], (A == k).mean(), (B == k).mean(), (A[:, 0] == k).mean(), (B[:, 0] == k).mean()))
print('CUTAB_STATS DONE')
