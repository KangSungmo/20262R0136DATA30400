"""Learning-to-rank on top of the final fused ranking (CPU, LightGBM).
Inputs (fuse.py --dump_feats): val_ltr_feats.npz (val rows, gold known) and test_ltr_feats.npz (test rows): the top-K
candidates of the final ranking with per-candidate features: final / fused score, every signal's z-score, its
inverted-softmax version and its rank, has_cross.  Optional category features:
  q_cat . i_cat   probability that query and product are in the same top-level group
  q_cat[i_top]    probability that the query belongs to the product's most likely group
query group probs: moe_gate.npz (reviews -> 5 groups; val rows were never in its training data);
product group probs: product text -> group, trained on the 20k gold products, 5-fold out-of-fold for those 20k
(so labelled and unlabelled products get the same kind of soft, predicted probabilities; never the true label).
Model: LightGBM lambdarank, 5-fold over val queries (out-of-fold R@10 is the honest number), early stopping on an
inner 20% of each training fold. Test: one model on all val, rounds = median of the folds' best iterations.
  python ltr.py
"""
import argparse, csv, json, os, re
import numpy as np, lightgbm as lgb
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import KFold, StratifiedKFold
from common import load_all, OUT_DIR, save_manifest, clean

p = argparse.ArgumentParser()
p.add_argument('--val', default=os.path.join(OUT_DIR, 'val_ltr_feats.npz'))
p.add_argument('--test', default=os.path.join(OUT_DIR, 'test_ltr_feats.npz'))
p.add_argument('--gate', default=os.path.join(OUT_DIR, 'moe_gate.npz'))
p.add_argument('--item_cat', default=os.path.join(OUT_DIR, 'item_cat.npz'))
p.add_argument('--tag', default='ltr')
args = p.parse_args()
run_dir = os.path.join(OUT_DIR, args.tag)
os.makedirs(run_dir, exist_ok=True)
log = open(os.path.join(run_dir, 'ltr.log'), 'a')


def say(*a):
    s = ' '.join(str(x) for x in a)
    print(s, flush=True); log.write(s + '\n'); log.flush()


cat, train, test = load_all()
G = np.load(args.gate)
groups = [str(g) for g in G['groups']]
K = len(groups)
gidx = lambda path: groups.index(path.split('>')[0].strip()) if path.split('>')[0].strip() in groups else K - 1

# ---- product -> group probabilities (OOF for the 20k gold products) ----
if not os.path.exists(args.item_cat):
    item_index = {c['item_id']: i for i, c in enumerate(cat)}
    txt = [' '.join([c['title'], c.get('store') or '', clean(c.get('features'))[:1000], clean(c.get('description'))[:1000]])
           for c in cat]
    lab_rows = np.array([item_index[q['item_id']] for q in train])
    y = np.array([gidx(q['category_path']) for q in train])
    X = TfidfVectorizer(sublinear_tf=True, ngram_range=(1, 2), min_df=2, max_features=300000).fit_transform(txt)
    P = np.zeros((len(cat), K), np.float32)
    accs = []
    for a, b in StratifiedKFold(5, shuffle=True, random_state=42).split(lab_rows, y):
        m = LogisticRegression(C=4.0, max_iter=2000).fit(X[lab_rows[a]], y[a])
        P[lab_rows[b]] = m.predict_proba(X[lab_rows[b]])
        accs.append((P[lab_rows[b]].argmax(1) == y[b]).mean())
    m = LogisticRegression(C=4.0, max_iter=2000).fit(X[lab_rows], y)
    rest = np.setdiff1d(np.arange(len(cat)), lab_rows)
    P[rest] = m.predict_proba(X[rest])
    say('product->group OOF acc on 20k gold products %.4f' % np.mean(accs),
        '| unlabelled products predicted share', dict(zip(groups, np.round(np.bincount(P[rest].argmax(1), minlength=K) / len(rest), 3))),
        '| gold share', dict(zip(groups, np.round(np.bincount(y, minlength=K) / len(y), 3))))
    np.savez(args.item_cat, P=P, groups=np.array(groups))
Pi = np.load(args.item_cat)['P']


def load(path, split):
    z = np.load(path)
    # the dense file differs by split (dense_val.npz for val, dense_full.npz for test): same role, one name
    names = [re.sub(r'^dense_.*?\.npz', 'dense', str(n)) for n in z['names']]
    X = z['X']
    qi = z['qidx']
    Pq = (G['train_P'] if split == 'train' else G['test_P'])[qi]          # (n, K)
    pi = Pi[z['cands']]                                                    # (n, k, K)
    same = (Pq[:, None, :] * pi).sum(-1)
    q_of_top = np.take_along_axis(Pq[:, None, :].repeat(pi.shape[1], 1), pi.argmax(-1)[..., None], -1)[..., 0]
    X = np.concatenate([X, same[..., None], q_of_top[..., None]], -1)
    names = names + ['cat_same', 'cat_q_of_item']
    d = dict(X=X.astype(np.float32), names=names, cands=z['cands'], qidx=qi, params=str(z['params']))
    if 'gold' in z.files:
        d['y'] = (z['cands'] == z['gold'][:, None]).astype(np.int32)
    return d


va, te = load(args.val, 'train'), load(args.test, 'test')
assert va['names'] == te['names'], (va['names'], te['names'])
names = va['names']
n, k, F = va['X'].shape
say(f'val {n} queries x {k} cands, {F} features: {names}')
y = va['y']
hit10 = lambda S: (np.take_along_axis(y, np.argsort(-S, 1)[:, :10], 1).sum(1) > 0)
base = hit10(va['X'][..., names.index('final')])
say(f'baseline (final fused order) R@10 {base.mean():.4f} | gold in top-{k} {y.any(1).mean():.4f}')
vgid = G['train_gid'][va['qidx']]

CAT = [names.index('cat_same'), names.index('cat_q_of_item')]
variants = {
    'lambdarank': dict(objective='lambdarank', feats=[i for i in range(F) if i not in CAT]),
    'lambdarank_cat': dict(objective='lambdarank', feats=list(range(F))),
    'xendcg_cat': dict(objective='rank_xendcg', feats=list(range(F))),
    # without the already-fused scores: the model has to build the combination itself from the raw signals
    # same three signals the linear fusion mixes, given to the trees: 3 raw scores only / x3 views (score, invs, rank)
    'lambdarank_raw3': dict(objective='lambdarank', feats=[names.index(x) for x in ('bm25', 'dense', 'cross')]),
    'lambdarank_raw9': dict(objective='lambdarank', feats=[names.index(x + v) for x in ('bm25', 'dense', 'cross')
                                                           for v in ('', '_invs', '_rank')]),
    'lambdarank_raw_cat': dict(objective='lambdarank', feats=[i for i in range(F) if names[i] not in ('final', 'fused')]),
}
PARAMS = dict(learning_rate=0.03, num_leaves=15, min_data_in_leaf=100, feature_fraction=0.8, bagging_fraction=0.8,
              bagging_freq=1, lambda_l2=1.0, metric='ndcg', eval_at=[10], lambdarank_truncation_level=20,
              verbose=-1, seed=42, num_threads=os.cpu_count())


def fit(rows, fe, obj, rounds=None):
    Xr = va['X'][rows][..., fe].reshape(-1, len(fe)); yr = y[rows].reshape(-1)
    prm = dict(PARAMS, objective=obj)
    if rounds is None:  # inner early stopping on 20% of these queries
        rng = np.random.RandomState(0); m = rng.rand(len(rows)) < 0.2
        a, b = rows[~m], rows[m]
        dtr = lgb.Dataset(va['X'][a][..., fe].reshape(-1, len(fe)), y[a].reshape(-1), group=[k] * len(a))
        dva = lgb.Dataset(va['X'][b][..., fe].reshape(-1, len(fe)), y[b].reshape(-1), group=[k] * len(b))
        bst = lgb.train(prm, dtr, 2000, valid_sets=[dva], callbacks=[lgb.early_stopping(100, verbose=False)])
        rounds = bst.best_iteration
    return lgb.train(prm, lgb.Dataset(Xr, yr, group=[k] * len(rows)), rounds), rounds


results = {}
for vname, v in variants.items():
    fe = v['feats']
    S = np.zeros((n, k)); its = []
    for f, (a, b) in enumerate(KFold(5, shuffle=True, random_state=42).split(np.arange(n))):
        bst, it = fit(a, fe, v['objective'])
        S[b] = bst.predict(va['X'][b][..., fe].reshape(-1, len(fe))).reshape(len(b), k)
        its.append(it)
    h = hit10(S)
    pg = {groups[g]: f'{base[vgid == g].mean():.3f}->{h[vgid == g].mean():.3f}' for g in range(K)}
    say(f'LTR {vname}: OOF val R@10 {h.mean():.4f} (baseline {base.mean():.4f}, {h.mean() - base.mean():+.4f}) | '
        f'won {int((h & ~base).sum())} lost {int((~h & base).sum())} | rounds {its} | per group {pg}')
    results[vname] = dict(r10=float(h.mean()), rounds=its)
    np.save(os.path.join(run_dir, f'val_oof_{vname}.npy'), S.astype(np.float32))

best = max(results, key=lambda x: results[x]['r10'])
fe = variants[best]['feats']
bst, _ = fit(np.arange(n), fe, variants[best]['objective'], rounds=int(np.median(results[best]['rounds'])))
bst.save_model(os.path.join(run_dir, f'model_{best}.txt'))
imp = sorted(zip(bst.feature_importance('gain'), [names[i] for i in fe]), reverse=True)
say('feature gain (best model):', [(nm, round(float(g), 1)) for g, nm in imp])
St = bst.predict(te['X'][..., fe].reshape(-1, len(fe))).reshape(te['X'].shape[:2])
top = np.take_along_axis(te['cands'], np.argsort(-St, 1)[:, :10], 1)
out = os.path.join(OUT_DIR, f'submission_{args.tag}_{best}.csv')
ids = [c['item_id'] for c in cat]
with open(out, 'w', newline='') as f:
    w = csv.writer(f)
    w.writerow(['query_id'] + [f'item_id_{j}' for j in range(1, 11)])
    for qi, row in zip(te['qidx'], top):
        assert len(set(row.tolist())) == 10
        w.writerow([test[qi]['query_id']] + [ids[j] for j in row])
same_top10 = np.mean([len(set(a) & set(b)) / 10 for a, b in zip(top, te['cands'][:, :10])])
say(f'LTR_DONE best {best} OOF R@10 {results[best]["r10"]:.4f} (baseline {base.mean():.4f}) | wrote {out} '
    f'({len(top)} rows; top-10 overlap with the final submission {same_top10:.3f})')
json.dump(results, open(os.path.join(run_dir, 'results.json'), 'w'), indent=1)
save_manifest(f'ltr_{args.tag}', args, results=results, best=best)
