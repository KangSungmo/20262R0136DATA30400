"""Diagnostic: review-date signal ("era") as a post-hoc rerank of the final top-K. CPU only.

Idea: the text models never see review timestamps. A product's text predicts WHEN it gets reviewed
(listing style, product generation): a TF-IDF ridge on the train products gives each catalog item a
predicted median review year. A query's five review dates should be close to its product's era.
 - item never seen in train  -> predicted era (noisy, MAE ~1.7y)
 - item is a train product   -> its actual median train-review date (MAE ~0.8y)   [--known 1]
Both are turned into a Laplace log-likelihood ratio  log p(gap | match) / p(gap | random pair), so the two
sources are comparable, and  lam * LLR  is added to the z-scored final score of the top-K candidates.

  val : python era_rerank.py --union ../v2_outputs/union_val_final.npz  --mode val
  test: python era_rerank.py --union ../v2_outputs/union_test_final.npz --mode test --known 1 --lam 0.7 --out sub.csv
Union files come from fuse.py --save_union (cands, valid, base=final score, gold, qidx).
"""
import argparse, csv, json, os
import numpy as np
from common import load_all, load_split, doc_text, clean, OUT_DIR, save_manifest

p = argparse.ArgumentParser()
p.add_argument('--union', required=True)
p.add_argument('--mode', default='val', choices=['val', 'test'])
p.add_argument('--topk', type=int, default=50)
p.add_argument('--lam', type=float, default=0.7)
p.add_argument('--known', type=int, default=1, help='1 = train products use their actual review dates')
p.add_argument('--lam_known', type=float, default=-1, help='weight of the known-date term (default: --lam)')
p.add_argument('--known_feat', default='median', choices=['median', 'kde'],
               help='median: gap between the two median dates. kde: likelihood of the five query dates under a Laplace '
                    'kernel density of the product\'s five train-review dates (uses all dates, not only the medians)')
p.add_argument('--kde_b', type=float, default=1.0, help='kernel width (years) of --known_feat kde')
p.add_argument('--out', default='')
p.add_argument('--cut_out', default='', help='CUT MODE (before the cross-encoder): --union is the STAGE-1 union; take its '
               'top --pool, re-score by z(stage-1) + --lam_cut * era, write the top --topk as a candidate file for '
               'cross_rerank.py and stop. lam_cut 0 = plain stage-1 top-K')
p.add_argument('--pool', type=int, default=100)
p.add_argument('--cut_era', default='kde', choices=['kde', 'pred', 'known'], help='cut mode: kde = known train-review dates for '
               'train products (as in the rerank); pred = predicted era for EVERY product (a train product whose '
               'known dates are far from the query can then not be cut before the cross-encoder sees it)')
p.add_argument('--lam_cut', type=float, default=0.7)
p.add_argument('--holdout_val', type=int, default=0, help='test mode: 1 = learn nothing from the 2k val products '
               '(use when the query file IS the val split, i.e. the rehearsal), so their review dates stay unseen')
p.add_argument('--queries', default='', help='test mode: query json to use instead of test_queries.json '
               '(same format; the union file must have been built from the same file)')
p.add_argument('--doc_emb', default='', help='dense npz with doc_emb: adds a second era model (ridge on product '
               'embeddings) and blends it with the TF-IDF one on out-of-fold predictions')
p.add_argument('--era_out', default=os.path.join(OUT_DIR, 'era_pred'))
p.add_argument('--era_cal', type=int, default=0, help='1 = calibrated era for products without known dates: (a) the ridge '
               'estimate is stacked with the review dates of the same store and of the most similar train products, (b) every '
               'item gets its OWN Laplace scale (expected error of its estimate, from out-of-fold errors binned by the estimated '
               'year) instead of one scale for all items')
p.add_argument('--cal_bins', type=int, default=10)
p.add_argument('--dump', default='', help='write the per-candidate scores of the top-K (cands, Z, era terms, final score) '
               'to this npz; used by listwise_rerank.py')
args = p.parse_args()

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from scipy.sparse import hstack, csr_matrix

cat, train, test = load_all()
if args.queries:
    test = json.load(open(args.queries))
    print('queries from', args.queries, len(test))
N = len(cat)
item_index = {c['item_id']: i for i, c in enumerate(cat)}
tr_ids, va_ids = load_split()
year = lambda q: np.array([r['timestamp'] for r in q['reviews']], np.float64) / 864e5 / 365.25 + 1970
TS_tr = np.stack([year(q) for q in train])


def date_matrix(Q):
    """(n, max reviews) review years, NaN-padded: a new query file may have any number of reviews / missing timestamps"""
    rows = [np.array([r.get('timestamp', np.nan) if r.get('timestamp') is not None else np.nan for r in q['reviews']],
                     np.float64) / 864e5 / 365.25 + 1970 for q in Q]
    M = np.full((len(rows), max(1, max(len(r) for r in rows))), np.nan)
    for i, r in enumerate(rows):
        M[i, :len(r)] = r
    return M


TS_te = date_matrix(test)
q_item = np.array([item_index[q['item_id']] for q in train])
# products whose reviews we may learn from: split-train in val mode (val products stay unseen), all train in test mode
fit = np.array([(args.mode == 'test' and not args.holdout_val) or q['query_id'] in tr_ids for q in train])
rng = np.random.default_rng(42)

# ---- era model: product text -> median review year ----
Xw = TfidfVectorizer(sublinear_tf=True, min_df=3, ngram_range=(1, 2), max_features=400000).fit_transform(
    [doc_text(c, 1000) for c in cat])
Xc = TfidfVectorizer(sublinear_tf=True, min_df=5, analyzer='char', ngram_range=(1, 3), lowercase=False,
                     max_features=200000).fit_transform([c['title'] + ' | ' + (c.get('features') or '')[:300] for c in cat])
ln = lambda f: np.array([len((c.get(f) or '').split()) for c in cat], np.float64)
num = np.log1p(np.c_[ln('title'), ln('features'), ln('description')]); num = (num - num.mean(0)) / num.std(0)
X = hstack([Xw, Xc, csr_matrix(num)]).tocsr()
y = np.median(TS_tr, 1)
fi = np.where(fit)[0]
# The ridge is solved iteratively (sparse conjugate gradient). With scikit-learn's default tolerance (1e-4) the stopping
# point depends on rounding (thread count, numpy/BLAS build), and the tree stack + per-item scale bins of --era_cal turn
# that into a different top-1 for ~2% of the queries (same Kaggle score, but not the same file). A tight tolerance makes
# the estimate the same on every run. ERA_RIDGE_LEGACY=1 gives the old solver settings.
RIDGE_KW = {} if os.environ.get('ERA_RIDGE_LEGACY') == '1' else dict(solver='sparse_cg', tol=1e-9, max_iter=5000)
def fit_predict(F, alpha):
    """5-fold out-of-fold predictions for the fit products + a full model's predictions for every item"""
    o_ = np.zeros(len(fi))
    for a, b in KFold(5, shuffle=True, random_state=42).split(fi):
        o_[b] = Ridge(alpha=alpha, **RIDGE_KW).fit(F[q_item[fi[a]]], y[fi[a]]).predict(F[q_item[fi[b]]])
    return o_, Ridge(alpha=alpha, **RIDGE_KW).fit(F[q_item[fi]], y[fi]).predict(F)


def report(nm, p_):
    if args.mode == 'val':   # val products were never used for fitting: honest error of the era model
        v = np.where(~fit)[0]
        print(f'ERA model [{nm}] on unseen val products: MAE {np.abs(y[v] - p_[q_item[v]]).mean():.3f} years, '
              f'R2 {1 - ((y[v] - p_[q_item[v]]) ** 2).sum() / ((y[v] - y[v].mean()) ** 2).sum():.3f}')


oof, pred = fit_predict(X, 1.0)
report('tfidf', pred)
if args.doc_emb:
    E = np.load(args.doc_emb)['doc_emb'].astype(np.float64)
    E = (E - E.mean(0)) / (E.std(0) + 1e-9)
    oof_e, pred_e = fit_predict(E, 300.0)
    report('embedding', pred_e)
    A = np.c_[oof, oof_e, np.ones(len(fi))]
    wb = np.linalg.lstsq(A, y[fi], rcond=None)[0]
    print('ERA blend weights (tfidf, embedding, intercept):', wb.round(3))
    oof = A @ wb; pred = np.c_[pred, pred_e, np.ones(N)] @ wb
    report('blend', pred)
item_scale = None
if args.era_cal:
    from sklearn.ensemble import HistGradientBoostingRegressor
    fit_items = q_item[fi]; yf = y[fi]
    pos = np.full(N, -1); pos[fit_items] = np.arange(len(fi))               # position among the fit products, -1 = not one
    # same-store dates (leave-one-out for the fit products themselves)
    store = [clean(c.get('store') or '').lower() for c in cat]
    by_store = {}
    for k, it in enumerate(fit_items):
        by_store.setdefault(store[it], []).append(k)
    st = np.full((N, 3), np.nan); st[:, 1] = 0
    for i in range(N):
        ks = [k for k in by_store.get(store[i], []) if k != pos[i]] if store[i] else []
        if ks:
            st[i] = (yf[ks].mean(), len(ks), yf[ks].std() if len(ks) > 1 else np.nan)
    # dates of the 20 most similar fit products (word TF-IDF cosine, the item itself excluded)
    KN = 20
    Xf = Xw[fit_items].T.tocsr()
    k_sim = np.zeros((N, KN)); k_y = np.zeros((N, KN))
    for s0 in range(0, N, 2000):
        D = (Xw[s0:s0 + 2000] @ Xf).toarray()
        me = pos[s0:s0 + 2000]
        D[np.where(me >= 0)[0], me[me >= 0]] = -1
        o_ = np.argpartition(-D, KN, 1)[:, :KN]; s_ = np.take_along_axis(D, o_, 1); oo = np.argsort(-s_, 1)
        k_sim[s0:s0 + 2000] = np.take_along_axis(s_, oo, 1); k_y[s0:s0 + 2000] = yf[np.take_along_axis(o_, oo, 1)]
    w_ = np.maximum(k_sim, 1e-6)
    side = np.c_[st, k_y[:, 0], k_y[:, :3].mean(1), k_y[:, :10].mean(1), (k_y * w_).sum(1) / w_.sum(1), k_sim[:, 0],
                 k_sim[:, :5].mean(1), k_y.std(1)]
    feats = lambda items, ridge: np.c_[ridge, side[items], ridge - k_y[items, :5].mean(1)]
    hgb = lambda: HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=50, random_state=0)
    Xs = feats(fit_items, oof)
    st_oof = np.zeros(len(fi))
    for a_, b_ in KFold(5, shuffle=True, random_state=1).split(fi):
        st_oof[b_] = hgb().fit(Xs[a_], yf[a_]).predict(Xs[b_])
    report('ridge before stacking', pred)
    pred = hgb().fit(Xs, yf).predict(feats(np.arange(N), pred)); oof = st_oof
    report('stacked (ridge + store dates + similar-product dates)', pred)
    edges = np.quantile(oof, np.linspace(0, 1, args.cal_bins + 1)[1:-1])
    err = np.abs(yf - oof); bi = np.digitize(oof, edges)
    bin_mae = np.array([err[bi == k].mean() for k in range(args.cal_bins)])
    item_scale = bin_mae[np.digitize(pred, edges)]
    print('ERA_CAL item scale (expected error in years) by estimated year: ' +
          ' '.join(f'<{e:.1f}:{m:.2f}' for e, m in zip(edges, bin_mae)) + f' later:{bin_mae[-1]:.2f}')
    if args.mode == 'val':
        v = np.where(~fit)[0]; ev = np.abs(y[v] - pred[q_item[v]]); sv = item_scale[q_item[v]]
        qs = np.quantile(sv, [.25, .5, .75])
        print('ERA_CAL check on unseen val products, actual error by quartile of the item scale: ' +
              ' '.join(f'{ev[(sv > lo) & (sv <= hi)].mean():.2f}' for lo, hi in zip([-1, *qs], [*qs, 99])))
r2 = 1 - ((y[fi] - oof) ** 2).sum() / ((y[fi] - y[fi].mean()) ** 2).sum()
b_pred = float(np.abs(y[fi] - oof).mean())                       # query median vs predicted era, true pairs
perm = np.argsort(rng.random(TS_tr.shape), 1); S = np.take_along_axis(TS_tr, perm, 1)
b_known = float(np.abs(np.median(S[:, :3], 1) - S[:, 3:].mean(1))[fit].mean())   # 3 vs 2 reviews of one product
b_rand = float(np.abs(y[fi] - y[rng.permutation(fi)]).mean())    # random pairs
print(f'ERA model: OOF R2 {r2:.3f} | Laplace scales (years): predicted {b_pred:.2f}, known {b_known:.2f}, random {b_rand:.2f}')
known_date = np.full(N, np.nan); known_date[q_item[fi]] = y[fi]
known_all = np.full((N, TS_tr.shape[1]), np.nan); known_all[q_item[fi]] = TS_tr[fi]
np.savez(args.era_out + f'_{args.mode}.npz', pred=pred.astype(np.float32), known_date=known_date,
         b=np.array([b_pred, b_known, b_rand]))

# ---- rerank the top-K of the final ranking ----
U = np.load(args.union)
C, valid, base, qidx = U['cands'], U['valid'], U['base'], U['qidx']
sc = np.where(valid, base, -np.inf)
K = args.pool if args.cut_out else args.topk
o = np.argsort(-sc, 1)[:, :K]
Ck = np.take_along_axis(C, o, 1); Bk = np.take_along_axis(sc, o, 1)
Z = (Bk - Bk.mean(1, keepdims=True)) / (Bk.std(1, keepdims=True) + 1e-9)
Qd = TS_tr[qidx] if args.mode == 'val' else TS_te[qidx]                # (n, m) query review dates, NaN = missing
no_date = np.isnan(Qd).all(1)
if no_date.any():
    print(f'ERA: {int(no_date.sum())} queries have no review date -> no era adjustment for them')
import warnings
with warnings.catch_warnings():
    warnings.simplefilter('ignore', RuntimeWarning)
    q_med = np.nanmedian(Qd, 1)[:, None]
llr = lambda gap, b: -np.abs(gap) / b + np.abs(gap) / b_rand - np.log(b / b_rand)
if item_scale is None:
    L_pred = np.nan_to_num(llr(pred[Ck] - q_med, b_pred), nan=0.0)
else:   # per-item scale, kept below the random-pair scale so that a closer date never counts against an item
    L_pred = np.nan_to_num(llr(pred[Ck] - q_med, np.minimum(item_scale, 0.9 * b_rand)[Ck]), nan=0.0)
kn = ~np.isnan(known_date[Ck])
lam_known = args.lam if args.lam_known < 0 else args.lam_known
if args.known_feat == 'median':
    L_known = np.nan_to_num(llr(np.nan_to_num(known_date[Ck]) - q_med, b_known), nan=0.0)
else:
    L_known = np.zeros(Ck.shape)
    for st in range(0, len(Ck), 512):
        q_ = Qd[st:st + 512]
        pair = np.abs(np.nan_to_num(known_all[Ck[st:st + 512]])[:, :, :, None] - np.nan_to_num(q_)[:, None, None, :])
        ll = np.log(np.exp(-pair / args.kde_b).mean(2) / (2 * args.kde_b) + 1e-12)       # (b, K, m)
        w_ = (~np.isnan(q_))[:, None, :].astype(np.float64)                                # ignore missing query dates
        L_known[st:st + 512] = (ll * w_).sum(2) / np.maximum(w_.sum(2), 1) + np.log(2 * b_rand)
    L_known[no_date] = 0.0
if args.cut_out:
    # known = known train-review dates in the form given by --known_feat (median or kde), estimate for the rest
    assert args.cut_era != 'kde' or args.known_feat == 'kde', '--cut_era kde needs --known_feat kde'
    assert np.isfinite(Bk).all(), 'a query has fewer than --pool candidates'
    ERA = L_pred if args.cut_era == 'pred' else np.where(kn, L_known, L_pred)
    oc = np.argsort(-(Z + args.lam_cut * ERA), 1)[:, :args.topk]
    newc = np.take_along_axis(Ck, oc, 1)
    plain = Ck[:, :args.topk]
    changed = np.mean([len(set(a) - set(b)) for a, b in zip(newc.tolist(), plain.tolist())]) / args.topk
    print(f'ERA_CUT pool {K} -> top-{args.topk}, lam_cut {args.lam_cut}, era source {args.cut_era} (known_feat {args.known_feat}, era_cal {args.era_cal}): {changed:.3f} of the candidates differ from the plain '
          f'stage-1 top-{args.topk}; train products among them {np.take_along_axis(kn, oc, 1).mean():.3f} (plain {kn[:, :args.topk].mean():.3f})')
    if 'gold' in U.files and (U['gold'] >= 0).any():
        g_ = U['gold'][:, None]
        print(f'ERA_CUT gold among the candidates: plain {(plain == g_).any(1).mean():.4f} -> era cut {(newc == g_).any(1).mean():.4f} '
              f'(pool {(Ck == g_).any(1).mean():.4f})')
    np.savez(args.cut_out, split=U['split'], qidx=qidx, cands=newc)
    print('wrote', args.cut_out, newc.shape)
    print('ERA_CUT DONE')
    raise SystemExit(0)
# L_mix is scaled so that a single --lam multiplies it: known items get lam_known, the others lam
L_mix = np.where(kn, L_known * (lam_known / max(args.lam, 1e-9)), L_pred)
print(f'ERA known-date term: {args.known_feat} (kde_b {args.kde_b}), lam_known {lam_known}, lam (predicted) {args.lam}')
print(f'top-{K} candidates that are train products: {kn.mean():.3f}')


def top10(S):
    return np.take_along_axis(Ck, np.argsort(-S, 1)[:, :10], 1)


if args.dump:
    L_use = L_mix if args.known else L_pred
    np.savez(args.dump, split=U['split'], qidx=qidx, cands=Ck, Z=Z.astype(np.float32), L_pred=L_pred.astype(np.float32),
             L_mix=L_mix.astype(np.float32), known=kn, score=(Z + args.lam * L_use).astype(np.float32),
             gold=(U['gold'] if 'gold' in U.files else np.full(len(Ck), -1)))
    print('wrote', args.dump, Ck.shape, 'score = Z + %.2f * era' % args.lam)


if args.mode == 'val':
    gold = U['gold']
    hit = lambda S: (top10(S) == gold[:, None]).any(1)
    h0 = hit(Z); n = len(gold)
    fold = np.random.default_rng(0).permutation(n) % 2
    print(f'ERA val base R@10 {h0.mean():.4f} (gold in top-{K}: {(Ck == gold[:, None]).any(1).mean():.4f})')
    for nm, L in (('predicted only', L_pred), ('known dates for train products', L_mix)):
        res = {l: hit(Z + l * L) for l in (0.1, 0.2, 0.3, 0.5, 0.7, 1.0, 1.5)}
        cv = np.zeros(n, bool)
        for f in (0, 1):
            bl = max(res, key=lambda l: res[l][fold != f].mean()); cv[fold == f] = res[bl][fold == f]
        print(f'ERA val {nm:32s} ' + ' '.join(f'{l}:{v.mean():.4f}' for l, v in res.items()) +
              f' | CV2 {cv.mean():.4f} won {int((cv & ~h0).sum())} lost {int((h0 & ~cv).sum())}')
else:
    L = L_mix if args.known else L_pred
    t10 = top10(Z + args.lam * L)
    t10_0 = top10(Z)
    print(f'ERA test: lam {args.lam} known {args.known} | queries whose top-10 set changes '
          f'{np.mean([set(a) != set(b) for a, b in zip(t10.tolist(), t10_0.tolist())]):.3f} | top-1 changes '
          f'{(t10[:, 0] != t10_0[:, 0]).mean():.3f} | top-1 is a train product {kn[np.arange(len(Ck)), np.argsort(-(Z + args.lam * L), 1)[:, 0]].mean():.3f} '
          f'(before {kn[:, 0].mean():.3f})')
    out = args.out or os.path.join(OUT_DIR, 'submission_era.csv')
    ids = [c['item_id'] for c in cat]
    with open(out, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['query_id'] + [f'item_id_{k}' for k in range(1, 11)])
        for qi, row in zip(qidx, t10):
            assert len(set(row.tolist())) == 10
            w.writerow([test[qi]['query_id']] + [ids[k] for k in row])
    print('wrote', out, len(t10))
    save_manifest(os.path.basename(out).replace('.csv', ''), args, b_pred=b_pred, b_known=b_known, b_rand=b_rand, era_r2=r2)
print('ERA_RERANK DONE')
