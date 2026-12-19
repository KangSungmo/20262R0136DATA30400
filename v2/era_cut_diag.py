"""Diagnostic (CPU, val only): use the review-date signal ("era") BEFORE the cross-encoder cut.

Today:    stage-1 (BM25 + dense, inverted softmax) -> top-50 -> cross-encoder -> final fuse -> era rerank.
Question: if the era score also helps to CHOOSE the 50 candidates, does the final val R@10 go up?

The A1 experiment already scored the stage-1 top-100 of every val query with the cross-encoder
(val_cross_top100.npz), so any top-K cut taken INSIDE that top-100 can be evaluated without a GPU:
  cut score = z(stage-1 score over the top-100) + lam_cut * era LLR     -> keep K candidates
  -> the cross score is visible only for the kept K (exactly as in the pipeline) -> final fuse with the
     fixed final params -> era rerank (kde for train products, lam 1.0), as era_rerank.py does.
lam_cut = 0 must reproduce the current pipeline (printed as REPRO).
It also prints how far a cut over the WHOLE union could go (gold recall only; those pairs have no cross score).
Nothing is written except the log; the pipeline files are not touched.

  python era_cut_diag.py            (from v2/, needs bm25_topk, dense_val, val_cross_top100, test_cross,
                                     fuse_params_stage1.json, fuse_params_final.json in ../v2_outputs)
"""
import argparse, json, os, sys
import numpy as np
from common import load_all, load_split, doc_text, OUT_DIR

p = argparse.ArgumentParser()
p.add_argument('--dense', default=os.path.join(OUT_DIR, 'dense_val.npz'))
p.add_argument('--cross_val', default=os.path.join(OUT_DIR, 'val_cross_top100.npz'))
p.add_argument('--cross_test', default=os.path.join(OUT_DIR, 'test_cross.npz'))
p.add_argument('--stage1_params', default=os.path.join(OUT_DIR, 'fuse_params_stage1.json'))
p.add_argument('--final_params', default=os.path.join(OUT_DIR, 'fuse_params_final.json'))
p.add_argument('--bm25_k', type=int, default=200)
p.add_argument('--dense_k', type=int, default=200)
p.add_argument('--lam_era', type=float, default=1.0, help='weight of the era LLR in the last rerank (pipeline: 1.0)')
p.add_argument('--kde_b', type=float, default=1.0)
p.add_argument('--lams', default='0,0.2,0.3,0.5,0.7,1.0,1.5,2.0')
p.add_argument('--ks', default='50,40,30')
p.add_argument('--seen_sim', type=int, default=1, help='also simulate golds that ARE train products (see SEEN section)')
args = p.parse_args()

need = [os.path.join(OUT_DIR, 'bm25_topk.npz'), args.dense, args.cross_val, args.cross_test, args.stage1_params,
        args.final_params]
miss = [f for f in need if not os.path.exists(f)]
if miss:
    print('ERA_CUT_DIAG MISSING FILES:', miss)
    sys.exit(2)

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from scipy.sparse import hstack, csr_matrix

cat, train, test = load_all()
N = len(cat)
item_index = {c['item_id']: i for i, c in enumerate(cat)}
tr_ids, va_ids = load_split()
P1 = json.load(open(args.stage1_params)); PF = json.load(open(args.final_params))
print('stage-1 params', {k: P1[k] for k in ('w', 'a', 't')}, '| final params', {k: PF[k] for k in ('w', 'a', 't')})
assert len(P1['w']) == 2 and len(PF['w']) == 3, 'expected stage-1 = [bm25, dense], final = [bm25, dense, cross]'

# ---------- union candidates + features: same construction as fuse.py (val mode, no exclusion, no known feats) ----------
_bm = np.load(os.path.join(OUT_DIR, 'bm25_topk.npz')); bm = {k: _bm[k] for k in _bm.files}
d = {k: v for k, v in np.load(args.dense).items()}
val_rows = [i for i, q in enumerate(train) if q['query_id'] in va_ids]
gold = np.array([item_index[train[i]['item_id']] for i in val_rows])
src = [('train', i) for i in val_rows] + [('test', j) for j in range(len(test))]
n_eval, nq = len(val_rows), len(src)
cand = [list(bm[s + '_idx'][i][:args.bm25_k]) for s, i in src]
D = d['doc_emb'].astype(np.float32)
Qall = np.stack([d['train_emb' if s == 'train' else 'test_emb'][i] for s, i in src]).astype(np.float32)
for st in range(0, nq, 2048):
    S = Qall[st:st + 2048] @ D.T
    top = np.argpartition(-S, args.dense_k, axis=1)[:, :args.dense_k]
    for k, r in enumerate(range(st, min(st + 2048, nq))):
        cand[r].extend(top[k].tolist())
L = max(len(set(c)) for c in cand)
C = np.full((nq, L), -1, np.int64)
for r in range(nq):
    u = list(dict.fromkeys(cand[r]))
    C[r, :len(u)] = u
valid = C >= 0
Cs = np.where(valid, C, 0)
print('queries', nq, 'candidate width', L)


def zscore(X):
    m = np.where(valid, X, 0).sum(1, keepdims=True) / valid.sum(1, keepdims=True)
    v = np.where(valid, (X - m) ** 2, 0).sum(1, keepdims=True) / valid.sum(1, keepdims=True)
    return np.where(valid, (X - m) / np.sqrt(v + 1e-9), 0)


def inv_softmax(Z, a, t):
    X = np.where(valid, Z / t, -np.inf)
    E = np.exp(X - X[valid].max())
    cs = np.bincount(Cs[valid], weights=E[valid], minlength=N)
    return np.where(valid, Z - a * t * np.log(cs[Cs] + 1e-30), -np.inf)


bm_s = np.zeros((nq, L), np.float32)
for r, (s, i) in enumerate(src):
    lookup = dict(zip(bm[s + '_idx'][i].tolist(), bm[s + '_score'][i].tolist()))
    floor = float(bm[s + '_score'][i][-1])
    bm_s[r] = [lookup.get(int(c), floor) for c in Cs[r]]
f_bm = zscore(np.log1p(bm_s))
ds = np.zeros((nq, L), np.float32)
for st in range(0, nq, 512):
    ds[st:st + 512] = np.einsum('qd,qkd->qk', Qall[st:st + 512], D[Cs[st:st + 512]])
f_dn = zscore(ds)
del Qall, ds, bm_s

S1 = inv_softmax(zscore(P1['w'][0] * f_bm + P1['w'][1] * f_dn), P1['a'], P1['t'])     # stage-1 ranking score
gpos = (Cs[:n_eval] == gold[:, None]) & valid[:n_eval]
in_union = gpos.any(1)
r1 = np.argsort(np.argsort(-S1[:n_eval], 1), 1)                                          # stage-1 rank of every candidate
g_rank1 = np.where(in_union, (r1 * gpos).sum(1), 10 ** 6)
print(f'stage-1 gold recall: @50 {(g_rank1 < 50).mean():.4f} @100 {(g_rank1 < 100).mean():.4f} '
      f'@200 {(g_rank1 < 200).mean():.4f} union {in_union.mean():.4f}')

# ---------- cross scores: val = A1 top-100 file, test = main top-50 file ----------
def load_cross(f):
    z = np.load(f); rows = {}
    for sp, qi, cr, sr in zip(z['split'], z['qidx'], z['cands'], z['scores']):
        rows.setdefault((str(sp), int(qi)), {}).update(zip(cr.tolist(), sr.tolist()))
    return rows


cross_rows = load_cross(args.cross_test); cross_rows.update(load_cross(args.cross_val))
cr_raw = np.zeros((nq, L), np.float32); has = np.zeros((nq, L), bool)
for r, key in enumerate(src):
    dd = cross_rows.get((key[0], int(key[1])), {})
    row = [dd.get(int(c)) for c in Cs[r]]
    has[r] = [v is not None for v in row]
    cr_raw[r] = [0.0 if v is None else v for v in row]
hv = has[:n_eval]
print(f'val cross coverage: scored candidates per query {hv.sum(1).mean():.1f} | of the stage-1 top-50 {(hv & (r1 < 50)).sum(1).mean():.1f} '
      f'| of the stage-1 top-100 {(hv & (r1 < 100)).sum(1).mean():.1f} | gold has a cross score {(hv & gpos).any(1).mean():.4f}')
if (hv & (r1 < 50)).sum(1).mean() < 49:
    print('WARNING: the cross file does not cover this stage-1 top-50 -> REPRO will be off; check --dense / --stage1_params')

# ---------- era model (same as era_rerank.py, val mode: only split-train products are "known") ----------
year = lambda q: np.array([r['timestamp'] for r in q['reviews']], np.float64) / 864e5 / 365.25 + 1970
TS = np.stack([year(q) for q in train])
q_item = np.array([item_index[q['item_id']] for q in train])
fit = np.array([q['query_id'] in tr_ids for q in train]); fi = np.where(fit)[0]
rng = np.random.default_rng(42)
Xw = TfidfVectorizer(sublinear_tf=True, min_df=3, ngram_range=(1, 2), max_features=400000).fit_transform(
    [doc_text(c, 1000) for c in cat])
Xc = TfidfVectorizer(sublinear_tf=True, min_df=5, analyzer='char', ngram_range=(1, 3), lowercase=False,
                     max_features=200000).fit_transform([c['title'] + ' | ' + (c.get('features') or '')[:300] for c in cat])
ln = lambda f: np.array([len((c.get(f) or '').split()) for c in cat], np.float64)
num = np.log1p(np.c_[ln('title'), ln('features'), ln('description')]); num = (num - num.mean(0)) / num.std(0)
X = hstack([Xw, Xc, csr_matrix(num)]).tocsr()
y = np.median(TS, 1)
oof = np.zeros(len(fi))
for a_, b_ in KFold(5, shuffle=True, random_state=42).split(fi):
    oof[b_] = Ridge(alpha=1.0).fit(X[q_item[fi[a_]]], y[fi[a_]]).predict(X[q_item[fi[b_]]])
pred = Ridge(alpha=1.0).fit(X[q_item[fi]], y[fi]).predict(X)
b_pred = float(np.abs(y[fi] - oof).mean()); b_rand = float(np.abs(y[fi] - y[rng.permutation(fi)]).mean())
print(f'ERA model: Laplace scales (years) predicted {b_pred:.2f}, random {b_rand:.2f}')
known_all = np.full((N, 5), np.nan); known_all[q_item[fi]] = TS[fi]
Qd = TS[val_rows]; q_med = np.median(Qd, 1)[:, None]
Cv, Vv = Cs[:n_eval], valid[:n_eval]
gap = pred[Cv] - q_med
L_pred = -np.abs(gap) / b_pred + np.abs(gap) / b_rand - np.log(b_pred / b_rand)
L_known = np.zeros(Cv.shape)
for st in range(0, n_eval, 256):
    pair = np.abs(np.nan_to_num(known_all[Cv[st:st + 256]])[:, :, :, None] - Qd[st:st + 256][:, None, None, :])
    L_known[st:st + 256] = np.log(np.exp(-pair / args.kde_b).mean(2) / (2 * args.kde_b) + 1e-12).mean(2) + np.log(2 * b_rand)
ERA = np.where(np.isnan(known_all[Cv][:, :, 0]), L_pred, L_known)                        # (n_eval, L)

# ---------- evaluation of one candidate cut ----------
fold = np.random.default_rng(0).permutation(n_eval) % 2


def evaluate(keep, era=None):
    """keep: (n_eval, L) bool, the candidates of each val query that get a cross score.
    era: era LLR matrix used by the last rerank (default: the 5-date val matrix ERA).
    Returns hits of (final fuse) and (final fuse + era rerank of its top-50), as in the pipeline."""
    era = ERA if era is None else era
    h_ = has.copy(); h_[:n_eval] = keep & hv
    lo = np.where(h_, cr_raw, np.inf).min(1, keepdims=True) - 1.0
    f_cr = zscore(np.where(h_, cr_raw, np.where(np.isfinite(lo), lo, 0.0)))
    F = inv_softmax(zscore(PF['w'][0] * f_bm + PF['w'][1] * f_dn + PF['w'][2] * f_cr), PF['a'], PF['t'])[:n_eval]
    o = np.argsort(-F, 1)[:, :50]
    Ck = np.take_along_axis(Cv, o, 1); Bk = np.take_along_axis(F, o, 1)
    Z = (Bk - Bk.mean(1, keepdims=True)) / (Bk.std(1, keepdims=True) + 1e-9)
    hit = lambda S_: (np.take_along_axis(Ck, np.argsort(-S_, 1)[:, :10], 1) == gold[:, None]).any(1)
    return hit(Z), hit(Z + args.lam_era * np.take_along_axis(era, o, 1))


def cut(score, K, pool):
    """top-K of `score` inside `pool` (bool mask) -> bool mask"""
    s = np.where(pool, score, -np.inf)
    o = np.argsort(-s, 1)[:, :K]
    m = np.zeros(s.shape, bool); np.put_along_axis(m, o, True, 1)
    return m & pool


S1v = S1[:n_eval]
pool100 = Vv & (r1 < 100) & hv                    # stage-1 top-100 that A1 scored
mu = np.where(pool100, S1v, 0).sum(1, keepdims=True) / np.maximum(pool100.sum(1, keepdims=True), 1)
sd = np.sqrt(np.where(pool100, (S1v - mu) ** 2, 0).sum(1, keepdims=True) / np.maximum(pool100.sum(1, keepdims=True), 1))
Z1 = (S1v - mu) / (sd + 1e-9)                     # stage-1 score on the scale of each query's top-100

base_keep = cut(S1v, 50, Vv)
b0, b1 = evaluate(base_keep)
print(f'REPRO current pipeline (stage-1 top-50, no era in the cut): final R@10 {b0.mean():.4f} (expect 0.7310) '
      f'| + era rerank {b1.mean():.4f} (expect ~0.7675) | gold in the 50: {(base_keep & gpos).any(1).mean():.4f}')
a0, a1 = evaluate(pool100)
print(f'CONTROL cross on the whole stage-1 top-100 (A1, 2x cross cost): final R@10 {a0.mean():.4f} | + era rerank {a1.mean():.4f} '
      f'| gold in the 100: {(pool100 & gpos).any(1).mean():.4f}')

lams = [float(x) for x in args.lams.split(',')]
for K in [int(x) for x in args.ks.split(',')]:
    print(f'== era-aware cut: keep K={K} of the stage-1 top-100 (cross cost x{K / 50:.1f})')
    res = {}
    for lam in lams:
        keep = cut(Z1 + lam * ERA, K, pool100)
        h0, h1 = evaluate(keep)
        res[lam] = h1
        print(f'ERA_CUT K={K} lam_cut={lam:<4}: gold in the K {(keep & gpos).any(1).mean():.4f} | final R@10 {h0.mean():.4f} '
              f'| + era rerank {h1.mean():.4f} ({(h1.mean() - b1.mean()) * 100:+.2f}pt vs current; won {int((h1 & ~b1).sum())} '
              f'lost {int((b1 & ~h1).sum())}) | pairs not in the current top-50: {1 - (keep & base_keep).sum() / keep.sum():.3f}')
    cv = np.zeros(n_eval, bool)
    for f in (0, 1):
        bl = max(lams, key=lambda l: res[l][fold != f].mean()); cv[fold == f] = res[bl][fold == f]
    d_ = cv.astype(float) - b1.astype(float)
    bs = np.random.default_rng(1).integers(0, n_eval, (2000, n_eval))
    ci = np.percentile(d_[bs].mean(1), [2.5, 97.5]) * 100
    print(f'ERA_CUT_CV K={K}: lam_cut picked on the other half -> R@10 {cv.mean():.4f} vs current {b1.mean():.4f} '
          f'({d_.mean() * 100:+.2f}pt, 95% CI [{ci[0]:+.2f}, {ci[1]:+.2f}], won {int((cv & ~b1).sum())} lost {int((b1 & ~cv).sum())})')

# ---------- SEEN-gold simulation ----------
# On val the gold is never a train product, so the harsh known-date term (kde) can only reject WRONG candidates.
# On the real test ~40% of the golds are train products: their own known dates then enter the cut, and a gold whose
# train-review dates sit far from the query's dates could be cut away before the cross-encoder ever sees it.
# Simulation (date side only; text scores unchanged): split each val query's five dates into 3 "query" dates and
# 2 "known" dates of its gold (the real test has 5 known dates, so this is pessimistic for the kde).
#   unseen3 : gold treated as unseen (predicted era), query has 3 dates     -> reference for the 3-date setting
#   seen    : gold is a known product with the 2 held-out dates
# Cut variants:  kde  = the adopted cut (known products use their dates in the cut)
#                pred = the cut uses only the PREDICTED era for every product (known dates enter only the final rerank)
if args.seen_sim:
    perm = np.argsort(np.random.default_rng(7).random(Qd.shape), 1)
    Qp = np.take_along_axis(Qd, perm, 1); Q3, G2 = Qp[:, :3], Qp[:, 3:]
    lb = np.log(2 * b_rand)

    def era_mats(Qdates, gold_known=None):
        qm = np.median(Qdates, 1)[:, None]
        g_ = pred[Cv] - qm
        Lp = -np.abs(g_) / b_pred + np.abs(g_) / b_rand - np.log(b_pred / b_rand)
        Lk = np.zeros(Cv.shape)
        for st in range(0, n_eval, 256):
            pr = np.abs(np.nan_to_num(known_all[Cv[st:st + 256]])[:, :, :, None] - Qdates[st:st + 256][:, None, None, :])
            Lk[st:st + 256] = np.log(np.exp(-pr / args.kde_b).mean(2) / (2 * args.kde_b) + 1e-12).mean(2) + lb
        E = np.where(np.isnan(known_all[Cv][:, :, 0]), Lp, Lk)
        if gold_known is not None:
            pg = np.abs(gold_known[:, :, None] - Qdates[:, None, :])                      # (n, known dates, query dates)
            Lg = np.log(np.exp(-pg / args.kde_b).mean(1) / (2 * args.kde_b) + 1e-12).mean(1) + lb
            E = np.where(gpos, Lg[:, None], E)
        return E, Lp

    E_u3, Lp3 = era_mats(Q3)
    E_seen, _ = era_mats(Q3, G2)
    ge = lambda E: np.array([E[q][gpos[q]][0] for q in np.where(in_union)[0]])
    print(f'== SEEN simulation (3 query dates): gold era LLR  unseen(predicted) mean {ge(E_u3).mean():+.2f} | seen(2 known dates) '
          f'mean {ge(E_seen).mean():+.2f}, share below -1: {(ge(E_seen) < -1).mean():.3f}, below -3: {(ge(E_seen) < -3).mean():.3f}')
    base = {'unseen3': evaluate(base_keep, E_u3)[1], 'seen': evaluate(base_keep, E_seen)[1]}
    print(f'SEEN_BASE no era in the cut: unseen3 R@10 {base["unseen3"].mean():.4f} | seen R@10 {base["seen"].mean():.4f} '
          f'| 60/40 mix {0.6 * base["unseen3"].mean() + 0.4 * base["seen"].mean():.4f}')
    for var in ('kde', 'pred'):
        for lam in lams:
            if lam == 0:
                continue
            out = {}
            for mode, E in (('unseen3', E_u3), ('seen', E_seen)):
                keep = cut(Z1 + lam * (E if var == 'kde' else Lp3), 50, pool100)
                h = evaluate(keep, E)[1]
                out[mode] = (h, (keep & gpos).any(1).mean())
            du = (out['unseen3'][0].mean() - base['unseen3'].mean()) * 100
            dsn = (out['seen'][0].mean() - base['seen'].mean()) * 100
            print(f'SEEN_CUT cut={var:4s} lam_cut={lam:<4}: unseen3 R@10 {out["unseen3"][0].mean():.4f} ({du:+.2f}pt, gold in 50 '
                  f'{out["unseen3"][1]:.4f}) | seen R@10 {out["seen"][0].mean():.4f} ({dsn:+.2f}pt, gold in 50 {out["seen"][1]:.4f}, '
                  f'won {int((out["seen"][0] & ~base["seen"]).sum())} lost {int((base["seen"] & ~out["seen"][0]).sum())}) '
                  f'| 60/40 mix {0.6 * du + 0.4 * dsn:+.2f}pt')

# ---------- how far could a cut over the whole union go? (recall only: those pairs have no cross score) ----------
top200 = Vv & (r1 < 200)
mu = np.where(top200, S1v, 0).sum(1, keepdims=True) / top200.sum(1, keepdims=True)
sd = np.sqrt(np.where(top200, (S1v - mu) ** 2, 0).sum(1, keepdims=True) / top200.sum(1, keepdims=True))
Z2 = (S1v - mu) / (sd + 1e-9)
print('== recall only: era-aware top-50 taken from the stage-1 top-200 / the whole union (new pairs would need the GPU)')
for lam in lams:
    k200 = cut(Z2 + lam * ERA, 50, top200); kall = cut(Z2 + lam * ERA, 50, Vv)
    print(f'ERA_CUT_RECALL lam_cut={lam:<4}: gold@50 from top-200 {(k200 & gpos).any(1).mean():.4f} (pairs without a cross score '
          f'{(k200 & ~hv).sum() / k200.sum():.3f}) | from the union {(kall & gpos).any(1).mean():.4f} (pairs without a cross score '
          f'{(kall & ~hv).sum() / kall.sum():.3f})')
print('ERA_CUT_DIAG DONE')
