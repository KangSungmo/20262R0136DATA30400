"""Stage 2: candidate union, score fusion, train-item exclusion, inverted softmax.

Two facts about the data drive this stage:
 1. The 20k train products are all distinct and the catalog has 50k items, so a test
    query's product is (almost surely) not one of the train products -> drop them.
 2. Test queries are about distinct products too. If many queries like the same item,
    it is probably a generic "hub" item; if one query likes it far more than all
    others, it probably belongs to that query. Inverted softmax (one Sinkhorn column
    step) turns this into a score correction:
        s'(q,i) = z(q,i) - a * t * log sum_{q'} exp(z(q',i)/t)
    computed jointly over all evaluated queries (val + test, or test).

--mode val : evaluate on the 2k val split (pool excludes the 18k split-train products,
             normalization runs over val + test queries) and grid-search weights.
--mode test: write the Kaggle CSV with the chosen weights.
"""
import argparse, csv, json, os, sys
import numpy as np
from common import load_all, load_split, OUT_DIR, save_manifest

p = argparse.ArgumentParser()
p.add_argument('--mode', default='val', choices=['val', 'test'])
p.add_argument('--dense', nargs='*', default=[], help='dense npz files (same tag order in val/test)')
p.add_argument('--bm25_k', type=int, default=200)
p.add_argument('--dense_k', type=int, default=200)
p.add_argument('--params', default=os.path.join(OUT_DIR, 'fuse_params.json'))
p.add_argument('--out', default='')
p.add_argument('--save_cands', type=int, default=0, help='save top-N fused candidates for reranking')
p.add_argument('--pseudo_out', default='', help='write confident test pairs (test mode)')
p.add_argument('--exclude_train', type=int, default=int(os.environ.get('EXCLUDE_TRAIN', 0)),
               help='1 = drop train products from candidates. Kaggle showed test products DO overlap train, so default 0')
p.add_argument('--known', type=int, default=0,
               help='1 = add known-review features for products that appear in train (rev_topk.npz needed)')
p.add_argument('--w_rev', type=float, default=0.5, help='BM25 review<->train-review weight')
p.add_argument('--w_rev_dense', type=float, default=0.0, help='dense review<->train-review weight')
p.add_argument('--w_time', type=float, default=0.3, help='median review-date proximity weight')
p.add_argument('--w_near', type=float, default=0.3, help='nearest review-date proximity weight')
p.add_argument('--cross', nargs='*', default=[], help='cross-encoder score npz files from cross_rerank.py')
p.add_argument('--attn', nargs='*', default=[], help='attention-reranker score files from attn_feat.py (val+test), '
               'added as one more fused signal')
p.add_argument('--cands_tag', default='', help='suffix for saved candidate files, e.g. _top100 -> val_cands_top100.npz')
p.add_argument('--save_union', default='',
               help='write the whole candidate union + final fused score (input of attn_rerank.py)')
p.add_argument('--funnel', type=int, default=1, help='val: print gold recall@k of the fused ranking (experiment A0)')
p.add_argument('--cv', type=int, default=0, help='val: also 2-fold CV (tune weights/a/t on one half of the val queries, '
               'score the other half) -> honest R@10 without selection bias')
p.add_argument('--assign_diag', type=int, default=0, help='val: Sinkhorn k-step / lock / Hungarian diagnostics '
               '(assign_lib.py) on the best fused score')
p.add_argument('--hits_out', default='', help='val: write per-query top-10 hits (in-sample best and CV) to this json')
p.add_argument('--bn_dump', default='', help='val: write the bottleneck-analysis dump (per-query gold ranks per signal, '
               'top-K lists with every signal, item hub statistics, test top-10) to this npz')
p.add_argument('--bn_k', type=int, default=100)
p.add_argument('--bg_n', type=int, default=-1, help='val: use only this many random test rows as inverted-softmax background (-1 = all)')
p.add_argument('--bg_seed', type=int, default=0)
p.add_argument('--bg_train', type=int, default=0, help='val: add this many split-train queries as extra background rows (diagnostic only)')
p.add_argument('--val_alone', type=int, default=0, help='val: inverted softmax over the val queries only (no test rows): '
               'what happens when the pipeline is run on a small stand-alone query file')
p.add_argument('--bias_diag', type=int, default=0, help='val: run bias_diag.py (CE-version blends / separate signals / '
               'cascade / ce_r1 bias removal / per-signal hub correction) on the fused features and exit')
p.add_argument('--ce', nargs='*', default=[], help='bias_diag: name=val_cross file per CE version, e.g. old=... ce_r1=...')
p.add_argument('--negs', default='', help='bias_diag: negs.npz of the retrained CE whose bias is removed')
p.add_argument('--negs_name', default='ce_r1')
p.add_argument('--negs_hard', type=int, default=10, help='bias_diag: hard negatives per group in --negs')
p.add_argument('--bn_fixed', default='', help='val: skip the weight search and use this params json (w, a, t)')
args = p.parse_args()

cat, train, test = load_all()
N = len(cat)
ids = [c['item_id'] for c in cat]
item_index = {c: i for i, c in enumerate(ids)}
tr_ids, va_ids = load_split()
_bm = np.load(os.path.join(OUT_DIR, 'bm25_topk.npz'))
bm = {k: _bm[k] for k in _bm.files}
dense = [{k: v for k, v in np.load(f).items()} for f in args.dense]

banned = np.zeros(N, bool)
if args.mode == 'val':
    val_rows = [i for i, q in enumerate(train) if q['query_id'] in va_ids]
    for q in train:
        if args.exclude_train and q['query_id'] in tr_ids:
            banned[item_index[q['item_id']]] = True
    gold = np.array([item_index[train[i]['item_id']] for i in val_rows])
    # rows: ('train', i) for val, then ('test', j)
    _bg = [] if args.val_alone else [('test', j) for j in range(len(test))]
    if args.bg_n >= 0 and not args.val_alone:  # background-size diagnostic: random subset of the test rows
        _bg = [_bg[j] for j in sorted(np.random.RandomState(args.bg_seed).permutation(len(_bg))[:args.bg_n].tolist())]
    if args.bg_train:  # stress test: split-train queries as extra background rows (no cross scores for them)
        _bg += [('train', i) for i, q in enumerate(train) if q['query_id'] in tr_ids][:args.bg_train]
    src = [('train', i) for i in val_rows] + _bg
    n_eval = len(val_rows)
else:
    for q in train:
        if args.exclude_train:
            banned[item_index[q['item_id']]] = True
    src = [('test', j) for j in range(len(test))]
    n_eval = 0
allowed = np.where(~banned)[0]
print('queries', len(src), 'allowed items', len(allowed))


def qemb(d, s, i):
    return d['train_emb' if s == 'train' else 'test_emb'][i]


# ---- candidates per query (union of BM25 and each dense top-k) ----
nq = len(src)
cand = [None] * nq
for r, (s, i) in enumerate(src):
    b = bm[s + '_idx'][i]
    cand[r] = list(b[~banned[b]][:args.bm25_k])
dense_full = []  # per dense model: score matrix over allowed items, chunked top-k
for d in dense:
    D = d['doc_emb'][allowed].astype(np.float32)
    Qall = np.stack([qemb(d, s, i) for s, i in src]).astype(np.float32)
    for st in range(0, nq, 2048):
        S = Qall[st:st + 2048] @ D.T
        top = np.argpartition(-S, args.dense_k, axis=1)[:, :args.dense_k]
        for k, r in enumerate(range(st, min(st + 2048, nq))):
            cand[r].extend(allowed[top[k]].tolist())
    dense_full.append((Qall, d['doc_emb'].astype(np.float32)))
# ---- known-review signals (train products whose five reviews we already have) ----
if args.known:
    known_q = np.array([i for i, q in enumerate(train) if args.mode == 'test' or q['query_id'] in tr_ids])
    is_known_q = np.zeros(len(train), bool); is_known_q[known_q] = True
    q_item = np.array([item_index[q['item_id']] for q in train])
    _rv = np.load(os.path.join(OUT_DIR, 'rev_topk.npz')); rv = {k: _rv[k] for k in _rv.files}
    rev_bm, rev_dn = [], []
    for r, (s, i) in enumerate(src):
        tq, ts = rv[s + '_idx'][i], rv[s + '_score'][i]
        m = is_known_q[tq]
        d = {}
        for it, v in zip(q_item[tq[m]].tolist(), ts[m].tolist()):
            d.setdefault(it, v)
        rev_bm.append((d, float(ts[m][-1]) if m.any() else 0.0))
        cand[r].extend(list(d)[:50])
    for d_ in dense:
        TE = d_['train_emb'][known_q].astype(np.float32)
        Qall = np.stack([qemb(d_, s, i) for s, i in src]).astype(np.float32)
        for st in range(0, nq, 2048):
            S = Qall[st:st + 2048] @ TE.T
            top = np.argsort(-S, 1)[:, :50]
            for k, r in enumerate(range(st, min(st + 2048, nq))):
                d = {}
                for j in top[k]:
                    d.setdefault(int(q_item[known_q[j]]), float(S[k, j]))
                rev_dn.append((d, float(S[k, top[k][-1]])))
                cand[r].extend(list(d))
        break  # first dense model only
    # review dates (days): per train product, its five dates; per query, its five dates
    days = lambda q: np.array([r['timestamp'] for r in q['reviews']], np.float64) / 864e5
    item_days = np.full((N, 5), np.nan)
    for j in known_q:
        item_days[q_item[j]] = days(train[j])
    q_days = np.stack([days(train[i] if s == 'train' else test[i]) for s, i in src])
L = max(len(set(c)) for c in cand)
C = np.full((nq, L), -1, np.int64)
for r in range(nq):
    u = list(dict.fromkeys(cand[r]))
    C[r, :len(u)] = u
valid = C >= 0
Cs = np.where(valid, C, 0)
print('candidate width', L)

# ---- feature scores on candidates ----
def zscore(X):
    m = np.where(valid, X, 0).sum(1, keepdims=True) / valid.sum(1, keepdims=True)
    v = np.where(valid, (X - m) ** 2, 0).sum(1, keepdims=True) / valid.sum(1, keepdims=True)
    return np.where(valid, (X - m) / np.sqrt(v + 1e-9), 0)


bm_s = np.zeros((nq, L), np.float32)
for r, (s, i) in enumerate(src):
    lookup = dict(zip(bm[s + '_idx'][i].tolist(), bm[s + '_score'][i].tolist()))
    floor = float(bm[s + '_score'][i][-1])
    bm_s[r] = [lookup.get(int(c), floor) for c in Cs[r]]
feats = [zscore(np.log1p(bm_s))]
for Qall, Dall in dense_full:
    ds = np.zeros((nq, L), np.float32)
    for st in range(0, nq, 512):
        ds[st:st + 512] = np.einsum('qd,qkd->qk', Qall[st:st + 512], Dall[Cs[st:st + 512]])
    feats.append(zscore(ds))
names = ['bm25'] + [os.path.basename(f) for f in args.dense]
# cross-encoder scores exist only for the reranked top-N; other candidates get the row minimum
# and are pushed to the bottom (the reranked set already contains the strongest candidates).
cross_rows = {}
for f in args.cross:
    z = np.load(f)
    for sp, qi, cands_row, sc_row in zip(z['split'], z['qidx'], z['cands'], z['scores']):
        cross_rows.setdefault((str(sp), int(qi)), {}).update(zip(cands_row.tolist(), sc_row.tolist()))
if cross_rows:
    cr = np.zeros((nq, L), np.float32)
    has = np.zeros((nq, L), bool)
    for r, key in enumerate(src):
        d = cross_rows.get((key[0], int(key[1])), {})
        if d:
            row = [d.get(int(c)) for c in Cs[r]]
            lo = min(d.values()) - 1.0
            cr[r] = [lo if v is None else v for v in row]
            has[r] = [v is not None for v in row]
    print('cross coverage of rows', np.mean([bool(cross_rows.get((k[0], int(k[1])))) for k in src]))
    feats.append(zscore(cr))
    names.append('cross')


def score_feature(files):
    """per-candidate scores from npz files (split, qidx, cands, scores); missing candidates get row min - 1"""
    rows = {}
    for f in files:
        z = np.load(f)
        for sp, qi, cands_row, sc_row in zip(z['split'], z['qidx'], z['cands'], z['scores']):
            rows.setdefault((str(sp), int(qi)), {}).update(zip(cands_row.tolist(), sc_row.tolist()))
    X = np.zeros((nq, L), np.float32)
    for r, key in enumerate(src):
        d = rows.get((key[0], int(key[1])), {})
        if d:
            lo = min(d.values()) - 1.0
            X[r] = [d.get(int(c), lo) for c in Cs[r]]
    return X, np.mean([bool(rows.get((k[0], int(k[1])))) for k in src])


if args.attn:
    A_, cov = score_feature(args.attn)
    print('attn coverage of rows', cov)
    feats.append(zscore(A_))
    names.append('attn')


known_feats = []
if args.known:
    def from_dict(lst):
        X = np.zeros((nq, L), np.float32)
        for r, (d, floor) in enumerate(lst):
            X[r] = [d.get(int(c), floor) for c in Cs[r]]
        return X
    known_feats.append((args.w_rev, zscore(np.log1p(np.maximum(from_dict(rev_bm), 0)))))
    if rev_dn and args.w_rev_dense:
        known_feats.append((args.w_rev_dense, zscore(from_dict(rev_dn))))
    tmed = np.full((nq, L), np.nan); tnear = np.full((nq, L), np.nan)
    item_med = np.median(item_days, 1)                     # nan for products without train reviews
    q_med = np.median(q_days, 1)
    tmed = -np.log1p(np.abs(item_med[Cs] - q_med[:, None]))
    for st in range(0, nq, 1024):
        A = item_days[Cs[st:st + 1024]]                     # (b, L, 5)
        B = q_days[st:st + 1024][:, None, None, :]          # (b, 1, 1, 5)
        tnear[st:st + 1024] = -np.log1p(np.abs(A[..., None] - B).min(axis=(2, 3)))
    for w_, T in [(args.w_time, tmed), (args.w_near, tnear)]:
        lo = np.nanmin(np.where(valid, T, np.nan), 1, keepdims=True)  # unknown products get the row minimum
        T = np.nan_to_num(np.where(np.isnan(T), lo, T), nan=0.0)
        known_feats.append((w_, zscore(T)))
    print('known-review features on; weights', [w for w, _ in known_feats])


def inv_softmax(Z, a, t):
    X = np.where(valid, Z / t, -np.inf)
    E = np.exp(X - X[valid].max())
    cs = np.bincount(Cs[valid], weights=E[valid], minlength=N)
    return np.where(valid, Z - a * t * np.log(cs[Cs] + 1e-30), -np.inf)


def top10(score):
    score = np.where(valid, score, -np.inf)
    o = np.argsort(-score, 1)[:, :10]
    return np.take_along_axis(Cs, o, 1)


SEL = [np.arange(n_eval)]  # val queries the search scores (changed by --cv)


def hits(score):
    t = top10(score)[:n_eval]
    return np.array([g in row for g, row in zip(gold, t)])


def recall(score):
    return float(hits(score)[SEL[0]].mean())


USE_KNOWN = [args.mode == 'test']  # val products never have train reviews: tune base weights without them


def fused(w):
    base = zscore(sum(wi * f for wi, f in zip(w, feats)))
    if known_feats and USE_KNOWN[0]:
        base = zscore(base + sum(wk * f for wk, f in known_feats))
    return base


if args.mode == 'val':
    print('candidate recall (gold in union):', float(np.mean([g in C[r] for r, g in enumerate(gold)])))
    for n, f in zip(names, feats):
        print(f'{n:30s} raw {recall(f):.4f}  inv-softmax {recall(inv_softmax(f, 0.8, 1.0)):.4f}')
    if args.bias_diag:
        import bias_diag
        bias_diag.run(globals())
        sys.exit(0)
    import itertools
    steps = np.arange(0, 1.01, 0.1 if len(feats) <= 4 else 0.2)
    grid_w = [list(w) + [round(1 - sum(w), 2)] for w in itertools.product(steps, repeat=len(feats) - 1)
              if sum(w) <= 1.0 + 1e-9]

    def search(verbose=True):
        # 1) weights with a default inverted-softmax setting, 2) then (a, t) for the best weights
        best = (0, None)
        for w in grid_w:
            rc = recall(inv_softmax(fused(w), 0.8, 1.0))
            if rc > best[0]:
                best = (rc, dict(w=[float(x) for x in w], a=0.8, t=1.0))
        if verbose:
            print('weight search', best)
        F_ = fused(best[1]['w'])
        for a in [0.4, 0.6, 0.8, 1.0]:
            for t in [0.3, 0.5, 0.7, 1.0, 1.5, 2.0]:
                rc = recall(inv_softmax(F_, a, t))
                if rc > best[0]:
                    best = (rc, dict(best[1], a=a, t=t))
        return best, F_

    if args.bn_fixed:
        P0 = json.load(open(args.bn_fixed))
        F_ = fused(P0['w'])
        best = (recall(inv_softmax(F_, P0['a'], P0['t'])), dict(w=P0['w'], a=P0['a'], t=P0['t']))
        print('fixed params', best)
    else:
        best, F_ = search()
    in_hits = hits(inv_softmax(F_, best[1]['a'], best[1]['t']))
    oof = None
    if args.cv:
        fold = np.random.default_rng(0).permutation(n_eval) % 2  # same split in every run -> paired comparison
        oof = np.zeros(n_eval, bool)
        for f in (0, 1):
            SEL[0] = np.where(fold != f)[0]
            b, Fb = search(verbose=False)
            h = hits(inv_softmax(Fb, b[1]['a'], b[1]['t']))
            oof[fold == f] = h[fold == f]
            print(f'CV fold {f}: tuned on other half -> w {b[1]["w"]} a {b[1]["a"]} t {b[1]["t"]} '
                  f'(in-half {b[0]:.4f}) | held-out half R@10 {h[fold == f].mean():.4f}')
        SEL[0] = np.arange(n_eval)
        print(f'CV2 held-out R@10 {oof.mean():.4f}  (in-sample best {best[0]:.4f})')
    if args.assign_diag:
        import assign_lib as AL
        vrows = np.arange(n_eval)
        a0, t0 = best[1]['a'], best[1]['t']
        print(f'== ASSIGN diag on the best fused score (w {best[1]["w"]}); column steps over val+test rows as in '
              f'the pipeline; lock/Hungarian population = val rows only (val golds are 1:1)')
        grid = [(a_, t_, k_) for k_ in (1, 2, 3, 5) for a_ in (0.4, 0.6, 0.8, 1.0) for t_ in (0.5, 0.7, 1.0)]
        H = {}
        for g_ in grid:
            H[g_] = AL.top10_hits(AL.sinkhorn(F_, C, valid, N, *g_), C, valid, gold, vrows)
        for k_ in (1, 2, 3, 5):
            bk = max((g_ for g_ in grid if g_[2] == k_), key=lambda g_: H[g_].mean())
            print(f'  sinkhorn k={k_}: best a {bk[0]} t {bk[1]} -> val R@10 {H[bk].mean():.4f}')
        fold = np.random.default_rng(0).permutation(n_eval) % 2
        for name, sub in (('1-step only (current)', [g_ for g_ in grid if g_[2] == 1]), ('k in 1..5', grid)):
            oof = np.zeros(n_eval, bool)
            for f in (0, 1):
                tr = fold != f
                bg = max(sub, key=lambda g_: H[g_][tr].mean())
                oof[fold == f] = H[bg][fold == f]
            print(f'  CV2 held-out R@10, search over {name}: {oof.mean():.4f}')
        final = AL.sinkhorn(F_, C, valid, N, a0, t0, 1)
        AL.report(f'pipeline score (invs a {a0} t {t0})', final, C, valid, gold, vrows, N)
        trows = np.arange(n_eval, nq)
        if len(trows):
            print('  test rows (no labels): how much would a lock change test lists?')
            for fr in (0.1, 0.2, 0.3, 0.5):
                _, nl, touched, mut = AL.lock(final, C, valid, trows, fr, N)
                print(f'     test lock {fr:.1f}: mutual top-1 {mut:.3f}, locked {nl}, test rows whose list loses an item '
                      f'{touched:.3f}')
    if args.hits_out:
        json.dump(dict(in_sample=in_hits.astype(int).tolist(), cv=None if oof is None else oof.astype(int).tolist(),
                       best=best[1], names=names), open(args.hits_out, 'w'))
        print('wrote', args.hits_out)
    print('raw fused (no inv-softmax)', round(recall(F_), 4))
    print('BEST', best)
    if args.funnel:
        # A0: where is the gold item in the final fused ranking? (headroom for a pre-cross reranker)
        sc = np.where(valid, inv_softmax(F_, best[1]['a'], best[1]['t']), -np.inf)[:n_eval]
        gs = np.array([sc[r][C[r] == g].max() if (C[r] == g).any() else -np.inf for r, g in enumerate(gold)])
        rank = (sc > gs[:, None]).sum(1)  # 0-based rank of gold; inf score never counts
        inu = np.isfinite(gs)
        ks = [1, 5, 10, 20, 30, 50, 75, 100, 150, 200, 300, 400]
        print('FUNNEL fused+invs recall@k:', {k: round(float(np.mean(inu & (rank < k))), 4) for k in ks},
              'union', round(float(inu.mean()), 4))
        json.dump(dict(ks=ks, recall=[float(np.mean(inu & (rank < k))) for k in ks], union=float(inu.mean()),
                       gold_rank=np.where(inu, rank, -1).tolist()),
                  open(os.path.join(OUT_DIR, 'funnel_val%s.json' % args.cands_tag), 'w'))
    if args.bn_dump:
        # ---- bottleneck dump: everything needed to study WHICH golds are lost and to WHAT ----
        a0, t0 = best[1]['a'], best[1]['t']
        FIN = np.where(valid, inv_softmax(F_, a0, t0), -np.inf)
        X = np.where(valid, F_ / t0, -np.inf)
        E = np.exp(X - X[valid].max())
        cs = np.bincount(Cs[valid], weights=E[valid], minlength=N)
        pen_item = (a0 * t0 * np.log(cs + 1e-30)).astype(np.float32)      # hub penalty of every item
        K = args.bn_k
        order = np.argsort(-FIN, 1)[:, :K]
        ev = np.arange(n_eval)
        topo = order[:n_eval]
        D = dict(names=np.array(names), w=np.array(best[1]['w'], np.float32), a=a0, t=t0, n_eval=n_eval,
                 val_rows=np.array(val_rows), gold=gold.astype(np.int32),
                 top_idx=np.take_along_axis(Cs[:n_eval], topo, 1).astype(np.int32),
                 top_valid=np.take_along_axis(valid[:n_eval], topo, 1),
                 top_fused=np.take_along_axis(F_[:n_eval], topo, 1).astype(np.float32),
                 top_final=np.take_along_axis(FIN[:n_eval], topo, 1).astype(np.float32),
                 top_feats=np.stack([np.take_along_axis(f[:n_eval], topo, 1) for f in feats], 2).astype(np.float32),
                 pen_item=pen_item, union_size=valid[:n_eval].sum(1).astype(np.int32))
        if cross_rows:
            D['top_has_cross'] = np.take_along_axis(has[:n_eval], topo, 1)
        # gold position in the union and its value / rank under every signal
        gpos = np.array([int(np.argmax(C[r] == g)) if (C[r] == g).any() else -1 for r, g in enumerate(gold)])
        inu = gpos >= 0
        gp = np.where(inu, gpos, 0)

        def grank(M):
            M = np.where(valid[:n_eval], M[:n_eval], -np.inf)
            return np.where(inu, (M > M[ev, gp][:, None]).sum(1), -1).astype(np.int32)
        D.update(gold_in_union=inu, gold_rank_fused=grank(F_), gold_rank_final=grank(FIN),
                 gold_rank_feats=np.stack([grank(f) for f in feats], 1),
                 gold_feats=np.stack([np.where(inu, f[ev, gp], np.nan) for f in feats], 1).astype(np.float32),
                 gold_fused=np.where(inu, F_[ev, gp], np.nan).astype(np.float32),
                 gold_final=np.where(inu, FIN[ev, gp], np.nan).astype(np.float32))
        for n_, f in zip(names, feats):   # each signal alone + inv-softmax (does the hub correction help this signal?)
            D['gold_rank_invs_' + ('dense' if n_.startswith('dense') else n_)] = grank(inv_softmax(f, 0.8, 1.0))
        if cross_rows:
            D['gold_has_cross'] = inu & has[ev, gp]
        # raw retriever ranks over the whole catalog
        D['gold_rank_bm25_raw'] = np.array([int(np.argmax(bm['train_idx'][i] == g)) if (bm['train_idx'][i] == g).any()
                                            else -1 for i, g in zip(val_rows, gold)], np.int32)
        if dense_full:
            Qall, Dall = dense_full[0]
            S = Qall[:n_eval] @ Dall.T
            D['gold_dense_cos'] = S[ev, gold].astype(np.float32)
            D['gold_rank_dense_raw'] = (S > S[ev, gold][:, None]).sum(1).astype(np.int32)
            D['dense_top1_cos'] = S.max(1).astype(np.float32)
            dtop = np.argsort(-S, 1)[:, :20]
            D['dense_top_idx'] = dtop.astype(np.int32)
            D['dense_top_cos'] = np.take_along_axis(S, dtop, 1).astype(np.float32)
            # product-product neighbours in the dense space (near-duplicate products)
            nb_i = np.zeros((N, 6), np.int32); nb_s = np.zeros((N, 6), np.float32)
            for st in range(0, N, 2048):
                G = Dall[st:st + 2048] @ Dall.T
                G[np.arange(G.shape[0]), np.arange(st, st + G.shape[0])] = -1
                o_ = np.argpartition(-G, 6, 1)[:, :6]
                v_ = np.take_along_axis(G, o_, 1); oo = np.argsort(-v_, 1)
                nb_i[st:st + 2048] = np.take_along_axis(o_, oo, 1); nb_s[st:st + 2048] = np.take_along_axis(v_, oo, 1)
            D.update(item_nb_idx=nb_i, item_nb_cos=nb_s)
            # query-query: nearest other queries (val+test) in the dense query space, for hub/twin-query analysis
            Sq = Qall[:n_eval] @ Qall.T
            Sq[ev, ev] = -1
            qo = np.argsort(-Sq, 1)[:, :5]
            D.update(q_nb_row=qo.astype(np.int32), q_nb_cos=np.take_along_axis(Sq, qo, 1).astype(np.float32))
        # item-level demand: how many val / test rows put the item in their final top-1 / top-10 / union
        t10all = np.take_along_axis(Cs, order[:, :10], 1)
        for nm, rows_ in (('val', np.arange(n_eval)), ('test', np.arange(n_eval, nq))):
            D[f'item_top1_{nm}'] = np.bincount(t10all[rows_, 0], minlength=N).astype(np.int32)
            D[f'item_top10_{nm}'] = np.bincount(t10all[rows_].ravel(), minlength=N).astype(np.int32)
            D[f'item_union_{nm}'] = np.bincount(Cs[rows_][valid[rows_]], minlength=N).astype(np.int32)
        if nq > n_eval:   # test rows under the val-tuned params (val dense model): top-10 + scores, confidence analysis
            D['test_top_idx'] = t10all[n_eval:].astype(np.int32)
            D['test_top_final'] = np.take_along_axis(FIN[n_eval:], order[n_eval:, :10], 1).astype(np.float32)
            D['test_top_fused'] = np.take_along_axis(F_[n_eval:], order[n_eval:, :10], 1).astype(np.float32)
        np.savez_compressed(args.bn_dump, **D)
        hit10 = inu & (D['gold_rank_final'] < 10)
        print(f'BN_DUMP wrote {args.bn_dump}  ({os.path.getsize(args.bn_dump) / 1e6:.1f} MB)  val R@10 {hit10.mean():.4f}  '
              f'union {inu.mean():.4f}  keys {len(D)}')
        print('BN_DUMP DONE')
    if known_feats:
        USE_KNOWN[0] = True
        print('val with known-review features (cost on queries whose product has no train reviews):',
              recall(inv_softmax(fused(best[1]['w']), best[1]['a'], best[1]['t'])))
        USE_KNOWN[0] = False
    if args.save_cands:
        P_ = best[1]
        sc = inv_softmax(fused(P_['w']), P_['a'], P_['t'])
        o = np.argsort(-sc, 1)[:n_eval, :args.save_cands]
        np.savez(os.path.join(OUT_DIR, 'val_cands%s.npz' % args.cands_tag), split=np.array(['train'] * n_eval),
                 qidx=np.array(val_rows), cands=np.take_along_axis(Cs[:n_eval], o, 1))
        print('val candidate recall@%d' % args.save_cands,
              float(np.mean([g in row for g, row in zip(gold, np.take_along_axis(Cs[:n_eval], o, 1))])))
    if args.save_union:
        P_ = best[1]
        sc = inv_softmax(fused(P_['w']), P_['a'], P_['t'])[:n_eval]
        np.savez(args.save_union, split=np.array(['train'] * n_eval), qidx=np.array(val_rows),
                 cands=Cs[:n_eval].astype(np.int32), valid=valid[:n_eval],
                 base=np.where(valid[:n_eval], sc, 0).astype(np.float32), gold=gold.astype(np.int32))
        print('saved union', args.save_union, Cs[:n_eval].shape)
    json.dump(dict(best[1], names=names, val_recall10=best[0]), open(args.params, 'w'), indent=1)
else:
    P = json.load(open(args.params))
    final = inv_softmax(fused(P['w']), P['a'], P['t'])
    t10 = top10(final)
    out = args.out or os.path.join(OUT_DIR, 'submission.csv')
    with open(out, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['query_id'] + [f'item_id_{k}' for k in range(1, 11)])
        for (s, i), row in zip(src, t10):
            assert len(set(row.tolist())) == 10
            w.writerow([test[i]['query_id']] + [ids[k] for k in row])
    print('wrote', out)
    save_manifest(os.path.basename(out).replace('.csv', ''), args, params=P)
    if args.save_cands:
        o = np.argsort(-np.where(valid, final, -np.inf), 1)[:, :args.save_cands]
        np.savez(os.path.join(OUT_DIR, 'test_cands%s.npz' % args.cands_tag), split=np.array(['test'] * nq),
                 qidx=np.array([i for (s, i) in src]), cands=np.take_along_axis(Cs, o, 1))
    if args.save_union:
        np.savez(args.save_union, split=np.array(['test'] * nq), qidx=np.array([i for (s, i) in src]),
                 cands=Cs.astype(np.int32), valid=valid,
                 base=np.where(valid, final, 0).astype(np.float32), gold=np.full(nq, -1, np.int32))
        print('saved union', args.save_union, Cs.shape)
    if args.pseudo_out:
        # confident pairs: query's top-1 is also the item's best query, with a clear margin
        sc = np.where(valid, final, -np.inf)
        o = np.argsort(-sc, 1)
        top1 = Cs[np.arange(nq), o[:, 0]]
        v1 = sc[np.arange(nq), o[:, 0]]
        margin = v1 - sc[np.arange(nq), o[:, 1]]
        best_q = np.full(N, -np.inf)
        np.maximum.at(best_q, top1, v1)
        keep = (v1 >= best_q[top1]) & (margin >= np.quantile(margin, 0.5))
        np.savez(args.pseudo_out, test_q=np.array([i for (s, i) in src])[keep], item=top1[keep])
        print('pseudo pairs', keep.sum())
