"""DIAGNOSTIC (CPU, a few minutes). Two questions about test answers that are TRAIN products (about 40% of them):

1) How much of the Kaggle score comes from them?  --split_out writes a copy of a submission in which every product
   WITHOUT train reviews is replaced by a filler that cannot be the answer.  Its Kaggle score S_seen = hits on answers
   that are train products; (score of the original file - S_seen) = hits on answers that are not.

2) Can we tell from the reviews alone that a query's answer is a train product, and which one?
   For every test query: similarity of its five reviews to the five train reviews of every train product, with
   (a) the bi-encoder's review vectors (the BE of --dense; rr01 was trained to pull review groups of one product together),
   (b) BM25 (rev_topk.npz from rev_retrieve.py).
   'No true match' reference (null): the 2k val queries against the 18k split-train products - val answers are never
   train products, so every match there is a false one.  Statistics of the best match: its raw similarity, its gap to
   the 2nd best, and how far it stands out from ranks 2-30.  If the test queries exceed the null's 99th percentile far
   more often than 1%, the excess is the share of test queries whose train-product answer the detector can name.
   For the flagged queries it prints where the matched product sits in --sub, and writes Kaggle files in which a
   flagged product that is missing from the top-10 replaces the 10th item (files change only in those rows).

Nothing here changes the main pipeline."""
import argparse, csv, json, os, numpy as np
from common import load_all, load_split, OUT_DIR

p = argparse.ArgumentParser()
p.add_argument('--dense', default=os.path.join(OUT_DIR, 'dense_val_rr01.npz'), help='BE output with train_emb / test_emb')
p.add_argument('--rev', default=os.path.join(OUT_DIR, 'rev_topk.npz'), help="BM25 review<->train-review top-50 ('' = skip)")
p.add_argument('--sub', default='', help='submission csv to analyse / modify (the current best file)')
p.add_argument('--split_out', default='', help='write the train-products-only copy of --sub here')
p.add_argument('--out_prefix', default='', help='write <prefix>_<detector>_<stat>_p<pct>.csv for the --pcts thresholds')
p.add_argument('--pcts', type=float, nargs='+', default=[99.0, 99.9])
p.add_argument('--topk', type=int, default=50)
p.add_argument('--n_files', type=int, default=1, help='write files only for the N detector/statistic pairs with the largest excess')
args = p.parse_args()

cat, train, test = load_all()
ids = [c['item_id'] for c in cat]; item_index = {x: i for i, x in enumerate(ids)}
tr_ids, va_ids = load_split()
is_val = np.array([q['query_id'] in va_ids for q in train])
q_item = np.array([item_index[q['item_id']] for q in train])
is_train_item = np.zeros(len(cat), bool); is_train_item[q_item] = True
assert len(set(q_item.tolist())) == len(train), 'a product is the answer of two train queries'
print(f'RRDET data: {len(train)} train queries ({int(is_val.sum())} val), {len(test)} test queries, {len(cat)} products, '
      f'{is_train_item.mean():.3f} of the products have train reviews')
K = args.topk
KS = 30                                     # the statistics use the best 30 matches among split-train products

sub = None
if args.sub:
    rows = list(csv.reader(open(args.sub)))
    head, rows = rows[0], rows[1:]
    assert [r[0] for r in rows] == [q['query_id'] for q in test], '--sub is not in test_queries.json order'
    sub = np.array([[item_index[x] for x in r[1:11]] for r in rows])
    kn = is_train_item[sub]
    print(f'RRDET sub {os.path.basename(args.sub)}: train-product share of top-1 {kn[:, 0].mean():.3f}, of the top-10 {kn.mean():.3f}; '
          f'queries with no train product in the top-10: {(~kn.any(1)).mean():.3f}')


def write_sub(path, S):
    with open(path, 'w', newline='') as f:
        w = csv.writer(f); w.writerow(head)
        for q, r in zip(test, S):
            assert len(set(r.tolist())) == 10
            w.writerow([q['query_id']] + [ids[k] for k in r])
    print('RRDET wrote', path)


if args.split_out:
    assert sub is not None, '--split_out needs --sub'
    # fillers: products that are no train product and that the file never ranks in any top-10 (they cannot realistically be an answer hit)
    never = np.ones(len(cat), bool); never[sub.ravel()] = False
    fill = np.where(never & ~is_train_item)[0][:10]
    assert len(fill) == 10
    S = sub.copy()
    for r in range(len(S)):
        m = ~is_train_item[S[r]]
        S[r, m] = fill[:m.sum()]
    write_sub(args.split_out, S)
    print(f'RRDET split file: {(~is_train_item[sub]).mean():.3f} of all slots replaced by fillers. Kaggle score of this file = hits on answers '
          f'that are train products; (score of {os.path.basename(args.sub)} minus it) = hits on answers that are not. '
          f'With 40% of the answers being train products: R@10 on train-product answers = score / 0.40, on the others = the rest / 0.60.')


def stats(S):
    """S: (n, K) similarities sorted best first -> dict of statistics of the best match"""
    rest = S[:, 1:]
    return {'raw': S[:, 0], 'gap': S[:, 0] - S[:, 1], 'out': (S[:, 0] - rest.mean(1)) / (rest.std(1) + 1e-9)}


def topk_dense(Q, T):
    idx = np.zeros((len(Q), K), np.int32); sc = np.zeros((len(Q), K), np.float32)
    for st in range(0, len(Q), 2048):
        S = Q[st:st + 2048] @ T.T
        top = np.argpartition(-S, K, axis=1)[:, :K]
        v = np.take_along_axis(S, top, 1); o = np.argsort(-v, 1)
        idx[st:st + 2048] = np.take_along_axis(top, o, 1); sc[st:st + 2048] = np.take_along_axis(v, o, 1)
    return idx, sc


def keep_split_train(idx, sc):
    """drop val products from a top-list over all train queries (same reference set as the null), keep the best KS"""
    n, w = idx.shape
    I = np.zeros((n, KS), np.int32); S = np.zeros((n, KS), np.float32)
    short = 0
    for r in range(n):
        m = np.where(~is_val[idx[r]])[0][:KS]
        short += len(m) < KS
        m = np.concatenate([m, np.full(KS - len(m), m[-1])]).astype(int)      # rare: repeat the last one
        I[r] = idx[r][m]; S[r] = sc[r][m]
    if short:
        print(f'RRDET note: {short} of {n} rows had fewer than {KS} split-train matches in the top-{w}')
    return I, S


DET = {}   # name -> (null stats, test stats (split-train reference), test best match over ALL train products (item index))
if args.dense:
    d = np.load(args.dense)
    nrm = lambda X: X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-9)
    TR, TE = nrm(d['train_emb'].astype(np.float32)), nrm(d['test_emb'].astype(np.float32))
    assert len(TR) == len(train) and len(TE) == len(test), 'embedding rows do not match the query files'
    ref = np.where(~is_val)[0]
    _, s_null = topk_dense(TR[is_val], TR[ref])
    _, s_test = topk_dense(TE, TR[ref])
    i_all, _ = topk_dense(TE, TR)
    DET['BE'] = (stats(s_null[:, :KS]), stats(s_test[:, :KS]), q_item[i_all[:, 0]])
if args.rev and os.path.exists(args.rev):
    rv = np.load(args.rev)
    assert rv['train_idx'].shape[0] == len(train) and rv['test_idx'].shape[0] == len(test)
    _, s_null = keep_split_train(rv['train_idx'][is_val], rv['train_score'][is_val])
    _, s_test = keep_split_train(rv['test_idx'], rv['test_score'])
    DET['BM25'] = (stats(s_null), stats(s_test), q_item[rv['test_idx'][:, 0]])
assert DET, 'no detector input found (--dense / --rev)'

NAME = {'raw': 'similarity of the best match', 'gap': 'gap best - 2nd best', 'out': 'best match vs ranks 2-30 (std units)'}
PCT = [90.0, 95.0, 99.0, 99.9]
best = {}
for det, (sn, st, m_all) in DET.items():
    print(f'RRDET {det}: share of TEST queries above the percentile of the no-true-match reference (val queries); '
          f'a useless detector gives 0.100 / 0.050 / 0.010 / 0.001')
    for k_ in ('raw', 'gap', 'out'):
        thr = np.percentile(sn[k_], PCT)
        sh = [(st[k_] > t).mean() for t in thr]
        print(f'RRDET {det} {k_:3s} ({NAME[k_]:38s}): ' + '  '.join(f'p{p_:g} {s_:.3f}' for p_, s_ in zip(PCT, sh)) +
              f'  | excess at p99 {sh[2] - 0.01:+.3f}  (median null {np.median(sn[k_]):.3f}, test {np.median(st[k_]):.3f})')
        best[(det, k_)] = sh[2] - 0.01

if sub is not None:
    for (det, k_), exc in sorted(best.items(), key=lambda kv: -kv[1]):
        sn, st, m_all = DET[det]
        for pc in args.pcts:
            flag = st[k_] > np.percentile(sn[k_], pc)
            n = int(flag.sum()); fa = (1 - pc / 100) * len(test)
            pos = np.array([np.where(sub[r] == m_all[r])[0][0] if m_all[r] in sub[r] else -1 for r in np.where(flag)[0]])
            t1, in10, miss = (pos == 0).sum(), (pos > 0).sum(), (pos < 0).sum()
            print(f'RRDET {det} {k_} p{pc:g}: {n} test queries flagged ({n / len(test):.3f}; about {fa:.0f} false alarms expected if nothing matched) | '
                  f'matched product in {os.path.basename(args.sub)}: top-1 {t1} ({t1 / max(n, 1):.3f}), ranks 2-10 {in10} ({in10 / max(n, 1):.3f}), '
                  f'NOT in the top-10 {miss} ({miss / max(n, 1):.3f} = {miss / len(test) * 100:.2f}% of all test queries)')
            if args.out_prefix and (det, k_) in list(dict(sorted(best.items(), key=lambda kv: -kv[1])))[:args.n_files]:
                S = sub.copy()
                for r, ps in zip(np.where(flag)[0], pos):
                    if ps < 0:
                        S[r] = np.concatenate([[m_all[r]], S[r, :9]])
                write_sub(f'{args.out_prefix}_{det}_{k_}_p{pc:g}.csv', S)
print('RRDET DONE')
