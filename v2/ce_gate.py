"""The larger cross-encoder (CE) used BEFORE the listwise step instead of only inside the top-20 (ce_end.py).

Pipeline until the date step is unchanged (50 candidates per query, ranking "prior"). Then

    gate   G = prior + W * sd50(prior) * z50(new CE)        over all 50 candidates   (z50, sd50: inside the query's 50)
    lwx    the listwise reranker scores the top-20 of G     (listwise_rerank.py --score_dump <gated dump>)
    final  G + W_LW * z20(listwise)                         on that top-20

Why: at the end of the pipeline the new CE can only reorder the 20 candidates the old models chose. Val 12-19 (large BE,
2,000 queries, no listwise step): gold in the top-20 .8610 -> .8775, R@10 .7800 -> .8110 (W 0.75).

  python ce_gate.py gate --dump <era_dump.npz> --ce <cross_rerank.py scores of the dump's 50> --out <gated dump.npz>
        [--w 0.75] [--match_share 1]
  python ce_gate.py eval --dump <era_dump.npz> --lwx <lwx scores of the original top-20> --gated <gated dump.npz>
        --glwx <lwx scores of the gated top-20> [--w_lw 0.5 ...] [--match_share 1] [--gold e2e_gold.npz] [--out sub.csv]
  python ce_gate.py final --dump <era_dump.npz> --gated <gated dump.npz> --out sub.csv [--glwx <lwx scores of the gated
        top-20> --w_lw 0.5] [--lwx <lwx scores of the original top-20>] [--match_share 1] [--gold e2e_gold.npz]
        the file of a test run. Without --glwx the gated ranking itself is the result (no listwise step at all).
        Reference for the train-product share of the top-10: prior + lwx when --lwx is given, else the prior ranking.
        Val 12-19 (large BE, ceL, W .75): gate only .8110 raw; share held at the prior's .4067: .8065, at prior + lwx's
        .3996: .8095; reference prior + lwx .7925.

--match_share 1 (both steps): a constant is added to the products that appear in train so that their share is the same
as without the new CE (gate: share of the top-20; eval: share of the top-10 of prior + lwx). Label-free. Reason as in
ce_end.py: the new CE pushes train products down a little, which looks like a gain on val only.
The gated dump has the same keys as an era_rerank.py dump (score = G), so listwise_rerank.py and lw_combine.py read it.
"""
import argparse, csv
import numpy as np


def z(a):
    return (a - a.mean(1, keepdims=True)) / (a.std(1, keepdims=True) + 1e-9)


def ranked(D, keys=('cands', 'score', 'known')):
    o = np.argsort(-D['score'], 1)          # the same call as listwise_rerank.py / lw_combine.py / ce_end.py
    return o, [np.take_along_axis(D[k], o, 1) for k in keys]


def share_const(score, kn, k, target):
    """smallest constant for the train products that brings their share of the top-k back to the target"""
    top = lambda s: np.take_along_axis(kn, np.argsort(-s, 1, kind='stable')[:, :k], 1).mean()
    if top(score) >= target:
        return 0.0
    lo, hi = 0.0, 5.0
    for _ in range(50):
        mid = (lo + hi) / 2
        if top(score + mid * kn) < target:
            lo = mid
        else:
            hi = mid
    return hi


p = argparse.ArgumentParser()
p.add_argument('cmd', choices=['gate', 'eval', 'final'])
p.add_argument('--dump', required=True, help='era_rerank.py --dump of the ranking after the date step (50 candidates)')
p.add_argument('--ce', nargs='*', default=[], help='gate: cross_rerank.py scores of the new CE on the 50 candidates of the dump; '
               'several files = several CEs, the mean of their z50 scores is used (equal weights)')
p.add_argument('--w', type=float, default=0.75)
p.add_argument('--match_share', type=int, default=1)
p.add_argument('--lwx', default='', help='eval: listwise scores of the ORIGINAL top-20 (reference ranking)')
p.add_argument('--gated', default='', help='eval: the gated dump')
p.add_argument('--glwx', default='', help='eval: listwise scores of the top-20 of the gated dump')
p.add_argument('--w_lw', type=float, nargs='*', default=[0.5])
p.add_argument('--gold', default='')
p.add_argument('--out', default='', help='gate: gated dump npz; eval: submission csv (first --w_lw)')
args = p.parse_args()
D = np.load(args.dump)

if args.cmd == 'gate':
    assert args.ce and args.out
    o, (C, Pr, kn) = ranked(D)
    Pr = Pr.astype(np.float64); kn = kn.astype(bool)
    assert np.isfinite(Pr).all(), 'the dump holds non-finite scores'
    zs = []
    for f in args.ce:
        X = np.load(f)
        assert (X['qidx'] == D['qidx']).all(), 'query order of the CE scores differs from the dump'
        ce = np.full(C.shape, np.nan)
        for i in range(C.shape[0]):
            m = {int(c): float(s) for c, s, d in zip(X['cands'][i], X['scores'][i], X['done'][i]) if d}
            ce[i] = [m.get(int(c), np.nan) for c in C[i]]
        miss = np.isnan(ce)
        print(f'CE_GATE {f}: candidates without a score: {int(miss.sum())} of {ce.size} (they get the lowest score of their query)')
        assert miss.mean() <= 0.10, 'too many candidates without a score: the CE file is from another candidate list'
        zs.append(z(np.where(miss, np.nanmin(ce, 1, keepdims=True), ce)))
    G = Pr + args.w * Pr.std(1, keepdims=True) * np.mean(zs, 0)
    sh = lambda s, k: np.take_along_axis(kn, np.argsort(-s, 1, kind='stable')[:, :k], 1).mean()
    s20, g20 = sh(Pr, 20), sh(G, 20)
    c = share_const(G, kn, 20, s20) if args.match_share else 0.0
    G = G + c * kn
    newpos = np.argsort(-G, 1, kind='stable')[:, :20]
    print(f'CE_GATE w {args.w} | train products in the top-20: {s20:.4f} before -> {g20:.4f} with the new CE'
          + (f' -> {sh(G, 20):.4f} after adding {c:+.4f} to train products' if args.match_share else ' (raw, no constant)')
          + f' | members of the new top-20 that were in the old top-20: {np.mean(newpos < 20) * 20:.2f} of 20')
    out = {k: D[k] for k in D.files}
    for k in D.files:        # every per-candidate array in the old rank order, score = G
        if getattr(D[k], 'ndim', 0) == 2 and D[k].shape == D['cands'].shape:
            out[k] = np.take_along_axis(D[k], o, 1)
    out['prior0'] = Pr.astype(np.float32); out['score'] = G.astype(np.float32)
    np.savez(args.out, **out)
    if 'gold' in D.files and (D['gold'] >= 0).all():
        g = D['gold']; T = np.take_along_axis(C, np.argsort(-G, 1, kind='stable'), 1)
        print(f'CE_GATE_VAL (dump gold) R@10 {np.mean((T[:, :10] == g[:, None]).any(1)):.4f} gold in top-20 {np.mean((T[:, :20] == g[:, None]).any(1)):.4f}')
    print(f'CE_GATE wrote {args.out}')
    raise SystemExit(0)

if args.cmd == 'final':
    assert args.gated and args.out
    _, (C0, P0, k0) = ranked(D); P0 = P0.astype(np.float64); k0 = k0.astype(bool)
    Gd = np.load(args.gated); assert (Gd['qidx'] == D['qidx']).all()
    _, (C1, P1, k1) = ranked(Gd); P1 = P1.astype(np.float64); k1 = k1.astype(bool)
    assert (np.sort(C1, 1) == np.sort(C0, 1)).all(), '--gated was not made from --dump'
    gold = np.load(args.gold)['gold'] if args.gold else None
    t10 = lambda Ck, knk, sc: [np.take_along_axis(a, np.argsort(-sc, 1, kind='stable')[:, :10], 1) for a in (Ck, knk)]
    wl = args.w_lw[0]
    if args.lwx:        # reference = prior + lwx on the original top-20
        S0 = np.load(args.lwx); K = S0['cands'].shape[1]
        assert (C0[:, :K] == S0['cands']).all(), '--lwx was not made from --dump'
        T0, kk0 = t10(C0[:, :K], k0[:, :K], P0[:, :K] + wl * z(S0['listwise'].astype(np.float64))); rname = f'prior + {wl} lwx'
    else:               # reference = the ranking before the new CE
        T0, kk0 = t10(C0, k0, P0); rname = 'prior (no lwx)'
    if args.glwx:
        S1 = np.load(args.glwx); K = S1['cands'].shape[1]
        assert (C1[:, :K] == S1['cands']).all(), '--glwx was not made from --gated'
        Cf, kf, F = C1[:, :K], k1[:, :K], P1[:, :K] + wl * z(S1['listwise'].astype(np.float64)); fname = f'gate + {wl} lwx on its top-20'
    else:
        Cf, kf, F = C1, k1, P1; fname = 'gate only (no lwx)'
    c = share_const(F, kf, 10, kk0.mean()) if args.match_share else 0.0
    T1, kk1 = t10(Cf, kf, F + c * kf)
    rec = lambda T: '' if gold is None else f' | R@1 {(T[:, 0] == gold).mean():.4f} R@10 {(T == gold[:, None]).any(1).mean():.4f}'
    print(f'CE_GATE_FINAL reference {rname}: train products in the top-10 {kk0.mean():.4f} (top-1 {kk0[:, 0].mean():.4f}){rec(T0)}')
    Tr, kr = t10(Cf, kf, F)
    print(f'CE_GATE_FINAL {fname}, raw: train products in the top-10 {kr.mean():.4f} (top-1 {kr[:, 0].mean():.4f}){rec(Tr)}')
    print(f'CE_GATE_FINAL {fname}, written ({"share held, " + format(c, "+.4f") + " to train products" if args.match_share else "raw"}): '
          f'train products in the top-10 {kk1.mean():.4f} (top-1 {kk1[:, 0].mean():.4f}){rec(T1)} | items shared with the reference top-10 '
          f'{np.mean([len(set(a.tolist()) & set(b.tolist())) for a, b in zip(T0, T1)]):.2f}, same top-1 {(T0[:, 0] == T1[:, 0]).mean():.3f}')
    from common import load_all
    cat, _, test = load_all()
    ids = [x['item_id'] for x in cat]
    assert all(str(s) == 'test' for s in D['split']), 'the dump is not of a query file'
    with open(args.out, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['query_id'] + [f'item_id_{k}' for k in range(1, 11)])
        for qi, row in zip(D['qidx'], T1):
            assert len(set(row.tolist())) == 10
            w.writerow([test[qi]['query_id']] + [ids[k] for k in row])
    print(f'CE_GATE wrote {args.out} ({len(D["qidx"])} queries)')
    print('CE_GATE DONE')
    raise SystemExit(0)

assert args.lwx and args.gated and args.glwx
_, (C0, P0, k0) = ranked(D); P0 = P0.astype(np.float64); k0 = k0.astype(bool)
S0 = np.load(args.lwx); K = S0['cands'].shape[1]
assert (C0[:, :K] == S0['cands']).all(), '--lwx was not made from --dump'
Gd = np.load(args.gated)
_, (C1, P1, k1) = ranked(Gd); P1 = P1.astype(np.float64); k1 = k1.astype(bool)
S1 = np.load(args.glwx)
assert (Gd['qidx'] == D['qidx']).all() and (C1[:, :K] == S1['cands']).all(), '--glwx was not made from --gated'
gold = np.load(args.gold)['gold'] if args.gold else None


def top10(Ck, knk, score):
    o = np.argsort(-score, 1, kind='stable')[:, :10]
    return np.take_along_axis(Ck, o, 1), np.take_along_axis(knk, o, 1)


def line(name, T, kn, ref=None):
    s = f'{name}: train products in the top-10 {kn.mean():.4f} (top-1 {kn[:, 0].mean():.4f})'
    if gold is not None:
        h = (T == gold[:, None]).any(1)
        s += f' | R@1 {(T[:, 0] == gold).mean():.4f} R@10 {h.mean():.4f}'
        if ref is not None:
            d = h.astype(float) - ref
            rng = np.random.default_rng(0)
            bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(4000)]
            s += (f' | {d.mean() * 100:+.2f}pt CI95 [{np.percentile(bs, 2.5) * 100:+.2f}, {np.percentile(bs, 97.5) * 100:+.2f}] '
                  f'won {int((h & (ref < .5)).sum())} lost {int((~h & (ref > .5)).sum())}')
        return s, h.astype(float)
    return s, None


first = None
for wl in args.w_lw:
    T0, kk0 = top10(C0[:, :K], k0[:, :K], P0[:, :K] + wl * z(S0['listwise'].astype(np.float64)))
    s, h0 = line(f'CE_GATE_EVAL w_lw {wl} reference (prior + lwx, no new CE)', T0, kk0); print(s)
    F = P1[:, :K] + wl * z(S1['listwise'].astype(np.float64))
    Tg, kg = top10(C1[:, :K], k1[:, :K], P1[:, :K])
    s, _ = line(f'CE_GATE_EVAL w_lw {wl} gate only (no lwx)', Tg, kg, h0); print(s)
    T1, kk1 = top10(C1[:, :K], k1[:, :K], F)
    s, _ = line(f'CE_GATE_EVAL w_lw {wl} gate + lwx, raw', T1, kk1, h0); print(s)
    c = 0.0
    if args.match_share:
        c = share_const(F, k1[:, :K], 10, kk0.mean())
        T1, kk1 = top10(C1[:, :K], k1[:, :K], F + c * k1[:, :K])
        s, _ = line(f'CE_GATE_EVAL w_lw {wl} gate + lwx, top-10 share held ({c:+.4f} to train products)', T1, kk1, h0); print(s)
    if first is None:
        first = (T1, c, wl)
if args.out:
    from common import load_all
    cat, _, test = load_all()
    ids = [x['item_id'] for x in cat]
    assert all(str(s) == 'test' for s in D['split']), 'the dump is not of a query file'
    T1, c, wl = first
    with open(args.out, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['query_id'] + [f'item_id_{k}' for k in range(1, 11)])
        for qi, row in zip(D['qidx'], T1):
            assert len(set(row.tolist())) == 10
            w.writerow([test[qi]['query_id']] + [ids[k] for k in row])
    print(f'CE_GATE wrote {args.out} ({len(D["qidx"])} queries; lwx weight {wl}, end constant for train products {c:+.4f})')
print('CE_GATE DONE')
