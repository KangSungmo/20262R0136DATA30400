"""Second list for the large listwise reranker ("recheck" of candidates the first pass could not promote).

The first listwise pass only reads the top-20 of the gated ranking G, so a gold at rank 21-50 can never be recovered, and a
product that the first pass pushed out of the top-10 is never looked at again. This script builds, per query, a second list
of 20 candidates:
    the 10 winners of the first pass
  + products WITHOUT a train review that were in G's top-10 but lost their place        ("bumped")
  + products WITHOUT a train review from G's ranks 21-50, best first                     ("tail")
  + padding (any other candidate, context only) when fewer than 20 are found
in the order of their G rank.  Products that appear in train never move (their ids and slots stay as they are).

  build:  python lw_panel.py build --gate <gate npz> --lw <first listwise scores npz> --share_target 0.3982 --out panel.npz
          (winners = top-10 of  G + w_lw * z20(listwise) + c * [train product],  c = constant that holds the train-product
          share of the top-10 at the target; --ref_dump <era dump> takes the target from the ranking before the gate,
          --const gives c directly, default c = 0).  panel.npz is a ranking dump whose top-20 by "score" is the second
          list, so listwise_rerank.py --score_dump panel.npz --score_k 20 scores it without any change.
  apply:  python lw_panel.py apply --panel panel.npz --scores <listwise scores of the panel> [--gold e2e_gold.npz] [--out sub.csv]
          inside the second list  S2 = G + w_lw * z20(new listwise);  the best bumped/tail candidate replaces the weakest
          winner without a train review when its S2 is higher (at most ONE slot per query changes).
Label-free; the gold is only used to print val numbers.
"""
import argparse, json, os, sys
import numpy as np

p = argparse.ArgumentParser()
p.add_argument('cmd', choices=['build', 'apply'])
p.add_argument('--gate', default=''); p.add_argument('--lw', default=''); p.add_argument('--w_lw', type=float, default=1.0)
p.add_argument('--share_target', type=float, default=-1.0); p.add_argument('--ref_dump', default=''); p.add_argument('--const', type=float, default=0.0)
p.add_argument('--top10', default='', help='build: npz with key top10 (catalog indices, n x 10) that replaces the winners of the first pass '
               '(e.g. after the time-profile step); the train products must hold the same slots')
p.add_argument('--panel', default=''); p.add_argument('--scores', default=''); p.add_argument('--margin', type=float, default=0.0)
p.add_argument('--gold', default=''); p.add_argument('--out', default=''); p.add_argument('--out_top10', default='')
args = p.parse_args()
K = 20
z = lambda a: (a - a.mean(1, keepdims=True)) / (a.std(1, keepdims=True) + 1e-9)


def share_const(score, kn, k, target):
    """smallest constant for the train products that brings their share of the top-k back to the target (as in ce_gate.py)"""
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


if args.cmd == 'build':
    G = np.load(args.gate); N = len(G['cands'])
    o = np.argsort(-G['score'], 1, kind='stable'); tk = lambda k: np.take_along_axis(G[k], o, 1)
    C, P, kn = tk('cands'), tk('score').astype(np.float64), tk('known').astype(bool)
    L = np.load(args.lw); assert (L['cands'] == C[:, :K]).all(), '--lw was not made from --gate'
    S = P[:, :K] + args.w_lw * z(L['listwise'].astype(np.float64)); k20 = kn[:, :K]
    c = args.const
    if args.ref_dump:
        R = np.load(args.ref_dump); ro = np.argsort(-R['score'], 1, kind='stable')
        args.share_target = float(np.take_along_axis(R['known'], ro, 1)[:, :10].astype(bool).mean())
    if args.share_target >= 0:
        c = share_const(S, k20, 10, args.share_target)
    S = S + c * k20
    o2 = np.argsort(-S, 1, kind='stable'); frank = np.tile(np.arange(50), (N, 1)); f20 = np.empty((N, K), int)
    np.put_along_axis(f20, o2, np.tile(np.arange(K), (N, 1)), 1); frank[:, :K] = f20          # rank after the first pass, 0-based
    if args.top10:
        T = np.load(args.top10)['top10']; new = np.full((N, 50), 99)
        for i in range(N):
            pos = {int(x): j for j, x in enumerate(C[i].tolist())}
            for r_, x in enumerate(T[i].tolist()):
                new[i, pos[int(x)]] = r_
        old10 = np.argsort(frank, 1)[:, :10]; new10 = np.argsort(new, 1, kind='stable')[:, :10]
        ko = np.take_along_axis(kn, old10, 1)
        assert (np.take_along_axis(kn, new10, 1) == ko).all() and (old10[ko] == new10[ko]).all(), 'train slots differ in --top10'
        frank = np.where(new < 10, new, 11 + frank)
    r = np.tile(np.arange(50), (N, 1)); win = frank < 10
    bumped = ~win & ~kn & (r < 10); tail = ~win & ~kn & (r >= K)
    order = np.select([win, bumped, tail], [0, 1, 2], default=3)
    pidx = np.sort(np.argsort(order, 1, kind='stable')[:, :K], 1)                              # the second list, in G order
    inp = np.zeros((N, 50), bool); np.put_along_axis(inp, pidx, True, 1)
    score = np.where(inp, 1000.0 - r, -1000.0 - r)
    keep = {k: tk(k) for k in ('Z', 'L_pred', 'L_mix') if k in G.files}
    np.savez(args.out, split=G['split'], qidx=G['qidx'], cands=C, score=score.astype(np.float32), known=kn, gold=G['gold'],
             G=P, frank=frank.astype(np.int16), win=win, bumped=bumped, tail=tail, const=np.float64(c), w_lw=np.float64(args.w_lw), **keep)
    print(f'LW_PANEL build: {N} queries | constant on train products {c:+.4f} | train share of the first top-10 '
          f'{np.take_along_axis(kn, np.argsort(frank, 1)[:, :10], 1).mean():.4f} | per second list: bumped {np.take_along_axis(bumped, pidx, 1).sum(1).mean():.2f}, '
          f'from ranks 21-50 {np.take_along_axis(tail, pidx, 1).sum(1).mean():.2f} | queries with a winner without a train review '
          f'{(win & ~kn).any(1).mean():.3f} | wrote {args.out}')
    if args.gold:
        gold = np.load(args.gold)['gold']; g = C == gold[:, None]; open_ = (win & ~kn).any(1)
        print(f'LW_PANEL val: first pass R@10 {(g & win).any(1).mean():.4f} | golds the second list can still win: bumped '
              f'{int(((g & bumped & inp).any(1) & open_).sum())}, from ranks 21-50 {int(((g & tail & inp).any(1) & open_).sum())}')
    sys.exit(0)

# ---- apply ----
Pn = np.load(args.panel); N = len(Pn['cands']); C, kn, P, frank = Pn['cands'], Pn['known'].astype(bool), Pn['G'].astype(np.float64), Pn['frank'].astype(int)
win, bumped, tail = Pn['win'], Pn['bumped'], Pn['tail']; w = float(Pn['w_lw'])
pidx = np.argsort(-Pn['score'], 1, kind='stable')[:, :K]
S = np.load(args.scores); assert (S['cands'] == np.take_along_axis(C, pidx, 1)).all(), '--scores was not made from --panel'
S2 = np.take_along_axis(P, pidx, 1) + w * z(S['listwise'].astype(np.float64))
bm = np.take_along_axis(bumped | tail, pidx, 1); wm = np.take_along_axis(win & ~kn, pidx, 1)
best = np.where(bm, S2, -np.inf); worst = np.where(wm, S2, np.inf)
swap = (best.max(1) - worst.min(1) > args.margin) & bm.any(1) & wm.any(1)
row = np.arange(N); enter = pidx[row, best.argmax(1)]; leave = pidx[row, worst.argmin(1)]
init = np.argsort(frank, 1, kind='stable')[:, :10]; outp = init.copy()
rs = row[swap]; outp[rs, frank[rs, leave[rs]]] = enter[rs]
lock = np.take_along_axis(kn, init, 1)
assert (outp[lock] == init[lock]).all() and (np.take_along_axis(kn, outp, 1) == lock).all(), 'a train product moved'
assert (np.diff(np.sort(outp, 1), 1) > 0).all(), 'repeated item'
top = np.take_along_axis(C, outp, 1)
msg = f'LW_PANEL apply: {N} queries | swaps {int(swap.sum())} ({swap.mean():.3f}) of which bumped {int((swap & bumped[row, enter]).sum())}, from ranks 21-50 {int((swap & tail[row, enter]).sum())}'
if args.gold:
    gold = np.load(args.gold)['gold']; a = (np.take_along_axis(C, init, 1) == gold[:, None]).any(1); b = (top == gold[:, None]).any(1)
    for nm, m in (('bumped', bumped), ('tail', tail)):
        ch = swap & m[row, enter]; msg += f' | {nm}: won {int((ch & ~a & b).sum())} lost {int((ch & a & ~b).sum())}'
    msg += f' | R@10 {a.mean():.4f} -> {b.mean():.4f} (won {int((b & ~a).sum())} lost {int((a & ~b).sum())})'
print(msg)
if args.out_top10:
    np.savez(args.out_top10, top10=top, qidx=Pn['qidx'])
if args.out:
    from common import load_all
    cat, train, test = load_all(); ids = [x['item_id'] for x in cat]
    QS = test if str(Pn['split'][0]) == 'test' else train
    import csv
    with open(args.out, 'w', newline='') as f:
        wr = csv.writer(f); wr.writerow(['query_id'] + [f'item_id_{i}' for i in range(1, 11)])
        for i, q in enumerate(Pn['qidx']):
            wr.writerow([QS[int(q)]['query_id']] + [ids[int(x)] for x in top[i]])
    print('LW_PANEL wrote', args.out, N, 'queries')
