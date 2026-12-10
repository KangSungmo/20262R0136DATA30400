"""Global assignment post-processing for the review->product matching (each product belongs to at most one query
within a 1:1 population). Shared by fuse.py --assign_diag and assign_sim_bm25.py.

Score matrices are (rows, L) over candidate lists C (item ids, -1 = padding); `valid` = C >= 0.
  colstep   one inverted-softmax column step (= current pipeline):  z - a*t*log sum_q exp(z(q,i)/t)
  sinkhorn  k alternating column/row steps -> softer-to-harder approximation of a 1:1 assignment
  lock      greedy hard assignment of the most confident mutual top-1 pairs; their items are removed elsewhere
  hungarian maximum-weight 1:1 matching (scipy); matched item -> rank 1, items matched to other rows -> removed
"""
import numpy as np


def colstep(Z, C, valid, N, a, t, rows=None):
    """column normalisation over `rows` (default all rows); other rows untouched"""
    rows = np.arange(len(Z)) if rows is None else np.asarray(rows)
    Cs = np.where(valid, C, 0)
    X = np.where(valid[rows], Z[rows] / t, -np.inf)
    mx = X[valid[rows]].max()
    E = np.exp(X - mx)
    cs = np.bincount(Cs[rows][valid[rows]], weights=E[valid[rows]], minlength=N)
    out = np.array(Z, dtype=np.float64, copy=True)
    out[rows] = np.where(valid[rows], Z[rows] - a * t * (np.log(cs[Cs[rows]] + 1e-300) + mx), -np.inf)
    return out


def rowstep(Z, valid, t):
    X = np.where(valid, Z / t, -np.inf)
    mx = X.max(1, keepdims=True)
    lse = np.log(np.exp(X - mx).sum(1, keepdims=True)) + mx
    return np.where(valid, Z - t * lse, -np.inf)


def sinkhorn(Z, C, valid, N, a, t, k, rows=None):
    X = np.where(valid, Z, -np.inf).astype(np.float64)
    for j in range(k):
        if j:
            X = rowstep(X, valid, t)
        X = colstep(X, C, valid, N, a, t, rows)
    return X


def top10_hits(sc, C, valid, gold, rows):
    s = np.where(valid[rows], sc[rows], -np.inf)
    o = np.argsort(-s, 1)[:, :10]
    top = np.take_along_axis(C[rows], o, 1)
    return (top == gold[:, None]).any(1)


def top1(sc, C, valid, rows):
    s = np.where(valid[rows], sc[rows], -np.inf)
    o = np.argsort(-s, 1)
    i1 = np.take_along_axis(C[rows], o[:, :1], 1)[:, 0]
    s1 = np.take_along_axis(s, o[:, :1], 1)[:, 0]
    s2 = np.take_along_axis(s, o[:, 1:2], 1)[:, 0]
    return i1, s1, s1 - s2


def lock(sc, C, valid, rows, frac, N):
    rows = np.asarray(rows)
    i1, s1, margin = top1(sc, C, valid, rows)
    best = {}
    for r, (it, v) in enumerate(zip(i1.tolist(), s1.tolist())):
        if it not in best or v > best[it][0]:
            best[it] = (v, r)
    mutual = np.array([best[it][1] == r for r, it in enumerate(i1.tolist())])
    n = int(round(frac * len(rows)))
    cand = np.where(mutual)[0]
    chosen = cand[np.argsort(-margin[cand])][:n]
    owner = np.full(N, -1)
    owner[i1[chosen]] = rows[chosen]
    out = np.array(sc, dtype=np.float64, copy=True)
    sub = np.where(valid[rows], C[rows], 0)
    hit = (owner[sub] >= 0) & (owner[sub] != rows[:, None]) & valid[rows]
    blk = out[rows]; blk[hit] = -np.inf; out[rows] = blk
    return out, len(chosen), float(hit.any(1).mean()), float(mutual.mean())


def hungarian(sc, C, valid, rows, N, topk=50, boost=True):
    """max-weight matching rows x items on each row's top-k candidates. Returns new scores, matched item per row."""
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import min_weight_full_bipartite_matching
    rows = np.asarray(rows)
    s = np.where(valid[rows], sc[rows], -np.inf)
    o = np.argsort(-s, 1)[:, :topk]
    items = np.take_along_axis(C[rows], o, 1)
    w = np.take_along_axis(s, o, 1)
    ok = np.isfinite(w) & (items >= 0)
    uniq, col = np.unique(items[ok], return_inverse=True)
    rr = np.repeat(np.arange(len(rows)), ok.sum(1))
    w = w[ok]
    w = w - w.min() + 1.0  # strictly positive: zero entries would be read as missing edges
    M = csr_matrix((w, (rr, col)), shape=(len(rows), len(uniq)))
    try:
        _, match = min_weight_full_bipartite_matching(M, maximize=True)
    except ValueError:  # no full matching: fall back to dense LSA on the same edges (missing edge = very low)
        from scipy.optimize import linear_sum_assignment
        D = np.full((len(rows), len(uniq)), -1e6); D[rr, col] = w
        _, match = linear_sum_assignment(D, maximize=True)
    mitem = uniq[match]
    owner = np.full(N, -1); owner[mitem] = rows
    out = np.array(sc, dtype=np.float64, copy=True)
    sub = np.where(valid[rows], C[rows], 0)
    blk = out[rows]
    taken = (owner[sub] >= 0) & (owner[sub] != rows[:, None]) & valid[rows]
    blk[taken] = -np.inf
    if boost:
        mine = (sub == mitem[:, None]) & valid[rows]
        blk[mine] = np.inf
    out[rows] = blk
    return out, mitem


def report(name, sc, C, valid, gold, rows, N, base_hits=None, frac_grid=(0.1, 0.2, 0.3, 0.5)):
    """prints R@10 / R@1 for the score and for lock/hungarian on top of it (population = rows)"""
    h = top10_hits(sc, C, valid, gold, rows)
    i1, _, _ = top1(sc, C, valid, rows)
    print(f'  {name:34s} R@1 {np.mean(i1 == gold):.4f} R@10 {h.mean():.4f}')
    for fr in frac_grid:
        s2, nl, touched, mut = lock(sc, C, valid, rows, fr, N)
        h2 = top10_hits(s2, C, valid, gold, rows)
        print(f'     + lock {fr:.1f}: mutual top-1 {mut:.3f}, locked {nl}, rows touched {touched:.3f} | '
              f'R@10 {h2.mean():.4f} (won {int((h2 & ~h).sum())} lost {int((h & ~h2).sum())})')
    s3, mitem = hungarian(sc, C, valid, rows, N)
    h3 = top10_hits(s3, C, valid, gold, rows)
    print(f'     + hungarian (top-50): matched==gold {np.mean(mitem == gold):.4f} | R@10 {h3.mean():.4f} '
          f'(won {int((h3 & ~h).sum())} lost {int((h & ~h3).sum())})')
    s4, _ = hungarian(sc, C, valid, rows, N, boost=False)
    h4 = top10_hits(s4, C, valid, gold, rows)
    print(f'     + hungarian remove-only (no boost): R@10 {h4.mean():.4f} '
          f'(won {int((h4 & ~h).sum())} lost {int((h & ~h4).sum())})')
    return h
