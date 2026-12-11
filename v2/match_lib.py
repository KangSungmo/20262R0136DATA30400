"""One answer per product: soft matching of queries to products (CPU, numpy only).

Model: product j is the answer of AT MOST ONE query of the batch, and of one at all only with prior probability pi_j.
Query i prefers product j with weight exp(S_ij / T).  Mean-field solution of that matching:
    P_ij = u_i * exp(S_ij / T) * v_j ,   rows sum to 1 (u_i) ,   v_j = o_j / (1 + o_j * A_j) ,
    o_j = pi_j / (1 - pi_j) (prior odds) ,   A_j = sum_i u_i * exp(S_ij / T) (how much the batch asks for product j).
A product nobody else asks for keeps its prior odds (v_j = o_j); a product many queries ask for is pushed down
(v_j -> 1 / A_j, its total can never pass 1).  Ranking inside a query uses S_ij + T * log v_j.
"""
import numpy as np


def match_adjust(C, S, pi, T, pi_cap=0.9, iters=500, tol=1e-5, damp=0.3):
    """C (N, K) product index of each candidate, S (N, K) scores, pi (M,) prior probability that product j is an answer.
    Returns (T * log v_j for every candidate, info string)."""
    N, K = C.shape
    M = len(pi)
    E = np.exp((S - S.max(1, keepdims=True)) / T)
    o = np.clip(pi, 1e-4, pi_cap); o = o / (1 - o)
    lv = np.log(o)
    cols = C.ravel()
    for it in range(iters):
        W = E * np.exp(lv)[C]
        u = 1.0 / W.sum(1, keepdims=True)
        A = np.bincount(cols, weights=(E * u).ravel(), minlength=M)
        new = np.log(o) - np.log1p(o * A)
        d = np.abs(new - lv).max()
        lv = (1 - damp) * lv + damp * new
        if d < tol:
            break
    col = o * A / (1 + o * A)
    info = f'{it + 1} iterations, last change {d:.1e}, column totals: mean {col[np.unique(cols)].mean():.3f} max {col.max():.3f}'
    return T * lv[C], info
