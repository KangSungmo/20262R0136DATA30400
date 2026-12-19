"""Paired comparison of per-query top-10 hits written by fuse.py --hits_out (same val queries, same CV split).
  python hits_compare.py BASE.json OTHER.json [OTHER2.json ...]"""
import json, sys
import numpy as np
rng = np.random.default_rng(0)
base = json.load(open(sys.argv[1]))
for f in sys.argv[2:]:
    o = json.load(open(f))
    for key in ('in_sample', 'cv'):
        if base.get(key) is None or o.get(key) is None:
            continue
        a, b = np.array(base[key]), np.array(o[key])
        d = b - a
        bs = [d[rng.integers(len(d), size=len(d))].mean() for _ in range(2000)]
        lo, hi = np.percentile(bs, [2.5, 97.5])
        won, lost = int(((b == 1) & (a == 0)).sum()), int(((a == 1) & (b == 0)).sum())
        z = (won - lost) / max(1, np.sqrt(won + lost))
        print(f'{f.split("/")[-1]:32s} {key:9s} base {a.mean():.4f} -> {b.mean():.4f} ({d.mean():+.4f}) '
              f'CI95 [{lo:+.4f}, {hi:+.4f}] | won {won} lost {lost} sign z {z:.2f}')
