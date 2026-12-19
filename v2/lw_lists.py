"""Training lists for the listwise reranker made by the NEW pipeline (new bi-encoder + new large cross-encoder), so the
listwise model trains on the kind of wrong candidates it meets at prediction time.

  cut : union_train.npz (train_union.py: BM25 + BE candidates of the 18,000 split-train queries, fused stage-1 score)
        -> the top-N candidates per query            keys split, qidx, cands, base
        python lw_lists.py cut --union U.npz --out cands.npz --topn 50
  mix : + the cross-encoder scores of those candidates (cross_rerank.py --cands cands.npz, merged with cross_merge.py)
        -> train lists for listwise_rerank.py --train_lists      keys split, qidx, cands, scores, ce, base, done
        scores = z(CE) + w_base * z(base) inside each list; default w_base 0 = the CE order alone. Val check (BE pair +
        raw-start large CE): the 30 best wrong candidates by the CE alone hold 94% of the wrong candidates of the final
        top-20 (98% of its 10 best wrong ones); with the stage-1 score mixed in (0.75 CE weight) only 90% (96%).
        python lw_lists.py mix --cands cands.npz --ce cross.npz --out train_lists.npz
The BE and the CE saw these queries in training (in-sample; val stays the honest test).
"""
import argparse, numpy as np

p = argparse.ArgumentParser()
p.add_argument('cmd', choices=['cut', 'mix'])
p.add_argument('--union', default='')
p.add_argument('--cands', default='')
p.add_argument('--ce', default='')
p.add_argument('--old', default='', help='cut: earlier train lists (same queries), only to print the overlap')
p.add_argument('--topn', type=int, default=50)
p.add_argument('--w_base', type=float, default=0.0)
p.add_argument('--out', required=True)
a = p.parse_args()

z = lambda x: (x - x.mean(1, keepdims=True)) / (x.std(1, keepdims=True) + 1e-9)

if a.cmd == 'cut':
    u = np.load(a.union)
    base = np.where(u['valid'], u['base'].astype(np.float64), -1e30)
    o = np.argsort(-base, 1, kind='stable')[:, :a.topn]
    cands = np.take_along_axis(u['cands'], o, 1).astype(np.int32)
    b = np.take_along_axis(base, o, 1)
    assert (b > -1e29).all(), 'a query has fewer than --topn candidates'
    g = u['gold']
    hit = lambda k: float((cands[:, :k] == g[:, None]).any(1).mean())
    print('LW_LISTS cut | queries %d | gold in top-10 %.4f top-20 %.4f top-%d %.4f' % (len(g), hit(10), hit(20), a.topn, hit(a.topn)))
    if a.old:
        old = np.load(a.old)
        assert (old['qidx'] == u['qidx']).all()
        ov = np.mean([len(set(x) & set(y)) for x, y in zip(cands, old['cands'][:, :a.topn])])
        print('LW_LISTS cut | shared with the old lists: %.1f of %d candidates per query' % (ov, a.topn))
    np.savez_compressed(a.out, split=u['split'], qidx=u['qidx'], cands=cands, base=b.astype(np.float32))
else:
    c, s = np.load(a.cands), np.load(a.ce)
    assert (c['cands'] == s['cands']).all() and (c['qidx'] == s['qidx']).all(), 'CE scores belong to other candidates'
    assert s['done'].all(), 'some pairs have no CE score'
    ce = s['scores'].astype(np.float64)
    sc = z(ce) + a.w_base * z(c['base'].astype(np.float64))
    top = lambda x, k: np.take_along_axis(c['cands'], np.argsort(-x, 1)[:, :k], 1)
    same = np.mean([len(set(x) & set(y)) for x, y in zip(top(sc, 20), top(ce, 20))])
    print('LW_LISTS mix | queries %d | w_base %.2f | top-20 shared with the CE-only order: %.1f of 20' % (len(ce), a.w_base, same))
    np.savez_compressed(a.out, split=c['split'], qidx=c['qidx'], cands=c['cands'], scores=sc.astype(np.float32),
                        ce=s['scores'].astype(np.float32), base=c['base'], done=s['done'])
print('saved', a.out)
