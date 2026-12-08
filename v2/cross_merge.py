"""Merge cross_rerank.py --shard outputs (one per machine) into one *_cross.npz.
usage: python cross_merge.py --out ../v2_outputs/test_cross.npz ../v2_outputs/test_cross_shard0of2.npz ../v2_outputs/test_cross_shard1of2.npz
"""
import argparse, numpy as np

p = argparse.ArgumentParser()
p.add_argument('--out', required=True)
p.add_argument('shards', nargs='+')
a = p.parse_args()
zs = [np.load(f) for f in a.shards]
cands = zs[0]['cands']
scores = np.zeros(cands.shape, np.float32)
done = np.zeros(cands.shape, bool)
for z in zs:
    assert (z['cands'] == cands).all(), 'shards were made from different candidate files'
    scores = np.where(z['done'], z['scores'], scores)
    done |= z['done']
print('pairs scored', int(done.sum()), 'of', done.size)
assert done.all(), 'some pairs are missing: a shard is incomplete'
np.savez(a.out, split=zs[0]['split'], qidx=zs[0]['qidx'], cands=cands, scores=scores)
print('saved', a.out)
