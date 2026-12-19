"""Candidate union for the 18k split-TRAIN queries, so the attention reranker can learn from them (experiment A4-가).

Same layout as fuse.py --save_union (split, qidx, cands, valid, base, gold): BM25 top-k  U  dense top-k over all
50k products, base = BM25/dense z-score fusion + inverted softmax over these train rows. The dense model saw these
queries in training (moderate contamination, accepted: val stays the honest test).
  python train_union.py --dense ../v2_outputs/dense_val.npz --out ../v2_outputs/union_train.npz
"""
import argparse, os, numpy as np
from common import load_all, load_split, OUT_DIR, save_manifest

p = argparse.ArgumentParser()
p.add_argument('--dense', default=os.path.join(OUT_DIR, 'dense_val.npz'))
p.add_argument('--out', default=os.path.join(OUT_DIR, 'union_train.npz'))
p.add_argument('--bm25_k', type=int, default=200)
p.add_argument('--dense_k', type=int, default=200)
p.add_argument('--w_bm25', type=float, default=0.2)
p.add_argument('--a', type=float, default=0.8)
p.add_argument('--t', type=float, default=0.7)
p.add_argument('--limit', type=int, default=0, help='debug: only the first N train queries')
args = p.parse_args()

cat, train, test = load_all()
item_index = {c['item_id']: i for i, c in enumerate(cat)}
tr_ids, _ = load_split()
rows = [i for i, q in enumerate(train) if q['query_id'] in tr_ids]
if args.limit:
    rows = rows[:args.limit]
nq = len(rows)
gold = np.array([item_index[train[i]['item_id']] for i in rows])
bm = np.load(os.path.join(OUT_DIR, 'bm25_topk.npz'))
bm_idx, bm_sc = bm['train_idx'], bm['train_score']
d = np.load(args.dense)
D = d['doc_emb'].astype(np.float32)
Q = d['train_emb'][rows].astype(np.float32)

cand = [list(bm_idx[i][:args.bm25_k]) for i in rows]
for st in range(0, nq, 2048):
    S = Q[st:st + 2048] @ D.T
    top = np.argpartition(-S, args.dense_k, axis=1)[:, :args.dense_k]
    for k in range(len(top)):
        cand[st + k].extend(top[k].tolist())
L = max(len(set(c)) for c in cand)
C = np.full((nq, L), -1, np.int64)
for r in range(nq):
    u = list(dict.fromkeys(int(x) for x in cand[r]))
    C[r, :len(u)] = u
valid = C >= 0
Cs = np.where(valid, C, 0)


def zscore(X):
    m = np.where(valid, X, 0).sum(1, keepdims=True) / valid.sum(1, keepdims=True)
    v = np.where(valid, (X - m) ** 2, 0).sum(1, keepdims=True) / valid.sum(1, keepdims=True)
    return np.where(valid, (X - m) / np.sqrt(v + 1e-9), 0)


bm_s = np.zeros((nq, L), np.float32)
for r, i in enumerate(rows):
    lookup = dict(zip(bm_idx[i].tolist(), bm_sc[i].tolist()))
    floor = float(bm_sc[i][-1])
    bm_s[r] = [lookup.get(int(c), floor) for c in Cs[r]]
dn_s = np.zeros((nq, L), np.float32)
for st in range(0, nq, 256):
    q = Q[st:st + 256]
    dn_s[st:st + len(q)] = np.einsum('bd,bkd->bk', q, D[Cs[st:st + len(q)]])
F = zscore(args.w_bm25 * zscore(bm_s) + (1 - args.w_bm25) * zscore(dn_s))
X = np.where(valid, F / args.t, -np.inf)
E = np.exp(X - X[valid].max())
colsum = np.bincount(Cs[valid], weights=E[valid], minlength=len(cat))
base = np.where(valid, F - args.a * args.t * np.log(colsum[Cs] + 1e-30), -np.inf)

rank = (base > np.array([base[r][C[r] == g].max() if (C[r] == g).any() else np.inf
                         for r, g in enumerate(gold)])[:, None]).sum(1)
inu = np.array([(C[r] == g).any() for r, g in enumerate(gold)])
print('train queries', nq, 'width', L, '| gold in union %.4f' % inu.mean(),
      '| fused recall@10 %.4f @50 %.4f' % (np.mean(inu & (rank < 10)), np.mean(inu & (rank < 50))))
np.savez(args.out, split=np.array(['train'] * nq), qidx=np.array(rows), cands=Cs.astype(np.int32), valid=valid,
         base=np.where(valid, base, 0).astype(np.float32), gold=gold.astype(np.int32))
save_manifest('train_union', args, n=nq, width=L)
print('saved', args.out)
