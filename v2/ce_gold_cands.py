"""Queries of train_cross_top50.npz whose gold is NOT in the list -> a candidate file [gold, list top-1] for cross_rerank.py.
Scoring it with the CURRENT cross-encoder gives the gold's true rank among list + gold (ce_retrain.py --gold_scores),
so "the retriever missed the gold" is kept apart from "the cross-encoder ranks the gold low".
  python ce_gold_cands.py --out ../v2_outputs/ce0_gold_cands.npz
  python cross_rerank.py --cands ../v2_outputs/ce0_gold_cands.npz --topn 2 --ckpt ../v2_outputs/cross_epoch02_weights.pt --out ../v2_outputs/ce0_gold_scores.npz
"""
import argparse, os
import numpy as np
from common import load_all, OUT_DIR

p = argparse.ArgumentParser()
p.add_argument('--train_cross', default=os.path.join(OUT_DIR, 'train_cross_top50.npz'))
p.add_argument('--out', default=os.path.join(OUT_DIR, 'ce0_gold_cands.npz'))
args = p.parse_args()
cat, train, _ = load_all()
idx = {c['item_id']: i for i, c in enumerate(cat)}
z = np.load(args.train_cross)
qidx, C, S = z['qidx'].astype(np.int64), z['cands'], z['scores']
gold = np.array([idx[train[i]['item_id']] for i in qidx])
miss = ~(C == gold[:, None]).any(1)
top1 = C[np.arange(len(C)), S.argmax(1)]
np.savez(args.out, split=np.array(['train'] * int(miss.sum())), qidx=qidx[miss], cands=np.stack([gold[miss], top1[miss]], 1))
print(f'wrote {args.out}: {int(miss.sum())} of {len(qidx)} queries have no gold in the list ({miss.mean():.4f})')
