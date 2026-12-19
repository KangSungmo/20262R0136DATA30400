"""Two bi-encoders (BE) used as ONE: the embeddings are concatenated with weights sqrt(wa), sqrt(wb), so that the dot
product of the new vectors is  wa * cos_A + wb * cos_B  (both models give L2-normalised vectors). Every later step
(fuse.py, predict.sh, era_rerank.py, fuse.py --known) then reads the pair as a single BE file, with no code change.

  python be_concat.py --a dense_probe_mbL.npz --b dense_probe_mbmL.npz --out dense_probe_mbLx.npz [--wa 0.5 --wb 0.5]
        [--queries val_as_queries.json --pred_out <pred dir>/dense.npz]
--queries/--pred_out (val rehearsal only): writes the file predict.sh expects in its output folder (doc_emb + test_emb),
with test_emb = the train_emb rows of the queries of that file, looked up by query_id. predict.sh then skips its own
encoding step. For the real test queries link <pred dir>/dense.npz to --out (it holds test_emb of test_queries.json).
"""
import argparse, json
import numpy as np

p = argparse.ArgumentParser()
p.add_argument('--a', required=True); p.add_argument('--b', required=True)
p.add_argument('--wa', type=float, default=0.5); p.add_argument('--wb', type=float, default=0.5)
p.add_argument('--out', required=True)
p.add_argument('--queries', default=''); p.add_argument('--pred_out', default='')
args = p.parse_args()
A, B = np.load(args.a), np.load(args.b)
out = {}
for k in ('doc_emb', 'train_emb', 'test_emb'):
    if k in A.files and k in B.files:
        a, b = A[k].astype(np.float32), B[k].astype(np.float32)
        assert len(a) == len(b), (k, a.shape, b.shape)
        na, nb = np.linalg.norm(a[:1000], axis=1), np.linalg.norm(b[:1000], axis=1)
        assert abs(na.mean() - 1) < 0.02 and abs(nb.mean() - 1) < 0.02, f'{k}: vectors are not L2-normalised ({na.mean():.3f}, {nb.mean():.3f})'
        out[k] = np.concatenate([np.sqrt(args.wa) * a, np.sqrt(args.wb) * b], 1).astype(np.float16)
np.savez(args.out, **out)
print('BE_CONCAT wrote', args.out, {k: v.shape for k, v in out.items()}, f'weights {args.wa}/{args.wb}')
if args.pred_out:
    from common import load_all
    _, train, _ = load_all()
    row = {q['query_id']: i for i, q in enumerate(train)}
    qs = json.load(open(args.queries))
    rows = np.array([row[q['query_id']] for q in qs])
    np.savez(args.pred_out, doc_emb=out['doc_emb'], test_emb=out['train_emb'][rows])
    print('BE_CONCAT wrote', args.pred_out, 'queries', len(rows))
