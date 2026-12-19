"""Weight-space average ("model soup") of cross-encoder checkpoints that share one training trajectory.

Why: z-averaging the SCORES of the old CE (epoch_02) and a retrained CE helps on val (CE alone .7005 -> .7155),
but two CEs double the reranking time. ce_r1 / ce_r2 are epoch_02 + one low-lr epoch, so they sit close to it
in weight space; averaging the WEIGHTS gives ONE model (1x inference cost) that often behaves like the score
average. Whether it does here is an empirical question -> score val with it (run_soup.sh).

  python ce_soup.py --ckpts A.pt B.pt [C.pt] --w 0.5 0.5 --out ../v2_outputs/ce_soup_x/weights.pt
Output has the format cross_rerank.py --ckpt reads ({'model_state_dict': ...}); aspect heads are dropped.
"""
import argparse, os
import torch

p = argparse.ArgumentParser()
p.add_argument('--ckpts', nargs='+', required=True)
p.add_argument('--w', type=float, nargs='+', required=True)
p.add_argument('--out', required=True)
args = p.parse_args()
assert len(args.ckpts) == len(args.w) >= 2 and abs(sum(args.w) - 1) < 1e-6, 'one weight per checkpoint, summing to 1'
sds = [torch.load(f, map_location='cpu', weights_only=False)['model_state_dict'] for f in args.ckpts]
keys = [k for k in sds[0] if not k.startswith('aspect_heads')]
for f, sd in zip(args.ckpts, sds):
    miss = [k for k in keys if k not in sd]
    assert not miss, f'{f} lacks {len(miss)} tensors of the first checkpoint, e.g. {miss[:3]}'
out, n_avg, dist = {}, 0, 0.0
for k in keys:
    ts = [sd[k] for sd in sds]
    assert all(t.shape == ts[0].shape for t in ts), f'shape mismatch at {k}'
    if ts[0].is_floating_point():
        out[k] = sum(w * t.double() for w, t in zip(args.w, ts)).to(ts[0].dtype)
        n_avg += 1
        dist += float(((ts[0].double() - ts[1].double()) ** 2).sum())
    else:
        assert all(torch.equal(t, ts[0]) for t in ts), f'non-float tensor {k} differs between checkpoints'
        out[k] = ts[0].clone()
norm0 = sum(float((sds[0][k].double() ** 2).sum()) for k in keys if sds[0][k].is_floating_point()) ** 0.5
os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
torch.save({'model_state_dict': out, 'soup_of': args.ckpts, 'soup_w': args.w}, args.out)
print(f'CE_SOUP wrote {args.out}: {n_avg} float tensors averaged with w {args.w} | '
      f'relative weight distance of the first two checkpoints {dist ** 0.5 / norm0:.5f}')
