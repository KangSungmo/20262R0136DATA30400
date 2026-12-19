"""Stage 3: rerank top-N candidates with the already-trained ModernBERT cross-encoder
(DATA304_ModernBERT_Cross_Training_PairLoss.ipynb, epoch 2 = best val R@10 0.571).
Input format is copied from that notebook: reviews joined by ' [SEP] ' as sequence A,
'Product: ... [SEP] Store: ... [SEP] Features: ... [SEP] Description: ...' as sequence B,
truncation longest_first at 1024, mean pooling + linear ranking head.

usage: python cross_rerank.py --cands ../v2_outputs/test_cands.npz --ckpt <epoch_02.pt> --topn 50
"""
import argparse, glob, os, time
import numpy as np, torch, torch.nn as nn
from transformers import AutoConfig, AutoModel, AutoTokenizer
from common import load_all, OUT_DIR, set_seed, save_manifest

p = argparse.ArgumentParser()
p.add_argument('--cands', required=True)
p.add_argument('--ckpt', default='')
p.add_argument('--topn', type=int, default=50)
p.add_argument('--bs', type=int, default=32)
p.add_argument('--max_len', type=int, default=1024)
p.add_argument('--backbone', default='answerdotai/ModernBERT-base')
p.add_argument('--out', default='')
p.add_argument('--shard', default='', help='k/n: score only every n-th pair (from position k) of the length-sorted list, '
               'so n machines split the work evenly; merge with cross_merge.py')
p.add_argument('--reuse', default='', help='earlier *_cross.npz: pairs already scored there are copied, not recomputed')
p.add_argument('--rev_reviews', type=int, default=0, help='1: the reviews are joined in REVERSE order (the last review first). '
               'With longest_first truncation the tail of the review side is cut, so the two orders show the model different reviews')
p.add_argument('--only_trunc', type=int, default=0, help='1: score only the pairs whose REVIEW side is truncated at --max_len '
               '(the others keep done=False); with --rev_reviews 1 this is the extra pass of ce_tta.py')
p.add_argument('--save_vec', type=int, default=0, help='1: also save the 768-d pooled pair vector of every pair '
               '(fp16 memmap <out>_vecs.npy, shape (queries, topn, 768)) for heads trained on top (moe_train.py)')
args = p.parse_args()
assert not (args.save_vec and (args.reuse or args.shard)), '--save_vec needs every pair computed here (no --reuse/--shard)'
set_seed(42)
dev = 'cuda' if torch.cuda.is_available() else 'cpu'  # cpu only for smoke tests
if not args.ckpt:
    hits = sorted(glob.glob(os.path.join(os.path.dirname(OUT_DIR), 'data304_outputs', 'modernbert_cross_multiaspect',
                                         'checkpoints', '*', 'epoch_02.pt')))
    assert hits, 'pass --ckpt path/to/epoch_02.pt'
    args.ckpt = hits[0]
print('checkpoint', args.ckpt)

cat, train, test = load_all()


def metadata_text(item):
    fields = [('title', 'Product'), ('store', 'Store'), ('features', 'Features'), ('description', 'Description')]
    parts = [f'{label}: {(item.get(key) or "").strip()}' for key, label in fields if (item.get(key) or '').strip()]
    return ' [SEP] '.join(parts) or 'Product metadata not available'


CAT_TEXTS = [metadata_text(c) for c in cat]
tok = AutoTokenizer.from_pretrained(args.backbone, use_fast=True)
tok.truncation_side = 'right'; tok.padding_side = 'right'
cfg = AutoConfig.from_pretrained(args.backbone)
if hasattr(cfg, 'reference_compile'):
    cfg.reference_compile = False


class ModernCross(nn.Module):
    def __init__(self, backbone):
        super().__init__()
        self.encoder = backbone
        self.ranking_head = nn.Linear(backbone.config.hidden_size, 1)

    def forward(self, ids, mask, return_vec=False):
        h = self.encoder(input_ids=ids, attention_mask=mask, return_dict=True).last_hidden_state
        w = mask.unsqueeze(-1).to(h.dtype)
        pooled = (h * w).sum(1, dtype=torch.float32) / mask.sum(1, keepdim=True).clamp_min(1)
        s = self.ranking_head(pooled).flatten()
        return (s, pooled) if return_vec else s


model = ModernCross(AutoModel.from_config(cfg, attn_implementation='sdpa'))
state = torch.load(args.ckpt, map_location='cpu', weights_only=False)
state = state.get('model_state_dict', state)   # full checkpoint or bare state dict (cross_epoch02_weights.pt)
missing = model.load_state_dict({k: v for k, v in state.items() if not k.startswith('aspect_heads')}, strict=True)
model.to(dev).eval()

z = np.load(args.cands)
splits, qidx, cands = z['split'], z['qidx'], z['cands'][:, :args.topn]
_ord = (lambda rs: rs[::-1]) if args.rev_reviews else (lambda rs: rs)
rev = lambda s, i: f' {tok.sep_token} '.join(r['text'].strip() for r in _ord((train if s == 'train' else test)[i]['reviews']))
scores = np.zeros(cands.shape, np.float32)
out = args.out or args.cands.replace('_cands.npz', '_cross.npz')
if args.shard:
    out = out.replace('.npz', '') + '_shard%sof%s.npz' % tuple(args.shard.split('/'))
# partial results are checkpointed every few minutes, so a stopped instance resumes instead of starting over
partial = out.replace('.npz', '') + '.partial.npz'
done_m = np.zeros(cands.shape, bool)
if os.path.exists(partial):
    zp = np.load(partial)
    if zp['cands'].shape == cands.shape and (zp['cands'] == cands).all():
        done_m, scores = zp['done'].copy(), zp['scores'].copy()
        print('resuming from', partial, int(done_m.sum()), 'pairs already scored')
vecs = None
if args.save_vec:
    from numpy.lib.format import open_memmap
    vec_path = out.replace('.npz', '') + '_vecs.npy'
    shape = cands.shape + (model.ranking_head.in_features,)
    if done_m.any() and os.path.exists(vec_path):
        vecs = open_memmap(vec_path, mode='r+')
        assert vecs.shape == shape, (vecs.shape, shape)
    else:
        done_m[:] = False  # no vectors on disk for the scored pairs: start over
        vecs = open_memmap(vec_path, mode='w+', dtype=np.float16, shape=shape)
    print('pair vectors ->', vec_path, shape)
known = {}
if args.reuse:  # e.g. top-100 run reusing the top-50 scores: only ranks 51-100 are new work
    zr = np.load(args.reuse)
    for sp, qi, cr, sr in zip(zr['split'], zr['qidx'], zr['cands'], zr['scores']):
        known[(str(sp), int(qi))] = dict(zip(cr.tolist(), sr.tolist()))
pairs = []
for r in range(len(qidx)):
    kd = known.get((str(splits[r]), int(qidx[r])), {})
    for k in range(cands.shape[1]):
        v = kd.get(int(cands[r, k]))
        if v is None:
            pairs.append((r, k))
        else:
            scores[r, k] = v
            done_m[r, k] = True
if args.only_trunc:
    # longest_first: tokens are removed one at a time from the currently longer side. With T = max_len - 3 special tokens the
    # review side (a tokens) loses its tail exactly when a + b > T and a > T/2 (b = product tokens).
    T = args.max_len - 3
    ntok = lambda texts: np.array([len(x) for i in range(0, len(texts), 2000)
                                   for x in tok(texts[i:i + 2000], add_special_tokens=False)['input_ids']])
    qa = ntok([rev(splits[r], qidx[r]) for r in range(len(qidx))])
    ud = np.unique(cands); db = dict(zip(ud.tolist(), ntok([CAT_TEXTS[c] for c in ud]).tolist()))
    n0 = len(pairs)
    pairs = [(r, k) for r, k in pairs if qa[r] + db[int(cands[r, k])] > T and qa[r] > T / 2]
    print(f'only_trunc: {len(pairs)} of {n0} pairs have a truncated review side ({len(pairs) / max(n0, 1):.3f}); '
          f'queries with more than {T // 2} review tokens: {(qa > T / 2).mean():.3f}')
print('pairs to score', len(pairs), 'reused', cands.size - len(pairs))
# length bucketing: sort pairs by rough char length to minimise padding
lens = np.array([len(rev(splits[r], qidx[r])) + len(CAT_TEXTS[cands[r, k]]) for r, k in pairs])
order = np.argsort(lens, kind='stable')
if args.shard:
    sk, sn = map(int, args.shard.split('/'))
    order = order[sk::sn]
    print('shard', args.shard, 'pairs', len(order))
# resume: drop pairs finished before the stop (after sharding, so the k/n split stays the same)
order = np.array([j for j in order if not done_m[pairs[j]]], dtype=np.int64)
print('pairs left in this run', len(order))
t0 = time.time()
with torch.no_grad():
    for b in range(0, len(order), args.bs):
        idx = order[b:b + args.bs]
        A = [rev(splits[pairs[j][0]], qidx[pairs[j][0]]) for j in idx]
        B = [CAT_TEXTS[cands[pairs[j][0], pairs[j][1]]] for j in idx]
        enc = tok(A, text_pair=B, padding=True, truncation='longest_first', max_length=args.max_len,
                  return_token_type_ids=False, return_tensors='pt').to(dev)
        with torch.autocast(dev, dtype=torch.bfloat16):
            s, pv = model(enc['input_ids'], enc['attention_mask'], return_vec=True)
            s = s.float().cpu().numpy()
            if vecs is not None:
                pv = pv.float().cpu().numpy().astype(np.float16)
        for n_, (j, v) in enumerate(zip(idx, s)):
            scores[pairs[j]] = v
            done_m[pairs[j]] = True
            if vecs is not None:
                vecs[pairs[j]] = pv[n_]
        if (b // args.bs) % 300 == 299:
            if vecs is not None:
                vecs.flush()  # vectors on disk before the partial file marks them done
            np.savez(partial + '.tmp.npz', cands=cands, scores=scores, done=done_m)
            os.replace(partial + '.tmp.npz', partial)
        if (b // args.bs) % 200 == 0:
            done = b + len(idx)
            print(f'{done}/{len(order)} pairs, {done / (time.time() - t0):.0f} pairs/s', flush=True)
if vecs is not None:
    vecs.flush()
np.savez(out, split=splits, qidx=qidx, cands=cands, scores=scores, done=done_m)
print('saved', out)
if os.path.exists(partial):
    os.remove(partial)
save_manifest(os.path.basename(out).replace('.npz', ''), args, n_pairs=len(pairs))
