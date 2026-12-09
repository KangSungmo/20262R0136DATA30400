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
args = p.parse_args()
set_seed(42)
dev = 'cuda'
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

    def forward(self, ids, mask):
        h = self.encoder(input_ids=ids, attention_mask=mask, return_dict=True).last_hidden_state
        w = mask.unsqueeze(-1).to(h.dtype)
        pooled = (h * w).sum(1, dtype=torch.float32) / mask.sum(1, keepdim=True).clamp_min(1)
        return self.ranking_head(pooled).flatten()


model = ModernCross(AutoModel.from_config(cfg, attn_implementation='sdpa'))
state = torch.load(args.ckpt, map_location='cpu', weights_only=False)['model_state_dict']
missing = model.load_state_dict({k: v for k, v in state.items() if not k.startswith('aspect_heads')}, strict=True)
model.to(dev).eval()

z = np.load(args.cands)
splits, qidx, cands = z['split'], z['qidx'], z['cands'][:, :args.topn]
rev = lambda s, i: f' {tok.sep_token} '.join(r['text'].strip() for r in (train if s == 'train' else test)[i]['reviews'])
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
        with torch.autocast('cuda', dtype=torch.bfloat16):
            s = model(enc['input_ids'], enc['attention_mask']).float().cpu().numpy()
        for j, v in zip(idx, s):
            scores[pairs[j]] = v
            done_m[pairs[j]] = True
        if (b // args.bs) % 300 == 299:
            np.savez(partial + '.tmp.npz', cands=cands, scores=scores, done=done_m)
            os.replace(partial + '.tmp.npz', partial)
        if (b // args.bs) % 200 == 0:
            done = b + len(idx)
            print(f'{done}/{len(order)} pairs, {done / (time.time() - t0):.0f} pairs/s', flush=True)
np.savez(out, split=splits, qidx=qidx, cands=cands, scores=scores, done=done_m)
print('saved', out)
if os.path.exists(partial):
    os.remove(partial)
save_manifest(os.path.basename(out).replace('.npz', ''), args, n_pairs=len(pairs))
