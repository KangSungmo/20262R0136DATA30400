"""Report figures that need the GPU (12-19). Writes ONE npz; the plots are made on the CPU from it (no training, no test labels).

  python fig_gpu.py --out $OUT_DIR/fig_gpu.npz [--pairs fig_sal_pairs.json] [--per_cat 150] [--n_cat 8]

Part 1 (embeddings): 2,000-query validation split, the 8 largest level-2 categories, up to --per_cat queries each, and their
  gold products. Every query / product text is encoded exactly like dense_train.py / dense_encode.py (prefix 'query: ' /
  'product: ', fair review budget 512 tokens, product 512 tokens, mean pooling, L2 norm) by
    raw_mbL   answerdotai/ModernBERT-large            (MLM pre-training only = the start point of BE 1)
    tr_mbL5   OUT_DIR/dense_probe_mbL5_model           (BE 1 trained on the 18k split-train queries; val never seen)
    raw_mbmL  joe32140/ModernBERT-large-msmarco        (start point of BE 2)
    tr_mbmL5  OUT_DIR/dense_probe_mbmL5_model           (BE 2 trained on the 18k split)
  A model folder that is missing is pulled from pod-io (pod_io.py pull), or skipped with a message.
Part 2 (cross-encoder token attribution): the large CE (OUT_DIR/ceLr/weights.pt, backbone answerdotai/ModernBERT-large,
  input [reviews | product], 1,024 tokens, as cross_rerank.py) on the (val query, product) pairs of --pairs: score,
  gradient x input of the token embeddings (per token: sum over dims, signed), and the score with each review left out.
"""
import argparse, json, os, subprocess, sys, time
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from transformers import AutoConfig, AutoModel, AutoTokenizer
from common import load_all, load_split, review_texts, doc_text_dense, OUT_DIR, set_seed

p = argparse.ArgumentParser()
p.add_argument('--out', default=os.path.join(OUT_DIR, 'fig_gpu.npz'))
p.add_argument('--pairs', default=os.path.join(os.path.dirname(os.path.abspath(__file__)), 'params', 'fig_sal_pairs.json'))
p.add_argument('--per_cat', type=int, default=150)
p.add_argument('--n_cat', type=int, default=8)
p.add_argument('--models', default='raw_mbL,tr_mbL5,raw_mbmL,tr_mbmL5')
p.add_argument('--skip_sal', type=int, default=0)
p.add_argument('--limit', type=int, default=0, help='smoke test: only this many queries')
args = p.parse_args()
set_seed(42)
dev = 'cuda' if torch.cuda.is_available() else 'cpu'
amp = torch.bfloat16 if dev == 'cuda' else torch.float32
t0 = time.time()
cat, train, _ = load_all()
_, va = load_split()
val = [q for q in train if q['query_id'] in va]
lvl2 = lambda q: ' > '.join(q['category_path'].split(' > ')[:2])
from collections import Counter
top = [c for c, _ in Counter(lvl2(q) for q in val).most_common(args.n_cat)]
rng = np.random.default_rng(0)
sel = []
for c in top:
    idx = [i for i, q in enumerate(val) if lvl2(q) == c]
    sel += sorted(rng.choice(idx, min(args.per_cat, len(idx)), replace=False).tolist())
if args.limit:
    sel = sel[:args.limit]
qs = [val[i] for i in sel]
gold = np.array([int(q['item_id'][1:]) for q in qs])
assert all(cat[g]['item_id'] == q['item_id'] for g, q in zip(gold, qs))
labels = np.array([top.index(lvl2(q)) for q in qs])
print(f'FIG_GPU sample: {len(qs)} val queries, {len(set(gold.tolist()))} gold products, categories: {top}', flush=True)
res = dict(query_ids=np.array([q['query_id'] for q in qs]), gold=gold, label=labels, cat_names=np.array(top))

MODELS = {'raw_mbL': 'answerdotai/ModernBERT-large', 'tr_mbL5': os.path.join(OUT_DIR, 'dense_probe_mbL5_model'),
          'raw_mbmL': 'joe32140/ModernBERT-large-msmarco', 'tr_mbmL5': os.path.join(OUT_DIR, 'dense_probe_mbmL5_model')}


def ensure_dir(path):
    if path.startswith(OUT_DIR) and not os.path.isfile(os.path.join(path, 'model.safetensors')):
        rel = os.path.relpath(path, OUT_DIR)
        names = [f'{rel}/{f}' for f in ('config.json', 'tokenizer.json', 'tokenizer_config.json', 'model.safetensors')]
        print('pulling', names, flush=True)
        subprocess.run([sys.executable, 'pod_io.py', 'pull'] + names, check=False)
    return (not path.startswith(OUT_DIR)) or os.path.isfile(os.path.join(path, 'model.safetensors'))


def encode_with(name_or_dir, qlen=512, dlen=512):
    tok = AutoTokenizer.from_pretrained(name_or_dir)
    cfg = AutoConfig.from_pretrained(name_or_dir)
    if hasattr(cfg, 'reference_compile'):
        cfg.reference_compile = False
    model = AutoModel.from_pretrained(name_or_dir, config=cfg).to(dev).eval()
    SEP = tok.sep_token or ' | '

    def build_query(revs):     # = dense_encode.build_query
        ids = [tok(r, add_special_tokens=False)['input_ids'] for r in revs]
        budget = qlen - 2 - len(ids) - 2
        lens = [len(x) for x in ids]
        alloc, remaining = [0] * len(ids), budget
        for k, i in enumerate(sorted(range(len(ids)), key=lambda i: lens[i])):
            share = remaining // (len(ids) - k)
            alloc[i] = min(lens[i], share)
            remaining -= alloc[i]
        return 'query: ' + f' {SEP} '.join(tok.decode(x[:a]) for x, a in zip(ids, alloc))

    @torch.no_grad()
    def enc(texts, maxlen, bs=64):
        E = np.zeros((len(texts), model.config.hidden_size), np.float32)
        order = np.argsort([len(t) for t in texts])
        for i in range(0, len(texts), bs):
            idx = order[i:i + bs]
            b = tok([texts[j] for j in idx], padding=True, truncation=True, max_length=maxlen, return_tensors='pt').to(dev)
            with torch.autocast(device_type='cuda' if dev == 'cuda' else 'cpu', dtype=amp, enabled=amp != torch.float32):
                h = model(**b).last_hidden_state
            m = b['attention_mask'].unsqueeze(-1).to(h.dtype)
            E[idx] = F.normalize(((h * m).sum(1) / m.sum(1).clamp(min=1)).float(), dim=-1).cpu().numpy()
        return E
    Eq = enc([build_query(review_texts(q)) for q in qs], qlen)
    Ed = enc(['product: ' + doc_text_dense(cat[g]) for g in gold], dlen)
    del model; torch.cuda.empty_cache() if dev == 'cuda' else None
    return Eq.astype(np.float16), Ed.astype(np.float16)


for name in [m for m in args.models.split(',') if m]:
    path = MODELS[name]
    if not ensure_dir(path):
        print(f'FIG_GPU skip {name}: no model at {path}', flush=True); continue
    try:
        Eq, Ed = encode_with(path)
    except Exception as e:
        print(f'FIG_GPU skip {name}: {type(e).__name__}: {e}', flush=True); continue
    res[f'q_{name}'], res[f'd_{name}'] = Eq, Ed
    S = Eq.astype(np.float32) @ Ed.astype(np.float32).T
    r = (S > np.diag(S)[:, None]).sum(1)
    print(f'FIG_GPU emb {name}: in-sample R@1 {(r == 0).mean():.3f} R@10 {(r < 10).mean():.3f} '
          f'cos(query, gold) {np.diag(S).mean():.3f} vs random {S.mean():.3f}  ({time.time() - t0:.0f}s)', flush=True)
    np.savez(args.out, **res)

# ---------------- part 2: large CE token attribution ----------------
if not args.skip_sal and os.path.isfile(args.pairs):
    CK = os.path.join(OUT_DIR, 'ceLr', 'weights.pt')
    if not os.path.isfile(CK):
        subprocess.run([sys.executable, 'pod_io.py', 'pull', 'ceLr/weights.pt'], check=False)
    BB = 'answerdotai/ModernBERT-large'
    pairs = json.load(open(args.pairs))
    tok = AutoTokenizer.from_pretrained(BB, use_fast=True)
    tok.truncation_side = 'right'; tok.padding_side = 'right'
    cfg = AutoConfig.from_pretrained(BB)
    if hasattr(cfg, 'reference_compile'):
        cfg.reference_compile = False

    class ModernCross(nn.Module):           # = cross_rerank.ModernCross
        def __init__(self, backbone):
            super().__init__()
            self.encoder = backbone
            self.ranking_head = nn.Linear(backbone.config.hidden_size, 1)

        def forward(self, ids, mask):
            h = self.encoder(input_ids=ids, attention_mask=mask, return_dict=True).last_hidden_state
            w = mask.unsqueeze(-1).to(h.dtype)
            pooled = (h * w).sum(1, dtype=torch.float32) / mask.sum(1, keepdim=True).clamp_min(1)
            return self.ranking_head(pooled).flatten()

    model = ModernCross(AutoModel.from_config(cfg, attn_implementation='eager'))
    st = torch.load(CK, map_location='cpu', weights_only=False)
    st = st.get('model_state_dict', st)
    model.load_state_dict({k: v for k, v in st.items() if not k.startswith('aspect_heads')}, strict=True)
    model.to(dev).eval()

    def meta(item):                          # = cross_rerank.metadata_text
        fields = [('title', 'Product'), ('store', 'Store'), ('features', 'Features'), ('description', 'Description')]
        parts = [f'{lab}: {(item.get(k) or "").strip()}' for k, lab in fields if (item.get(k) or '').strip()]
        return ' [SEP] '.join(parts) or 'Product metadata not available'
    vq = {q['query_id']: q for q in val}
    emb_layer = model.encoder.embeddings.tok_embeddings
    store = {}

    def _hook(m, i, o):
        if o.requires_grad:
            o.retain_grad()
        store['e'] = o
    emb_layer.register_forward_hook(_hook)

    def score(A, B, grad=False):
        enc = tok([A], text_pair=[B], truncation='longest_first', max_length=1024, return_token_type_ids=False,
                  return_tensors='pt').to(dev)
        with torch.set_grad_enabled(grad):
            s = model(enc['input_ids'], enc['attention_mask'])[0]
        return s, enc['input_ids'][0]
    sal = []
    for pr in pairs:
        q = vq[pr['query_id']]
        revs = [r['text'].strip() for r in q['reviews']]
        sep = f' {tok.sep_token} '
        for which in ('gold', 'top'):
            if which == 'top' and pr['top'] == pr['gold']:
                continue
            B = meta(cat[pr[which]])
            model.zero_grad()
            s, ids = score(sep.join(revs), B, grad=True)
            s.backward()
            e = store['e']
            gxi = (e.grad[0] * e[0]).sum(-1).detach().float().cpu().numpy()
            gn = e.grad[0].norm(dim=-1).detach().float().cpu().numpy()
            loo = [float(score(sep.join(revs[:k] + revs[k + 1:]), B)[0]) for k in range(len(revs))]
            toks = tok.convert_ids_to_tokens(ids.tolist())
            sal.append(dict(query_id=pr['query_id'], kind=pr['kind'], which=which, product=int(pr[which]),
                            score=float(s), loo=loo, tokens=toks, gxi=gxi.tolist(), gnorm=gn.tolist()))
            print(f'FIG_GPU sal {pr["query_id"]} {pr["kind"]}/{which}: score {float(s):.3f} (stored {pr["score_" + which]:.3f}) '
                  f'leave-one-review-out {[round(x - float(s), 2) for x in loo]}', flush=True)
    res['sal_json'] = np.array(json.dumps(sal))
    np.savez(args.out, **res)
print(f'FIG_GPU DONE {args.out} ({time.time() - t0:.0f}s)', flush=True)
