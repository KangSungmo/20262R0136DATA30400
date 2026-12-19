"""Encode a query file (and optionally the catalog) with a SAVED bi-encoder (dense_<tag>_model from dense_train.py).
No training. Same text building as dense_train.py: query = five reviews with a fair token budget, doc = product text.

  python dense_encode.py --model_dir ../v2_outputs/dense_val_rr01_model --doc_from ../v2_outputs/dense_val_rr01.npz \
      --out $OUT_DIR/dense.npz           (queries = QUERIES env or test_queries.json)
--doc_from: reuse doc_emb of an npz made by the SAME model (skips encoding 50k products). Without it the catalog is encoded.
Output npz: doc_emb, test_emb (the keys fuse.py --mode test reads) + train_emb when --doc_from has it.
"""
import argparse, os
import numpy as np, torch, torch.nn.functional as F
from transformers import AutoConfig, AutoModel, AutoTokenizer
from common import load_all, review_texts, doc_text_dense, OUT_DIR, set_seed, save_manifest

p = argparse.ArgumentParser()
p.add_argument('--model_dir', required=True)
p.add_argument('--doc_from', default='')
p.add_argument('--out', default=os.path.join(OUT_DIR, 'dense.npz'))
p.add_argument('--qlen', type=int, default=512)
p.add_argument('--dlen', type=int, default=256)
p.add_argument('--limit', type=int, default=0, help='debug: only the first N queries / products')
args = p.parse_args()
set_seed(42)
dev = 'cuda' if torch.cuda.is_available() else 'cpu'
amp_dtype = torch.bfloat16 if (dev == 'cuda' and torch.cuda.is_bf16_supported()) else torch.float32
assert os.path.isdir(args.model_dir) and os.listdir(args.model_dir), f'no saved model in {args.model_dir}'
cat, train, test = load_all()
tok = AutoTokenizer.from_pretrained(args.model_dir)
cfg = AutoConfig.from_pretrained(args.model_dir)
if hasattr(cfg, 'reference_compile'):
    cfg.reference_compile = False
model = AutoModel.from_pretrained(args.model_dir, config=cfg).to(dev).eval()
SEP = tok.sep_token or ' | '


def build_query(revs):
    """identical to dense_train.build_query (no shuffle): short reviews keep everything, the rest share the budget"""
    ids = [tok(r, add_special_tokens=False)['input_ids'] for r in revs]
    budget = args.qlen - 2 - len(ids) - 2
    lens = [len(x) for x in ids]
    alloc = [0] * len(ids)
    remaining, order = budget, sorted(range(len(ids)), key=lambda i: lens[i])
    for k, i in enumerate(order):
        share = remaining // (len(ids) - k)
        alloc[i] = min(lens[i], share)
        remaining -= alloc[i]
    return 'query: ' + f' {SEP} '.join(tok.decode(x[:a]) for x, a in zip(ids, alloc))


@torch.no_grad()
def encode_all(texts, maxlen, bs):
    E = None
    order = np.argsort([len(t) for t in texts])
    for i in range(0, len(texts), bs):
        idx = order[i:i + bs]
        b = tok([texts[j] for j in idx], padding=True, truncation=True, max_length=maxlen, return_tensors='pt').to(dev)
        with torch.autocast(device_type='cuda' if dev == 'cuda' else 'cpu', dtype=amp_dtype, enabled=amp_dtype != torch.float32):
            h = model(**b).last_hidden_state
        m = b['attention_mask'].unsqueeze(-1).to(h.dtype)
        e = F.normalize(((h * m).sum(1) / m.sum(1).clamp(min=1)).float(), dim=-1).cpu().half().numpy()
        if E is None:
            E = np.zeros((len(texts), e.shape[1]), np.float16)
        E[idx] = e
        if (i // bs) % 50 == 0:
            print(f'encoded {i + len(idx)}/{len(texts)}', flush=True)
    return E


if args.limit:
    test = test[:args.limit]
te_emb = encode_all([build_query(review_texts(q)) for q in test], args.qlen, 64)
extra = {}
if args.doc_from:
    _d = np.load(args.doc_from)
    doc_emb = _d['doc_emb']
    assert doc_emb.shape == (len(cat), te_emb.shape[1]), (doc_emb.shape, te_emb.shape)
    if 'train_emb' in _d.files:      # the train-query embeddings (the seen-review step of fuse.py --known reads them)
        extra['train_emb'] = _d['train_emb']
    print('doc_emb reused from', args.doc_from, '| also copied:', list(extra))
else:
    docs = ['product: ' + doc_text_dense(c) for c in cat]
    doc_emb = encode_all(docs[:args.limit] if args.limit else docs, args.dlen, 128)
np.savez(args.out, doc_emb=doc_emb, test_emb=te_emb, **extra)
print('saved', args.out, 'queries', te_emb.shape, 'docs', doc_emb.shape)
save_manifest(os.path.basename(args.out).replace('.npz', ''), args, n_queries=len(test))
print('DENSE_ENCODE DONE')
