"""Experiment A3, step 1: token features for the attention reranker (Alex's AttentionScorer idea).

Takes the fine-tuned dense bi-encoder saved by dense_train.py (dense_<tag>_model/), runs it once over
  * every catalog product      ('product: ' + title | store | features | description, 256 tokens)
  * every query of the given union files (the five reviews joined by [SEP] exactly as dense_train builds them)
and keeps the last hidden state of every real token, projected 768 -> --dim with PCA (fit here on a
sample of product + query tokens) and L2-normalised (like the ColBERT vectors of Alex's notebook).

Why the dense model and not a new one: it is already fine-tuned for review <-> product matching, and
the val queries were held out of its training (dense_val), so val features are honest.
Use the SAME model for val and test features (the reranker learns on val and is applied to test).

Outputs (in --out_dir):
  pca.npz                          mean, components (dim x 768), explained variance ratio
  doc_tok.npy   [50k, dlen, dim]   fp16, valid tokens packed to the left;  doc_len.npy [50k] int16
  <union>_qtok.npy [nq, qlen, dim] fp16, packed;  <union>_qseg.npy [nq, qlen] int8 = review index, -1 = pad
  meta.json
GPU time (L4, estimate): ~5 min products, ~3 min per 10k queries.

usage: python attn_features.py --model_dir ../v2_outputs/dense_val_model \
         --union ../v2_outputs/union_val.npz ../v2_outputs/union_test.npz --out_dir ../v2_outputs/attn_feats
"""
import argparse, json, os, time
import numpy as np, torch
from transformers import AutoModel, AutoTokenizer
from common import load_all, review_texts, doc_text_dense, OUT_DIR, set_seed, save_manifest

p = argparse.ArgumentParser()
p.add_argument('--model_dir', default=os.path.join(OUT_DIR, 'dense_val_model'))
p.add_argument('--union', nargs='+', required=True, help='union npz files from fuse.py --save_union')
p.add_argument('--out_dir', default=os.path.join(OUT_DIR, 'attn_feats'))
p.add_argument('--dim', type=int, default=128)
p.add_argument('--qlen', type=int, default=512)
p.add_argument('--dlen', type=int, default=256)
p.add_argument('--bs', type=int, default=64)
p.add_argument('--pca_docs', type=int, default=4000)
p.add_argument('--pca_queries', type=int, default=1000)
p.add_argument('--l2', type=int, default=1)
p.add_argument('--limit_docs', type=int, default=0, help='debug: only encode the first N products')
args = p.parse_args()
set_seed(42)
os.makedirs(args.out_dir, exist_ok=True)
dev = 'cuda' if torch.cuda.is_available() else 'cpu'
amp = torch.bfloat16 if dev == 'cuda' and torch.cuda.is_bf16_supported() else torch.float32

cat, train, test = load_all()
tok = AutoTokenizer.from_pretrained(args.model_dir)
model = AutoModel.from_pretrained(args.model_dir).to(dev).eval()
SEP = tok.sep_token or ' | '
SPECIAL = torch.tensor(sorted(set(tok.all_special_ids)), device=dev)
N = args.limit_docs or len(cat)


def build_query(revs, qlen):
    """Copy of dense_train.build_query (shuffle=False): fair token budget per review."""
    ids = [tok(r, add_special_tokens=False)['input_ids'] for r in revs]
    budget = qlen - 2 - len(ids) - 2
    lens = [len(x) for x in ids]
    alloc = [0] * len(ids)
    remaining, order = budget, sorted(range(len(ids)), key=lambda i: lens[i])
    for k, i in enumerate(order):
        share = remaining // (len(ids) - k)
        alloc[i] = min(lens[i], share)
        remaining -= alloc[i]
    return 'query: ' + f' {SEP} '.join(tok.decode(x[:a]) for x, a in zip(ids, alloc))


@torch.no_grad()
def hidden(texts, maxlen):
    b = tok(texts, padding=True, truncation=True, max_length=maxlen, return_tensors='pt').to(dev)
    with torch.autocast(device_type=dev, dtype=amp, enabled=amp != torch.float32):
        h = model(**b).last_hidden_state
    ids = b['input_ids']
    valid = b['attention_mask'].bool() & ~torch.isin(ids, SPECIAL)
    seg = torch.cumsum((ids == tok.sep_token_id).long(), 1)  # review index = number of [SEP] before the token
    return h.float(), valid, seg


doc_texts = ['product: ' + doc_text_dense(c) for c in cat[:N]]
unions = {os.path.splitext(os.path.basename(f))[0]: np.load(f) for f in args.union}
qtexts = {}
for name, z in unions.items():
    qtexts[name] = [build_query(review_texts((train if s == 'train' else test)[int(i)]), args.qlen)
                    for s, i in zip(z['split'], z['qidx'])]
    print(name, 'queries', len(qtexts[name]), flush=True)

# ---- 1) PCA on a token sample (streaming covariance, nothing big kept in memory) ----
pca_path = os.path.join(args.out_dir, 'pca.npz')
if not os.path.exists(pca_path):
    rng = np.random.default_rng(42)
    samp_d = [doc_texts[i] for i in rng.choice(N, min(args.pca_docs, N), replace=False)]
    allq = [t for v in qtexts.values() for t in v]
    samp_q = [allq[i] for i in rng.choice(len(allq), min(args.pca_queries, len(allq)), replace=False)]
    S1 = torch.zeros(model.config.hidden_size, dtype=torch.float64, device=dev)
    S2 = torch.zeros(model.config.hidden_size, model.config.hidden_size, dtype=torch.float64, device=dev)
    n = 0
    for texts, L in [(samp_d, args.dlen), (samp_q, args.qlen)]:
        for i in range(0, len(texts), args.bs):
            h, valid, _ = hidden(texts[i:i + args.bs], L)
            x = h[valid].double()
            S1 += x.sum(0); S2 += x.T @ x; n += len(x)
    mean = S1 / n
    cov = S2 / n - torch.outer(mean, mean)
    ev, evec = torch.linalg.eigh(cov)
    comps = evec[:, -args.dim:].flip(1).T.float()  # (dim, 768), largest variance first
    ratio = float(ev[-args.dim:].sum() / ev.sum())
    np.savez(pca_path, mean=mean.float().cpu().numpy(), comps=comps.cpu().numpy(), explained=ratio, n_tokens=n)
    print(f'PCA fit on {n} tokens, {args.dim} dims keep {ratio:.3f} of variance', flush=True)
_pz = np.load(pca_path)
MEAN = torch.tensor(_pz['mean'], device=dev)
COMPS = torch.tensor(_pz['comps'], device=dev)


def project(h):
    v = (h - MEAN) @ COMPS.T
    return torch.nn.functional.normalize(v, dim=-1) if args.l2 else v


def encode_store(texts, L, tok_path, aux_path, with_seg):
    if os.path.exists(tok_path) and os.path.exists(aux_path):
        print('exists, skip', tok_path); return
    T = np.lib.format.open_memmap(tok_path + '.tmp.npy', 'w+', np.float16, (len(texts), L, args.dim))
    aux = np.full((len(texts), L), -1, np.int8) if with_seg else np.zeros(len(texts), np.int16)
    order = np.argsort([len(t) for t in texts])  # length bucketing
    t0 = time.time()
    for bi in range(0, len(order), args.bs):
        idx = order[bi:bi + args.bs]
        h, valid, seg = hidden([texts[j] for j in idx], L)
        v = project(h).half().cpu().numpy()
        valid, seg = valid.cpu().numpy(), seg.cpu().numpy()
        for k, j in enumerate(idx):
            m = valid[k]
            n = int(m.sum())
            T[j, :n] = v[k][m]
            if with_seg:
                aux[j, :n] = np.minimum(seg[k][m], 127)
            else:
                aux[j] = n
        if (bi // args.bs) % 100 == 0:
            print(f'  {os.path.basename(tok_path)} {bi + len(idx)}/{len(texts)} {time.time() - t0:.0f}s', flush=True)
    T.flush(); del T
    os.replace(tok_path + '.tmp.npy', tok_path)
    np.save(aux_path, aux)


# ---- 2) products ----
encode_store(doc_texts, args.dlen, os.path.join(args.out_dir, 'doc_tok.npy'),
             os.path.join(args.out_dir, 'doc_len.npy'), with_seg=False)
# ---- 3) queries of each union file (rows aligned with the union file) ----
for name, texts in qtexts.items():
    encode_store(texts, args.qlen, os.path.join(args.out_dir, f'{name}_qtok.npy'),
                 os.path.join(args.out_dir, f'{name}_qseg.npy'), with_seg=True)
json.dump(dict(vars(args), n_docs=N, unions={k: len(v) for k, v in qtexts.items()},
               pca_explained=float(_pz['explained'])), open(os.path.join(args.out_dir, 'meta.json'), 'w'), indent=1)
save_manifest('attn_features', args, pca_explained=float(_pz['explained']))
print('done', args.out_dir)
