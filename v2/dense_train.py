"""Stage 1b: fine-tune a bi-encoder (dense retriever) and save embeddings.

Query  = five reviews, each given a fair share of the token budget, joined by [SEP].
Doc    = title | store | features | description.
Loss   = InfoNCE (query -> in-batch docs + BM25 hard negatives)
         + reverse InfoNCE (doc -> in-batch queries).  The reverse term matches the
         "one product <-> one query" structure that the inverted-softmax step exploits.

--hard_file : hard negatives come from the pipeline's own candidate lists of the train queries (train_cross_top50.npz:
              stage-1 top-50 + cross-encoder scores) instead of BM25 ranks; near-duplicates of the gold are never used.
--distill_w : adds a KL term that makes the BE scores of [gold + its hard negatives] follow the cross-encoder scores of
              that file (needs --hard_file).

--mode val : train on the 18k split-train queries (for model selection on the 2k val)
--mode full: train on all 20k train queries (+ optional pseudo pairs) for the submission
Outputs: dense_<tag>.npz with doc_emb (50k x d), train_emb, test_emb (fp16).
"""
import argparse, math, os, random, time
import numpy as np, torch, torch.nn.functional as F
from transformers import AutoConfig, AutoModel, AutoTokenizer
from common import load_all, load_split, review_texts, doc_text_dense, OUT_DIR, set_seed, save_manifest

p = argparse.ArgumentParser()
p.add_argument('--mode', default='val', choices=['val', 'full'])
p.add_argument('--model', default='answerdotai/ModernBERT-base')
p.add_argument('--epochs', type=int, default=3)
p.add_argument('--bs', type=int, default=32)
p.add_argument('--lr', type=float, default=3e-5)
p.add_argument('--qlen', type=int, default=512)
p.add_argument('--dlen', type=int, default=256)
p.add_argument('--temp', type=float, default=0.05)
p.add_argument('--hard_negs', type=int, default=1, help='BM25 hard negatives per query')
p.add_argument('--hard_from', type=int, default=3, help='sample hard negs from BM25 ranks [hard_from, hard_to)')
p.add_argument('--hard_to', type=int, default=60)
p.add_argument('--pseudo', default='', help='npz with test_q, item arrays of pseudo pairs (full mode)')
p.add_argument('--tag', default='')
p.add_argument('--limit', type=int, default=0, help='debug: use only N training queries')
p.add_argument('--rr_weight', type=float, default=0.0,
               help='review-review contrastive weight (Alex pair-loss idea). 0 = off, identical to the base run')
p.add_argument('--rr_qlen', type=int, default=256, help='token budget of each review subset in the rr loss')
p.add_argument('--resume', type=int, default=1,
               help='1 = if dense_<tag>_state.pt exists, continue from the last finished epoch')
p.add_argument('--no_grad_ckpt', action='store_true', help='disable gradient checkpointing (needs >24GB at bs 32)')
p.add_argument('--hard_file', default='',
               help='npz (qidx, cands, scores) with the pipeline candidate list of every train query, e.g. train_cross_top50.npz: '
                    '--hard_negs negatives per query are sampled from that list instead of BM25 ranks')
p.add_argument('--dup_jacc', type=float, default=0.8,
               help='--hard_file: candidates with the same title as the gold or title token-Jaccard >= this are never negatives')
p.add_argument('--distill_w', type=float, default=0.0,
               help='weight of KL(cross-encoder || BE) over [gold + its sampled hard negatives]; needs --hard_file. 0 = off')
p.add_argument('--distill_temp', type=float, default=1.0, help='temperature of the cross-encoder logits in the KL term')
args = p.parse_args()
set_seed(42)
dev = 'cuda' if torch.cuda.is_available() else 'cpu'
amp_dtype = torch.bfloat16 if (dev == 'cuda' and torch.cuda.is_bf16_supported()) else torch.float32
tag = args.tag or f'{args.mode}'

cat, train, test = load_all()
item_index = {c['item_id']: i for i, c in enumerate(cat)}
tr_ids, va_ids = load_split()
_bm = np.load(os.path.join(OUT_DIR, 'bm25_topk.npz'))
bm = {k: _bm[k] for k in _bm.files}  # materialize once (NpzFile reloads on every access)

# ---------- training pairs ----------
pairs = []  # (list_of_reviews, gold_item_idx, bm25_ranked_idx)
for qi, q in enumerate(train):
    if args.mode == 'val' and q['query_id'] not in tr_ids:
        continue
    pairs.append((review_texts(q), item_index[q['item_id']], bm['train_idx'][qi], qi))
if args.pseudo:
    ps = np.load(args.pseudo)
    for tq, it in zip(ps['test_q'], ps['item']):
        pairs.append((review_texts(test[tq]), int(it), bm['test_idx'][tq], -1))
    print('pseudo pairs added:', len(ps['item']))
if args.limit:
    pairs = pairs[:args.limit]
print('training pairs:', len(pairs), 'device', dev, amp_dtype)

# ---------- hard negatives from the pipeline's own candidate lists (--hard_file) ----------
# POOL[train index] = (candidate items, their cross-encoder scores, cross-encoder score of the gold or nan)
POOL = {}
if args.distill_w > 0 and not args.hard_file:
    raise SystemExit('--distill_w needs --hard_file (the cross-encoder scores come from that file)')
if args.hard_file:
    import re as _re
    _nt = lambda t: ' '.join(_re.findall(r'[a-z0-9]+', (t or '').lower()))
    _titles = [_nt(c.get('title')) for c in cat]
    _ttok = [set(t.split()) for t in _titles]
    hz = np.load(args.hard_file)
    _row = {int(q): r for r, q in enumerate(hz['qidx'])}
    n_dup = n_nogold = n_nolist = 0
    for _, g, _, qi in pairs:
        r = _row.get(qi)
        if r is None:
            n_nolist += 1
            continue
        cc, sc = hz['cands'][r], hz['scores'][r].astype(np.float32)
        keep = []
        for j, d in enumerate(cc):
            d = int(d)
            if d == g:
                continue
            jac = len(_ttok[d] & _ttok[g]) / max(1, len(_ttok[d] | _ttok[g]))
            if _titles[d] == _titles[g] or jac >= args.dup_jacc:
                n_dup += 1
                continue
            keep.append(j)
        isg = cc == g
        gs = float(sc[isg][0]) if isg.any() else float('nan')
        n_nogold += int(not isg.any())
        POOL[qi] = (cc[keep].astype(np.int64), sc[keep], gs)
    _sz = np.array([len(v[0]) for v in POOL.values()] or [0])
    print(f'hard negatives from {args.hard_file}: lists for {len(POOL)} of {len(pairs)} training queries (BM25 negatives for the '
          f'other {n_nolist}) | usable candidates per query median {np.median(_sz):.0f} min {_sz.min()} | near-duplicates of the '
          f'gold dropped {n_dup} | gold not in its list {n_nogold} (no KL term for those) | {args.hard_negs} sampled per query '
          f'per step | distill_w {args.distill_w} temp {args.distill_temp}', flush=True)
    assert len(POOL) >= 0.9 * len(pairs) or args.limit, 'the --hard_file lists do not cover the training queries'

tok = AutoTokenizer.from_pretrained(args.model)
cfg = AutoConfig.from_pretrained(args.model)
if hasattr(cfg, 'reference_compile'):
    cfg.reference_compile = False  # no torch.compile on SageMaker (same as the ModernBERT cross notebook)
model = AutoModel.from_pretrained(args.model, config=cfg).to(dev)
if not args.no_grad_ckpt:
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
doc_texts = ['product: ' + doc_text_dense(c) for c in cat]
SEP = tok.sep_token or ' | '


def build_query(revs, shuffle=False, qlen=None):
    """Fair token budget: short reviews keep everything, the rest is split among long ones."""
    revs = list(revs)
    if shuffle:
        random.shuffle(revs)
    ids = [tok(r, add_special_tokens=False)['input_ids'] for r in revs]
    budget = (qlen or args.qlen) - 2 - len(ids) - 2
    lens = [len(x) for x in ids]
    alloc = [0] * len(ids)
    remaining, order = budget, sorted(range(len(ids)), key=lambda i: lens[i])
    for k, i in enumerate(order):
        share = remaining // (len(ids) - k)
        alloc[i] = min(lens[i], share)
        remaining -= alloc[i]
    return ('query: ' + f' {SEP} '.join(tok.decode(x[:a]) for x, a in zip(ids, alloc)))


def encode(texts, maxlen, train_mode=False):
    b = tok(texts, padding=True, truncation=True, max_length=maxlen, return_tensors='pt').to(dev)
    with torch.autocast(device_type='cuda' if dev == 'cuda' else 'cpu', dtype=amp_dtype, enabled=amp_dtype != torch.float32):
        h = model(**b).last_hidden_state
    m = b['attention_mask'].unsqueeze(-1).to(h.dtype)
    e = (h * m).sum(1) / m.sum(1).clamp(min=1)
    return F.normalize(e.float(), dim=-1)


# ---------- train ----------
opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
steps = args.epochs * math.ceil(len(pairs) / args.bs)
sched = torch.optim.lr_scheduler.LambdaLR(
    opt, lambda s: min(1.0, s / max(1, int(0.06 * steps))) * max(0.0, (steps - s) / max(1, steps - int(0.06 * steps))))
step, rr_run, start_ep = 0, 0.0, 0
kd_run = 0.0
run = 0.0   # --epochs 0: the pretrained checkpoint is saved and encoded as it is
# Full training state (weights + AdamW moments + LR schedule + RNG) saved after every epoch,
# so a crashed/stopped run resumes exactly where it was.
state_path = os.path.join(OUT_DIR, f'dense_{tag}_state.pt')
if args.resume and os.path.exists(state_path):
    st = torch.load(state_path, map_location='cpu', weights_only=False)
    model.load_state_dict(st['model']); opt.load_state_dict(st['opt']); sched.load_state_dict(st['sched'])
    step, start_ep = st['step'], st['epoch'] + 1
    random.setstate(st['py_rng']); np.random.set_state(st['np_rng']); torch.set_rng_state(st['torch_rng'])
    if dev == 'cuda' and st.get('cuda_rng') is not None:
        torch.cuda.set_rng_state_all(st['cuda_rng'])
    print(f'resumed from {state_path}: epoch {st["epoch"]} done, step {step}')
for ep in range(start_ep, args.epochs):
    model.train()
    order = np.random.permutation(len(pairs))
    t0, run = time.time(), 0.0
    for bi in range(0, len(order), args.bs):
        batch = [pairs[i] for i in order[bi:bi + args.bs]]
        golds = [g for _, g, _, _ in batch]
        gold_set = set(golds)
        docs = list(golds)
        own = []  # per query: (first column of its own hard negatives, how many, their cross-encoder scores, gold's score)
        for _, g, ranked, qi in batch:
            pool = POOL.get(qi)
            if pool is not None and len(pool[0]):
                ok = [j for j in range(len(pool[0])) if int(pool[0][j]) not in gold_set]
                sel = random.sample(ok, min(args.hard_negs, len(ok)))
                own.append((len(docs), len(sel), [float(pool[1][j]) for j in sel], pool[2]))
                docs += [int(pool[0][j]) for j in sel]
            else:
                cand = [int(x) for x in ranked[args.hard_from:args.hard_to] if int(x) not in gold_set]
                sel = random.sample(cand, min(args.hard_negs, len(cand)))
                own.append((len(docs), len(sel), None, float('nan')))
                docs += sel
        qe = encode([build_query(r, shuffle=True) for r, _, _, _ in batch], args.qlen)
        de = encode([doc_texts[d] for d in docs], args.dlen)
        logits = qe @ de.T / args.temp
        # mask duplicate docs that equal the gold of another query (same item twice)
        docs_t = torch.tensor(docs, device=dev)
        gold_t = torch.tensor(golds, device=dev)
        same = (docs_t[None, :] == gold_t[:, None])
        same[torch.arange(len(batch)), torch.arange(len(batch))] = False
        logits = logits.masked_fill(same, -1e4)
        target = torch.arange(len(batch), device=dev)
        loss = F.cross_entropy(logits, target) + F.cross_entropy(logits[:, :len(batch)].T, target)
        if args.distill_w > 0:
            # the BE's scores of [gold, its own hard negatives] should follow the cross-encoder's scores of the same products
            kd = []
            for i, (c0, n, tsc, gsc) in enumerate(own):
                if n == 0 or tsc is None or gsc != gsc:
                    continue
                cols = torch.tensor([i] + list(range(c0, c0 + n)), device=dev)
                s_log = F.log_softmax((qe[i] @ de[cols].T) / args.temp, -1)
                t_prob = F.softmax(torch.tensor([gsc] + tsc, device=dev) / args.distill_temp, -1)
                kd.append(F.kl_div(s_log, t_prob, reduction='sum'))
            if kd:
                kd_loss = torch.stack(kd).mean()
                loss = loss + args.distill_w * kd_loss
                kd_run = 0.98 * kd_run + 0.02 * kd_loss.item() if step > 0 else kd_loss.item()
        if args.rr_weight > 0:
            # Review-review contrastive term (Alex's ColBERT pair loss, in-batch version):
            # split each query's reviews into two disjoint random subsets (e.g. 2 vs 3);
            # subset A of query i must find subset B of query i among all B's in the batch.
            # This trains "reviews of the same product look alike", the same similarity the
            # test-review <-> train-review matching signal uses at inference.
            sub_a, sub_b = [], []
            for revs, _, _, _ in batch:
                revs = list(revs)
                random.shuffle(revs)
                k = max(1, len(revs) // 2)
                sub_a.append(build_query(revs[:k], qlen=args.rr_qlen))
                sub_b.append(build_query(revs[k:] or revs[:k], qlen=args.rr_qlen))
            ua, ub = encode(sub_a, args.rr_qlen), encode(sub_b, args.rr_qlen)
            rr = ua @ ub.T / args.temp
            dup = (gold_t[None, :] == gold_t[:, None])
            dup[torch.arange(len(batch)), torch.arange(len(batch))] = False
            rr = rr.masked_fill(dup, -1e4)
            rr_loss = 0.5 * (F.cross_entropy(rr, target) + F.cross_entropy(rr.T, target))
            loss = loss + args.rr_weight * rr_loss
            rr_run = 0.98 * rr_run + 0.02 * rr_loss.item() if step > 0 else rr_loss.item()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sched.step(); step += 1
        run = 0.98 * run + 0.02 * loss.item() if step > 1 else loss.item()
        if step % 50 == 0:
            print(f'ep {ep} step {step}/{steps} loss {run:.4f}' + (f' rr {rr_run:.4f}' if args.rr_weight > 0 else '') + (f' kd {kd_run:.4f}' if args.distill_w > 0 else '') + f' {time.time() - t0:.0f}s', flush=True)
    torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(), step=step, epoch=ep,
                    py_rng=random.getstate(), np_rng=np.random.get_state(), torch_rng=torch.get_rng_state(),
                    cuda_rng=torch.cuda.get_rng_state_all() if dev == 'cuda' else None,
                    args=vars(args)), state_path + '.tmp')
    os.replace(state_path + '.tmp', state_path)
    print(f'saved training state after epoch {ep}: {state_path}', flush=True)

# ---------- save weights (reproducibility; re-encoding new text later) ----------
model_dir = os.path.join(OUT_DIR, f'dense_{tag}_model')
model.save_pretrained(model_dir)
tok.save_pretrained(model_dir)
print('saved model', model_dir)
save_manifest(f'dense_{tag}', args, steps=step, final_running_loss=run, n_pairs=len(pairs), model_dir=model_dir)

# ---------- encode ----------
model.eval()


@torch.no_grad()
def encode_all(texts, maxlen, bs=128):
    out = []
    order = np.argsort([len(t) for t in texts])  # length bucketing for speed
    for i in range(0, len(texts), bs):
        idx = order[i:i + bs]
        out.append((idx, encode([texts[j] for j in idx], maxlen).cpu().half().numpy()))
    E = np.zeros((len(texts), out[0][1].shape[1]), np.float16)
    for idx, e in out:
        E[idx] = e
    return E


doc_emb = encode_all(doc_texts, args.dlen)
tr_emb = encode_all([build_query(review_texts(q)) for q in train], args.qlen, bs=64)
te_emb = encode_all([build_query(review_texts(q)) for q in test], args.qlen, bs=64)
np.savez(os.path.join(OUT_DIR, f'dense_{tag}.npz'), doc_emb=doc_emb, train_emb=tr_emb, test_emb=te_emb)
print('saved', os.path.join(OUT_DIR, f'dense_{tag}.npz'))
