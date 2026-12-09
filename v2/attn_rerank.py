"""Experiment A3, step 2: Alex's AttentionScorer as a residual reranker on the fused candidate union.

Goal: put the gold product into the top-N that the cross-encoder sees (val: top-50 recall 0.875).

Scorer (DATA304_ColBERT_CrossAttention_Reranker_Training_mod.ipynb, AttentionScorer), unchanged in spirit:
  * every review token (Q) attends to the candidate's product tokens (K/V), 4 heads
  * z = [x, h, |x-h|, x*h]; match-MLP(z) summed over a review's tokens = review score
  * weight-MLP(mean z of the review) -> softmax over the 5 reviews = alpha; g = sum alpha * review score
Differences, and why:
  * tokens come from the v2 dense model (PCA-128, attn_features.py) instead of frozen ColBERT-64
  * the five reviews are one 512-token sequence (as the dense model encodes them); a review id per token
    replaces the [5, L] padding, so the result is the same per-review computation
  * residual: score = fused score (post inverted-softmax, fixed) + g, and the last match layer starts near 0,
    so before training the ranking is (almost) exactly the fused ranking; a useless scorer cannot do much harm
  * loss: listwise CE (gold vs negatives) as in the notebook; negatives = top hard ones of the fused ranking
    + random ones from the rest of the top-K

Leakage: the dense model saw the 18k split-train queries, so those are too easy. We train only on the 2k
val queries with K-fold (each val query is scored by a model that never saw it). Test is scored by the
average of the K fold models.

Everything is saved per fold and epoch: scorer weights, AdamW state, RNG, args (attn_<tag>/fold{k}_ep{e}.pt).

usage:
  python attn_rerank.py --val_union ../v2_outputs/union_val.npz --test_union ../v2_outputs/union_test.npz \
      --feats ../v2_outputs/attn_feats --tag a3
"""
import argparse, json, os, random, time
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from common import OUT_DIR, set_seed, save_manifest

p = argparse.ArgumentParser()
p.add_argument('--val_union', default=os.path.join(OUT_DIR, 'union_val.npz'))
p.add_argument('--test_union', default='')
p.add_argument('--feats', default=os.path.join(OUT_DIR, 'attn_feats'))
p.add_argument('--tag', default='a3')
p.add_argument('--folds', type=int, default=5)
p.add_argument('--epochs', type=int, default=8)
p.add_argument('--lr', type=float, default=1e-3)
p.add_argument('--wd', type=float, default=0.01)
p.add_argument('--heads', type=int, default=4)
p.add_argument('--dropout', type=float, default=0.1)
p.add_argument('--rerank_k', type=int, default=200, help='only the top-K of the fused ranking are rescored')
p.add_argument('--hard', type=int, default=23, help='hardest fused negatives per training group')
p.add_argument('--rand', type=int, default=8, help='random negatives from the rest of the top-K')
p.add_argument('--bs', type=int, default=8, help='queries per step')
p.add_argument('--chunk', type=int, default=50, help='candidates scored at once at inference')
p.add_argument('--temp', type=float, default=1.0)
p.add_argument('--gmax', type=float, default=0.0,
               help='bound the correction: g = gmax * tanh(g / gmax), so it can only reorder nearby ranks (0 = off)')
p.add_argument('--test_epoch', type=int, default=0, help='epoch used for test (1-based); 0 = best OOF recall@50')
p.add_argument('--save_cands', type=int, default=100, help='write top-N of the new ranking for cross_rerank.py')
p.add_argument('--seed', type=int, default=42)
p.add_argument('--limit', type=int, default=0, help='debug: use only N val queries')
p.add_argument('--train_union', default='', help='union of the 18k split-train queries (train_union.py): added to '
               'the training set of every fold (A4-가; the dense model saw them, val stays the honest test)')
p.add_argument('--limit_train', type=int, default=0, help='debug: use only N train-union queries')
p.add_argument('--standalone', type=int, default=0, help='1: score = g alone (no fused base), as in the notebook')
p.add_argument('--neg', default='fused', choices=['fused', 'notebook'],
               help="fused: --hard hardest + --rand random of the fused top-K; notebook: 8 negatives as in Alex's "
                    'notebook = 4 hardest fused, 2 strata (ranks 5-50, 51-K), 1 random product, 1 same-category product')
p.add_argument('--loss', default='ce', choices=['ce', 'topk'],
               help='ce: listwise CE over the sampled group; topk: put the gold above the --topk_k-th negative of the '
                    'whole fused top-K (boundary loss, residual only) + --topk_lambda x CE')
p.add_argument('--topk_k', type=int, default=50, help='boundary rank (cross-encoder sees the top-50)')
p.add_argument('--topk_win', type=int, default=8, help='negatives ranked k-win..k+win-1 form the boundary set')
p.add_argument('--topk_T', type=float, default=1.0, help='temperature of the boundary softplus')
p.add_argument('--topk_match', type=float, default=0.0,
               help='>0: on the TRAIN union put the boundary at the smallest k whose fused recall@k reaches this value '
                    '(train queries are easier than val: val fused recall@50 = .875 -> --topk_match 0.875)')
p.add_argument('--topk_lambda', type=float, default=0.5, help='weight of the listwise CE term in --loss topk')
args = p.parse_args()
if args.loss == 'topk' and (args.standalone or args.neg != 'fused'):
    p.error('--loss topk ranks the fused top-K with base + g: use --standalone 0 --neg fused')
if args.neg == 'notebook' and not args.standalone:
    p.error('--neg notebook picks products outside the fused top-K (no base score): use --standalone 1')
set_seed(args.seed)
dev = 'cuda' if torch.cuda.is_available() else 'cpu'
amp = torch.bfloat16 if dev == 'cuda' and torch.cuda.is_bf16_supported() else torch.float32
run_dir = os.path.join(OUT_DIR, f'attn_{args.tag}')
os.makedirs(run_dir, exist_ok=True)
NR = 8  # max review index kept (queries have 5 reviews; the 'query:' prefix belongs to review 0)

# ---------------- data ----------------
doc_tok = np.load(os.path.join(args.feats, 'doc_tok.npy'), mmap_mode='r')
doc_len = np.load(os.path.join(args.feats, 'doc_len.npy')).astype(np.int64)
D = doc_tok.shape[2]
# all product tokens on the GPU once (50k x 256 x 128 fp16 = 3.3 GB) when there is room; else gather from disk
DOC_GPU = None
if dev == 'cuda':
    DOC_GPU = torch.empty(doc_tok.shape, dtype=torch.float16, device=dev)
    for s in range(0, len(doc_tok), 4096):
        DOC_GPU[s:s + 4096] = torch.from_numpy(np.ascontiguousarray(doc_tok[s:s + 4096])).to(dev)
DOC_LEN = torch.from_numpy(doc_len).to(dev)


def load_union(path):
    z = np.load(path)
    name = os.path.splitext(os.path.basename(path))[0]
    u = {k: z[k] for k in z.files}
    u['qtok'] = np.load(os.path.join(args.feats, f'{name}_qtok.npy'), mmap_mode='r')
    u['qseg'] = np.load(os.path.join(args.feats, f'{name}_qseg.npy'))
    # fused order, top-K only
    base = np.where(u['valid'], u['base'], -np.inf)
    o = np.argsort(-base, 1)[:, :args.rerank_k]
    u['topk'] = np.take_along_axis(u['cands'], o, 1)
    u['topk_base'] = np.take_along_axis(base, o, 1).astype(np.float32)
    u['topk_valid'] = np.isfinite(u['topk_base'])
    u['topk_base'] = np.where(u['topk_valid'], u['topk_base'], 0).astype(np.float32)
    u['gpos'] = np.array([np.flatnonzero(u['topk'][r] == u['gold'][r])[0] if (u['topk'][r] == u['gold'][r]).any()
                          else -1 for r in range(len(u['gold']))])
    return u


def doc_batch(ids):
    """ids: LongTensor [B, C] -> tokens [B, C, M, D] (fp32), mask [B, C, M]"""
    lens = DOC_LEN[ids]
    M = max(int(lens.max()), 1)
    if DOC_GPU is not None:
        d = DOC_GPU[ids, :M].float()
    else:
        flat = ids.flatten().cpu().numpy()
        d = torch.from_numpy(np.ascontiguousarray(doc_tok[flat][:, :M]).astype(np.float32)).view(*ids.shape, M, D)
    mask = torch.arange(M, device=dev)[None, None] < lens[..., None]
    mask[..., 0] |= lens == 0  # an empty product still gets one (zero) key, so attention never sees only padding
    return d.to(dev), mask


def query_batch(u, rows):
    seg = u['qseg'][rows]
    L = max(int((seg >= 0).sum(1).max()), 1)
    q = torch.from_numpy(np.ascontiguousarray(u['qtok'][rows][:, :L]).astype(np.float32)).to(dev)
    s = torch.from_numpy(seg[:, :L].astype(np.int64)).to(dev)
    return q, s


# ---------------- model ----------------
class AttentionScorer(nn.Module):
    """Each review token looks only at the candidate's product tokens (one-directional cross-attention)."""

    def __init__(self, dim, heads, dropout, gmax=0.0):
        super().__init__()
        self.gmax = gmax
        self.scale = dim ** 0.5  # L2-normalised tokens have ~1/sqrt(dim) per coordinate; rescale to ~1 so the
        # MLPs see unit-size inputs (without this the scorer barely moved at lr 3e-4 in a synthetic test)
        self.attention = nn.MultiheadAttention(dim, heads, dropout=dropout, batch_first=True)
        self.match = nn.Sequential(nn.Linear(4 * dim, 128), nn.GELU(), nn.Dropout(dropout), nn.Linear(128, 1))
        self.weight = nn.Sequential(nn.Linear(4 * dim, 64), nn.GELU(), nn.Dropout(dropout), nn.Linear(64, 1))
        nn.init.zeros_(self.weight[-1].weight); nn.init.zeros_(self.weight[-1].bias)  # alpha starts at 1/5
        # residual: g starts ~0 (tiny, not exactly 0, so the lower layers get gradient from step 1)
        nn.init.normal_(self.match[-1].weight, std=1e-3); nn.init.zeros_(self.match[-1].bias)

    def forward(self, q, seg, docs, doc_mask):
        """q [B,L,D], seg [B,L] (-1 = pad), docs [B,C,M,D], doc_mask [B,C,M] -> g [B,C], alpha [B,C,R]"""
        b, c, m, d = docs.shape
        L = q.shape[1]
        q, docs = q * self.scale, docs * self.scale
        raw = q[:, None].expand(b, c, L, d).reshape(b * c, L, d)
        kv = docs.reshape(b * c, m, d)
        h, _ = self.attention(raw, kv, kv, key_padding_mask=~doc_mask.reshape(b * c, m), need_weights=False)
        z = torch.cat((raw, h, (raw - h).abs(), raw * h), -1).view(b, c, L, 4 * d)
        onehot = F.one_hot(seg.clamp(0, NR - 1), NR).float() * (seg >= 0)[..., None].float()  # [B,L,R]
        tok_score = self.match(z).squeeze(-1).float()                                         # [B,C,L]
        review_score = torch.einsum('bcl,blr->bcr', tok_score, onehot)
        n_r = onehot.sum(1)                                                                   # [B,R]
        pooled = torch.einsum('bcld,blr->bcrd', z.float(), onehot) / n_r.clamp_min(1)[:, None, :, None]
        logits = self.weight(pooled).squeeze(-1).float().masked_fill((n_r == 0)[:, None, :], -1e4)
        alpha = torch.softmax(logits, -1)
        g = (alpha * review_score).sum(-1)
        if self.gmax > 0:
            g = self.gmax * torch.tanh(g / self.gmax)
        return g, alpha


def score_rows(model, u, rows, cand_idx):
    """g for candidates cand_idx [B, C] (np, catalog ids) of union rows `rows`."""
    q, s = query_batch(u, rows)
    out = []
    for st in range(0, cand_idx.shape[1], args.chunk):
        ids = torch.from_numpy(cand_idx[:, st:st + args.chunk].astype(np.int64)).to(dev)
        dk, dm = doc_batch(ids)
        with torch.autocast(device_type=dev, dtype=amp, enabled=amp != torch.float32):
            g, _ = model(q, s, dk, dm)
        out.append(g.float())
    return torch.cat(out, 1)


@torch.no_grad()
def predict(models, u, rows):
    """mean g over models for the top-K of each row -> [len(rows), K] np"""
    G = np.zeros((len(rows), args.rerank_k), np.float32)
    for m_ in models:
        m_.eval()
    for st in range(0, len(rows), args.bs):
        r = rows[st:st + args.bs]
        g = sum(score_rows(m_, u, r, u['topk'][r]) for m_ in models) / len(models)
        G[st:st + len(r)] = g.cpu().numpy()
    return G


def new_ranking(u, rows, G):
    s = np.where(u['topk_valid'][rows], (0 if args.standalone else u['topk_base'][rows]) + G, -np.inf)
    o = np.argsort(-s, 1, kind='stable')
    return np.take_along_axis(u['topk'][rows], o, 1)


def recall_at(ranked, gold, ks=(10, 20, 50, 100, 200)):
    return {k: round(float(np.mean([g in row[:k] for g, row in zip(gold, ranked)])), 4) for k in ks}


# ---------------- training groups ----------------
val = load_union(args.val_union)
nval = len(val['gold']) if not args.limit else args.limit
gold = val['gold'][:nval]
gpos = val['gpos'][:nval]
print('val queries', nval, '| gold in fused top-%d: %.4f' % (args.rerank_k, np.mean(gpos >= 0)))
print('fused (base) recall', recall_at(val['topk'][:nval], gold))
tru = load_union(args.train_union) if args.train_union else None
ntr = 0 if tru is None else (min(args.limit_train, len(tru['gold'])) if args.limit_train else len(tru['gold']))
if tru is not None:
    print('train-union queries', ntr, '| gold in fused top-%d: %.4f' % (args.rerank_k, np.mean(tru['gpos'][:ntr] >= 0)))
NDOC = len(doc_len)
ITEM_CAT, CAT_ITEMS = {}, {}
if args.neg == 'notebook':
    # same-category negatives: categories known from the split-train gold products only (as in the notebook)
    from common import load_all, load_split
    _cat, _train, _ = load_all()
    _idx = {c['item_id']: i for i, c in enumerate(_cat)}
    _tr, _ = load_split()
    for q in _train:
        if q['query_id'] in _tr and q.get('category_path'):
            it = _idx[q['item_id']]
            ITEM_CAT[it] = q['category_path']
            CAT_ITEMS.setdefault(q['category_path'], []).append(it)
    del _cat, _train


def make_group(u, r, rng):
    """-> (products [G], base [G]); column 0 = gold"""
    if args.neg == 'fused':  # [gold, hardest fused negatives, random negatives from the rest of the top-K]
        neg = [k for k in range(args.rerank_k) if k != u['gpos'][r] and u['topk_valid'][r, k]]
        pick = np.array([u['gpos'][r]] + neg[:args.hard] + rng.sample(neg[args.hard:], min(args.rand, len(neg[args.hard:]))))
        return u['topk'][r][pick], u['topk_base'][r][pick]
    g = int(u['gold'][r])
    negs = [int(x) for x in u['topk'][r][u['topk_valid'][r]] if x != g]  # fused order
    used = {g}
    out = [g]

    def take(pool, n):
        pool = [x for x in pool if x not in used]
        for x in (pool[:n] if n == 'head' else rng.sample(pool, min(n, len(pool)))):
            used.add(x); out.append(x)

    out_hard = negs[:4]
    for x in out_hard:
        used.add(x); out.append(x)
    take(negs[4:50], 1)
    take(negs[50:], 1)
    while len(out) < 8:  # 1 random product (more if a stratum was empty)
        x = rng.randrange(NDOC)
        if x not in used:
            used.add(x); out.append(x)
    take([x for x in CAT_ITEMS.get(ITEM_CAT.get(g), []) if x < NDOC], 1)
    while len(out) < 9:
        x = rng.randrange(NDOC)
        if x not in used:
            used.add(x); out.append(x)
    return np.array(out[:9]), np.zeros(9, np.float32)


def make_group_topk(u, r, s_all, rng, k=None):
    """boundary group from the CURRENT ranking (base + g of the whole top-K, no grad):
    [gold, --hard hardest negatives, boundary negatives (ranks k-win..k+win-1), --rand random rest] -> (pick idx, nW)"""
    gp = u['gpos'][r]
    neg = [int(k) for k in np.argsort(-s_all, kind='stable') if k != gp and u['topk_valid'][r, k]]
    k = k or args.topk_k
    hard = min(args.hard, max(k - args.topk_win, 1))  # hard negatives stay above the boundary window
    k0, k1 = max(k - args.topk_win, hard), k + args.topk_win
    W = neg[k0:k1]
    rest = [x for x in neg[hard:] if x not in set(W)]
    pick = [gp] + W + neg[:hard] + rng.sample(rest, min(args.rand + args.hard - hard, len(rest)))
    return np.array(pick), len(W)


def boundary_k(u, n):
    """rank used as the top-k boundary when training on union u"""
    if args.loss != 'topk':
        return args.topk_k
    if args.topk_match > 0 and u is tru:
        gp = u['gpos'][:n]
        for k in range(args.topk_win + 1, args.rerank_k + 1):
            if np.mean((gp >= 0) & (gp < k)) >= args.topk_match:
                return k
    return args.topk_k


BK = {}
if args.loss == 'topk':
    BK['val'] = boundary_k(val, nval)
    if tru is not None:
        BK['train'] = boundary_k(tru, ntr)
    print('top-k boundary used in training:', BK, '(evaluation: recall@%d)' % args.topk_k)


rng_f = np.random.default_rng(args.seed)
fold_of = rng_f.permutation(nval) % args.folds
oof = np.zeros((args.epochs, nval, args.rerank_k), np.float32)
log = open(os.path.join(run_dir, 'train.log'), 'a')


def say(msg):
    print(msg, flush=True); log.write(msg + '\n'); log.flush()


say(f'args {json.dumps(vars(args))}')
for f in range(args.folds):
    set_seed(args.seed + f)
    # fused negatives need the gold inside the top-K; notebook negatives use the gold product directly
    keep = (lambda u, r: True) if args.neg == 'notebook' else (lambda u, r: u['gpos'][r] >= 0)
    tr = [r for r in range(nval) if fold_of[r] != f and keep(val, r)]
    tr_t = [] if tru is None else [r for r in range(ntr) if keep(tru, r)]
    te = np.array([r for r in range(nval) if fold_of[r] == f])
    model = AttentionScorer(D, args.heads, args.dropout, args.gmax).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    steps = args.epochs * ((len(tr) + args.bs - 1) // args.bs + (len(tr_t) + args.bs - 1) // args.bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=steps, pct_start=0.1)
    start = 0
    last = max([e for e in range(1, args.epochs + 1) if os.path.exists(os.path.join(run_dir, f'fold{f}_ep{e}.pt'))],
               default=0)
    if last:  # resume: weights, AdamW, schedule, RNG and the OOF scores of finished epochs
        st = torch.load(os.path.join(run_dir, f'fold{f}_ep{last}.pt'), map_location='cpu', weights_only=False)
        model.load_state_dict(st['model']); opt.load_state_dict(st['opt']); sched.load_state_dict(st['sched'])
        random.setstate(st['py_rng']); np.random.set_state(st['np_rng']); torch.set_rng_state(st['torch_rng'])
        for e in range(last):
            oof[e, te] = st['oof'][e]
        start = last
        say(f'fold {f}: resumed after epoch {last}')
    rng = random.Random(f'{args.seed}|{f}')
    for ep in range(start, args.epochs):
        model.train()
        batches = []  # each batch from one union (query tokens live in per-union files)
        for u_, rr_ in [(val, tr), (tru, tr_t)]:
            if rr_:
                o_ = list(rr_); random.shuffle(o_)
                batches += [(u_, np.array(o_[i:i + args.bs])) for i in range(0, len(o_), args.bs)]
        random.shuffle(batches)
        t0, run = time.time(), []
        for u_, rows in batches:
            if args.loss == 'topk':
                # current ranking of the whole top-K (no grad) -> where is the top-k boundary for each query
                model.eval()
                with torch.no_grad():
                    g_all = score_rows(model, u_, rows, u_['topk'][rows]).cpu().numpy()
                model.train()
                s_all = np.where(u_['topk_valid'][rows], u_['topk_base'][rows] + g_all, -np.inf)
                kb = BK['train'] if u_ is tru else BK['val']
                grp = [make_group_topk(u_, r, s_all[i], rng, kb) for i, r in enumerate(rows)]
                G_ = min(len(x[0]) for x in grp)  # equal width (a query with few candidates shortens the batch)
                pick = np.stack([x[0][:G_] for x in grp])
                nW = min(x[1] for x in grp)
                cand = np.take_along_axis(u_['topk'][rows], pick, 1)
                base = torch.from_numpy(np.take_along_axis(u_['topk_base'][rows], pick, 1)).to(dev)
            else:
                grp = [make_group(u_, r, rng) for r in rows]
                cand = np.stack([x[0] for x in grp])                                 # [B, G], col 0 = gold
                base = torch.from_numpy(np.stack([x[1] for x in grp]).astype(np.float32)).to(dev)
            if args.standalone:
                base = torch.zeros_like(base)
            q, s = query_batch(u_, rows)
            dk, dm = doc_batch(torch.from_numpy(cand.astype(np.int64)).to(dev))
            with torch.autocast(device_type=dev, dtype=amp, enabled=amp != torch.float32):
                g, _ = model(q, s, dk, dm)
            sc = base + g.float()
            logits = sc / args.temp
            loss = F.cross_entropy(logits, torch.zeros(len(rows), dtype=torch.long, device=dev))
            if args.loss == 'topk':
                # boundary: gold above the mean score of the negatives around rank k (smooth "gold in top-k")
                thr = sc[:, 1:1 + nW].mean(1) if nW else sc[:, 1:].max(1).values
                loss = F.softplus((thr - sc[:, 0]) / args.topk_T).mean() + args.topk_lambda * loss
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step()
            run.append(loss.item())
        oof[ep, te] = predict([model], val, te)
        rk = new_ranking(val, te, oof[ep, te])
        rb = val['topk'][te]
        say(f'fold {f} ep {ep + 1} loss {np.mean(run):.4f} {time.time() - t0:.0f}s | held-out fold: '
            f'base {recall_at(rb, gold[te], (10, 50, 100))} -> attn {recall_at(rk, gold[te], (10, 50, 100))}')
        torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(), epoch=ep + 1, fold=f,
                        py_rng=random.getstate(), np_rng=np.random.get_state(), torch_rng=torch.get_rng_state(),
                        oof=oof[:ep + 1, te], args=vars(args), dim=D),
                   os.path.join(run_dir, f'fold{f}_ep{ep + 1}.pt'))

# ---------------- out-of-fold result per epoch ----------------
res = []
for ep in range(args.epochs):
    rk = new_ranking(val, np.arange(nval), oof[ep])
    res.append(recall_at(rk, gold))
    say(f'OOF epoch {ep + 1}: {res[-1]}')
base_r = recall_at(val['topk'][:nval], gold)
say(f'OOF base (fused): {base_r}')
best_ep = args.test_epoch or 1 + int(np.argmax([r[50] for r in res]))
say(f'epoch used for test / saved candidates: {best_ep}')
json.dump(dict(base=base_r, per_epoch=res, best_epoch=best_ep, args=vars(args)),
          open(os.path.join(run_dir, 'oof_summary.json'), 'w'), indent=1)
save_manifest(f'attn_{args.tag}', args, oof_base=base_r, oof_per_epoch=res, best_epoch=best_ep)

# val candidates (out-of-fold) for cross_rerank.py; same format as fuse.py --save_cands
rk = new_ranking(val, np.arange(nval), oof[best_ep - 1])
np.savez(os.path.join(OUT_DIR, f'val_cands_attn_{args.tag}.npz'), split=val['split'][:nval], qidx=val['qidx'][:nval],
         cands=rk[:, :args.save_cands])
np.savez(os.path.join(run_dir, 'val_scores.npz'), topk=val['topk'][:nval], base=val['topk_base'][:nval],
         g=oof[best_ep - 1], gold=gold)

# ---------------- test: average of the fold models ----------------
if args.test_union:
    tst = load_union(args.test_union)
    models = []
    for f in range(args.folds):
        m_ = AttentionScorer(D, args.heads, args.dropout, args.gmax).to(dev)
        m_.load_state_dict(torch.load(os.path.join(run_dir, f'fold{f}_ep{best_ep}.pt'), map_location=dev,
                                      weights_only=False)['model'])
        models.append(m_)
    rows = np.arange(len(tst['qidx']))
    t0 = time.time()
    G = predict(models, tst, rows)
    rk = new_ranking(tst, rows, G)
    np.savez(os.path.join(OUT_DIR, f'test_cands_attn_{args.tag}.npz'), split=tst['split'], qidx=tst['qidx'],
             cands=rk[:, :args.save_cands])
    np.savez(os.path.join(run_dir, 'test_scores.npz'), topk=tst['topk'], base=tst['topk_base'], g=G)
    say(f'test scored {len(rows)} queries in {time.time() - t0:.0f}s -> test_cands_attn_{args.tag}.npz')
