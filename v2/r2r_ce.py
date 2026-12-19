"""Review<->review cross-encoder (R2R): reads two SETS of reviews in ONE sequence and scores "same product or not".

Why: about half of the test answers are train products, and for those we hold five train reviews. The pipeline uses them only
through BM25 word overlap (fuse.py --w_rev) and the review dates. This model reads both review sets together.

A "bag" = the five reviews of one query. A product's reviews were split at random between its train query and (if it is a
test answer) its test query, so two parts of ONE bag are the same kind of pair as (test bag, train bag of the same product).
  train   positive: a reviews of a bag | the other b reviews of the SAME bag            (a, b) = (3, 2) or (2, 3)
          negative: the same a reviews | b reviews of ANOTHER bag of the SAME pool      (BM25-nearest bags + random bags)
          pools: split-train bags (labelled products) and, with --pool_test 1, the test-query bags (label-free: a bag is one
          product; no test<->train pair is ever used, because the true train product of a test query would be among them).
          loss: softmax over the group + pair_w * balanced BCE (the notebook's pair loss).
  eval    R2R_EVAL lines: the 2k val products (never trained on, their own 3 + 2 split, 15 nearest split-train bags as wrong
          candidates) - top-1 of 16 for this model and for a TF-IDF cosine on the same groups.
  score   for every candidate of --dump that is a train product: (query's 5 reviews | the product's 5 train reviews).
          'full' = one sequence with 5 + 5 reviews (twice the training length); 'sub' = mean of --sub_k sequences with 3 + 2 or
          2 + 3 reviews (the training shape). Products without train reviews get NaN (the caller treats them as neutral).
Manual stop: `touch <run dir>/STOP` -> the current step finishes, weights.pt is written, the run ends normally (R2R train DONE).

  python r2r_ce.py train --tag r2rL --backbone answerdotai/ModernBERT-large
  QUERIES=../v2_outputs/val_as_queries.json python r2r_ce.py score --tag r2rL --backbone ... --dump <gate.npz> --out <npz>
"""
import argparse, json, os, re, sys, time
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from transformers import AutoConfig, AutoModel, AutoTokenizer
from common import load_all, load_split, clean, OUT_DIR, set_seed, save_manifest

p = argparse.ArgumentParser()
p.add_argument('mode', choices=['train', 'score'])
p.add_argument('--tag', default='r2rL')
p.add_argument('--backbone', default='answerdotai/ModernBERT-large')
p.add_argument('--init', default='', help='optional weights.pt of a cross-encoder of the same backbone (encoder.* / ranking_head.*)')
p.add_argument('--rev_len', type=int, default=192, help='tokens kept per review (right truncation of each review on its own)')
p.add_argument('--rating', type=int, default=1, help='1: every review starts with its star rating "(4/5) "')
# train
p.add_argument('--split', default='val', choices=['val', 'full'], help='val: train on the 18k split-train bags, the 2k val bags '
               'are held out for R2R_EVAL; full: all 20k train bags, no eval')
p.add_argument('--pool_test', type=int, default=1, help='1: the test-query bags are a second pool of label-free positives')
p.add_argument('--n_hard', type=int, default=4, help='wrong candidates sampled from the --nn_k nearest bags of the same pool')
p.add_argument('--n_rand', type=int, default=1, help='wrong candidates from random bags of the same pool')
p.add_argument('--nn_k', type=int, default=30)
p.add_argument('--dup_jacc', type=float, default=0.8, help='train bags whose product title is (nearly) the same are never used as '
               'wrong candidates of each other')
p.add_argument('--epochs', type=float, default=1.0)
p.add_argument('--bs', type=int, default=8, help='groups (bags) per AdamW step')
p.add_argument('--pair_bs', type=int, default=24, help='pairs per encoder call (pairs of a step are sorted by length first)')
p.add_argument('--lr', type=float, default=1e-5)
p.add_argument('--head_lr', type=float, default=1e-4)
p.add_argument('--warmup', type=float, default=0.06)
p.add_argument('--pair_w', type=float, default=0.1)
p.add_argument('--eval_every', type=int, default=500)
p.add_argument('--eval_n', type=int, default=1000, help='val bags used by the R2R_EVAL lines during training (all 2k at the end)')
p.add_argument('--eval_negs', type=int, default=15)
p.add_argument('--save_every', type=int, default=500)
p.add_argument('--limit', type=int, default=0, help='smoke test: only the first N bags of every pool')
p.add_argument('--fake', type=int, default=int(os.environ.get('R2R_FAKE', 0)), help='1: tiny random model + hash tokenizer (CPU '
               'smoke test, no download)')
# score
p.add_argument('--dump', default='', help='npz with cands (n, K) and known (n, K): rows = the queries of QUERIES / test_queries.json')
p.add_argument('--out', default='')
p.add_argument('--modes', default='full,sub')
p.add_argument('--sub_k', type=int, default=4)
p.add_argument('--self_split', type=int, default=0, help="1 (val queries only): also score every query's own 3 + 2 split with the "
               "same query parts as the 'sub' shape (self_k): the score its product would get if it were a train product that holds "
               "the other reviews. Labelled check of the seen side; never mixed into the candidate scores")
p.add_argument('--topn', type=int, default=0, help='score only train products among the --topn best columns by the dump\'s score (0 = all)')
p.add_argument('--rows', default='', help='optional npy of row numbers: score only these queries')
p.add_argument('--max_tokens', type=int, default=60000, help='padded tokens per scoring batch')
args = p.parse_args()
set_seed(42)
dev = 'cuda' if torch.cuda.is_available() else 'cpu'
run_dir = os.path.join(OUT_DIR, f'r2r_{args.tag}')
os.makedirs(run_dir, exist_ok=True)
logf = open(os.path.join(run_dir, f'{args.mode}.log'), 'a')


def say(*a):
    s = ' '.join(str(x) for x in a)
    print(s, flush=True)
    logf.write(s + '\n'); logf.flush()


# ------------------------------------------------------------------------------------------------ data
cat, train, test = load_all()
ITEM = {c['item_id']: i for i, c in enumerate(cat)}
tr_ids, va_ids = load_split()
is_val = np.array([q['query_id'] in va_ids for q in train])
tr_item = np.array([ITEM[q['item_id']] for q in train])
bag_of_item = {int(it): k for k, it in enumerate(tr_item)}


def rev_text(r):
    t = clean(r['text'])
    return (f"({int(r['rating'])}/5) " + t) if args.rating and r.get('rating') is not None else t


class HashTok:                                    # smoke tests only
    cls_token_id, sep_token_id, pad_token_id = 1, 2, 0

    def __call__(self, texts, **kw):
        return {'input_ids': [[3 + (hash(w) % 90) for w in t.split()][:kw.get('max_length', 64)] for t in texts]}


if args.fake:
    from transformers import ModernBertConfig
    tok = HashTok()
    cfg = ModernBertConfig(vocab_size=100, hidden_size=32, intermediate_size=64, num_hidden_layers=3, num_attention_heads=4,
                           pad_token_id=0, local_attention=8, global_attn_every_n_layers=3, max_position_embeddings=4096)
else:
    tok = AutoTokenizer.from_pretrained(args.backbone, use_fast=True)
    cfg = AutoConfig.from_pretrained(args.backbone)
if hasattr(cfg, 'reference_compile'):
    cfg.reference_compile = False
CLS, SEP, PAD = tok.cls_token_id, tok.sep_token_id, tok.pad_token_id


def tokenize_bags(qs):
    texts = [rev_text(r) for q in qs for r in q['reviews']]
    ids = []
    for s in range(0, len(texts), 4096):
        ids += tok(texts[s:s + 4096], add_special_tokens=False, truncation=True, max_length=args.rev_len)['input_ids']
    assert all(len(q['reviews']) == 5 for q in qs), 'every query must have five reviews'
    return [ids[5 * k:5 * k + 5] for k in range(len(qs))], [' '.join(texts[5 * k:5 * k + 5]) for k in range(len(qs))]


def build(A, B):
    """[CLS] a1 [SEP] a2 [SEP] ... [SEP] [SEP] b1 [SEP] b2 [SEP]   (the doubled [SEP] marks where the second set starts)"""
    out = [CLS]
    for r in A:
        out += r; out.append(SEP)
    out.append(SEP)
    for r in B:
        out += r; out.append(SEP)
    return out


class ModernCross(nn.Module):                     # same layout as cross_rerank.py (mean pooling + linear head)
    def __init__(self, backbone):
        super().__init__()
        self.encoder = backbone
        self.ranking_head = nn.Linear(backbone.config.hidden_size, 1)

    def forward(self, ids, mask):
        h = self.encoder(input_ids=ids, attention_mask=mask, return_dict=True).last_hidden_state
        w = mask.unsqueeze(-1).to(h.dtype)
        pooled = (h * w).sum(1, dtype=torch.float32) / mask.sum(1, keepdim=True).clamp_min(1)
        return self.ranking_head(pooled.to(self.ranking_head.weight.dtype)).flatten().float()


def make_model():
    if args.fake or args.mode == 'score':
        enc = AutoModel.from_config(cfg, attn_implementation='sdpa')
    else:
        enc = AutoModel.from_pretrained(args.backbone, config=cfg, attn_implementation='sdpa')
    return ModernCross(enc)


def encode(model, seqs, grad=False, max_tokens=None, pair_bs=None):
    """Scores of token-id sequences. Sorted by length; batches of pair_bs sequences (training) or max_tokens padded tokens."""
    order = np.argsort([len(s) for s in seqs], kind='stable')
    outs, pos, i = [], [], 0
    while i < len(order):
        if pair_bs:
            j = min(len(order), i + pair_bs)
        else:
            j = i + 1
            while j < len(order) and (j - i + 1) * len(seqs[order[j]]) <= max_tokens:
                j += 1
        idx = order[i:j]; L = max(len(seqs[k]) for k in idx)
        ids = torch.full((len(idx), L), PAD, dtype=torch.long); mask = torch.zeros((len(idx), L), dtype=torch.long)
        for r, k in enumerate(idx):
            ids[r, :len(seqs[k])] = torch.tensor(seqs[k]); mask[r, :len(seqs[k])] = 1
        with torch.set_grad_enabled(grad), torch.autocast('cuda', dtype=torch.bfloat16, enabled=dev == 'cuda'):
            outs.append(model(ids.to(dev), mask.to(dev)))
        pos.append(torch.as_tensor(idx)); i = j
    s = torch.cat(outs); inv = torch.empty(len(order), dtype=torch.long); inv[torch.cat(pos)] = torch.arange(len(order))
    return s[inv.to(s.device)]


# ================================================================================================ score
if args.mode == 'score':
    assert args.dump and args.out
    z = np.load(args.dump)
    C, KN = z['cands'], z['known'].astype(bool)
    assert len(C) == len(test), f'{args.dump} has {len(C)} rows, the query file {len(test)} queries'
    if args.topn:
        rk = np.argsort(np.argsort(-z['score'], 1, kind='stable'), 1)
        KN = KN & (rk < args.topn)
    if args.rows:
        keep = np.zeros(len(C), bool); keep[np.load(args.rows)] = True
        KN = KN & keep[:, None]
    qb, _ = tokenize_bags(test)
    tb, _ = tokenize_bags(train)
    rows, cols = np.where(KN)
    bags = np.array([bag_of_item.get(int(C[i, j]), -1) for i, j in zip(rows, cols)])
    assert (bags >= 0).all(), 'a candidate marked known has no train reviews'
    same = np.array([train[b]['query_id'] == test[i]['query_id'] for i, b in zip(rows, bags)])
    assert not same.any(), 'a query would be compared with its own reviews (val query vs its own train bag)'
    model = make_model()
    state = torch.load(os.path.join(run_dir, 'weights.pt'), map_location='cpu', weights_only=False)
    model.load_state_dict(state.get('model_state_dict', state), strict=True)
    model.to(dev).eval()
    say(f'R2R score | {args.tag} | {args.dump} | {len(rows)} pairs of {len(C)} queries ({len(rows) / len(C):.1f} per query) | '
        f'modes {args.modes} | review {args.rev_len} tokens')
    out = dict(cands=C, known=KN)
    CH = 20000
    for mode in args.modes.split(','):
        t0 = time.time(); S = np.full(C.shape, np.nan, np.float32)
        reps = 1 if mode == 'full' else args.sub_k
        acc = np.zeros(len(rows), np.float64); per_k = np.zeros((len(rows), reps), np.float64)
        for k in range(reps):
            for s in range(0, len(rows), CH):
                seqs = []
                for i, b in zip(rows[s:s + CH], bags[s:s + CH]):
                    if mode == 'full':
                        seqs.append(build(qb[i], tb[b]))
                    else:                         # the training shape: 3 + 2 (even k) or 2 + 3 (odd k); a subset depends only on
                        a = 3 if k % 2 == 0 else 2  # (query, k) or (train bag, k), so all candidates of a query see the same part
                        qa = np.random.default_rng([11, int(i), k]).permutation(5)[:a]
                        cb = np.random.default_rng([13, int(b), k]).permutation(5)[:5 - a]
                        seqs.append(build([qb[i][x] for x in qa], [tb[b][x] for x in cb]))
                with torch.no_grad():
                    per_k[s:s + CH, k] = encode(model, seqs, max_tokens=args.max_tokens).double().cpu().numpy()
                acc[s:s + CH] += per_k[s:s + CH, k]
                if s == 0 and k == 0:
                    el = time.time() - t0
                    say(f'R2R score {mode}: first {min(CH, len(rows))} pairs in {el:.0f} s -> about '
                        f'{el * reps * len(rows) / min(CH, len(rows)) / 60:.1f} min for this mode')
        S[rows, cols] = (acc / reps).astype(np.float32)
        out[mode] = S
        if mode == 'sub':
            SK = np.full(C.shape + (reps,), np.nan, np.float32); SK[rows, cols] = per_k.astype(np.float32); out['sub_k'] = SK
            if args.self_split:                   # the query's own bag: the same query part vs its remaining reviews
                seqs = []
                for i in range(len(C)):
                    for k in range(reps):
                        a = 3 if k % 2 == 0 else 2
                        perm = np.random.default_rng([11, int(i), k]).permutation(5)
                        seqs.append(build([qb[i][x] for x in perm[:a]], [qb[i][x] for x in perm[a:]]))
                with torch.no_grad():
                    out['self_k'] = encode(model, seqs, max_tokens=args.max_tokens).cpu().numpy().reshape(len(C), reps).astype(np.float32)
                say(f"R2R_SCORE self split: own 3 + 2 parts of {len(C)} queries, mean {out['self_k'].mean():.3f} (wrong pairs above: mean {np.nanmean(S):.3f})")
        say(f'R2R_SCORE {mode}: {len(rows)} pairs x {reps} in {time.time() - t0:.0f} s ({len(rows) * reps / (time.time() - t0):.0f} seq/s) | '
            f'score mean {np.nanmean(S):.3f} sd {np.nanstd(S):.3f} | best minus median inside a query: mean '
            f'{float(np.mean([np.nanmax(r) - np.nanmedian(r) for r in S[np.isfinite(S).any(1)]])):.3f}')
        np.savez(args.out, **out)                 # written after every mode: a finished mode is never lost
    say('R2R_SCORE wrote', args.out)
    sys.exit(0)

# ================================================================================================ train
import bm25s, Stemmer
stem = Stemmer.Stemmer('english')
btok = lambda L: bm25s.tokenize(L, stopwords='en', stemmer=stem, show_progress=False)


def neighbours(index_texts, query_texts, k, drop_self):
    ret = bm25s.BM25(k1=1.2, b=0.75); ret.index(btok(index_texts), show_progress=False)
    kk = min(k + (1 if drop_self else 0), len(index_texts))
    res, _ = ret.retrieve(btok(query_texts), k=kk, n_threads=os.cpu_count(), show_progress=False)
    res = np.asarray(res)
    if drop_self:
        out = np.full((len(res), k), -1, np.int64)
        for i, r in enumerate(res):
            r = r[r != i][:k]; out[i, :len(r)] = r
        return out
    return res.astype(np.int64)


t0 = time.time()
tr_tok, tr_txt = tokenize_bags(train)
pool_tr = np.where(~is_val)[0] if args.split == 'val' else np.arange(len(train))
val_bags = np.where(is_val)[0] if args.split == 'val' else np.zeros(0, np.int64)
if args.limit:
    pool_tr, val_bags = pool_tr[:args.limit], val_bags[:max(8, args.limit // 4)]
POOLS = [dict(name='train', tok=[tr_tok[i] for i in pool_tr], txt=[tr_txt[i] for i in pool_tr])]
if args.pool_test:
    te = test[:args.limit] if args.limit else test
    te_tok, te_txt = tokenize_bags(te)
    POOLS.append(dict(name='test', tok=te_tok, txt=te_txt))
say(f'R2R train | {args.tag} | {args.backbone} | review {args.rev_len} tokens | pools: ' +
    ', '.join(f"{P['name']} {len(P['tok'])} bags" for P in POOLS) + f' | held-out val bags {len(val_bags)} | tokenised in {time.time() - t0:.0f} s')
nn_path = os.path.join(run_dir, 'neighbours.npz')
if os.path.exists(nn_path) and not args.limit:
    zz = np.load(nn_path)
    for P in POOLS:
        P['nn'] = zz[P['name']]; assert len(P['nn']) == len(P['tok']), 'neighbours.npz from another setting: use a new --tag'
    val_nn = zz['val']
else:
    t0 = time.time()
    for P in POOLS:
        P['nn'] = neighbours(P['txt'], P['txt'], args.nn_k, True)
    # near-duplicate products (same or almost the same title) are not valid wrong candidates of each other (train pool only)
    norm = lambda t: set(re.findall(r'[a-z0-9]+', (t or '').lower()))
    T = [norm(cat[tr_item[i]].get('title')) for i in pool_tr]
    n_dup = 0
    for i, r in enumerate(POOLS[0]['nn']):
        for c, j in enumerate(r):
            if j >= 0 and len(T[i] & T[j]) / max(1, len(T[i] | T[j])) >= args.dup_jacc:
                r[c] = -1; n_dup += 1
    val_nn = neighbours(POOLS[0]['txt'], [tr_txt[i] for i in val_bags], args.eval_negs, False) if len(val_bags) else np.zeros((0, args.eval_negs), np.int64)
    if not args.limit:
        np.savez(nn_path, val=val_nn, **{P['name']: P['nn'] for P in POOLS})
    say(f'nearest bags inside each pool (BM25, top {args.nn_k}) in {time.time() - t0:.0f} s | train-pool neighbours dropped as '
        f'near-duplicate titles: {n_dup} ({n_dup / max(1, POOLS[0]["nn"].size):.4f})')

G = 1 + args.n_hard + args.n_rand
BAGS = [(pi, i) for pi, P in enumerate(POOLS) for i in range(len(P['tok']))]
steps_per_epoch = len(BAGS) // args.bs
total = max(1, int(round(args.epochs * steps_per_epoch)))


def group(pi, i, rng):
    """Sequences of one group: index 0 is the positive."""
    P = POOLS[pi]; n = len(P['tok'])
    perm = rng.permutation(5); a = 3 if rng.random() < 0.5 else 2
    A = [P['tok'][i][x] for x in perm[:a]]; B = [P['tok'][i][x] for x in perm[a:]]; b = 5 - a
    near = P['nn'][i]; near = near[near >= 0]
    neg = list(rng.choice(near, min(args.n_hard, len(near)), replace=False)) if len(near) else []
    while len(neg) < G - 1:
        j = int(rng.integers(n))
        if j != i and j not in neg:
            neg.append(j)
    seqs = [build(A, B)]
    for j in neg:
        sub = rng.permutation(5)[:b]
        seqs.append(build(A, [P['tok'][j][x] for x in sub]))
    return seqs


# fixed evaluation groups: val bag (3 reviews) vs its other 2 reviews and 2 reviews of each of the nearest split-train bags
erng = np.random.default_rng(777)
EV = []
for k, vb in enumerate(val_bags):
    perm = erng.permutation(5); A = [tr_tok[vb][x] for x in perm[:3]]
    seqs = [build(A, [tr_tok[vb][x] for x in perm[3:]])]; parts = [(vb, perm[:3]), (vb, perm[3:])]
    for j in val_nn[k]:
        sub = erng.permutation(5)[:2]
        seqs.append(build(A, [POOLS[0]['tok'][j][x] for x in sub])); parts.append((pool_tr[j], sub))
    EV.append((seqs, parts))
TFIDF_TOP1 = float('nan')
if EV:
    try:                                          # word-overlap reference on exactly the same groups
        from sklearn.feature_extraction.text import TfidfVectorizer
        rt = lambda q, idx: ' '.join(rev_text(train[q]['reviews'][x]) for x in idx)
        vec = TfidfVectorizer(sublinear_tf=True, min_df=2, stop_words='english').fit(tr_txt)
        hit = 0
        for seqs, parts in EV:
            M = vec.transform([rt(q, idx) for q, idx in parts])
            sc = (M[1:] @ M[0].T).toarray().ravel(); hit += int(sc.argmax() == 0)
        TFIDF_TOP1 = hit / len(EV)
    except Exception as e:
        say('TF-IDF reference skipped:', repr(e))


def evaluate(model, n):
    model.eval(); hit = mrr = 0; ev = EV[:n]
    with torch.no_grad():
        for s in range(0, len(ev), 64):
            chunk = ev[s:s + 64]
            sc = encode(model, [x for seqs, _ in chunk for x in seqs], max_tokens=args.max_tokens).view(len(chunk), -1)
            rk = (sc > sc[:, :1]).sum(1)
            hit += int((rk == 0).sum()); mrr += float((1.0 / (rk + 1)).sum())
    model.train()
    return hit / max(1, len(ev)), mrr / max(1, len(ev))


model = make_model()
if args.init:
    st = torch.load(args.init, map_location='cpu', weights_only=False); st = st.get('model_state_dict', st)
    miss = model.load_state_dict({k: v for k, v in st.items() if not k.startswith('aspect_heads')}, strict=False)
    say('init from', args.init, '| missing', len(miss.missing_keys), 'unexpected', len(miss.unexpected_keys))
model.to(dev).train()
opt = torch.optim.AdamW([{'params': model.encoder.parameters(), 'lr': args.lr},
                         {'params': model.ranking_head.parameters(), 'lr': args.head_lr}], weight_decay=0.01)
wu = max(1, int(args.warmup * total))
sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / wu if s < wu else max(0.0, (total - s) / max(1, total - wu)))
step = 0
last = os.path.join(run_dir, 'last.pt')
if os.path.exists(last):
    ck = torch.load(last, map_location='cpu', weights_only=False)
    model.load_state_dict(ck['model']); opt.load_state_dict(ck['opt']); sched.load_state_dict(ck['sched']); step = ck['step']
    say(f'resumed from {last} at step {step}')
say(f'R2R plan: {len(BAGS)} bags, {G} sequences per group (1 right + {args.n_hard} near + {args.n_rand} random), {args.bs} groups per step, '
    f'{total} steps ({args.epochs} epoch) | lr {args.lr} head {args.head_lr} | eval groups {len(EV)} x {1 + args.eval_negs} | '
    f'TF-IDF top-1 on the eval groups {TFIDF_TOP1:.4f} | manual stop: touch {os.path.join(run_dir, "STOP")}')
if EV and step == 0:
    a1, mr = evaluate(model, args.eval_n)
    say(f'R2R_EVAL step 0/{total} | top-1 of {1 + args.eval_negs}: {a1:.4f} mrr {mr:.4f} | TF-IDF top-1 {TFIDF_TOP1:.4f} | chance {1 / (1 + args.eval_negs):.4f}')


def save_weights():
    torch.save({'model_state_dict': model.state_dict(), 'step': step, 'total': total, 'args': vars(args)}, os.path.join(run_dir, 'weights.pt.tmp'))
    os.replace(os.path.join(run_dir, 'weights.pt.tmp'), os.path.join(run_dir, 'weights.pt'))


t0 = time.time(); s0 = step; run_loss = run_acc = 0.0; n_run = 0; stopped = False; n_tok = 0; n_oom = 0
target = torch.zeros(args.bs, dtype=torch.long, device=dev)
bce_t = torch.zeros(args.bs, G, device=dev); bce_t[:, 0] = 1.0
pos_w = torch.tensor(float(G - 1), device=dev)
while step < total:
    ep = step // steps_per_epoch
    order = np.random.default_rng([42, ep]).permutation(len(BAGS))
    b0 = (step % steps_per_epoch) * args.bs
    rng = np.random.default_rng([42, 7, step])
    seqs = [x for k in order[b0:b0 + args.bs] for x in group(*BAGS[k], rng)]
    n_tok += sum(len(x) for x in seqs)
    try:
        sc = encode(model, seqs, grad=True, pair_bs=args.pair_bs).view(args.bs, G)
        loss = F.cross_entropy(sc, target) + args.pair_w * F.binary_cross_entropy_with_logits(sc, bce_t, pos_weight=pos_w)
        opt.zero_grad(set_to_none=True); loss.backward()
    except torch.OutOfMemoryError:                # one very long batch: skip it, keep the run alive
        n_oom += 1; sc = loss = None
        opt.zero_grad(set_to_none=True); torch.cuda.empty_cache()
        say(f'R2R step {step + 1}: out of memory ({sum(len(x) for x in seqs)} tokens), step skipped ({n_oom} so far)')
        assert n_oom <= 20, 'too many out-of-memory steps: lower --pair_bs / --bs'
        sched.step(); step += 1
        continue
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step(); sched.step(); step += 1
    run_loss += float(loss.detach()); run_acc += float((sc.argmax(1) == 0).float().mean()); n_run += 1
    if step - s0 in (20, 100) or step % 100 == 0:
        el = time.time() - t0; sps = el / (step - s0)
        say(f'R2R step {step}/{total} | loss {run_loss / n_run:.4f} | right one first in its group {run_acc / n_run:.3f} | {sps:.3f} s/step '
            f'({n_tok / el:.0f} tokens/s) | training ends in {(total - step) * sps / 60:.0f} min')
        run_loss = run_acc = 0.0; n_run = 0
    if EV and (step % args.eval_every == 0 or step == total):
        a1, mr = evaluate(model, len(EV) if step == total else args.eval_n)
        say(f'R2R_EVAL step {step}/{total} | top-1 of {1 + args.eval_negs}: {a1:.4f} mrr {mr:.4f} | TF-IDF top-1 {TFIDF_TOP1:.4f} | '
            f'chance {1 / (1 + args.eval_negs):.4f}')
    if step % args.save_every == 0 and step < total:
        torch.save({'model': model.state_dict(), 'opt': opt.state_dict(), 'sched': sched.state_dict(), 'step': step}, last + '.tmp')
        os.replace(last + '.tmp', last)
    if os.path.exists(os.path.join(run_dir, 'STOP')):
        stopped = True
        say(f'STOP file found: ending after step {step}/{total} (weights are written, the run ends normally)')
        if EV:
            a1, mr = evaluate(model, len(EV))
            say(f'R2R_EVAL step {step}/{total} (stopped) | top-1 of {1 + args.eval_negs}: {a1:.4f} mrr {mr:.4f} | TF-IDF top-1 {TFIDF_TOP1:.4f}')
        break
save_weights()
if not args.fake:
    tok.save_pretrained(os.path.join(run_dir, 'tokenizer'))
save_manifest(f'r2r_{args.tag}', args, steps_done=step, steps_planned=total, stopped_by_hand=stopped, pools={P['name']: len(P['tok']) for P in POOLS})
say(f'R2R train DONE | steps {step}/{total}{" (stopped by hand)" if stopped else ""} | {(time.time() - t0) / 60:.1f} min | {os.path.join(run_dir, "weights.pt")}')
