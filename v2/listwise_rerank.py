"""Listwise reranker (val experiment): ONE ModernBERT input holds the five reviews and the top-K candidates, and
every candidate gets a score from the mean of its own token span. Unlike the pointwise cross-encoder, the model can
compare the candidates with each other ("only this one is round", "only this one is for RVs").

  train lists : split-train queries, gold + (k-1) negatives sampled from the CE top-`pool` of train_cross_top50.npz
  val lists   : top-K of the final ranking after the era rerank (era_rerank.py --dump), val products never trained on
  output      : v2_outputs/lw_<tag>/{weights.pt,last.pt,val_scores_k*.npz,train.log}, LW_EVAL / LW_FINAL lines

Run through run_listwise.sh. Nothing here changes the main pipeline.
"""
import argparse, json, math, os, sys, time
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
from transformers import AutoTokenizer, AutoModel, AutoConfig
from common import load_all, load_split, set_seed, save_manifest, clean, OUT_DIR

p = argparse.ArgumentParser()
p.add_argument('--train_lists', default=os.path.join(OUT_DIR, 'train_cross_top50.npz'))
p.add_argument('--val_dump', default=os.path.join(OUT_DIR, 'era_dump_val.npz'))
p.add_argument('--init', default=os.path.join(OUT_DIR, 'cross_epoch02_weights.pt'),
               help="pointwise CE checkpoint to start from (encoder + ranking head); 'mlm' = pretrained backbone only")
p.add_argument('--backbone', default='answerdotai/ModernBERT-base')
p.add_argument('--tag', default='lw1')
p.add_argument('--k', type=int, default=20, help='candidates per training list (gold included)')
p.add_argument('--k_mix', default='', help="comma list of training list sizes used in turn, one size per AdamW step "
               "(e.g. '20,30'); empty = --k only. A list of K candidates samples its negatives from the CE top-max(POOL, 1.5K)")
p.add_argument('--max_cells', type=int, default=40, help='most candidates per forward: a step with K=30 lists runs one query per '
               'forward (memory about the same as two K=20 queries)')
p.add_argument('--seed', type=int, default=42, help='order of the training queries and sampling of negatives (use another value '
               'for a continuation run so that it does not repeat the first epoch)')
p.add_argument('--pool', type=int, default=30, help='training negatives are sampled from the CE top-POOL non-gold candidates')
p.add_argument('--neg_top', type=int, default=0, help='the NEG_TOP best-scored wrong candidates of the pool are in EVERY training '
               'list, the other negatives are sampled from the rest of the pool (0 = all negatives sampled uniformly, as before). '
               'At prediction time the list always holds the hardest wrong candidates; uniform sampling shows only ~6 of the top 10')
p.add_argument('--rev_len', type=int, default=128, help='token budget of each review')
p.add_argument('--cand_len', type=int, default=128, help='token budget of each candidate')
p.add_argument('--epochs', type=float, default=1.0)
p.add_argument('--lr', type=float, default=2e-5)
p.add_argument('--head_lr', type=float, default=1e-4)
p.add_argument('--warmup', type=float, default=0.05)
p.add_argument('--micro', type=int, default=2, help='queries per forward')
p.add_argument('--accum', type=int, default=2, help='forwards per AdamW step')
p.add_argument('--eval_every', type=int, default=1000, help='AdamW steps between val evaluations (first --eval_k only)')
p.add_argument('--eval_k', type=int, nargs='+', default=[20, 30], help='val list sizes; all are scored at the end')
p.add_argument('--eval_perms', type=int, default=2, help='candidate orders averaged at evaluation')
p.add_argument('--eval_bs', type=int, default=4)
p.add_argument('--save_every', type=int, default=300)
p.add_argument('--stop_patience', type=int, default=0, help='0 = off. Stop the training after this many val evaluations in a row '
               'that show no progress over the start of this run (see LW_TRACK lines); the model at that step is saved as usual')
p.add_argument('--stop_min_alone', type=float, default=0.004, help='progress = listwise alone R@10 above the start by at least this')
p.add_argument('--stop_min_comb', type=float, default=0.002, help='... or prior + listwise R@10 (2-fold) above the start by at least this')
p.add_argument('--limit', type=int, default=0, help='smoke test: first N train queries and N val queries')
p.add_argument('--eval_only', type=int, default=0, help='1: load lw_<tag>/weights.pt and only evaluate')
p.add_argument('--no_grad_ckpt', action='store_true')
p.add_argument('--score_dump', default='', help='SCORE MODE: era_rerank.py --dump of any ranking (val or test queries). Loads '
               'lw_<tag>/weights.pt, scores the top --score_k candidates of every query, writes --score_out, no training')
p.add_argument('--score_out', default='')
p.add_argument('--score_k', type=int, default=20)
p.add_argument('--cross_layers', type=int, default=0, help='CROSS-CANDIDATE HEAD: number of extra Transformer layers with full '
               'self-attention over the K pooled candidate vectors + one review-summary vector (no positions: candidate order does '
               'not matter). 0 = off (the original model). Its output layer starts at zero, so at step 0 the scores equal the init model')
p.add_argument('--loss_prior_w', type=float, default=0.0, help='RESIDUAL LOSS: 0 = off (listwise alone picks the gold). >0: the '
               'softmax is taken over listwise + w * z(CE score of the candidate in the training list), so lists the CE already gets '
               'right give little gradient and the model learns what the CE misses. A gold outside the CE top-50 gets the 50th score')
p.add_argument('--zero_head', type=int, default=-1, help='1 = the scoring layer starts at zero (scores start at 0, so with '
               '--loss_prior_w the start is exactly the CE prior); -1 = on when --loss_prior_w > 0 and the run starts from step 0')
p.add_argument('--loss_r10_w', type=float, default=0.0, help='R@10 TERM: 0 = off. >0 adds w * -log sigmoid((gold - 10th best negative) / '
               '--loss_r10_tau) on the same scores, strongest when the gold sits near rank 10')
p.add_argument('--loss_r10_tau', type=float, default=1.0)
p.add_argument('--cross_heads', type=int, default=8)
p.add_argument('--cross_ff', type=int, default=2048)
p.add_argument('--cross_dropout', type=float, default=0.1)
args = p.parse_args()

set_seed(42)
dev = 'cuda' if torch.cuda.is_available() else 'cpu'
OUT = os.path.join(OUT_DIR, 'lw_' + args.tag)
os.makedirs(OUT, exist_ok=True)
LOG = open(os.path.join(OUT, 'train.log'), 'a')


def say(*a):
    s = ' '.join(str(x) for x in a)
    print(s, flush=True); LOG.write(s + '\n'); LOG.flush()


cat, train, test = load_all()
N = len(cat)
item_index = {c['item_id']: i for i, c in enumerate(cat)}
tr_ids, va_ids = load_split()

# ---------------- lists ----------------
T = np.load(args.train_lists)
assert all(str(s) == 'train' for s in T['split'][:5]), 'train_lists must hold train-file queries'
t_q, t_c, t_s = T['qidx'], T['cands'], T['scores']
keep = np.array([train[q]['query_id'] in tr_ids for q in t_q])
assert keep.any(), 'no split-train query in --train_lists'
n_val_in_train = int((~keep).sum())
t_q, t_c, t_s = t_q[keep], t_c[keep], t_s[keep]
t_gold = np.array([item_index[train[q]['item_id']] for q in t_q])
order_ce = np.argsort(-t_s, 1)
t_c = np.take_along_axis(t_c, order_ce, 1)                         # candidates in CE order
t_s = np.take_along_axis(t_s, order_ce, 1).astype(np.float32)
KS = [int(x) for x in args.k_mix.split(',')] if args.k_mix else [args.k]
pool_for = lambda K: max(args.pool, (3 * K) // 2)                    # K=20 -> 30 (as in the first run), K=30 -> 45
PMAX = max(pool_for(K) for K in KS)
neg_pool = []
for row, g in zip(t_c, t_gold):
    r = row[row != g][:PMAX]
    assert len(r) == PMAX, f'a training list has only {len(r)} non-gold candidates, {PMAX} are needed'
    neg_pool.append(r)
neg_pool = np.stack(neg_pool)
gold_in = (t_c == t_gold[:, None]).any(1).mean()
SCORE = bool(args.score_dump)
V = np.load(args.score_dump if SCORE else args.val_dump)
v_q, v_c, v_s, v_gold = V['qidx'], V['cands'], V['score'], V['gold']
vo = np.argsort(-v_s, 1)
v_c = np.take_along_axis(v_c, vo, 1); v_s = np.take_along_axis(v_s, vo, 1)   # final (era) order
# class-neutral prior (same text-estimated date term for every product) and the train-product flag, when the dump has them
HAS_NEUTRAL = all(k_ in V.files for k_ in ('Z', 'L_pred', 'known'))
if HAS_NEUTRAL:
    v_neu = np.take_along_axis(V['Z'] + V['L_pred'], vo, 1).astype(np.float64); v_kn = np.take_along_axis(V['known'], vo, 1).astype(bool)
v_split = str(V['split'][0]) if SCORE else 'train'
assert all(str(x) == v_split for x in V['split']), 'one dump = one query file'
QS = test if v_split == 'test' else train                                    # the query file the dump rows point into
if SCORE:
    assert args.score_out and os.path.exists(os.path.join(OUT, 'weights.pt')), 'score mode needs --score_out and lw_<tag>/weights.pt'
    assert args.score_k <= v_c.shape[1]
else:
    assert all(train[q]['query_id'] in va_ids for q in v_q), 'val dump must hold only val queries'
    assert not (set(v_q.tolist()) & set(t_q.tolist())), 'val query inside the training lists'
if args.limit:
    t_q, t_gold, neg_pool = t_q[:args.limit], t_gold[:args.limit], neg_pool[:args.limit]
    v_q, v_c, v_s, v_gold = v_q[:args.limit], v_c[:args.limit], v_s[:args.limit], v_gold[:args.limit]
    if HAS_NEUTRAL:
        v_neu, v_kn = v_neu[:args.limit], v_kn[:args.limit]
say(f'LW lists: train queries {len(t_q)} (val rows dropped from the file: {n_val_in_train}; CE top-50 holds the gold for '
    f'{gold_in:.4f}, gold is always added) | val queries {len(v_q)}, list depth {v_c.shape[1]}')
used = np.bincount(neg_pool.ravel(), minlength=N)
say(f'LW negative pool: {int((used > 0).sum())} items, median uses {int(np.median(used[used > 0]))}, '
    f'max {int(used.max())}; share that are split-train gold items '
    f'{np.isin(neg_pool, t_gold).mean():.3f}; val gold items inside the pool {np.isin(neg_pool, v_gold).mean():.4f}')

# ---------------- tokens ----------------
tok = AutoTokenizer.from_pretrained(args.backbone, use_fast=True)
CLS, SEP, PAD = tok.cls_token_id, tok.sep_token_id, tok.pad_token_id
assert None not in (CLS, SEP, PAD)


def item_text(c):
    parts = [clean(c.get(k) or '') for k in ('title', 'store', 'features', 'description')]
    return ' | '.join(x for x in parts if x) or 'no product text'


def encode(texts, maxlen):
    out = []
    for i in range(0, len(texts), 2000):
        out += tok(texts[i:i + 2000], add_special_tokens=False, truncation=True, max_length=maxlen)['input_ids']
    return out


t0 = time.time()
need_items = np.unique(v_c[:, :args.score_k]) if SCORE else np.unique(np.concatenate([neg_pool.ravel(), t_gold, v_c[:, :max(args.eval_k)].ravel()]))
c_tok = dict(zip(need_items.tolist(), encode([item_text(cat[i]) for i in need_items], args.cand_len)))
# score mode: only the dump's queries (indices into QS); otherwise train-file indices for both train and val lists
need_q = np.unique(v_q) if SCORE else np.unique(np.concatenate([t_q, v_q]))
r_flat = encode([clean(r['text']) or 'empty review' for q in need_q for r in QS[q]['reviews']], args.rev_len)
q_tok, pos = {}, 0
for q in need_q:
    n_r = len(QS[q]['reviews'])
    q_tok[int(q)] = r_flat[pos:pos + n_r]; pos += n_r
say(f'LW tokens: {len(c_tok)} items, {len(q_tok)} queries, {time.time() - t0:.0f}s | mean candidate length '
    f'{np.mean([len(v) for v in c_tok.values()]):.0f}, mean query length {np.mean([sum(map(len, v)) for v in q_tok.values()]):.0f}')


def build(batch):
    """batch: list of (query row id, candidate item ids). Returns ids, mask, seg (0 = not a candidate, j+1 = candidate j)."""
    seqs, segs = [], []
    for q, cands in batch:
        ids = [CLS]
        for r in q_tok[int(q)]:
            ids += r + [SEP]
        seg = [0] * len(ids)
        for j, c in enumerate(cands):
            t = c_tok[int(c)]
            ids += t + [SEP]; seg += [j + 1] * len(t) + [0]
        seqs.append(ids); segs.append(seg)
    L = max(map(len, seqs))
    I = torch.full((len(seqs), L), PAD, dtype=torch.long); M = torch.zeros((len(seqs), L), dtype=torch.long)
    S = torch.zeros((len(seqs), L), dtype=torch.long)
    for b, (ids, seg) in enumerate(zip(seqs, segs)):
        I[b, :len(ids)] = torch.tensor(ids); M[b, :len(ids)] = 1; S[b, :len(seg)] = torch.tensor(seg)
    return I.to(dev), M.to(dev), S.to(dev)


# ---------------- model ----------------
class Listwise(nn.Module):
    def __init__(self, backbone, cross_layers=0):
        super().__init__()
        self.encoder = backbone
        d = backbone.config.hidden_size
        self.ranking_head = nn.Linear(d, 1)
        self.cross_layers = cross_layers
        if cross_layers:
            # every candidate vector attends to every other candidate and to the review summary (full attention, no positions)
            layer = nn.TransformerEncoderLayer(d, args.cross_heads, args.cross_ff, args.cross_dropout, activation='gelu',
                                               batch_first=True, norm_first=True)
            self.cross = nn.TransformerEncoder(layer, cross_layers, enable_nested_tensor=False)
            self.cross_review_type = nn.Parameter(torch.zeros(d))                 # marks the review-summary token
            self.cross_norm = nn.LayerNorm(d)
            self.cross_out = nn.Linear(d, 1)
            nn.init.zeros_(self.cross_out.weight); nn.init.zeros_(self.cross_out.bias)   # step 0 = the init model

    def forward(self, ids, mask, seg, k):
        h = self.encoder(input_ids=ids, attention_mask=mask, return_dict=True).last_hidden_state
        w = F.one_hot(seg, k + 1)[:, :, 1:].to(h.dtype)                      # (B, T, k) span membership
        pooled = torch.einsum('btk,btd->bkd', w.float(), h.float()) / w.float().sum(1).clamp_min(1).unsqueeze(-1)
        s = self.ranking_head(pooled).squeeze(-1)                              # (B, k)
        if not self.cross_layers:
            return s
        # review summary = mean of the tokens before the first candidate ([CLS], reviews, their [SEP]s)
        rv = ((seg == 0) & (torch.cumsum((seg > 0).long(), 1) == 0) & (mask > 0)).float()
        rvec = torch.einsum('bt,btd->bd', rv, h.float()) / rv.sum(1, keepdim=True).clamp_min(1)
        x = torch.cat([(rvec + self.cross_review_type)[:, None], pooled], 1)   # (B, 1 + k, d)
        x = self.cross(x)[:, 1:]
        return s + self.cross_out(self.cross_norm(x)).squeeze(-1)


cfg = AutoConfig.from_pretrained(args.backbone)
if hasattr(cfg, 'reference_compile'):
    cfg.reference_compile = False
if (SCORE or args.eval_only) and os.path.exists(os.path.join(OUT, 'weights.pt')):
    _a = torch.load(os.path.join(OUT, 'weights.pt'), map_location='cpu', weights_only=False).get('args') or {}
    for _k in ('cross_layers', 'cross_heads', 'cross_ff'):
        if _k in _a and getattr(args, _k) != _a[_k]:
            say(f'LW {_k} = {_a[_k]} from lw_{args.tag}/weights.pt'); setattr(args, _k, _a[_k])
if args.init == 'mlm':
    enc = AutoModel.from_pretrained(args.backbone, config=cfg, attn_implementation='sdpa')
    model = Listwise(enc, args.cross_layers)
    say('LW init: pretrained backbone (MLM weights), fresh head')
else:
    assert os.path.exists(args.init), f'--init {args.init} not found (pass --init mlm to start from the backbone)'
    model = Listwise(AutoModel.from_config(cfg, attn_implementation='sdpa'), args.cross_layers)
    state = torch.load(args.init, map_location='cpu', weights_only=False)
    is_lw = isinstance(state.get('args'), dict) and 'rev_len' in state['args']      # weights.pt written by this script
    state = state.get('model_state_dict', state)
    miss, unexp = model.load_state_dict({k_: v for k_, v in state.items() if not k_.startswith('aspect_heads')}, strict=False)
    # only the NEW cross-candidate head may be missing from the init checkpoint; anything else is an error
    assert not unexp and all(m.startswith('cross') for m in miss), f'init mismatch: missing {miss[:5]} unexpected {unexp[:5]}'
    say('LW init:', 'listwise checkpoint (continuation run)' if is_lw else 'pointwise CE checkpoint', args.init,
        f'| new cross-candidate head ({args.cross_layers} layers, {sum(p_.numel() for n_, p_ in model.named_parameters() if n_.startswith("cross")) / 1e6:.1f}M parameters, starts at zero)' if miss else '')
if dev == 'cuda' and not args.no_grad_ckpt and hasattr(model.encoder, 'gradient_checkpointing_enable'):
    model.encoder.gradient_checkpointing_enable()
model.to(dev)
amp = dict(device_type=dev, dtype=torch.bfloat16, enabled=(dev == 'cuda'))


# ---------------- evaluation ----------------
def r10(S, C, gold):
    top = np.take_along_axis(C, np.argsort(-S, 1, kind='stable')[:, :10], 1)
    return (top == gold[:, None]).any(1)


@torch.no_grad()
def score_val(K, ckpt=''):
    """mean listwise logit of every candidate over --eval_perms random candidate orders.
    ckpt (score mode): partial sums are saved every ~300 batches and a restarted run continues from there."""
    model.eval()
    n = len(v_q); out = np.zeros((n, K), np.float64)
    rng = np.random.default_rng(1234)
    start = (0, 0)
    if ckpt and os.path.exists(ckpt):
        z_ = np.load(ckpt)
        if z_['out'].shape == out.shape and int(z_['n']) == n:
            out, start = z_['out'].copy(), (int(z_['perm']), int(z_['b']))
            say(f'LW_SCORE resuming from {ckpt}: order {start[0] + 1}, batch {start[1] // args.eval_bs}')
    order = np.argsort([sum(map(len, q_tok[int(q)])) for q in v_q], kind='stable')          # length buckets
    t0 = time.time(); nb = 0
    for pi in range(args.eval_perms):
        perms = np.stack([rng.permutation(K) for _ in range(n)])
        for b in range(0, n, args.eval_bs):
            if (pi, b) < start:
                continue
            idx = order[b:b + args.eval_bs]
            I, M, S = build([(v_q[i], v_c[i, :K][perms[i]]) for i in idx])
            with torch.autocast(**amp):
                lg = model(I, M, S, K).float().cpu().numpy()
            for i, l in zip(idx, lg):
                out[i, perms[i]] += l / args.eval_perms
            nb += 1
            if ckpt and nb % 300 == 0:
                np.savez(ckpt + '.tmp.npz', out=out, perm=pi, b=b + args.eval_bs, n=n); os.replace(ckpt + '.tmp.npz', ckpt)
                left = (args.eval_perms - pi) * n - b
                say(f'LW_SCORE order {pi + 1}/{args.eval_perms}, {b + len(idx)}/{n} queries, {(time.time() - t0) / nb / args.eval_bs:.3f} s/query, '
                    f'ETA {left * (time.time() - t0) / nb / args.eval_bs / 60:.0f} min')
    model.train()
    return out


TRACK_F = os.path.join(OUT, 'track.json')
TRACK = []                                                                   # one entry per val evaluation of the FIRST --eval_k


def track(step, K, alone, lw_only, base_only, either, comb, base):
    """Is more training teaching the model something the rest of the pipeline does not already get right?
    'listwise only' = queries the listwise score alone puts in the top-10 while the prior misses them."""
    global TRACK
    TRACK = [e for e in TRACK if e['step'] < step] + [dict(step=int(step), K=int(K), alone=float(alone), lw_only=float(lw_only),
                                                             base_only=float(base_only), either=float(either), comb=float(comb), base=float(base))]
    json.dump(TRACK, open(TRACK_F, 'w'))
    e0, e = TRACK[0], TRACK[-1]
    say(f"LW_TRACK step {step} K={K}: listwise alone R@10 {e['alone']:.4f} ({e['alone'] - e0['alone']:+.4f} vs step {e0['step']}) | "
        f"listwise hits where the prior misses {e['lw_only']:.4f} ({e['lw_only'] - e0['lw_only']:+.4f}) | prior hits where listwise misses "
        f"{e['base_only']:.4f} | either hits {e['either']:.4f} | prior + listwise (2-fold) {e['comb']:.4f} = prior {e['comb'] - e['base']:+.4f} "
        f"({e['comb'] - e0['comb']:+.4f} vs step {e0['step']})")


def no_progress_streak():
    e0, n = TRACK[0], 0
    for e in reversed(TRACK[1:]):
        if e['alone'] >= e0['alone'] + args.stop_min_alone or e['comb'] >= e0['comb'] + args.stop_min_comb:
            break
        n += 1
    return n


def evaluate(K, label, step=None):
    lw = score_val(K)
    if step is not None:
        np.savez(os.path.join(OUT, f'val_scores_k{K}_step{step}.npz'), qidx=v_q, cands=v_c[:, :K], prior=v_s[:, :K],
                 listwise=lw.astype(np.float32), gold=v_gold)
    C, P = v_c[:, :K], v_s[:, :K].astype(np.float64)
    assert K >= 10                                                           # ranks beyond K never enter the top-10
    z = (lw - lw.mean(1, keepdims=True)) / (lw.std(1, keepdims=True) + 1e-9)
    h0 = r10(P, C, v_gold); h_lw = r10(lw, C, v_gold)
    res = {w: r10(P + w * z, C, v_gold) for w in (0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0)}
    fold = np.random.default_rng(0).permutation(len(v_q)) % 2
    cv = np.zeros(len(v_q), bool)
    for f in (0, 1):
        bw = max(res, key=lambda w: res[w][fold != f].mean()); cv[fold == f] = res[bw][fold == f]
    inlist = (C == v_gold[:, None]).any(1)
    top1 = lambda S: (np.take_along_axis(C, np.argmax(S, 1)[:, None], 1)[:, 0] == v_gold).mean()
    bw = max(res, key=lambda w: res[w].mean())
    say(f'LW_EVAL {label} K={K}: gold in list {inlist.mean():.4f} | prior R@10 {h0.mean():.4f} R@1 {top1(P):.4f} | '
        f'listwise alone R@10 {h_lw.mean():.4f} R@1 {top1(lw):.4f} | prior + w*listwise ' +
        ' '.join(f'{w}:{v.mean():.4f}' for w, v in res.items()) +
        f' | CV2 {cv.mean():.4f} ({cv.mean() - h0.mean():+.4f}) won {int((cv & ~h0).sum())} lost {int((h0 & ~cv).sum())}'
        f' | R@1 at best w {top1(P + bw * z):.4f}')
    if HAS_NEUTRAL:
        # Val golds are never train products, so a score that merely pushes train products down looks good on val.
        # This line uses a prior that treats all products alike and reports the train-product share of the top-10.
        Pn, kn = v_neu[:, :K], v_kn[:, :K]
        share = lambda S: np.take_along_axis(kn, np.argsort(-S, 1, kind='stable')[:, :10], 1).mean()
        n0 = r10(Pn, C, v_gold); rn = {w: r10(Pn + w * z, C, v_gold) for w in (0.25, 0.5, 0.75, 1.0, 1.5)}
        cvn = np.zeros(len(v_q), bool)
        for f in (0, 1):
            bwn = max(rn, key=lambda w: rn[w][fold != f].mean()); cvn[fold == f] = rn[bwn][fold == f]
        bwn = max(rn, key=lambda w: rn[w].mean())
        say(f'LW_EVAL_NEUTRAL {label} K={K}: neutral prior R@10 {n0.mean():.4f} (train-product share of top-10 {share(Pn):.3f}) | + w*listwise ' +
            ' '.join(f'{w}:{v.mean():.4f}' for w, v in rn.items()) +
            f' | CV2 {cvn.mean():.4f} ({cvn.mean() - n0.mean():+.4f}) won {int((cvn & ~n0).sum())} lost {int((n0 & ~cvn).sum())}'
            f' | share at best w {share(Pn + bwn * z):.3f}, listwise alone {share(lw):.3f}')
        if step is not None:
            track(step, K, h_lw.mean(), (h_lw & ~n0).mean(), (n0 & ~h_lw).mean(), (h_lw | n0).mean(), cvn.mean(), n0.mean())
        return lw, cv.mean(), float(cvn.mean() - n0.mean())
    if step is not None:
        track(step, K, h_lw.mean(), (h_lw & ~h0).mean(), (h0 & ~h_lw).mean(), (h_lw | h0).mean(), cv.mean(), h0.mean())
    return lw, cv.mean(), float('nan')


if SCORE:
    model.load_state_dict(torch.load(os.path.join(OUT, 'weights.pt'), map_location='cpu')['model_state_dict'])
    model.to(dev)
    K = args.score_k
    t0 = time.time()
    part = args.score_out.replace('.npz', '') + '.partial.npz'
    lw = score_val(K, part)
    np.savez(args.score_out, split=V['split'][:len(v_q)], qidx=v_q, cands=v_c[:, :K], prior=v_s[:, :K], listwise=lw.astype(np.float32), gold=v_gold)
    say(f'LW_SCORE wrote {args.score_out}: {len(v_q)} {v_split} queries x top-{K}, {args.eval_perms} orders, {time.time() - t0:.0f}s')
    if (v_gold >= 0).any():
        z_ = (lw - lw.mean(1, keepdims=True)) / (lw.std(1, keepdims=True) + 1e-9)
        say('LW_SCORE check (gold known): prior R@10 %.4f | listwise alone %.4f | prior + 0.5*z %.4f' % (
            r10(v_s[:, :K].astype(np.float64), v_c[:, :K], v_gold).mean(), r10(lw, v_c[:, :K], v_gold).mean(),
            r10(v_s[:, :K] + 0.5 * z_, v_c[:, :K], v_gold).mean()))
    if os.path.exists(part):
        os.remove(part)
    say('LW_SCORE DONE')
    sys.exit(0)

if args.eval_only:
    model.load_state_dict(torch.load(os.path.join(OUT, 'weights.pt'), map_location='cpu')['model_state_dict'])
    model.to(dev)
    for K in args.eval_k:
        evaluate(min(K, v_c.shape[1]), 'eval_only')
    sys.exit(0)

# ---------------- training ----------------
if (args.zero_head == 1 or (args.zero_head == -1 and args.loss_prior_w > 0)) and not SCORE and not args.eval_only:
    nn.init.zeros_(model.ranking_head.weight); nn.init.zeros_(model.ranking_head.bias)
    say('LW scoring layer set to zero: at step 0 the listwise score is 0 for every candidate (residual start)')
HEADS = ('ranking_head', 'cross')                                            # new or small parts: --head_lr
head = [p_ for n_, p_ in model.named_parameters() if n_.startswith(HEADS)]
body = [p_ for n_, p_ in model.named_parameters() if not n_.startswith(HEADS)]
opt = torch.optim.AdamW([{'params': body, 'lr': args.lr}, {'params': head, 'lr': args.head_lr}], weight_decay=0.01)
per_step = args.micro * args.accum
total = max(1, int(len(t_q) * args.epochs) // per_step)
warm = max(1, int(total * args.warmup))
sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / warm if s < warm else max(0.0, (total - s) / max(1, total - warm)))
rng = np.random.default_rng(args.seed)
n_ep = int(math.ceil(args.epochs))
qorder = np.concatenate([rng.permutation(len(t_q)) for _ in range(n_ep)])[:total * per_step]
step0 = 0
LOSS_TAG = f'prior{args.loss_prior_w}_r10{args.loss_r10_w}_{args.loss_r10_tau}' + (f'_negtop{args.neg_top}' if args.neg_top else '')
last = os.path.join(OUT, 'last.pt')
if os.path.exists(last):
    ck = torch.load(last, map_location='cpu', weights_only=False)
    if ck.get('total') == total and ck.get('k') == args.k and ck.get('k_mix', '') == args.k_mix and ck.get('seed', 42) == args.seed \
            and ck.get('cross_layers', 0) == args.cross_layers and ck.get('loss', '') == LOSS_TAG:
        model.load_state_dict(ck['model_state_dict']); opt.load_state_dict(ck['opt']); sched.load_state_dict(ck['sched'])
        step0 = ck['step']
        say(f'LW resume from {last} at step {step0}/{total}')
    else:
        say(f'LW {last} belongs to another configuration: starting from step 0')
say(f'LW train: {total} AdamW steps x {per_step} queries, list sizes {KS} used in turn (negatives from the CE top-{[pool_for(K) for K in KS]}), '
    f'queries per forward {[max(1, min(args.micro, args.max_cells // K)) for K in KS]}, seed {args.seed}, lr {args.lr}/{args.head_lr}, '
    f'review/candidate budget {args.rev_len}/{args.cand_len} tokens, device {dev} | cross-candidate head layers {args.cross_layers} | '
    f'loss: softmax CE' + (f' over listwise + {args.loss_prior_w} * z(CE score)' if args.loss_prior_w else ' over listwise alone') +
    (f' + {args.loss_r10_w} * R@10 term (tau {args.loss_r10_tau})' if args.loss_r10_w else '') +
    (f' | the {args.neg_top} best wrong candidates of the pool are in every list' if args.neg_top else ''))
if step0 > 0 and os.path.exists(TRACK_F):
    TRACK = [e for e in json.load(open(TRACK_F)) if e['step'] <= step0]
if step0 == 0:
    evaluate(min(args.eval_k[0], v_c.shape[1]), 'step 0', 0)
stopped = 0
model.train()
t0 = time.time(); run_loss = run_acc = 0.0; run_n = 0; ntok = 0
for step in range(step0, total):
    opt.zero_grad(set_to_none=True)
    K = KS[step % len(KS)]                                                  # one list size per step
    chunk = max(1, min(args.micro, args.max_cells // K))                    # queries per forward
    step_rows = qorder[step * per_step:(step + 1) * per_step]
    for a in range(0, len(step_rows), chunk):
        rows = step_rows[a:a + chunk]
        # sampling depends only on the step: resumable (with the defaults this is the sampling of the first run)
        r_ = np.random.default_rng(100003 * step + a // chunk + 7919 * (args.seed - 42))
        batch, tgt, pri = [], [], []
        for i in rows:
            pool_i = neg_pool[i][:pool_for(K)]; nt = min(args.neg_top, K - 1)
            negs = np.concatenate([pool_i[:nt], r_.choice(pool_i[nt:], K - 1 - nt, replace=False)]) if nt else r_.choice(pool_i, K - 1, replace=False)
            cands = np.concatenate([[t_gold[i]], negs]); perm = r_.permutation(K)
            batch.append((t_q[i], cands[perm])); tgt.append(int(np.where(perm == 0)[0][0]))
            if args.loss_prior_w:
                sc = dict(zip(t_c[i].tolist(), t_s[i].tolist()))
                pr = np.array([sc.get(int(c), float(t_s[i].min())) for c in cands[perm]], np.float32)
                pri.append((pr - pr.mean()) / (pr.std() + 1e-6))
        I, M, S = build(batch); ntok += int(M.sum())
        with torch.autocast(**amp):
            lg = model(I, M, S, K).float()
        y = torch.tensor(tgt, device=dev)
        if args.loss_prior_w:
            lg = lg + args.loss_prior_w * torch.tensor(np.stack(pri), device=dev)
        loss = F.cross_entropy(lg, y)
        if args.loss_r10_w and K > 10:
            g = lg.gather(1, y[:, None])[:, 0]
            neg = lg.masked_fill(F.one_hot(y, K).bool(), float('-inf'))
            tenth = neg.topk(10, 1).values[:, -1]
            loss = loss - args.loss_r10_w * F.logsigmoid((g - tenth) / args.loss_r10_tau).mean()
        (loss * len(rows) / len(step_rows)).backward()
        run_loss += loss.item() * len(rows); run_acc += (lg.argmax(1) == y).float().sum().item(); run_n += len(rows)
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step(); sched.step()
    done = step + 1
    if done % 50 == 0 or done == total:
        el = time.time() - t0
        say(f'LW step {done}/{total} loss {run_loss / run_n:.4f} top1 {run_acc / run_n:.3f} | {el / (done - step0):.2f} s/step, '
            f'{ntok / el:.0f} tok/s, ETA {(total - done) * el / (done - step0) / 60:.0f} min')
        run_loss = run_acc = 0.0; run_n = 0
    if done % args.save_every == 0 and done < total:
        torch.save({'model_state_dict': model.state_dict(), 'opt': opt.state_dict(), 'sched': sched.state_dict(),
                    'step': done, 'total': total, 'k': args.k, 'k_mix': args.k_mix, 'seed': args.seed,
                    'cross_layers': args.cross_layers, 'loss': LOSS_TAG}, last + '.tmp')
        os.replace(last + '.tmp', last)
    if done % args.eval_every == 0 and done < total:
        evaluate(min(args.eval_k[0], v_c.shape[1]), f'step {done}', done)
        model.train()
        if args.stop_patience and len(TRACK) > 1 and no_progress_streak() >= args.stop_patience:
            say(f'LW_STOP at step {done}/{total}: {args.stop_patience} val evaluations in a row without progress over step {TRACK[0]["step"]} '
                f'(listwise alone below +{args.stop_min_alone}, prior + listwise below +{args.stop_min_comb}). Saving the model of this step.')
            stopped = done
            break

torch.save({'model_state_dict': model.state_dict(), 'args': vars(args)}, os.path.join(OUT, 'weights.pt'))
tok.save_pretrained(os.path.join(OUT, 'tokenizer'))
best, best_neutral = {}, {}
for K in args.eval_k:
    K = min(K, v_c.shape[1])
    lw, cvv, gain_n = evaluate(K, 'final', (stopped or total) if K == min(args.eval_k[0], v_c.shape[1]) else None)
    best[K] = float(cvv); best_neutral[K] = gain_n
    np.savez(os.path.join(OUT, f'val_scores_k{K}.npz'), qidx=v_q, cands=v_c[:, :K], prior=v_s[:, :K], listwise=lw.astype(np.float32),
             gold=v_gold)
save_manifest('lw_' + args.tag, args, steps=stopped or total, planned_steps=total, track=TRACK, val_cv_r10=best, val_neutral_gain=best_neutral, train_queries=int(len(t_q)))
if os.path.exists(last):
    os.remove(last)
say('LW_FINAL', json.dumps(best), '| gain over the class-neutral prior', json.dumps(best_neutral), '| weights', os.path.join(OUT, 'weights.pt'))
say('LISTWISE DONE')
