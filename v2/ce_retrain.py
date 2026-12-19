"""Continue training the ModernBERT cross-encoder (CE) on its OWN current mistakes in the v2 candidate lists.
Why (ce_seen_diag.py): a negative the CE was trained on beats the gold ~40% less often, and part of that carries
over to new queries (+1.1pt band-matched on val); but only 48% of its old hard negatives (ColBERT-mined) appear in
the v2 fused top-50 it ranks today.
Design agreed with Alex (2026-12-10, "no bias" variant):
  start   epoch_02 weights (Alex's PairLoss + multi-aspect notebook), 1 more epoch, constant lr (default 1e-5)
  groups  per split-train query: gold + n_hard negatives sampled from the CE's own ranks [hard_lo, hard_hi] among the
          negatives of its v2 fused top-50 (train_cross_top50.npz) + n_rand random catalog items.
          Train gold items are NOT excluded (pure matcher; the "train gold may be the answer" prior belongs in fuse).
          Near-duplicates of the gold (same normalized title, or title token-Jaccard >= dup_jacc) are dropped
          (likely false negatives).
  loss    exactly the notebook's: listwise CE over the group (w 1.0) + balanced pair BCE (w 0.1)
          + review-only aspect loss (w 0.1, targets rebuilt from data304_outputs/*.json like the notebook)
  batch   4 queries per AdamW step (2 per micro-batch), grad clip 1.0, bf16 autocast, gradient checkpointing
Saves (v2_outputs/<tag>/): negs.npz (the sampled groups), last.pt (model+AdamW+step, every --save_every steps,
  resumable), weights.pt (model_state_dict incl. aspect heads, same format cross_rerank.py reads), tokenizer/,
  train.log, manifest.
  python ce_retrain.py --ckpt ../v2_outputs/cross_epoch02_weights.pt --tag ce_r1
"""
import argparse, json, os, random, re, time
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from transformers import AutoConfig, AutoModel, AutoTokenizer
from common import load_all, ROOT, OUT_DIR, set_seed, save_manifest

p = argparse.ArgumentParser()
p.add_argument('--ckpt', default=os.path.join(OUT_DIR, 'cross_epoch02_weights.pt'))
p.add_argument('--train_cross', default=os.path.join(OUT_DIR, 'train_cross_top50.npz'))
p.add_argument('--tag', default='ce_r1')
p.add_argument('--hard_lo', type=int, default=3, help='CE rank among the negatives, 1-based, inclusive')
p.add_argument('--hard_hi', type=int, default=15)
p.add_argument('--n_hard', type=int, default=10)
p.add_argument('--n_rand', type=int, default=2)
p.add_argument('--dup_jacc', type=float, default=0.8)
p.add_argument('--exclude_train_gold', type=int, default=0, help='1: never use a train gold item (another query\'s answer) '
               'as a hard negative (variant B: keeps the CE\'s lean toward train golds, which can be test answers)')
p.add_argument('--lr', type=float, default=1e-5)
p.add_argument('--epochs', type=int, default=1)
p.add_argument('--micro', type=int, default=2, help='queries per forward')
p.add_argument('--accum', type=int, default=2, help='micro-batches per AdamW step')
p.add_argument('--pair_bs', type=int, default=3, help='pairs per encoder call (memory)')
p.add_argument('--max_len', type=int, default=1024)
p.add_argument('--rank_w', type=float, default=1.0)
p.add_argument('--pair_w', type=float, default=0.1)
p.add_argument('--aspect_w', type=float, default=0.1)
p.add_argument('--save_every', type=int, default=300, help='AdamW steps between resumable checkpoints')
p.add_argument('--limit', type=int, default=0, help='smoke test: only the first N queries')
p.add_argument('--backbone', default='answerdotai/ModernBERT-base')
p.add_argument('--gold_scores', default='', help='npz of cross_rerank.py (the CURRENT cross-encoder) on the file written by '
               'ce_gold_cands.py: [gold, list top-1] of the queries whose gold is not in the train list. With it those queries get '
               'their true rank among list + gold; without it they are never counted as wrong (weight 1)')
p.add_argument('--boost_w', type=float, default=1.0, help='loss weight of the queries the CURRENT cross-encoder gets wrong in '
               '--train_cross (gold outside its top 10 of the list, or not in the list); 1 = off')
p.add_argument('--warmup_frac', type=float, default=0.0, help='linear warm-up over this share of all steps (0 = constant lr, as before)')
p.add_argument('--lr_decay', type=int, default=0, help='1: linear decay to 0 after the warm-up (for a model trained from pretrained weights)')
args = p.parse_args()
set_seed(42)
dev = 'cuda' if torch.cuda.is_available() else 'cpu'
run_dir = os.path.join(OUT_DIR, args.tag)
os.makedirs(run_dir, exist_ok=True)
logf = open(os.path.join(run_dir, 'train.log'), 'a')


def say(*a):
    s = ' '.join(str(x) for x in a)
    print(s, flush=True)
    logf.write(s + '\n'); logf.flush()


cat, train, _ = load_all()
ITEM_IDS = [c['item_id'] for c in cat]
ITEM_TO_IDX = {iid: i for i, iid in enumerate(ITEM_IDS)}


def metadata_text(item):  # identical to the notebook / cross_rerank.py
    fields = [('title', 'Product'), ('store', 'Store'), ('features', 'Features'), ('description', 'Description')]
    parts = [f'{label}: {(item.get(key) or "").strip()}' for key, label in fields if (item.get(key) or '').strip()]
    return ' [SEP] '.join(parts) or 'Product metadata not available'


CAT_TEXTS = [metadata_text(c) for c in cat]
norm_title = lambda t: ' '.join(re.findall(r'[a-z0-9]+', (t or '').lower()))
TITLES = [norm_title(c.get('title')) for c in cat]
TITLE_TOK = [set(t.split()) for t in TITLES]

# ---------------------------------------------------------------- negatives from the CE's own v2 ranking
z = np.load(args.train_cross)
assert z['done'].all()
qidx, C, S = z['qidx'].astype(np.int64), z['cands'], z['scores'].astype(np.float32)
if args.limit:
    qidx, C, S = qidx[:args.limit], C[:args.limit], S[:args.limit]
# per-query loss weight (--boost_w): queries whose gold the current cross-encoder ranks below 10 in its own list
_gold = np.array([ITEM_TO_IDX[train[i]['item_id']] for i in qidx])
_isg = C == _gold[:, None]
_grank = np.where(_isg.any(1), (S > np.where(_isg, S, -np.inf).max(1, keepdims=True)).sum(1), -1)   # candidates above the gold
_miss = ~_isg.any(1)
if args.gold_scores:
    gs = np.load(args.gold_scores)
    row_of = {int(q): r for r, q in enumerate(qidx)}
    top1_s, top1_c = S.max(1), C[np.arange(len(C)), S.argmax(1)]
    n_set, dif = 0, []
    for q, cc, sc in zip(gs['qidx'], gs['cands'], gs['scores']):
        r = row_of.get(int(q))
        if r is None or not _miss[r]:
            continue
        assert cc[0] == _gold[r], 'gold_scores file does not hold the gold in column 0'
        if cc[1] == top1_c[r]:
            dif.append(abs(float(sc[1]) - float(top1_s[r])))     # same pair scored twice: must agree
        _grank[r] = int((S[r] > sc[0]).sum()); n_set += 1
    say(f'gold not in the list: {int(_miss.sum())} queries, rank among list + gold set for {n_set} from {args.gold_scores} | '
        f're-scored list top-1 differs from the stored score by median {np.median(dif) if dif else float("nan"):.4f} '
        f'max {max(dif) if dif else float("nan"):.4f} ({len(dif)} pairs) | of them wrong (11th or lower) '
        f'{float((_grank[_miss] >= 10).mean()) if _miss.any() else 0:.3f}')
    assert not dif or np.median(dif) < 0.05, 'gold_scores were not made by the cross-encoder that made --train_cross'
_wrong = _grank >= 10
QW = np.where(_wrong, args.boost_w, 1.0).astype(np.float32)
QW = QW / QW.mean()                      # mean weight 1 over the data: the weighted run has the same overall step size
say(f'boost_w {args.boost_w}: {_wrong.mean():.3f} of the queries are "wrong under the current cross-encoder" (gold 11th or lower; '
    f'gold not in list {_miss.mean():.3f}, counted as wrong {float((_wrong & _miss).mean()):.3f}) | weights after normalisation: '
    f'wrong {QW.max():.3f}, others {QW.min():.3f}')
neg_path = os.path.join(run_dir, 'negs.npz')
G = 1 + args.n_hard + args.n_rand
if os.path.exists(neg_path):
    groups = np.load(neg_path)['groups']
    assert groups.shape == (len(qidx), G), 'negs.npz from a different setting: use a new --tag'
    say('reusing', neg_path)
else:
    rng = np.random.default_rng(42)
    groups = np.zeros((len(qidx), G), np.int64)
    n_dup = n_short = n_traingold = 0
    train_gold_items = {ITEM_TO_IDX[r['item_id']] for r in train}
    for r in range(len(qidx)):
        gold = ITEM_TO_IDX[train[qidx[r]]['item_id']]
        neg = [int(d) for d in C[r][np.argsort(-S[r], kind='stable')] if d != gold]
        ok = []
        for d in neg:
            jac = len(TITLE_TOK[d] & TITLE_TOK[gold]) / max(1, len(TITLE_TOK[d] | TITLE_TOK[gold]))
            if TITLES[d] == TITLES[gold] or jac >= args.dup_jacc:
                n_dup += 1
                continue
            if args.exclude_train_gold and d in train_gold_items:
                continue
            ok.append(d)
        pool = ok[args.hard_lo - 1:args.hard_hi]
        hard = list(rng.choice(pool, min(args.n_hard, len(pool)), replace=False)) if pool else []
        rest = [d for d in ok[args.hard_hi:] if d not in hard]  # pool too small: next CE ranks
        while len(hard) < args.n_hard and rest:
            hard.append(rest.pop(0)); n_short += 1
        excl = {gold, *hard}
        while len(hard) < args.n_hard + args.n_rand:
            d = int(rng.integers(len(ITEM_IDS)))
            if d not in excl:
                hard.append(d); excl.add(d)
        n_traingold += sum(d in train_gold_items for d in hard[:args.n_hard])
        groups[r] = [gold] + [int(d) for d in hard]
    np.savez(neg_path, qidx=qidx, groups=groups)
    _cnt = np.bincount(groups[:, 1:1 + args.n_hard].ravel(), minlength=len(ITEM_IDS))
    say(f'hard-negative exposure: {int((_cnt > 0).sum())} distinct products | per product max {_cnt.max()}, 99.9th pct '
        f'{np.percentile(_cnt[_cnt > 0], 99.9):.0f}, median {np.median(_cnt[_cnt > 0]):.0f} | top-5 counts {sorted(_cnt.tolist())[-5:]}')
    say(f'negatives: {len(qidx)} queries x ({args.n_hard} hard CE ranks {args.hard_lo}-{args.hard_hi} + {args.n_rand} random)'
        f' | near-duplicates dropped {n_dup} | filled from lower ranks {n_short} | hard negs that are train gold items '
        f'{n_traingold / max(1, len(qidx) * args.n_hard):.3f} | saved {neg_path}')

# ---------------------------------------------------------------- aspect targets (notebook rules)
RUN = os.path.join(ROOT, 'data304_outputs')
ASPECT_KEYS = ('category', 'brand', 'color', 'material', 'size', 'features')
vocab_record = json.load(open(os.path.join(RUN, 'aspect_vocabulary_and_config.json'), encoding='utf-8-sig'))
VOCABS = {k: vocab_record['vocabularies'][k] for k in ASPECT_KEYS}
ASPECTS = json.load(open(os.path.join(RUN, 'metadata_aspects.json'), encoding='utf-8-sig'))
UNKNOWN = {'', 'unknown', 'none', 'null', 'n/a', 'nan'}


def parse_aspects(x):
    d = {}
    for key in ASPECT_KEYS:
        val = x.get(key, [] if key == 'features' else 'unknown')
        if key == 'features':
            if isinstance(val, str):
                val = [] if val.lower() == 'unknown' else [val]
            if not isinstance(val, list):
                val = []
            d[key] = [str(y).strip().lower() for y in val[:5] if str(y).strip().lower() not in ('', 'unknown', 'none')]
        else:
            d[key] = str(val).strip().lower() if val is not None else 'unknown'
            if not d[key] or d[key] in ('none', 'n/a', 'null'):
                d[key] = 'unknown'
    return d


def review_targets(row):
    reviews = [r['text'].strip().lower() for r in row['reviews']]
    cpath = tuple(x.strip() for x in (row.get('category_path') or '').split('>') if x.strip())
    path = ' > '.join(cpath).lower()
    result = {k: [] for k in ASPECT_KEYS}
    if path in VOCABS['category'] and all(level.lower() not in UNKNOWN for level in cpath):
        result['category'] = [VOCABS['category'][path]]
    labels = parse_aspects(ASPECTS.get(row['item_id']) or {})
    mentioned = lambda v: len(v) >= 2 and any(v in t for t in reviews)
    for key in ('brand', 'color', 'material', 'size'):
        v = labels[key]
        if v not in UNKNOWN and v in VOCABS[key] and mentioned(v):
            result[key] = [VOCABS[key][v]]
    vocab = VOCABS['features']
    known = {vocab[v] for v in labels['features'] if v in vocab and v not in UNKNOWN and len(v) >= 2}
    visible = {i for v, i in vocab.items() if v not in UNKNOWN and mentioned(v)} if known else set()
    result['features'] = sorted(known & visible)
    result['feature_ignore'] = sorted(known ^ visible)
    return result


# ---------------------------------------------------------------- model (notebook architecture)
tok = AutoTokenizer.from_pretrained(args.backbone, use_fast=True)
tok.truncation_side = 'right'; tok.padding_side = 'right'
cfg = AutoConfig.from_pretrained(args.backbone)
if hasattr(cfg, 'reference_compile'):
    cfg.reference_compile = False
REVIEW_TEXT = lambda i: f' {tok.sep_token} '.join(r['text'].strip() for r in train[i]['reviews'])


class ModernCross(nn.Module):
    def __init__(self, backbone):
        super().__init__()
        self.encoder = backbone
        dim = backbone.config.hidden_size
        self.ranking_head = nn.Linear(dim, 1)
        self.aspect_heads = nn.ModuleDict({k: nn.Linear(dim, len(VOCABS[k])) for k in ASPECT_KEYS})

    def pooled(self, ids, mask):
        h = self.encoder(input_ids=ids, attention_mask=mask, return_dict=True).last_hidden_state
        w = mask.unsqueeze(-1).to(h.dtype)
        return (h * w).sum(1, dtype=torch.float32) / mask.sum(1, keepdim=True).clamp_min(1)

    def rank(self, ids, mask):
        return self.ranking_head(self.pooled(ids, mask)).flatten()


FRESH = args.ckpt.lower() == 'none'   # --ckpt none: a NEW cross-encoder from the pretrained backbone weights
if FRESH:
    assert not args.aspect_w, '--ckpt none needs --aspect_w 0 (no trained aspect heads)'
    backbone = AutoModel.from_pretrained(args.backbone, config=cfg, attn_implementation='sdpa')
else:
    backbone = AutoModel.from_config(cfg, attn_implementation='sdpa')
backbone.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
model = ModernCross(backbone)
if FRESH:
    has_aspect = False
    say(f'fresh cross-encoder from {args.backbone} (ranking head random)')
else:
    state = torch.load(args.ckpt, map_location='cpu', weights_only=False)
    state = state.get('model_state_dict', state)
    has_aspect = any(k.startswith('aspect_heads') for k in state)
    res = model.load_state_dict(state, strict=False)
    assert not [k for k in res.missing_keys if not k.startswith('aspect_heads')], res.missing_keys
    assert not res.unexpected_keys, res.unexpected_keys
if not has_aspect and args.aspect_w:
    raise SystemExit('checkpoint has no aspect heads: the notebook loss needs them. Pass a checkpoint with '
                     'aspect_heads.* (e.g. --aspect_ckpt from the full epoch_02.pt) or explicitly --aspect_w 0')
model.to(dev)
opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01, foreach=False)
amp = (lambda: torch.autocast('cuda', dtype=torch.bfloat16)) if dev == 'cuda' else (lambda: torch.autocast('cpu', enabled=False))

last = os.path.join(run_dir, 'last.pt')
steps_per_epoch = -(-len(qidx) // (args.micro * args.accum))
start_step = 0
if os.path.exists(last):
    ck = torch.load(last, map_location='cpu', weights_only=False)
    model.load_state_dict(ck['model_state_dict']); opt.load_state_dict(ck['optimizer_state_dict'])
    start_step = ck['step']
    say(f'resumed from {last} at step {start_step}')
total_steps = steps_per_epoch * args.epochs
say(f'CE retrain {args.tag} | queries {len(qidx)} | group {G} | steps {total_steps} | lr {args.lr} | device {dev} | '
    f'loss {args.rank_w} rank + {args.pair_w} pair + {args.aspect_w} aspect')


def rank_scores(texts, docs):
    out = []
    for s in range(0, len(docs), args.pair_bs):
        enc = tok(texts[s:s + args.pair_bs], text_pair=[CAT_TEXTS[d] for d in docs[s:s + args.pair_bs]],
                  padding=True, truncation='longest_first', max_length=args.max_len, return_token_type_ids=False,
                  return_tensors='pt').to(dev)
        with amp():
            if len(docs) > args.pair_bs:
                o = checkpoint(model.rank, enc['input_ids'], enc['attention_mask'], use_reentrant=False,
                               preserve_rng_state=True)
            else:
                o = model.rank(enc['input_ids'], enc['attention_mask'])
        out.append(o.float())
    return torch.cat(out)


def aspect_sums(texts, targets):
    enc = tok(texts, padding=True, truncation='longest_first', max_length=args.max_len, return_token_type_ids=False,
              return_tensors='pt').to(dev)
    with amp():
        pooled = model.pooled(enc['input_ids'], enc['attention_mask'])
    losses = []
    for key, head in model.aspect_heads.items():
        valid = [i for i, t in enumerate(targets) if t[key]]
        if not valid:
            losses.append(pooled.new_zeros(()).float()); continue
        logits = head(pooled[valid].float())
        if key == 'features':
            labels = torch.zeros_like(logits); known = torch.ones_like(logits, dtype=torch.bool)
            for j, i in enumerate(valid):
                labels[j, targets[i][key]] = 1.0
                known[j, targets[i]['feature_ignore']] = False
            el = F.binary_cross_entropy_with_logits(logits, labels, reduction='none')
            losses.append(((el * known).sum(1) / known.sum(1).clamp_min(1)).sum())
        else:
            lab = torch.tensor([targets[i][key][0] for i in valid], device=dev)
            losses.append(F.cross_entropy(logits, lab, reduction='sum'))
    return torch.stack(losses)


t0 = time.time()
model.train()
run = dict(rank=0.0, pair=0.0, n=0)
for step in range(start_step, total_steps):
    ep, s_in = divmod(step, steps_per_epoch)
    order = np.random.default_rng(1000 + ep).permutation(len(qidx))  # same order after a resume
    rows = order[s_in * args.micro * args.accum:(s_in + 1) * args.micro * args.accum]
    targets = [review_targets(train[qidx[r]]) for r in rows]
    counts = np.array([sum(bool(t[k]) for t in targets) for k in ASPECT_KEYS])
    coeff = torch.tensor(np.divide(1.0, counts, out=np.zeros(len(counts)), where=counts > 0)
                         / max(int((counts > 0).sum()), 1), dtype=torch.float32, device=dev)
    torch.manual_seed(42 + step)
    opt.zero_grad(set_to_none=True)
    for m in range(0, len(rows), args.micro):
        rr = rows[m:m + args.micro]
        texts = [REVIEW_TEXT(qidx[r]) for r in rr]
        docs = groups[rr]
        logits = rank_scores([t for t in texts for _ in range(G)], docs.ravel().tolist()).reshape(len(rr), G)
        gold_col = torch.zeros(len(rr), dtype=torch.long, device=dev)
        qw = torch.tensor(QW[rr], device=dev)
        rank_sum = (F.cross_entropy(logits, gold_col, reduction='none') * qw).sum()
        bce = F.binary_cross_entropy_with_logits(logits, torch.zeros_like(logits).index_fill_(1, torch.tensor([0], device=dev), 1.0),
                                                 reduction='none')
        pair_sum = (0.5 * (bce[:, 0] + bce[:, 1:].mean(1)) * qw).sum()
        obj = (args.rank_w * rank_sum + args.pair_w * pair_sum) / len(rows)
        if args.aspect_w:
            obj = obj + args.aspect_w * torch.dot(aspect_sums(texts, targets[m:m + args.micro]), coeff)
        obj.backward()
        run['rank'] += rank_sum.item(); run['pair'] += pair_sum.item(); run['n'] += len(rr)
    nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    if args.warmup_frac or args.lr_decay:   # schedule is a pure function of the step, so a resume continues it exactly
        warm = max(1, int(args.warmup_frac * total_steps))
        f = min(1.0, (step + 1) / warm) if args.warmup_frac else 1.0
        if args.lr_decay and step + 1 > warm:
            f = max(0.0, (total_steps - step) / max(1, total_steps - warm))
        for g in opt.param_groups:
            g['lr'] = args.lr * f
    opt.step()
    done = step + 1
    if done % 50 == 0 or done == total_steps:
        el = time.time() - t0
        say(f'step {done}/{total_steps} | rank {run["rank"] / run["n"]:.4f} pair {run["pair"] / run["n"]:.4f} | '
            f'{el / (done - start_step):.2f} s/step | ETA {(total_steps - done) * el / (done - start_step) / 60:.0f} min')
        run = dict(rank=0.0, pair=0.0, n=0)
    if done % args.save_every == 0 or done == total_steps:
        torch.save(dict(model_state_dict=model.state_dict(), optimizer_state_dict=opt.state_dict(), step=done),
                   last + '.tmp')
        os.replace(last + '.tmp', last)
torch.save({'model_state_dict': model.state_dict()}, os.path.join(run_dir, 'weights.pt'))
tok.save_pretrained(os.path.join(run_dir, 'tokenizer'))
save_manifest(f'ce_retrain_{args.tag}', args, n_queries=len(qidx), steps=total_steps)
say(f'CE_RETRAIN DONE -> {os.path.join(run_dir, "weights.pt")}')
