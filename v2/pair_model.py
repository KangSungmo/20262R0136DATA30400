"""Pair-comparison reranker: the ModernBERT cross-encoder (CE epoch_02) trained further to read
[reviews | product A | product B] in ONE input and say which of the two products is the answer.

Why: lwx and the CE each squeeze a product into one vector / 128 tokens before comparing. Here the two close rivals sit side by side
with 256 tokens each, so a review token ("54x72") can be matched against both product texts directly.

Stages (one GPU job at a time; every stage is resumable and prints its own DONE line):
  python pair_model.py --stage train --tag C     pairs (PAIR_STATS) -> training with 4 checkpoints + quick val -> PAIR_CKPT -> PAIR_TRAIN DONE
  python pair_model.py --stage val   --tag C     round robin on val window, PAIR_VAL table, val_summary.json           -> PAIR_VAL DONE
  python pair_model.py --stage pick              which variants get test-scored (best NET FLIPS; second only if > 0)   -> PAIR_PICK
  python pair_model.py --stage test  --tag C     PAIR_TEST_REPRO, test round robin, submission files                   -> PAIR_TEST DONE
Variants (training pairs, always gold vs a rival of the same CE top-20 list of a split-train query; never random products):
  C  confusable pairs: every rival above the gold (max 10, nearest in rank) + every rival below the gold within 1 std (max 10 nearest)
  B  10 per query: all rivals above first (nearest first), then nearest below, 10 per query (capped slots are refilled by the next rank)
  U  above only: rivals above the gold (max 10 nearest)
Mining ranking COMB = z(CE) + 0.5 z(lwx) inside the list (as pair_counts.py); margin unit = std of the 20 COMB scores.
Val (never trained on): base = class-neutral prior + 0.5 z(lwx) (.7670); only base ranks 5-15 are reordered by
z_window(base) + lambda * z_window(win-sum), win-sum_i = sum_j sigmoid(s(i,j)), s(A,B) = (f(q,A,B) - f(q,B,A)) / 2.
PAIR_FAKE=1: tiny random model + hash tokenizer, for smoke tests without downloads."""
import argparse, csv, json, os, shutil, subprocess, sys, time
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
from common import load_all, load_split, set_seed, OUT_DIR

p = argparse.ArgumentParser()
p.add_argument('--stage', required=True, choices=['train', 'val', 'test', 'pick'])
p.add_argument('--tag', default='C', choices=['C', 'B', 'U', 'SC', 'SR', 'SCV'])
p.add_argument('--tol', type=float, default=0.5, help='SC/SR: a couple is kept if its two |margins| differ by at most this many std')
p.add_argument('--holdout', type=int, default=600, help='SC/SR: train queries held out with all their couples (TRAIN-HELDOUT)')
p.add_argument('--min_pairs', type=int, default=20000, help='SC/SR: under this total, redo the matching with tolerance 1.0')
p.add_argument('--pairs_only', action='store_true', help='SC/SR: build the pair set, print PAIR_STATS / PAIR_BALANCE, stop (CPU, no tokenizer)')
p.add_argument('--init', default=os.path.join(OUT_DIR, 'cross_epoch02_weights.pt'))
p.add_argument('--backbone', default='answerdotai/ModernBERT-base')
p.add_argument('--epochs', type=float, default=0, help='0 = C 2, B 1, U 3, SC 3, SR 5')
p.add_argument('--bs', type=int, default=32)
p.add_argument('--eval_bs', type=int, default=128)
p.add_argument('--lr', type=float, default=2e-5)
p.add_argument('--head_lr', type=float, default=1e-4)
p.add_argument('--wd', type=float, default=0.01)
p.add_argument('--warmup', type=float, default=0.1)
p.add_argument('--rev_budget', type=int, default=512)
p.add_argument('--prod_len', type=int, default=256)
p.add_argument('--win_lo', type=int, default=5)
p.add_argument('--win_hi', type=int, default=15)
p.add_argument('--lw_w', type=float, default=0.5)
p.add_argument('--limit', type=int, default=0, help='smoke: first N train / val / test queries')
p.add_argument('--tags', default='C,B,U', help='pick stage: variants to compare')
p.add_argument('--test_dump', default=os.path.join(OUT_DIR, 'era_dump_test_cutB.npz'))
p.add_argument('--test_lw', default=os.path.join(OUT_DIR, 'lwx_test_scores_cutB.npz'))
p.add_argument('--test_base', default=os.path.join(OUT_DIR, 'submission_lwx_cutB_w0.5.csv'), help='the Kaggle .84751 file; lambda 0 must reproduce it')
p.add_argument('--seed', type=int, default=42)
p.add_argument('--suffix', default='', help='smoke: output dir pair_<TAG><suffix> and submission names get it too')
args = p.parse_args()
set_seed(args.seed)
FAKE = os.environ.get('PAIR_FAKE') == '1'
V2 = args.tag in ('SC', 'SR', 'SCV')
VALFT = args.tag == 'SCV'                                # further training of the SC model on val-query couples only (no val check possible after)
if False:
    V2 = args.tag in ('SC', 'SR')                           # retry design: mirror-matched couples, query batches, last checkpoint
TAG = args.tag
OUT = os.path.join(OUT_DIR, 'pair_' + TAG + args.suffix)
os.makedirs(OUT, exist_ok=True)
dev = 'cuda' if torch.cuda.is_available() else 'cpu'
LOG = open(os.path.join(OUT_DIR, 'pair_model_run.log'), 'a')
K, LO, HI = 20, args.win_lo - 1, args.win_hi          # window = base positions LO..HI-1
NW = HI - LO
LAMS = [0.0, 0.25, 0.5, 1.0, 2.0, float('inf')]         # inf = pair model only
lam_name = lambda l: 'pair-only' if l == float('inf') else str(l)


def say(*a):
    s = ' '.join(str(x) for x in a)
    print(s, flush=True); LOG.write(s + '\n'); LOG.flush()


def die(msg):
    say('PAIR FAILED: ' + msg); sys.exit(1)


git = subprocess.run(['git', 'log', '--oneline', '-1'], capture_output=True, text=True).stdout.strip()
say(f'==== pair_model {args.stage} {TAG} {time.strftime("%Y-%m-%d %H:%M:%S")} | {git} | {vars(args)}')
zs = lambda a: (a - a.mean(1, keepdims=True)) / (a.std(1, keepdims=True) + 1e-9)

# =====================================================================================================
if args.stage == 'pick':
    rows = []
    for t in args.tags.split(','):
        f = os.path.join(OUT_DIR, 'pair_' + t + args.suffix, 'val_summary.json')
        if os.path.exists(f):
            rows.append((json.load(open(f))['net_flips'], t))
    if not rows:
        die('no val_summary.json of any variant')
    rows.sort(key=lambda r: -r[0])
    chosen = [rows[0][1]] + ([rows[1][1]] if len(rows) > 1 and rows[1][0] > 0 else [])
    say('PAIR_PICK net flips: ' + ', '.join(f'{t} {n}' for n, t in rows) + ' -> test-score ' + ' then '.join(chosen))
    open(os.path.join(OUT_DIR, f'pair_pick{args.suffix}.txt'), 'w').write(' '.join(chosen) + '\n')
    sys.exit(0)

cat, train, test = load_all()
item_index = {c['item_id']: i for i, c in enumerate(cat)}
tr_ids, va_ids = load_split()


# ---------------- text -> token ids (CE format, product text builder copied from cross_rerank.py) ----------------
def metadata_text(item):
    fields = [('title', 'Product'), ('store', 'Store'), ('features', 'Features'), ('description', 'Description')]
    parts = [f'{label}: {(item.get(key) or "").strip()}' for key, label in fields if (item.get(key) or '').strip()]
    return ' [SEP] '.join(parts) or 'Product metadata not available'


if FAKE or args.pairs_only:
    class FakeTok:
        cls_token_id, sep_token_id, pad_token_id = 1, 2, 0

        def __call__(self, texts, **kw):
            one = isinstance(texts, str)
            out = [[3 + (hash(w) % 997) for w in t.split()][:kw.get('max_length') or 10 ** 9] for t in ([texts] if one else texts)]
            return {'input_ids': out[0] if one else out}

        def save_pretrained(self, d):
            open(os.path.join(d, 'fake_tokenizer.txt'), 'w').write('fake')
    tok = FakeTok()
else:
    from transformers import AutoConfig, AutoModel, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.backbone, use_fast=True)
CLS, SEP, PAD = tok.cls_token_id, tok.sep_token_id, tok.pad_token_id
MARK = {s: tok(f'Candidate {s}:', add_special_tokens=False)['input_ids'] for s in 'AB'}
P_MAX = args.prod_len - max(len(v) for v in MARK.values())
_ptok, _qtok = {}, {}


def prod_tokens(items):
    need = [int(i) for i in set(map(int, items)) if int(i) not in _ptok]
    for s in range(0, len(need), 2000):
        chunk = need[s:s + 2000]
        enc = tok([metadata_text(cat[i]) for i in chunk], add_special_tokens=False, truncation=True, max_length=P_MAX)['input_ids']
        _ptok.update(zip(chunk, enc))


def waterfill(lens, budget):
    """longest reviews share what the short ones leave: largest level L with sum(min(len, L)) <= budget"""
    if sum(lens) <= budget:
        return list(lens)
    lo, hi = 0, max(lens)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if sum(min(l, mid) for l in lens) <= budget:
            lo = mid
        else:
            hi = mid - 1
    keep = [min(l, lo) for l in lens]; left = budget - sum(keep)
    for i in np.argsort(lens)[::-1]:                    # hand the few leftover tokens to the longest reviews
        if left <= 0:
            break
        if lens[i] > keep[i]:
            keep[i] += 1; left -= 1
    return keep


def query_tokens(split, qis):
    need = [(split, int(q)) for q in set(map(int, qis)) if (split, int(q)) not in _qtok]
    src = train if split == 'train' else test
    for s in range(0, len(need), 500):
        chunk = need[s:s + 500]
        texts, cnt = [], []
        for _, q in chunk:
            rv = [r['text'].strip() or 'empty review' for r in src[q]['reviews']] or ['empty review']
            texts += rv; cnt.append(len(rv))
        enc = tok(texts, add_special_tokens=False, truncation=True, max_length=args.rev_budget)['input_ids']
        pos = 0
        for key, n in zip(chunk, cnt):
            rs = enc[pos:pos + n]; pos += n
            keep = waterfill([len(r) for r in rs], args.rev_budget)
            ids = []
            for r, k_ in zip(rs, keep):                 # reviews separated by [SEP], as in the CE input
                ids += r[:k_] + [SEP]
            _qtok[key] = ids                            # ends with [SEP]
    return None


def build(split, q, a, b):
    return [CLS] + _qtok[(split, int(q))] + MARK['A'] + _ptok[int(a)] + [SEP] + MARK['B'] + _ptok[int(b)] + [SEP]


def collate(seqs):
    L = max(len(s) for s in seqs)
    ids = torch.full((len(seqs), L), PAD, dtype=torch.long); mask = torch.zeros((len(seqs), L), dtype=torch.long)
    for i, s in enumerate(seqs):
        ids[i, :len(s)] = torch.tensor(s); mask[i, :len(s)] = 1
    return ids.to(dev), mask.to(dev)


# ---------------- model ----------------
class ModernCross(nn.Module):                           # same class and pooling as cross_rerank.py
    def __init__(self, backbone, d):
        super().__init__()
        self.encoder = backbone
        self.ranking_head = nn.Linear(d, 1)

    def forward(self, ids, mask):
        h = self.encoder(input_ids=ids, attention_mask=mask, return_dict=True).last_hidden_state
        w = mask.unsqueeze(-1).to(h.dtype)
        pooled = (h * w).sum(1, dtype=torch.float32) / mask.sum(1, keepdim=True).clamp_min(1)
        return self.ranking_head(pooled).flatten()


class FakeEnc(nn.Module):
    def __init__(self):
        super().__init__(); self.emb = nn.Embedding(1000, 32); self.rnn = nn.GRU(32, 32, batch_first=True)

    def forward(self, input_ids, attention_mask, return_dict=True):
        h, _ = self.rnn(self.emb(input_ids))
        return type('O', (), {'last_hidden_state': h})


def new_model(weights, pretrained=False):
    """weights: CE epoch_02 (train start; the ranking head is re-initialised, see below) or a pair-model state dict.
    pretrained=True (arm SR): the raw MLM backbone from the hub, no CE weights at all."""
    if FAKE:
        m = ModernCross(FakeEnc(), 32)
    else:
        cfg = AutoConfig.from_pretrained(args.backbone)
        if hasattr(cfg, 'reference_compile'):
            cfg.reference_compile = False
        enc = AutoModel.from_pretrained(args.backbone, config=cfg, attn_implementation='sdpa') if pretrained else AutoModel.from_config(cfg, attn_implementation='sdpa')
        m = ModernCross(enc, cfg.hidden_size)
    if weights and not pretrained and not (FAKE and weights == args.init):
        st = torch.load(weights, map_location='cpu', weights_only=False)
        st = st.get('model_state_dict', st)
        m.load_state_dict({k: v for k, v in st.items() if not k.startswith('aspect_heads')}, strict=True)
    return m.to(dev)


@torch.no_grad()
def score_items(model, items, label=''):
    """items: list of (split, q, a, b) -> f(q, a, b) logits. Sorted by length, large batches."""
    model.eval()
    if not items:
        return np.zeros(0, np.float32)
    for sp in set(i[0] for i in items):
        query_tokens(sp, [i[1] for i in items if i[0] == sp])
    prod_tokens([i[2] for i in items] + [i[3] for i in items])
    lens = np.array([len(_qtok[(sp, int(q))]) + len(_ptok[int(a)]) + len(_ptok[int(b)]) for sp, q, a, b in items])
    order = np.argsort(lens, kind='stable'); out = np.zeros(len(items), np.float32); t0 = time.time()
    for s in range(0, len(order), args.eval_bs):
        idx = order[s:s + args.eval_bs]
        ids, mask = collate([build(*items[j]) for j in idx])
        with torch.autocast(dev, dtype=torch.bfloat16, enabled=dev == 'cuda'):
            out[idx] = model(ids, mask).float().cpu().numpy()
        if label and (s // args.eval_bs) % 200 == 199:
            say(f'  {label}: {s + len(idx)}/{len(order)} inputs, {(s + len(idx)) / (time.time() - t0):.0f}/s')
    return out


def round_robin(model, split, Q, Cw, label, partial=''):
    """Cw: (n, NW) window items. Returns Fm (n, NW, NW): Fm[i, a, b] = f(q_i, item a, item b), diagonal 0. Chunked + resumable."""
    n = len(Q); Fm = np.zeros((n, NW, NW), np.float32); done = 0
    if partial and os.path.exists(partial):
        zp = np.load(partial)
        if zp['Cw'].shape == Cw.shape and (zp['Cw'] == Cw).all():
            Fm, done = zp['Fm'].copy(), int(zp['done']); say(f'  {label}: resuming at query {done}/{n}')
    ab = [(a, b) for a in range(NW) for b in range(NW) if a != b]
    t0 = time.time(); step = 400
    for s in range(done, n, step):
        items = [(split, Q[i], Cw[i, a], Cw[i, b]) for i in range(s, min(n, s + step)) for a, b in ab]
        f = score_items(model, items).reshape(-1, len(ab))
        for k_, (a, b) in enumerate(ab):
            Fm[s:s + step, a, b] = f[:, k_]
        d2 = min(n, s + step)
        if partial:
            np.savez(partial + '.tmp.npz', Cw=Cw, Fm=Fm, done=d2); os.replace(partial + '.tmp.npz', partial)
        el = time.time() - t0
        say(f'  {label}: {d2}/{n} queries, {(d2 - done) * len(ab) / el:.0f} inputs/s, ETA {(n - d2) * el / max(1, d2 - done) / 60:.0f} min')
    return Fm


def win_sum(Fm):
    s = (Fm - Fm.transpose(0, 2, 1)) / 2                 # s[i, a, b] > 0: a beats b
    w = 1 / (1 + np.exp(-s)); w[:, np.arange(Fm.shape[1]), np.arange(Fm.shape[1])] = 0
    return s, w.sum(2)


def reorder(Cb, Sb, win, lam, lo=LO, hi=HI):
    """only positions lo..hi-1 change; stable, so lambda 0 returns the base order"""
    zb = zs(Sb[:, lo:hi]); comb = zs(win) if lam == float('inf') else zb + lam * zs(win)
    o = np.argsort(-comb, 1, kind='stable'); C2 = Cb.copy()
    C2[:, lo:hi] = np.take_along_axis(Cb[:, lo:hi], o, 1)
    return C2


# ---------------- val lists and base (as lw_pairhead.py / pair_counts.py) ----------------
P_ = os.path.join(OUT_DIR, 'lw_pairhead')
V = np.load(os.path.join(OUT_DIR, 'era_dump_val.npz'))
vo = np.argsort(-V['score'], 1)
fv = np.load(os.path.join(P_, 'feats_val.npz')); m_ = len(fv['qidx'])
v_q, v_g = V['qidx'][:m_], V['gold'][:m_]
v_c = np.take_along_axis(V['cands'], vo, 1)[:m_, :K]
v_kn = np.take_along_axis(V['known'], vo, 1)[:m_, :K].astype(bool)
assert (fv['qidx'] == v_q).all() and (fv['cands'] == v_c).all(), 'feats_val lists differ from the val dump'
assert all(train[q]['query_id'] in va_ids for q in v_q), 'val dump must hold only val queries'
v_base = np.take_along_axis(V['Z'] + V['L_pred'], vo, 1)[:m_, :K].astype(np.float64) + args.lw_w * zs(fv['logit'].astype(np.float64))
bo = np.argsort(-v_base, 1, kind='stable')
Cb, Sb, KNb = np.take_along_axis(v_c, bo, 1), np.take_along_axis(v_base, bo, 1), np.take_along_axis(v_kn, bo, 1)
if args.limit:
    v_q, v_g, Cb, Sb, KNb = v_q[:args.limit], v_g[:args.limit], Cb[:args.limit], Sb[:args.limit], KNb[:args.limit]
nv = len(v_q)
hit = lambda C: (C[:, :10] == v_g[:, None]).any(1)
h_base = hit(Cb)
if not args.limit and not FAKE and abs(h_base.mean() - 0.7670) > 1e-9:
    die(f'PAIR_VAL_REPRO: base R@10 {h_base.mean():.4f} is not .7670')
say(f'PAIR_VAL_REPRO OK: base (class-neutral prior + {args.lw_w} z(lwx)) R@10 {h_base.mean():.4f} on {nv} val queries')
v_std = Sb.std(1)
g_in = (Cb[:, LO:HI] == v_g[:, None]).any(1); g_pos = np.argmax(Cb[:, LO:HI] == v_g[:, None], 1)     # gold position inside the window
fold = np.random.default_rng(0).permutation(len(V['qidx'][:m_]))[:nv] % 2
BUCKETS = ['rival above by > 1 std', 'rival above within 1 std', 'rival below within 1 std', 'rival below beyond 1 std']


def bucket_of(d):                                        # d = (rival score - gold score) / std
    return np.where(d > 1, 0, np.where(d > 0, 1, np.where(d >= -1, 2, 3)))


def gold_pairs(s):
    """gold-vs-rival pairs of the window: returns (pair right, base right, bucket) flattened over queries with the gold in the window"""
    qs = np.where(g_in)[0]; pr, br, bk = [], [], []
    for i in qs:
        g = g_pos[i]
        for j in range(NW):
            if j != g:
                pr.append(s[i, g, j] > 0); br.append(g < j)
                bk.append(int(bucket_of((Sb[i, LO + j] - Sb[i, LO + g]) / (v_std[i] + 1e-9))))
    return np.array(pr), np.array(br), np.array(bk)


def acc_line(pr, br, bk):
    return (f'pair model {pr.mean():.3f} vs base {br.mean():.3f} on {len(pr)} gold-vs-rival pairs | ' +
            ' | '.join(f'{BUCKETS[b]}: {pr[bk == b].mean():.3f} (n {int((bk == b).sum())})' for b in range(4) if (bk == b).any()))


def sym_acc(pr, bk):
    """mean of the two mirrored bucket means: near = (above within 1 std, below within 1 std), far = (above > 1 std, below beyond 1 std)"""
    a = [pr[bk == b].mean() if (bk == b).any() else np.nan for b in range(4)]
    near, far = np.nanmean([a[1], a[2]]), np.nanmean([a[0], a[3]])
    return float(np.nanmean([near, far])), float(near), float(far)


def sym_line(pr, bk):
    sy, near, far = sym_acc(pr, bk)
    return (f'SYMMETRIC ACCURACY {sy:.3f} (near pair {near:.3f}, far pair {far:.3f}) | overall {pr.mean():.3f} on {len(pr)} gold-vs-rival pairs | ' +
            ' | '.join(f'{BUCKETS[b]}: {pr[bk == b].mean():.3f} (n {int((bk == b).sum())})' for b in range(4) if (bk == b).any()))


def quick_set(model, split, q, g, r, d):
    """gold-vs-rival pairs given as arrays (query, gold item, rival item, d = (rival - gold) / std), both orders -> (pair right, bucket)"""
    items = []
    for a, b, c in zip(q, g, r):
        items += [(split, a, b, c), (split, a, c, b)]
    f = score_items(model, items).reshape(-1, 2)
    return (f[:, 0] - f[:, 1]) > 0, bucket_of(np.asarray(d))


def val_window_pairs():
    qs = np.where(g_in)[0]; q, g, r, d = [], [], [], []
    for i in qs:
        for j in range(NW):
            if j != g_pos[i]:
                q.append(v_q[i]); g.append(Cb[i, LO + g_pos[i]]); r.append(Cb[i, LO + j]); d.append((Sb[i, LO + j] - Sb[i, LO + g_pos[i]]) / (v_std[i] + 1e-9))
    return np.array(q), np.array(g), np.array(r), np.array(d)


def quick_val(model):
    """gold vs each of the other 10 window items, both orders, on val queries whose gold sits at base ranks 5-15"""
    qs = np.where(g_in)[0]
    items = []
    for i in qs:
        g = Cb[i, LO + g_pos[i]]
        for j in range(NW):
            if j != g_pos[i]:
                items += [('train', v_q[i], g, Cb[i, LO + j]), ('train', v_q[i], Cb[i, LO + j], g)]
    f = score_items(model, items).reshape(-1, 2)
    s = np.zeros((nv, NW, NW), np.float32); k_ = 0
    for i in qs:
        for j in range(NW):
            if j != g_pos[i]:
                s[i, g_pos[i], j] = (f[k_, 0] - f[k_, 1]) / 2; k_ += 1
    pr, br, bk = gold_pairs(s)
    return float(pr.mean()), acc_line(pr, br, bk)


# =====================================================================================================
# Retry design (arms SC / SR): mirror-matched couples inside each query, whole-query batches, last checkpoint, symmetric accuracy
if args.stage == 'train' and V2:
    W_FINAL = os.path.join(OUT, 'weights.pt')
    if os.path.exists(W_FINAL) and not args.pairs_only:
        say(f'PAIR_TRAIN DONE (already there: {W_FINAL})'); sys.exit(0)
    if VALFT:                                            # val queries only: the same top-20 lists the val CE scores and lwx scores were made on
        cv_ = np.load(os.path.join(P_, 'ce_val_cross.npz'))
        assert (cv_['qidx'] == fv['qidx']).all() and (cv_['cands'] == fv['cands']).all() and cv_['done'].all(), 'ce_val_cross lists differ from feats_val'
        tq, tc, ts, tlw = fv['qidx'], fv['cands'].astype(np.int64), cv_['scores'].astype(np.float64), fv['logit'].astype(np.float64)
        tg = V['gold'][:m_]
        assert all(train[q]['query_id'] in va_ids for q in tq)
        args.holdout = 0
    else:
        T = np.load(os.path.join(OUT_DIR, 'train_cross_top50.npz'))
        keep = np.array([train[q]['query_id'] in tr_ids for q in T['qidx']])
        tq, tc, ts = T['qidx'][keep], T['cands'][keep], T['scores'][keep]
        o = np.argsort(-ts, 1, kind='stable'); tc = np.take_along_axis(tc, o, 1)[:, :K]; ts = np.take_along_axis(ts, o, 1)[:, :K].astype(np.float64)
        ft = np.load(os.path.join(P_, 'feats_train.npz')); n = len(ft['qidx'])
        assert (ft['qidx'] == tq[:n]).all() and (ft['cands'] == tc[:n]).all(), 'feats_train lists differ'
        tq, tc, ts = tq[:n], tc[:n], ts[:n]
        tlw = ft['logit'].astype(np.float64)
        tg = np.array([item_index[train[q]['item_id']] for q in tq])
        assert not (set(tq.tolist()) & set(V['qidx'].tolist())), 'LEAK: a val query is in the train lists'
    comb = zs(ts) + args.lw_w * zs(tlw)
    inl = (tc == tg[:, None]).any(1); gp = np.argmax(tc == tg[:, None], 1)
    qs = np.where(inl)[0]
    if args.limit:
        qs = qs[:args.limit]

    def mine(tol):
        """rows: (query row, rival position, signed margin m = (COMB(gold) - COMB(rival)) / std, couple id). Every above rival (m < 0) is
        coupled with a distinct below rival of the same query whose margin is closest to |m|; kept only if the two |margins| differ <= tol."""
        rows, cid = [], 0
        for q in qs:
            sd = comb[q].std() + 1e-9; m = (comb[q, gp[q]] - comb[q]) / sd
            ab = sorted([j for j in range(K) if j != gp[q] and m[j] < 0], key=lambda j: -m[j])          # nearest above first
            be = [j for j in range(K) if j != gp[q] and m[j] >= 0]
            for j in ab:
                if not be:
                    break
                k = min(be, key=lambda k_: abs(m[k_] + m[j]))
                if abs(m[k] + m[j]) <= tol:
                    rows += [(q, j, m[j], cid), (q, k, m[k], cid)]; cid += 1; be.remove(k)
        return np.array(rows, np.float64).reshape(-1, 4)

    tol = args.tol; allp = mine(tol)
    if len(allp) < args.min_pairs and not args.limit and not VALFT:
        say(f'PAIR_TOL: only {len(allp)} pairs at tolerance {tol} std -> redoing with tolerance 1.0 std'); tol = 1.0; allp = mine(tol)
    say(f'PAIR_TOL {tol} std: {len(allp)} pairs = {len(allp) // 2} couples from {len(np.unique(allp[:, 0]))} queries (gold in the CE top-20 list: {len(qs)} queries)')
    # The couples balance the COMB preference exactly, but not CE alone or lwx alone (checked on the real lists: gold CE-preferred in .42 of
    # the pairs, lwx-preferred in .65), and a CE-initialised encoder can read the CE preference. So keep the largest subset of couples in which
    # all three are balanced: per couple, c = (pairs where the gold is CE-preferred) - 1 and l = the same for lwx, both in {-1, 0, 1};
    # choose how many couples of each (c, l) type to keep (linear programme: max total, sum c = 0, sum l = 0), then draw them at random.
    from scipy.optimize import linprog
    zc, zl = zs(ts), zs(tlw)
    aq, aj, ac = allp[:, 0].astype(int), allp[:, 1].astype(int), allp[:, 3].astype(int)
    c_ce = (np.bincount(ac, zc[aq, gp[aq]] > zc[aq, aj]) - 1).astype(int); c_lw = (np.bincount(ac, zl[aq, gp[aq]] > zl[aq, aj]) - 1).astype(int)
    keys = [(a_, b_) for a_ in (-1, 0, 1) for b_ in (-1, 0, 1)]
    have = {k: np.where((c_ce == k[0]) & (c_lw == k[1]))[0] for k in keys}
    lp = linprog([-1] * 9, A_eq=[[k[0] for k in keys], [k[1] for k in keys]], b_eq=[0, 0], bounds=[(0, len(have[k])) for k in keys])
    if not lp.success:
        die('balance LP failed')
    r_b = np.random.default_rng(args.seed + 7); keep_c = np.zeros(len(c_ce), bool)
    for k, x in zip(keys, lp.x):
        keep_c[r_b.permutation(have[k])[:int(np.floor(x + 1e-6))]] = True
    say(f'PAIR_SUBSET: {int(keep_c.sum())} of {len(c_ce)} couples kept so that CE alone and lwx alone are balanced too | kept per (CE, lwx) type: ' +
        ', '.join(f'{k}: {int(keep_c[have[k]].sum())}/{len(have[k])}' for k in keys))
    allp = allp[keep_c[ac]]
    if len(allp) < args.min_pairs and not args.limit and not VALFT:
        say(f'PAIR_SUBSET WARNING: {len(allp)} pairs is under {args.min_pairs}')
    # hold out whole queries (never trained on)
    uq_all = np.unique(allp[:, 0]).astype(int)
    ho_q = np.random.default_rng(args.seed).permutation(uq_all)[:min(args.holdout, len(uq_all) // 5)]
    hop_n = len(ho_q)
    is_ho = np.isin(allp[:, 0].astype(int), ho_q)
    hop, trp = allp[is_ho], allp[~is_ho]
    # per-product rival cap on the training part: p99 of the rival counts; over the cap whole couples go, largest |margin| first
    prod_of = lambda a: tc[a[:, 0].astype(int), a[:, 1].astype(int)]
    cnt = np.bincount(prod_of(trp), minlength=len(cat)); nz0 = cnt[cnt > 0]; cap = int(np.ceil(np.percentile(nz0, 99)))
    cmax = {}
    for r_ in trp:
        cmax[int(r_[3])] = max(cmax.get(int(r_[3]), 0.0), abs(r_[2]))
    rows_of = {}
    for i, r_ in enumerate(trp):
        rows_of.setdefault(int(r_[3]), []).append(i)
    alive = np.ones(len(trp), bool); pr_ = prod_of(trp); dropped = 0
    for c in sorted(cmax, key=lambda c_: -cmax[c_]):
        ii = rows_of[c]
        if any(cnt[pr_[i]] > cap for i in ii):
            for i in ii:
                cnt[pr_[i]] -= 1; alive[i] = False
            dropped += 1
    trp = trp[alive]
    pq, pj, pm, pc = trp[:, 0].astype(int), trp[:, 1].astype(int), trp[:, 2], trp[:, 3].astype(int)
    hq, hj, hm = hop[:, 0].astype(int), hop[:, 1].astype(int), hop[:, 2]
    assert not (set(pq.tolist()) & set(hq.tolist())), 'a held-out query is in the training pairs'
    assert (np.bincount(pc)[np.unique(pc)] == 2).all(), 'a couple is incomplete'
    cnt = np.bincount(tc[pq, pj], minlength=len(cat)); nz = cnt[cnt > 0]
    qt = lambda a: [round(float(x), 3) for x in np.percentile(np.abs(a), [25, 50, 75])]
    stats = dict(variant=TAG, design='mirror-matched couples', tolerance_std=tol, pairs=int(len(trp)), couples=int(len(trp) // 2), queries=int(len(np.unique(pq))),
                 heldout_queries=int(len(np.unique(hq))), heldout_pairs=int(len(hop)), abs_margin_quartiles=qt(pm),
                 abs_margin_quartiles_above=qt(pm[pm < 0]), abs_margin_quartiles_below=qt(pm[pm >= 0]), cap=cap, couples_dropped_by_cap=dropped,
                 rival_count=dict(products=int(len(nz)), p50=float(np.percentile(nz, 50)), p90=float(np.percentile(nz, 90)), p99=float(np.percentile(nz, 99)), max=int(nz.max())),
                 share_rivals_that_are_train_gold=float(np.isin(tc[pq, pj], tg).mean()))
    say('PAIR_STATS ' + json.dumps(stats))
    bal = dict(comb=float((pm > 0).mean()), ce=float((zc[pq, gp[pq]] > zc[pq, pj]).mean()), lwx=float((zl[pq, gp[pq]] > zl[pq, pj]).mean()),
               mean_signed_margin=float(pm.mean()))
    say(f'PAIR_BALANCE {TAG}: share of training pairs in which the gold is the preferred item: COMB (mining ranking) {bal["comb"]:.3f} | CE alone {bal["ce"]:.3f} | '
        f'lwx alone {bal["lwx"]:.3f} | mean signed margin {bal["mean_signed_margin"]:+.3f} std (0 = the base preference says nothing about the label)')
    if not args.limit and not all(0.45 <= bal[k] <= 0.55 for k in ('comb', 'ce', 'lwx')):   # noqa
        die(f'PAIR_BALANCE outside .45-.55: {bal}')
    # ---- leak test: can "A is the gold" be guessed from the base scores alone (random A/B sides)? 5-fold AUC, folds split by query ----
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.model_selection import GroupKFold
    from sklearn.metrics import roc_auc_score
    rk = lambda z_: np.argsort(np.argsort(-z_, 1, kind='stable'), 1)
    zcomb = zs(comb); r_comb, r_ce, r_lw = rk(comb), rk(zc), rk(zl)
    side = np.random.default_rng(args.seed + 11).random(len(pq)) < 0.5        # True: the gold is A
    sg = np.where(side, 1.0, -1.0); gcol = gp[pq]
    d_ = lambda M: sg * (M[pq, gcol] - M[pq, pj])                             # A - B
    Xl = np.stack([d_(zcomb), d_(zc), d_(zl), np.abs(d_(zcomb)), np.abs(d_(zc)), np.abs(d_(zl)), d_(r_comb), d_(r_ce), d_(r_lw)], 1)
    yl = side.astype(int)

    def leak_auc(w=None):
        oof = np.zeros(len(yl))
        for tr_i, te_i in GroupKFold(5).split(Xl, yl, groups=pq):
            m_ = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, max_leaf_nodes=15, random_state=args.seed)
            m_.fit(Xl[tr_i], yl[tr_i], sample_weight=None if w is None else w[tr_i]); oof[te_i] = m_.predict_proba(Xl[te_i])[:, 1]
        return float(roc_auc_score(yl, oof, sample_weight=w)), oof

    auc0, oof = leak_auc()
    pw = np.ones(len(pq))
    if auc0 > 0.55 and not args.limit:
        p_true = np.where(yl == 1, oof, 1 - oof); pw = np.clip(0.5 / np.clip(p_true, 1e-6, 1), 0.5, 2.0); pw = pw / pw.mean()
        auc1, _ = leak_auc(pw)
        say(f'PAIR_LEAK {TAG}: the answer side can be guessed from the base scores alone with AUC {auc0:.3f} (> .55) -> pairs weighted by the clipped inverse '
            f'out-of-fold probability of their true side (0.5/p in [0.5, 2], mean 1); weighted AUC after {auc1:.3f}')
    else:
        auc1 = None
        say(f'PAIR_LEAK {TAG}: the answer side can be guessed from the base scores alone (COMB, CE, lwx differences, their sizes, rank differences; '
            f'gradient boosting, 5 folds by query) with AUC {auc0:.3f} (aim <= .55, .50 = no information) -> no pair weights')
    stats['leak_auc'] = auc0; stats['leak_auc_weighted'] = auc1
    np.savez(os.path.join(OUT, 'pairs.npz'), qidx=tq[pq], gold=tg[pq], rival=tc[pq, pj], margin=pm.astype(np.float32), couple=pc, weight=pw.astype(np.float32),
             heldout_qidx=tq[hq], heldout_gold=tg[hq], heldout_rival=tc[hq, hj], heldout_margin=hm.astype(np.float32),
             rival_items=np.where(cnt > 0)[0], rival_counts=nz)
    if args.pairs_only:
        say(f'PAIR_PAIRS_ONLY DONE {TAG}'); sys.exit(0)

    # ---- whole-query batches: all pairs of a query in one optimizer step, a query never in two steps of an epoch ----
    epochs = int(args.epochs or {'SC': 3, 'SR': 5, 'SCV': 3}[TAG])
    by_q = {}
    for i, q in enumerate(pq):
        by_q.setdefault(int(q), []).append(i)
    qkeys = np.array(sorted(by_q))

    def epoch_batches(ep):
        r_ = np.random.default_rng(args.seed * 1000 + ep); out, cur = [], []
        for q in r_.permutation(qkeys):
            if cur and len(cur) + len(by_q[int(q)]) > args.bs:
                out.append(np.array(cur)); cur = []
            cur += by_q[int(q)]
        if cur:
            out.append(np.array(cur))
        return out, r_.random(len(pq)) < 0.5             # gold on side A or B, drawn per pair, seeded

    plan = [epoch_batches(ep) for ep in range(epochs)]
    sched_b = [(ep, b) for ep in range(epochs) for b in plan[ep][0]]
    total = len(sched_b); ep_end = np.cumsum([len(plan[ep][0]) for ep in range(epochs)]).tolist()
    cks = sorted(set(ep_end))                           # quick metrics + checkpoint after every epoch
    for ep in range(epochs):                             # design check: a query sits in exactly one step per epoch
        owner = {}
        for bi, b in enumerate(plan[ep][0]):
            for q in set(pq[b].tolist()):
                assert owner.setdefault(q, bi) == bi, 'a query is split over two steps'
        assert len(owner) == len(qkeys)
    vq_, vg_, vr_, vd_ = val_window_pairs()
    hd_ = -hm                                            # d = (rival - gold) / std
    query_tokens('train', np.concatenate([tq[pq], tq[hq], vq_])); prod_tokens(np.concatenate([tg[pq], tc[pq, pj], tg[hq], tc[hq, hj], vg_, vr_]))
    model = new_model(args.init, pretrained=(TAG == 'SR'))
    if not VALFT:                                        # SCV continues the trained pair model (args.init = pair_SC/weights.pt), head kept
        nn.init.normal_(model.ranking_head.weight, std=0.02); nn.init.zeros_(model.ranking_head.bias)
    opt = torch.optim.AdamW([{'params': model.encoder.parameters(), 'lr': args.lr}, {'params': model.ranking_head.parameters(), 'lr': args.head_lr}],
                            weight_decay=args.wd)
    wu = max(1, int(total * args.warmup))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s_: (s_ + 1) / wu if s_ < wu else max(0.0, (total - s_) / max(1, total - wu)))
    step, hist, loss_acc = 0, [], []
    LAST = os.path.join(OUT, 'last.pt')
    if os.path.exists(LAST):
        ck = torch.load(LAST, map_location='cpu', weights_only=False)
        if ck['total'] == total and ck['pairs'] == len(trp):
            model.load_state_dict(ck['model']); opt.load_state_dict(ck['opt']); sched.load_state_dict(ck['sched']); step, hist = ck['step'], ck['hist']
            say(f'PAIR resume at step {step}/{total}')
    say(f'PAIR train {TAG}: init {"raw " + args.backbone + " (MLM only)" if TAG == "SR" else args.init}, {len(trp)} pairs from {len(qkeys)} queries, '
        f'{epochs} epoch(s) = {total} steps of whole queries (mean {len(trp) * epochs / total:.1f} pairs per step), checkpoints at {cks}, lr {args.lr} (head {args.head_lr}), warmup {wu}')

    def measure(label):
        if VALFT:                                        # val is being trained on and nothing is held out: no honest check exists
            say(f'PAIR_QUICK {TAG} {label} (no check: the val queries are the training data)')
            return dict(val_sym=float('nan'), val_acc=float('nan'), heldout_sym=float('nan'), heldout_acc=float('nan'))
        pv, bv = quick_set(model, 'train', vq_, vg_, vr_, vd_)
        ph, bh = quick_set(model, 'train', tq[hq], tg[hq], tc[hq, hj], hd_)
        say(f'PAIR_QUICK {TAG} {label} VAL window pairs: {sym_line(pv, bv)}')
        say(f'PAIR_QUICK {TAG} {label} TRAIN-HELDOUT couples: {sym_line(ph, bh)}')
        return dict(val_sym=sym_acc(pv, bv)[0], val_acc=float(pv.mean()), heldout_sym=sym_acc(ph, bh)[0], heldout_acc=float(ph.mean()))

    if step == 0:
        measure('step 0 (before training)')
    t0 = time.time(); s_start = step; seen = 0
    while step < total:
        ep, idx = sched_b[step]; flip = plan[ep][1]; model.train()
        seqs = [build('train', tq[pq[i]], tc[pq[i], pj[i]], tg[pq[i]]) if flip[i] else build('train', tq[pq[i]], tg[pq[i]], tc[pq[i], pj[i]]) for i in idx]
        y = torch.tensor([0.0 if flip[i] else 1.0 for i in idx], device=dev)
        ids, mask = collate(seqs)
        with torch.autocast(dev, dtype=torch.bfloat16, enabled=dev == 'cuda'):
            lo_ = model(ids, mask)
        wt = torch.tensor(pw[idx], device=dev, dtype=torch.float32)
        loss = (F.binary_cross_entropy_with_logits(lo_.float(), y, reduction='none') * wt).sum() / wt.sum()
        opt.zero_grad(set_to_none=True); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sched.step()
        step += 1; seen += len(idx); loss_acc.append(loss.item())
        if step % 100 == 0:
            el = time.time() - t0
            say(f'  step {step}/{total} loss {np.mean(loss_acc[-100:]):.4f} | {seen / el:.0f} pairs/s, ETA {(total - step) * el / (step - s_start) / 60:.0f} min')
        if step in cks:
            tl = float(np.mean(loss_acc)) if loss_acc else float('nan'); loss_acc = []
            lab = f'step {step} ({"epoch " + str(ep_end.index(step) + 1) + " end" if step in ep_end else "50%"}), mean train loss since last checkpoint {tl:.4f},'
            hist.append(dict(step=step, epoch=ep_end.index(step) + 1, train_loss=tl, **measure(lab)))
            torch.save(model.state_dict(), os.path.join(OUT, f'ck_{step}.pt'))
            torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(), step=step, hist=hist, total=total, pairs=len(trp)), LAST + '.tmp')
            os.replace(LAST + '.tmp', LAST)
    best = hist[-1] if VALFT else max(hist, key=lambda h: h['heldout_sym'])     # chosen on TRAIN-HELDOUT only; val is never used to choose (first maximum on ties)
    say(f'PAIR_CKPT {TAG}: ' + ' | '.join(f'epoch {h["epoch"]} loss {h["train_loss"]:.4f} train-heldout symmetric {h["heldout_sym"]:.3f} val symmetric {h["val_sym"]:.3f}' for h in hist) +
        f' -> using epoch {best["epoch"]} (best train-heldout symmetric accuracy; val not used for the choice)')
    os.replace(os.path.join(OUT, f'ck_{best["step"]}.pt'), W_FINAL)
    for h in hist:
        f_ = os.path.join(OUT, f'ck_{h["step"]}.pt')
        if os.path.exists(f_):
            os.remove(f_)
    os.remove(LAST)
    tok.save_pretrained(OUT)
    json.dump(dict(args=vars(args), git=git, seed=args.seed, pair_stats=stats, pair_balance=bal, checkpoints=hist, used=best, epochs=epochs, steps=total,
                   init=('raw ' + args.backbone) if TAG == 'SR' else args.init, head='kept from the init pair model' if VALFT else 're-initialised (normal 0.02)', trained_on='val queries only (further training of the SC pair model)' if VALFT else 'split-train queries', torch=torch.__version__,
                   batching='whole queries per step, a query once per epoch'), open(os.path.join(OUT, 'manifest.json'), 'w'), indent=1, default=str)
    say(f'PAIR_TRAIN DONE {TAG} {time.strftime("%H:%M:%S")}')
    sys.exit(0)

# =====================================================================================================
if args.stage == 'train':
    W_FINAL = os.path.join(OUT, 'weights.pt')
    if os.path.exists(W_FINAL):
        say(f'PAIR_TRAIN DONE (already there: {W_FINAL})'); sys.exit(0)
    # ---- lists ----
    T = np.load(os.path.join(OUT_DIR, 'train_cross_top50.npz'))
    keep = np.array([train[q]['query_id'] in tr_ids for q in T['qidx']])
    tq, tc, ts = T['qidx'][keep], T['cands'][keep], T['scores'][keep]
    o = np.argsort(-ts, 1, kind='stable'); tc = np.take_along_axis(tc, o, 1)[:, :K]; ts = np.take_along_axis(ts, o, 1)[:, :K].astype(np.float64)
    ft = np.load(os.path.join(P_, 'feats_train.npz')); n = len(ft['qidx'])
    assert (ft['qidx'] == tq[:n]).all() and (ft['cands'] == tc[:n]).all(), 'feats_train lists differ'
    tq, tc, ts = tq[:n], tc[:n], ts[:n]
    tg = np.array([item_index[train[q]['item_id']] for q in tq])
    assert not (set(tq.tolist()) & set(V['qidx'].tolist())), 'LEAK: a val query is in the train lists'
    comb = zs(ts) + args.lw_w * zs(ft['logit'].astype(np.float64))
    inl = (tc == tg[:, None]).any(1); gp = np.argmax(tc == tg[:, None], 1)
    qs = np.where(inl)[0]
    if args.limit:
        qs = qs[:args.limit]
    # ---- pairs: rows (query row, rival position, margin in std, kind 0 above / 1 below within 1 std / 2 below beyond) ----
    rng = np.random.default_rng(args.seed)
    cand, spare = [], {}
    for q in qs:
        order = np.argsort(-comb[q], kind='stable'); gi = int(np.where(order == gp[q])[0][0]); sd = comb[q].std() + 1e-9
        mg = lambda j: (comb[q, j] - comb[q, gp[q]]) / sd
        above = [int(j) for j in order[:gi][::-1]]; below = [int(j) for j in order[gi + 1:]]        # nearest to the gold first
        kind = lambda j: 0 if mg(j) > 0 else (1 if mg(j) >= -1 else 2)
        if TAG == 'U':
            take = above[:10]; rest = []
        elif TAG == 'C':
            take = above[:10] + [j for j in below if mg(j) >= -1][:10]; rest = []
        else:
            pref = above + below; take, rest = pref[:10], pref[10:]
        cand += [(q, j, mg(j), kind(j)) for j in take]
        spare[q] = [(q, j, mg(j), kind(j)) for j in rest]
    cand = np.array(cand, np.float64)
    prod = tc[cand[:, 0].astype(int), cand[:, 1].astype(int)]
    cnt0 = np.bincount(prod, minlength=len(cat)); nz0 = cnt0[cnt0 > 0]
    cap = int(np.ceil(np.percentile(nz0, 99)))
    # over the cap: keep that product's pairs with the smallest |margin| (ties by seed)
    tie = rng.random(len(cand)); order = np.lexsort((tie, np.abs(cand[:, 2]), prod))
    rank_in_prod = np.empty(len(cand), np.int64); sp_ = prod[order]
    start = np.r_[0, np.where(sp_[1:] != sp_[:-1])[0] + 1]; rank_in_prod[order] = np.arange(len(cand)) - np.repeat(start, np.diff(np.r_[start, len(cand)]))
    keepm = rank_in_prod < cap
    dropped = int((~keepm).sum()); kept = [tuple(r) for r in cand[keepm]]; moved = lost = 0
    if TAG == 'B':                                       # refill freed slots with the next-nearest rank of the same query
        cnt = np.bincount(prod[keepm], minlength=len(cat))
        for q in rng.permutation(np.unique(cand[~keepm, 0]).astype(int)):
            need_n = int(((cand[:, 0] == q) & ~keepm).sum())
            for r in spare[q]:
                if need_n == 0:
                    break
                if cnt[tc[q, r[1]]] < cap:
                    cnt[tc[q, r[1]]] += 1; kept.append(r); moved += 1; need_n -= 1
            lost += need_n
    pairs = np.array(kept, np.float64)
    pq, pj, pm, pk = pairs[:, 0].astype(int), pairs[:, 1].astype(int), pairs[:, 2], pairs[:, 3].astype(int)
    cnt = np.bincount(tc[pq, pj], minlength=len(cat)); nz = cnt[cnt > 0]
    stats = dict(variant=TAG, pairs=int(len(pairs)), queries_with_gold_in_list=int(len(qs)), queries_contributing=int(len(np.unique(pq))),
                 share_above=float((pk == 0).mean()), share_below_within_1std=float((pk == 1).mean()), share_below_beyond_1std=float((pk == 2).mean()),
                 cap=cap, pairs_over_cap=dropped, refilled_from_next_rank=moved, slots_lost=lost if TAG == 'B' else dropped,
                 rival_count_uncapped=dict(p50=float(np.percentile(nz0, 50)), p90=float(np.percentile(nz0, 90)), p99=float(np.percentile(nz0, 99)), max=int(nz0.max())),
                 rival_count_final=dict(products=int(len(nz)), p50=float(np.percentile(nz, 50)), p90=float(np.percentile(nz, 90)), p99=float(np.percentile(nz, 99)), max=int(nz.max())),
                 share_rivals_that_are_train_gold=float(np.isin(tc[pq, pj], tg).mean()))
    say('PAIR_STATS ' + json.dumps(stats))
    np.savez(os.path.join(OUT, 'pairs.npz'), qidx=tq[pq], gold=tg[pq], rival=tc[pq, pj], margin=pm.astype(np.float32), kind=pk,
             rival_items=np.where(cnt > 0)[0], rival_counts=nz)
    query_tokens('train', tq[pq]); prod_tokens(np.concatenate([tg[pq], tc[pq, pj]]))
    plen = np.array([len(_qtok[('train', int(q))]) + len(_ptok[int(g)]) + len(_ptok[int(r)]) + 2 * len(MARK['A']) + 3
                     for q, g, r in zip(tq[pq], tg[pq], tc[pq, pj])])
    say(f'PAIR input length (tokens): median {int(np.median(plen))} p90 {int(np.percentile(plen, 90))} max {plen.max()} | '
        f'queries whose reviews were cut to the {args.rev_budget}-token budget: '
        f'{np.mean([sum(len(tok(r["text"].strip(), add_special_tokens=False)["input_ids"]) for r in train[q]["reviews"]) > args.rev_budget for q in np.unique(tq[pq])[:500]]):.3f} (first 500)')

    # ---- training ----
    epochs = args.epochs or {'C': 2, 'B': 1, 'U': 3}[TAG]
    spe = int(np.ceil(len(pairs) / args.bs)); total = int(round(spe * epochs))
    cks = sorted(set(max(1, int(round(total * f))) for f in (0.25, 0.5, 0.75, 1.0)))
    model = new_model(args.init)
    nn.init.normal_(model.ranking_head.weight, std=0.02); nn.init.zeros_(model.ranking_head.bias)   # new question (A vs B), new head
    opt = torch.optim.AdamW([{'params': model.encoder.parameters(), 'lr': args.lr}, {'params': model.ranking_head.parameters(), 'lr': args.head_lr}],
                            weight_decay=args.wd)
    wu = max(1, int(total * args.warmup))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / wu if s < wu else max(0.0, (total - s) / max(1, total - wu)))
    step, hist, loss_acc = 0, [], []
    LAST = os.path.join(OUT, 'last.pt')
    if os.path.exists(LAST):
        ck = torch.load(LAST, map_location='cpu', weights_only=False)
        if ck['total'] == total and ck['pairs'] == len(pairs):
            model.load_state_dict(ck['model']); opt.load_state_dict(ck['opt']); sched.load_state_dict(ck['sched']); step, hist = ck['step'], ck['hist']
            say(f'PAIR resume at step {step}/{total}')
    say(f'PAIR train {TAG}: {len(pairs)} pairs, batch {args.bs}, {epochs} epochs = {total} steps, checkpoints at {cks}, lr {args.lr} (head {args.head_lr}), warmup {wu}')
    if step == 0:
        a0, l0 = quick_val(model); say(f'PAIR_QUICK step 0 (before training): {l0}')

    def batches(ep):
        r_ = np.random.default_rng(args.seed * 1000 + ep)
        perm = r_.permutation(len(pairs)); flip = r_.random(len(pairs)) < 0.5            # gold on side A or B, re-drawn each epoch
        out = []
        for s in range(0, len(perm), args.bs * 50):                                      # sort by length inside chunks of 50 batches
            ch = perm[s:s + args.bs * 50]; ch = ch[np.argsort(plen[ch], kind='stable')]
            out += [ch[b:b + args.bs] for b in range(0, len(ch), args.bs)]
        return [out[i] for i in r_.permutation(len(out))], flip

    t0 = time.time(); s_start = step
    ep = step // spe
    while step < total:
        bl, flip = batches(ep)
        for bi in range(step - ep * spe, len(bl)):
            if step >= total:
                break
            idx = bl[bi]; model.train()
            seqs = [build('train', tq[pq[i]], tc[pq[i], pj[i]], tg[pq[i]]) if flip[i] else build('train', tq[pq[i]], tg[pq[i]], tc[pq[i], pj[i]]) for i in idx]
            y = torch.tensor([0.0 if flip[i] else 1.0 for i in idx], device=dev)
            ids, mask = collate(seqs)
            with torch.autocast(dev, dtype=torch.bfloat16, enabled=dev == 'cuda'):
                lo_ = model(ids, mask)
            loss = F.binary_cross_entropy_with_logits(lo_.float(), y)
            opt.zero_grad(set_to_none=True); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sched.step()
            step += 1; loss_acc.append(loss.item())
            if step % 100 == 0:
                el = time.time() - t0
                say(f'  step {step}/{total} loss {np.mean(loss_acc[-100:]):.4f} | {(step - s_start) * args.bs / el:.0f} pairs/s, ETA {(total - step) * el / (step - s_start) / 60:.0f} min')
            if step in cks:
                acc, line = quick_val(model)
                pct = int(round(100 * step / total)); tl = float(np.mean(loss_acc)) if loss_acc else float('nan'); loss_acc = []
                hist.append(dict(step=step, pct=pct, train_loss=tl, quick_acc=acc))
                say(f'PAIR_QUICK {TAG} step {step} ({pct}%): mean train loss since last checkpoint {tl:.4f} | {line}')
                torch.save(model.state_dict(), os.path.join(OUT, f'ck_{step}.pt'))
                torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(), step=step, hist=hist, total=total, pairs=len(pairs)), LAST + '.tmp')
                os.replace(LAST + '.tmp', LAST)
        ep += 1
    best = max(hist, key=lambda h: h['quick_acc'])
    falling = len(hist) > 1 and hist[-1]['train_loss'] < hist[0]['train_loss'] and hist[-1]['quick_acc'] <= max(h['quick_acc'] for h in hist[:-1])
    say(f'PAIR_CKPT {TAG}: ' + ' | '.join(f'{h["pct"]}% loss {h["train_loss"]:.4f} quick-val acc {h["quick_acc"]:.4f}' for h in hist) +
        f' -> using the {best["pct"]}% checkpoint' + (' | MEMORISATION SIGN: train loss fell while quick-val accuracy did not improve at the end' if falling else ''))
    os.replace(os.path.join(OUT, f'ck_{best["step"]}.pt'), W_FINAL)
    for h in hist:
        f_ = os.path.join(OUT, f'ck_{h["step"]}.pt')
        if os.path.exists(f_):
            os.remove(f_)
    os.remove(LAST)
    tok.save_pretrained(OUT)
    json.dump(dict(args=vars(args), git=git, seed=args.seed, pair_stats=stats, checkpoints=hist, used=best, epochs=epochs, steps=total,
                   init=args.init, head='re-initialised (normal 0.02)', torch=torch.__version__), open(os.path.join(OUT, 'manifest.json'), 'w'), indent=1, default=str)
    say(f'PAIR_TRAIN DONE {TAG} {time.strftime("%H:%M:%S")}')
    sys.exit(0)

# =====================================================================================================
W_FINAL = os.path.join(OUT, 'weights.pt')
if not os.path.exists(W_FINAL):
    die(f'no {W_FINAL}: train first')
model = new_model(W_FINAL)

if args.stage == 'val':
    Fm = round_robin(model, 'train', v_q, Cb[:, LO:HI], f'val round robin {TAG}', os.path.join(OUT, 'val_pairs.partial.npz'))
    s, win = win_sum(Fm)
    np.savez(os.path.join(OUT, 'val_pair_scores.npz'), qidx=v_q, window_items=Cb[:, LO:HI], F=Fm, win_sum=win.astype(np.float32), gold=v_g,
             base_items=Cb, base_scores=Sb.astype(np.float32))
    res = {l: hit(reorder(Cb, Sb, win, l)) for l in LAMS}
    cv = np.zeros(nv, bool); picks = []
    for f in (0, 1):
        bl = max(LAMS, key=lambda l: res[l][fold != f].mean()); picks.append(bl); cv[fold == f] = res[bl][fold == f]
    fit = max(LAMS, key=lambda l: res[l].mean())         # first maximum = smallest lambda; 0 when nothing beats the base
    C_fit = reorder(Cb, Sb, win, fit)
    share = lambda C: np.take_along_axis(KNb, np.array([[np.where(Cb[i] == c)[0][0] for c in C[i, :10]] for i in range(nv)]), 1).mean()
    pr, br, bk = gold_pairs(s)
    dis = pr != br; net = int((pr & ~br).sum() - (~pr & br).sum())
    # sub-window 8-13 from the same scores
    lo2, hi2 = 7 - LO, 13 - LO
    s2, w2 = win_sum(Fm[:, lo2:hi2, lo2:hi2])
    res2 = {l: hit(reorder(Cb, Sb, w2, l, 7, 13)) for l in LAMS}; cv2 = np.zeros(nv, bool)
    for f in (0, 1):
        bl = max(LAMS, key=lambda l: res2[l][fold != f].mean()); cv2[fold == f] = res2[bl][fold == f]
    # memorisation: rival count in training vs mean pair score on val
    pz = np.load(os.path.join(OUT, 'pairs.npz')); cdict = dict(zip(pz['rival_items'].tolist(), pz['rival_counts'].tolist()))
    items = Cb[:, LO:HI].ravel(); ms = s.sum(2).ravel() / (NW - 1)
    uq, inv = np.unique(items, return_inverse=True); mean_s = np.bincount(inv, ms) / np.bincount(inv)
    cnts = np.array([cdict.get(int(i), 0) for i in uq])
    corr = float(np.corrcoef(cnts, mean_s)[0, 1]) if cnts.std() > 0 else float('nan')
    say(f'PAIR_VAL {TAG}: R@10 by lambda (in-sample, base {h_base.mean():.4f}): ' + ' '.join(f'{lam_name(l)}:{res[l].mean():.4f}' for l in LAMS) +
        f' | CV2 {cv.mean():.4f} ({(cv.mean() - h_base.mean()) * 100:+.2f}pt) lambda per fold {[lam_name(l) for l in picks]} won {int((cv & ~h_base).sum())} lost {int((h_base & ~cv).sum())} '
        f'| lambda fitted on all val: {lam_name(fit)} -> {res[fit].mean():.4f}')
    say(f'PAIR_VAL {TAG} pairs: gold in the window for {int(g_in.sum())} queries, {len(pr)} gold-vs-rival pairs | pair model and base disagree on {int(dis.sum())} '
        f'({dis.mean():.3f}), pair model right in {pr[dis].mean() if dis.any() else float("nan"):.3f} of those | NET FLIPS {net:+d} '
        f'(pair right & base wrong {int((pr & ~br).sum())}, pair wrong & base right {int((~pr & br).sum())})')
    say(f'PAIR_VAL {TAG} accuracy: {acc_line(pr, br, bk)}')
    say(f'PAIR_VAL {TAG} symmetric: {sym_line(pr, bk)}')
    say(f'PAIR_VAL {TAG} base accuracy per bucket: ' + ' | '.join(f'{BUCKETS[b]}: {br[bk == b].mean():.3f}' for b in range(4) if (bk == b).any()))
    say(f'PAIR_VAL {TAG} train-product share of the top-10: before {share(Cb):.3f} after (fitted lambda) {share(C_fit):.3f} | R@1 unchanged by design (ranks 1-4 fixed)')
    say(f'PAIR_VAL {TAG} sub-window 8-13 (report only): in-sample ' + ' '.join(f'{lam_name(l)}:{res2[l].mean():.4f}' for l in LAMS) + f' | CV2 {cv2.mean():.4f} ({(cv2.mean() - h_base.mean()) * 100:+.2f}pt)')
    say(f'PAIR_VAL {TAG} memorisation: correlation between a product\'s rival count in training and its mean pair score on val {corr:+.3f} over {len(uq)} products '
        f'({int((cnts > 0).sum())} of them were training rivals)')
    json.dump(dict(tag=TAG, net_flips=net, fit_lam=lam_name(fit), cv2=float(cv.mean()), base=float(h_base.mean()), in_sample={lam_name(l): float(res[l].mean()) for l in LAMS},
                   won=int((cv & ~h_base).sum()), lost=int((h_base & ~cv).sum()), disagree=int(dis.sum()), pair_right_share=float(pr[dis].mean()) if dis.any() else None,
                   pair_acc=float(pr.mean()), base_acc=float(br.mean()), corr_count_score=corr, sym_acc=sym_acc(pr, bk)[0]), open(os.path.join(OUT, 'val_summary.json'), 'w'), indent=1)
    say(f'PAIR_VAL DONE {TAG} {time.strftime("%H:%M:%S")}')
    sys.exit(0)

# ---------------- test ----------------
summ = json.load(open(os.path.join(OUT, 'val_summary.json')))
D = np.load(args.test_dump); S = np.load(args.test_lw)
assert all(str(x) == 'test' for x in D['split']) and (D['qidx'] == S['qidx']).all()
o = np.argsort(-D['score'], 1)
Ct = np.take_along_axis(D['cands'], o, 1)[:, :K]; Pt = np.take_along_axis(D['score'], o, 1)[:, :K].astype(np.float64)
KNt = np.take_along_axis(D['known'], o, 1)[:, :K].astype(bool)
assert (Ct == S['cands'][:, :K]).all(), 'the lwx test scores were made from a different ranking'
t_base = Pt + args.lw_w * zs(S['listwise'].astype(np.float64)[:, :K])
bo = np.argsort(-t_base, 1, kind='stable')
Ctb, Stb, KNtb = np.take_along_axis(Ct, bo, 1), np.take_along_axis(t_base, bo, 1), np.take_along_axis(KNt, bo, 1)
tqi = D['qidx']
ids = [c['item_id'] for c in cat]


def write(path, C):
    with open(path, 'w', newline='') as f:
        w = csv.writer(f); w.writerow(['query_id'] + [f'item_id_{k}' for k in range(1, 11)])
        for qi, row in zip(tqi, C[:, :10]):
            assert len(set(row.tolist())) == 10
            w.writerow([test[qi]['query_id']] + [ids[k] for k in row])


f0 = os.path.join(OUT, 'submission_lambda0_check.csv'); write(f0, Ctb)
if not FAKE:
    if not os.path.exists(args.test_base):
        die(f'PAIR_TEST_REPRO: base file {args.test_base} is missing')
    if open(f0).read() != open(args.test_base).read():
        die(f'PAIR_TEST_REPRO DIFF: lambda 0 output differs from {args.test_base}')
    say(f'PAIR_TEST_REPRO OK: lambda 0 output is identical to {args.test_base} (Kaggle .84751)')
if args.limit:
    tqi, Ctb, Stb, KNtb = tqi[:args.limit], Ctb[:args.limit], Stb[:args.limit], KNtb[:args.limit]
Fm = round_robin(model, 'test', tqi, Ctb[:, LO:HI], f'test round robin {TAG}', os.path.join(OUT, 'test_pairs.partial.npz'))
s, win = win_sum(Fm)
np.savez(os.path.join(OUT, 'test_pair_scores.npz'), qidx=tqi, window_items=Ctb[:, LO:HI], F=Fm, win_sum=win.astype(np.float32))
fit = float('inf') if summ['fit_lam'] == 'pair-only' else float(summ['fit_lam'])
if fit == 0:
    todo = [('l025', 0.25), ('l05', 0.5)]
elif fit == float('inf'):
    todo = [('fit', fit), ('half', 2.0)]                 # half of "pair only" = the largest finite weight of the grid
else:
    todo = [('fit', fit), ('half', fit / 2)]
for name, lam in todo:
    C2 = reorder(Ctb, Stb, win, lam)
    out = os.path.join(OUT_DIR, f'submission_pair{TAG}{args.suffix}_cutB_lwx_{name}.csv'); write(out, C2)
    kn2 = np.array([[KNtb[i, np.where(Ctb[i] == c)[0][0]] for c in C2[i, :10]] for i in range(len(C2))])
    say(f'PAIR_TEST {TAG} {name} (lambda {lam_name(lam)}; lambda fitted on val = {summ["fit_lam"]}): top-10 set changed in '
        f'{np.mean([set(a) != set(b) for a, b in zip(C2[:, :10].tolist(), Ctb[:, :10].tolist())]):.3f} of the queries, top-10 order changed in '
        f'{np.mean((C2[:, :10] != Ctb[:, :10]).any(1)):.3f} | train products in the top-10 {kn2.mean():.3f} (before {KNtb[:, :10].mean():.3f}) | wrote {out}')
os.remove(os.path.join(OUT, 'test_pairs.partial.npz')) if os.path.exists(os.path.join(OUT, 'test_pairs.partial.npz')) else None
say(f'PAIR_TEST DONE {TAG} {time.strftime("%H:%M:%S")}')
