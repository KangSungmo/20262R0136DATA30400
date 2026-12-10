"""Is the train-side cross-encoder (CE) signal contaminated, and does a clean training set help the heads?
The CE (Alex's ModernBERT pair-loss ckpt, epoch 2) was trained on the 18k split-train queries with their golds, so its
train pair vectors are "seen" ones (train CE R@10 .854 vs val .70). Heads trained on them (moe_train.py) may learn the
"seen pair" signature instead of relevance. Val (2k) was never seen by the CE -> clean, but small.

Part A  diagnostics (no training of heads):
  A1 gold CE score / margin to the place-10 negative, train vs val
  A2 domain classifier (logistic regression, 5-fold AUC): can a linear probe tell a TRAIN gold vector from a VAL gold
     vector? Control: the same probe on the place-10 negative vectors (never trained as positives). Gold AUC >> neg AUC
     = the gold vectors carry a "seen by the CE" signature (feature contamination, not just a lower error rate).
     A2b: same, but train golds restricted to CE rank 11-30 (as hard as val's boundary cases).
Part B  K-fold cross-fitting on val (every val query is scored by heads that never saw it, OOF):
  T    train 18k only (the old setup, re-evaluated with the same OOF folds = baseline)
  Tk   train only, but the boundary is raised to place k' where train CE R@k' ~ val CE R@10 (Alex's "harder problem")
  V    val folds only (clean, ~1.6k queries per fold)
  TV   train + val folds, val rows oversampled x --val_rep
  Every config: E1 (linear head, boundary loss) and E2 (+ residual MLP). Fixed epochs (no per-fold early stop);
  OOF R@10 printed for every epoch; paired wins/losses vs E0 and a bootstrap 95% CI on the difference.
  OOF scores -> v2_outputs/val_cv_<cfg>_<exp>_ep<k>.npz (fuse.py --cross input).
  python moe_valcv.py --train ../v2_outputs/train_cross_top50.npz --val ../v2_outputs/val_cross_vec.npz
"""
import argparse, json, os, time
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from common import load_all, OUT_DIR, set_seed, save_manifest

p = argparse.ArgumentParser()
p.add_argument('--train', default=os.path.join(OUT_DIR, 'train_cross_top50.npz'))
p.add_argument('--val', default=os.path.join(OUT_DIR, 'val_cross_vec.npz'))
p.add_argument('--ckpt', default=os.path.join(OUT_DIR, 'cross_epoch02_weights.pt'))
p.add_argument('--cfgs', nargs='*', default=['T', 'Tk', 'V', 'TV'])
p.add_argument('--exps', nargs='*', default=['E1', 'E2'])
p.add_argument('--folds', type=int, default=5)
p.add_argument('--epochs', type=int, default=4, help='train-containing configs (T, Tk, TV)')
p.add_argument('--epochs_v', type=int, default=12, help='val-only config (V, ~10x fewer rows per epoch)')
p.add_argument('--val_rep', type=int, default=5, help='TV: each val row is repeated this many times per epoch')
p.add_argument('--bs', type=int, default=128)
p.add_argument('--lr', type=float, default=1e-3)
p.add_argument('--lr_head', type=float, default=1e-4)
p.add_argument('--hidden', type=int, default=256)
p.add_argument('--dropout', type=float, default=0.1)
p.add_argument('--margin', type=float, default=1.0)
p.add_argument('--aux', type=float, default=0.1)
p.add_argument('--n_probe', type=int, default=2000, help='A2: train golds sampled for the domain probe')
p.add_argument('--skip_b', type=int, default=0, help='1: diagnostics only')
p.add_argument('--tag', default='valcv')
args = p.parse_args()
set_seed(42)
dev = 'cuda' if torch.cuda.is_available() else 'cpu'
run_dir = os.path.join(OUT_DIR, args.tag)
os.makedirs(run_dir, exist_ok=True)
log = open(os.path.join(run_dir, 'valcv.log'), 'a')


def say(*a):
    s = ' '.join(str(x) for x in a)
    print(s, flush=True)
    log.write(s + '\n'); log.flush()


cat, train, test = load_all()
item_index = {c['item_id']: i for i, c in enumerate(cat)}


def load(path):
    z = np.load(path)
    V = np.load(path.replace('.npz', '') + '_vecs.npy', mmap_mode='r')
    assert z['done'].all(), (path, 'not every pair scored')
    qi = z['qidx'].astype(np.int64)
    gold = np.array([item_index[train[i]['item_id']] for i in qi])
    y = z['cands'] == gold[:, None]
    return dict(qidx=qi, s=z['scores'].astype(np.float32), V=np.asarray(V), y=y, cands=z['cands'])


tr, va = load(args.train), load(args.val)
assert not set(tr['qidx'].tolist()) & set(va['qidx'].tolist()), 'train and val queries overlap'


def rank_of_gold(S, y):  # 0-based rank of the gold inside the list; list length if absent
    gs = np.where(y.any(1), np.where(y, S, -np.inf).max(1), np.inf)
    r = (S > gs[:, None]).sum(1)
    return np.where(y.any(1), r, S.shape[1])


def recall_at(S, y, k=10):
    return rank_of_gold(S, y) < k


def place_k_neg(S, y, k=10):  # index of the negative holding place k (k-th highest negative)
    neg = np.where(y, -np.inf, S)
    return np.argsort(-neg, 1)[:, k - 1]


# ------------------------------------------------------------------ Part A
say(f'==== Part A: contamination diagnostics | train {len(tr["s"])}x{tr["s"].shape[1]}  val {len(va["s"])}x{va["s"].shape[1]}')
for name, d in (('train', tr), ('val', va)):
    has = d['y'].any(1)
    r = rank_of_gold(d['s'], d['y'])
    sg = np.where(d['y'], d['s'], -np.inf).max(1)[has]
    i10 = place_k_neg(d['s'], d['y'], 10)
    s10 = d['s'][np.arange(len(r)), i10][has]
    m = sg - s10
    rk = {k: float(np.mean(r[has] < k)) for k in (1, 3, 5, 10, 20, 30)}
    say(f'[A1 {name}] gold in list {has.mean():.4f} | R@k given gold in list {json.dumps({k: round(v, 4) for k, v in rk.items()})}')
    say(f'[A1 {name}] gold CE score q10/50/90 {np.percentile(sg, [10, 50, 90]).round(2).tolist()} | '
        f'place-10 neg q10/50/90 {np.percentile(s10, [10, 50, 90]).round(2).tolist()} | '
        f'margin gold-place10 q10/50/90 {np.percentile(m, [10, 50, 90]).round(2).tolist()}')
val_r10 = float(recall_at(va['s'], va['y']).mean())
tr_has = tr['y'].any(1)
tr_r = rank_of_gold(tr['s'], tr['y'])
k_match = next(k for k in range(1, tr['s'].shape[1]) if np.mean(tr_r < k) >= val_r10)
say(f'[A1] boundary matching: train CE R@{k_match} = {np.mean(tr_r < k_match):.4f} ~ val CE R@10 = {val_r10:.4f} '
    f'-> Tk uses place {k_match}; train queries teaching that boundary (gold rank {k_match + 1}-{k_match + 20}): '
    f'{np.mean((tr_r >= k_match) & (tr_r < k_match + 20)):.4f} vs val 11-30 {np.mean((rank_of_gold(va["s"], va["y"]) >= 10) & (rank_of_gold(va["s"], va["y"]) < 30)):.4f}')

try:
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import cross_val_score
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import make_pipeline
    rng = np.random.default_rng(0)

    def vecs(d, rows, kind):
        if kind == 'gold':
            j = np.argmax(d['y'][rows], 1)
        else:
            j = place_k_neg(d['s'][rows], d['y'][rows], 10)
        return d['V'][rows, j].astype(np.float32)

    def probe(tr_rows, va_rows, kind):
        X = np.concatenate([vecs(tr, tr_rows, kind), vecs(va, va_rows, kind)])
        lab = np.r_[np.ones(len(tr_rows)), np.zeros(len(va_rows))]
        clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=2000))
        return cross_val_score(clf, X, lab, cv=5, scoring='roc_auc').mean()

    va_rows = np.where(va['y'].any(1))[0]
    tr_all = np.where(tr_has)[0]
    n = min(args.n_probe, len(va_rows))
    trs = rng.choice(tr_all, n, replace=False)
    vas = rng.choice(va_rows, n, replace=False)
    say(f'[A2] linear probe "train vs val" AUC (0.5 = indistinguishable): gold vectors {probe(trs, vas, "gold"):.3f} | '
        f'place-10 negative vectors (control) {probe(trs, vas, "neg"):.3f}')
    va_r = rank_of_gold(va['s'], va['y'])
    tr_h = np.where(tr_has & (tr_r >= 10) & (tr_r < 30))[0]
    va_h = np.where((va_r >= 10) & (va_r < 30))[0]
    n = min(len(tr_h), len(va_h))
    if n < 50:
        say(f'[A2b] skipped: only {n} golds at CE rank 11-30')
    else:
      say(f'[A2b] same, only golds at CE rank 11-30 (n={n} each): gold {probe(rng.choice(tr_h, n, replace=False), rng.choice(va_h, n, replace=False), "gold"):.3f}'
          f' | control neg {probe(rng.choice(tr_h, n, replace=False), rng.choice(va_h, n, replace=False), "neg"):.3f}')
except ImportError:
    say('[A2] sklearn missing -> pip install scikit-learn; probe skipped')
if args.skip_b:
    raise SystemExit

# ------------------------------------------------------------------ Part B
state = torch.load(args.ckpt, map_location='cpu', weights_only=False)
state = state.get('model_state_dict', state)
W0, b0 = state['ranking_head.weight'].float(), state['ranking_head.bias'].float()
D = W0.shape[1]


class Head(nn.Module):
    def __init__(self, exp):
        super().__init__()
        self.head = nn.Linear(D, 1)
        with torch.no_grad():
            self.head.weight.copy_(W0); self.head.bias.copy_(b0)
        self.mlp = None
        if exp == 'E2':
            self.mlp = nn.Sequential(nn.LayerNorm(D), nn.Linear(D, args.hidden), nn.GELU(), nn.Dropout(args.dropout),
                                     nn.Linear(args.hidden, 1))
            nn.init.zeros_(self.mlp[-1].weight); nn.init.zeros_(self.mlp[-1].bias)

    def forward(self, v):
        s = self.head(v).squeeze(-1)
        return s if self.mlp is None else s + self.mlp(v).squeeze(-1)


def loss_fn(s, y, k):
    sg = (s * y).sum(1)
    s_k = s.masked_fill(y, -1e4).topk(k, dim=1).values[:, -1]
    lb = F.softplus(s_k - sg + args.margin)
    lce = -(F.log_softmax(s, 1) * y).sum(1)
    return (lb + args.aux * lce).mean()


def predict(model, V, bs=256):
    out = np.zeros(V.shape[:2], np.float32)
    model.eval()
    with torch.no_grad():
        for i in range(0, len(out), bs):
            out[i:i + bs] = model(torch.from_numpy(V[i:i + bs].astype(np.float32)).to(dev)).float().cpu().numpy()
    return out


def batches(rows_src, rep_val):
    """rows_src: list of (dataset, rows). Returns shuffled list of (dataset, row-batch)."""
    items = []
    for d, rows, rep in rows_src:
        for _ in range(rep):
            items += [(d, r) for r in rows]
    order = np.random.permutation(len(items))
    out, cur = [], {}
    for o in order:
        d, r = items[o]
        cur.setdefault(id(d), (d, []))[1].append(r)
        if len(cur[id(d)][1]) == args.bs:
            out.append((d, np.sort(np.array(cur.pop(id(d))[1]))))
    out += [(d, np.sort(np.array(rs))) for d, rs in cur.values() if rs]
    np.random.shuffle(out)
    return out


def paired(a, b, n_boot=2000):  # a, b: bool hit arrays; diff = mean(b) - mean(a)
    rng = np.random.default_rng(1)
    d = b.astype(float) - a.astype(float)
    bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(n_boot)]
    return d.mean(), np.percentile(bs, [2.5, 97.5]), int((d > 0).sum()), int((d < 0).sum())


nq = len(va['s'])
fold = np.random.default_rng(7).permutation(nq) % args.folds
tr_rows = np.where(tr_has)[0]
e0_hit = recall_at(va['s'], va['y'])
say(f'==== Part B: {args.folds}-fold OOF on val | E0 (CE as is) R@10 {e0_hit.mean():.4f} | device {dev}')
results = {}
for cfg in args.cfgs:
    k = k_match if cfg == 'Tk' else 10
    n_ep = args.epochs_v if cfg == 'V' else args.epochs
    for exp in args.exps:
        t0 = time.time()
        oof = np.zeros((n_ep + 1,) + va['s'].shape, np.float32)
        for f in range(args.folds):
            set_seed(42 + f)
            te = np.where(fold == f)[0]
            vtr = np.where((fold != f) & va['y'].any(1))[0]
            src = []
            if cfg in ('T', 'Tk', 'TV'):
                src.append((tr, tr_rows, 1))
            if cfg in ('V', 'TV'):
                src.append((va, vtr, args.val_rep if cfg == 'TV' else 1))
            model = Head(exp).to(dev)
            opt = torch.optim.AdamW([{'params': model.head.parameters(), 'lr': args.lr_head}] +
                                    ([{'params': model.mlp.parameters(), 'lr': args.lr}] if model.mlp else []),
                                    weight_decay=1e-4)
            Vte = va['V'][te]
            oof[0, te] = predict(model, Vte)
            for ep in range(1, n_ep + 1):
                model.train()
                for d, idx in batches(src, 1):
                    v = torch.from_numpy(d['V'][idx].astype(np.float32)).to(dev)
                    y = torch.from_numpy(d['y'][idx]).to(dev)
                    loss = loss_fn(model(v), y, k)
                    opt.zero_grad(); loss.backward(); opt.step()
                oof[ep, te] = predict(model, Vte)
            torch.save(model.state_dict(), os.path.join(run_dir, f'{cfg}_{exp}_fold{f}.pt'))
        curve = [round(float(recall_at(oof[e], va['y']).mean()), 4) for e in range(n_ep + 1)]
        last = recall_at(oof[n_ep], va['y'])
        dm, ci, w, l = paired(e0_hit, last)
        say(f'[B {cfg} {exp} k={k}] OOF R@10 by epoch {curve} | last vs E0 {dm:+.4f} CI95 [{ci[0]:+.4f}, {ci[1]:+.4f}] '
            f'wins {w} losses {l} | {time.time() - t0:.0f}s')
        for e in sorted({n_ep, int(np.argmax(curve))} - {0}):
            np.savez(os.path.join(OUT_DIR, f'val_cv_{cfg}_{exp}_ep{e}.npz'), split=np.array(['train'] * nq),
                     qidx=va['qidx'], cands=va['cands'], scores=oof[e])
        results[f'{cfg}_{exp}'] = dict(k=k, curve=curve, last_minus_e0=float(dm), ci95=[float(ci[0]), float(ci[1])],
                                       wins=w, losses=l)
        json.dump(results, open(os.path.join(run_dir, 'summary.json'), 'w'), indent=1)
say('VALCV SUMMARY', json.dumps({k: (v['curve'][-1], round(v['last_minus_e0'], 4)) for k, v in results.items()}))
save_manifest(f'moe_{args.tag}', args, k_match=k_match)
