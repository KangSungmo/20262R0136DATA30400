"""Heads on top of the frozen cross-encoder pair vectors, trained with a top-10 boundary loss (Alex's idea).
Experiments, all on the SAME frozen 768-d vectors (cross_rerank.py --save_vec 1), so differences are clean:
  E0  cross-encoder as is (no training; also checks that the saved vectors reproduce its scores)
  E1  re-train only the cross-encoder's linear ranking head                 -> effect of the boundary loss
  E2  E1 + one residual MLP (no gate)                                       -> effect of extra capacity
  E3  E1 + 5 residual expert MLPs mixed by the category gate (soft MoE)    -> effect of category experts (vs E2)
  E4  E3 + gate probabilities also fed into every expert as input
score(v) = head(v) + sum_k g_k * expert_k(v); head starts from the cross-encoder's ranking head, the experts'
last layers start at zero, so every model starts exactly at E0.
Boundary loss: Recall@10 counts a query iff s_gold > the 10th-highest NEGATIVE score (the neg holding place 10),
  L = softplus(s_neg(10) - s_gold + margin)  (+ aux * listwise softmax CE, small, keeps the rest of the list sane)
Train: 18k split-train queries (cross-encoder saw them: accepted, val is the honest check). Val: all 2k, top-50.
  python moe_train.py --exps E0 E1 E2 E3 E4
"""
import argparse, json, os, time
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from common import load_all, OUT_DIR, set_seed, save_manifest

p = argparse.ArgumentParser()
p.add_argument('--train', default=os.path.join(OUT_DIR, 'train_cross_top30.npz'))
p.add_argument('--val', default=os.path.join(OUT_DIR, 'val_cross_vec.npz'))
p.add_argument('--gate', default=os.path.join(OUT_DIR, 'moe_gate.npz'))
p.add_argument('--ckpt', default=os.path.join(OUT_DIR, 'cross_epoch02_weights.pt'))
p.add_argument('--exps', nargs='*', default=['E0', 'E1', 'E2', 'E3', 'E4'])
p.add_argument('--epochs', type=int, default=6)
p.add_argument('--bs', type=int, default=128)
p.add_argument('--lr', type=float, default=1e-3, help='MLP / expert lr')
p.add_argument('--lr_head', type=float, default=1e-4, help='lr of the linear head that starts from the cross-encoder')
p.add_argument('--hidden', type=int, default=256)
p.add_argument('--depth', type=int, default=1, help='hidden layers per MLP/expert (1 = 768->hidden->1)')
p.add_argument('--dropout', type=float, default=0.0)
p.add_argument('--loss', default='softplus', choices=['softplus', 'sigmoid'],
               help='softplus: push grows to a constant for golds far below place 10; sigmoid: smooth 0/1 '
                    '"gold in top-10", push is largest right at the boundary and fades for hopeless golds')
p.add_argument('--temp', type=float, default=1.0, help='sigmoid loss: sigmoid(x / temp)')
p.add_argument('--margin', type=float, default=1.0)
p.add_argument('--aux', type=float, default=0.1, help='weight of the listwise CE term')
p.add_argument('--tag', default='moe')
args = p.parse_args()
set_seed(42)
dev = 'cuda' if torch.cuda.is_available() else 'cpu'
run_dir = os.path.join(OUT_DIR, args.tag)
os.makedirs(run_dir, exist_ok=True)
log = open(os.path.join(run_dir, 'train.log'), 'a')


def say(*a):
    s = ' '.join(str(x) for x in a)
    print(s, flush=True)
    log.write(s + '\n'); log.flush()


cat, train, test = load_all()
item_index = {c['item_id']: i for i, c in enumerate(cat)}
G = np.load(args.gate)
groups = [str(g) for g in G['groups']]
K = len(groups)


def load(path):
    z = np.load(path)
    V = np.load(path.replace('.npz', '') + '_vecs.npy', mmap_mode='r')
    assert z['done'].all(), (path, 'not every pair scored')
    assert (z['split'] == 'train').all()
    qi = z['qidx'].astype(np.int64)
    gold = np.array([item_index[train[i]['item_id']] for i in qi])
    y = z['cands'] == gold[:, None]
    return dict(qidx=qi, cands=z['cands'], s=z['scores'].astype(np.float32), V=np.asarray(V), y=y,
                g=G['train_P'][qi].astype(np.float32), gid=G['train_gid'][qi])


tr, va = load(args.train), load(args.val)


def recall10(S, y):  # gold anywhere in the list and among its top-10
    top = np.argsort(-S, 1)[:, :10]
    return np.take_along_axis(y, top, 1).any(1)


def rank_of_gold(S, y):
    gs = np.where(y.any(1), np.where(y, S, -np.inf).max(1), np.inf)
    return (S > gs[:, None]).sum(1)


for name, d in (('train', tr), ('val', va)):
    r = rank_of_gold(d['s'], d['y'])
    has = d['y'].any(1)
    say(f'[{name}] queries {len(r)} list {d["s"].shape[1]} | gold in list {has.mean():.4f} | CE R@10 {recall10(d["s"], d["y"]).mean():.4f}'
        f' | gold rank 1-10 {np.mean(has & (r < 10)):.4f}, 11-30 {np.mean(has & (r >= 10) & (r < 30)):.4f}, '
        f'31+ {np.mean(has & (r >= 30)):.4f}  <- 11-30 = queries that teach the boundary')

state = torch.load(args.ckpt, map_location='cpu', weights_only=False)
state = state.get('model_state_dict', state)
W0, b0 = state['ranking_head.weight'].float(), state['ranking_head.bias'].float()
D = W0.shape[1]


class Expert(nn.Module):
    def __init__(self, din):
        super().__init__()
        layers, d = [nn.LayerNorm(din)], din
        for _ in range(args.depth):
            layers += [nn.Linear(d, args.hidden), nn.GELU(), nn.Dropout(args.dropout)]
            d = args.hidden
        self.net = nn.Sequential(*layers, nn.Linear(d, 1))
        nn.init.zeros_(self.net[-1].weight); nn.init.zeros_(self.net[-1].bias)

    def forward(self, x):
        return self.net(x).squeeze(-1)


class Head(nn.Module):
    def __init__(self, exp):
        super().__init__()
        self.exp = exp
        self.head = nn.Linear(D, 1)
        with torch.no_grad():
            self.head.weight.copy_(W0); self.head.bias.copy_(b0)
        n = {'E0': 0, 'E1': 0, 'E2': 1, 'E3': K, 'E4': K}[exp]
        din = D + (K if exp == 'E4' else 0)
        self.experts = nn.ModuleList([Expert(din) for _ in range(n)])

    def forward(self, v, g):  # v (B, L, D), g (B, K)
        s = self.head(v).squeeze(-1)
        if self.exp == 'E2':
            s = s + self.experts[0](v)
        elif self.exp in ('E3', 'E4'):
            x = torch.cat([v, g[:, None, :].expand(-1, v.shape[1], -1) * 3.0], -1) if self.exp == 'E4' else v
            s = s + sum(g[:, k, None] * e(x) for k, e in enumerate(self.experts))
        return s


def boundary_loss(s, y):
    # s, y: (B, L); every row has its gold in the list
    sg = (s * y).sum(1)
    neg = s.masked_fill(y, -1e4)
    kth = min(10, s.shape[1] - 1)
    s10 = neg.topk(kth, dim=1).values[:, -1]           # the negative holding place 10
    x = s10 - sg + args.margin
    lb = F.softplus(x) if args.loss == 'softplus' else torch.sigmoid(x / args.temp)
    lce = -(F.log_softmax(s, 1) * y).sum(1)
    return lb, lce


def predict(model, d, bs=256):
    out = np.zeros_like(d['s'])
    model.eval()
    with torch.no_grad():
        for i in range(0, len(out), bs):
            v = torch.from_numpy(d['V'][i:i + bs].astype(np.float32)).to(dev)
            g = torch.from_numpy(d['g'][i:i + bs]).to(dev)
            out[i:i + bs] = model(v, g).float().cpu().numpy()
    return out


def per_group(S, d):
    h = recall10(S, d['y'])
    return {groups[k]: round(float(h[d['gid'] == k].mean()), 4) for k in range(K) if (d['gid'] == k).any()}


summary = {}
tr_rows = np.where(tr['y'].any(1))[0]
for exp in args.exps:
    set_seed(42)
    model = Head(exp).to(dev)
    S0 = predict(model, va)
    r0 = recall10(S0, va['y']).mean()
    say(f'== {exp} | val R@10 at start {r0:.4f} (stored CE scores {recall10(va["s"], va["y"]).mean():.4f}; '
        f'max |vec score - stored| {np.abs(S0 - va["s"]).max():.3f})')
    best = (r0, 0, S0)
    hist = [dict(epoch=0, val_r10=float(r0))]
    if exp != 'E0':
        opt = torch.optim.AdamW([{'params': model.head.parameters(), 'lr': args.lr_head},
                                 {'params': model.experts.parameters(), 'lr': args.lr}], weight_decay=1e-4)
        for ep in range(1, args.epochs + 1):
            model.train()
            perm = np.random.permutation(tr_rows)
            t0, tot, totb = time.time(), 0.0, 0.0
            for i in range(0, len(perm), args.bs):
                idx = np.sort(perm[i:i + args.bs])
                v = torch.from_numpy(tr['V'][idx].astype(np.float32)).to(dev)
                g = torch.from_numpy(tr['g'][idx]).to(dev)
                y = torch.from_numpy(tr['y'][idx]).to(dev)
                lb, lce = boundary_loss(model(v, g), y)
                loss = (lb + args.aux * lce).mean()
                opt.zero_grad(); loss.backward(); opt.step()
                tot += loss.item() * len(idx); totb += lb.sum().item()
            S = predict(model, va)
            r = recall10(S, va['y']).mean()
            Str = predict(model, {k: (v_[tr_rows[:3000]] if isinstance(v_, np.ndarray) else v_) for k, v_ in tr.items()})
            rtr = recall10(Str, tr['y'][tr_rows[:3000]]).mean()
            say(f'{exp} ep{ep} loss {tot / len(perm):.4f} boundary {totb / len(perm):.4f} | train R@10 {rtr:.4f} '
                f'| val R@10 {r:.4f} | {time.time() - t0:.0f}s')
            hist.append(dict(epoch=ep, loss=tot / len(perm), train_r10=float(rtr), val_r10=float(r)))
            torch.save(model.state_dict(), os.path.join(run_dir, f'{exp}_ep{ep}.pt'))
            if r > best[0]:
                best = (r, ep, S)
    r, ep, S = best
    say(f'{exp} BEST val R@10 {r:.4f} at epoch {ep} (E0 {recall10(va["s"], va["y"]).mean():.4f}) | per group {per_group(S, va)}')
    np.savez(os.path.join(OUT_DIR, f'val_{args.tag}_{exp}.npz'), split=np.array(['train'] * len(S)), qidx=va['qidx'],
             cands=va['cands'], scores=S.astype(np.float32))
    summary[exp] = dict(best_val_r10=float(r), best_epoch=ep, per_group=per_group(S, va), history=hist)
    json.dump(summary, open(os.path.join(run_dir, 'summary.json'), 'w'), indent=1)
say('SUMMARY', json.dumps({k: (v['best_val_r10'], v['best_epoch']) for k, v in summary.items()}))
save_manifest(f'moe_{args.tag}', args, groups=groups)
