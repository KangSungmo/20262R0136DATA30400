"""Small correction head on top of the FROZEN listwise reranker lwx (lw_lwx/weights.pt).

Idea: lwx already orders the top-20 well; a small head looks at lwx's own per-candidate vectors and learns
"when two candidates look alike to lwx, which one is the gold", without touching lwx.

  --stage feats   GPU. Runs frozen lwx once over
                    train: split-train queries, top-20 of train_cross_top50.npz in CE order (2 candidate orders averaged)
                    val  : top-20 of era_dump_val.npz in final order (same 2 orders and batches as the lwx val scores)
                  and saves, per candidate, the vector right before lwx's scoring layer = cross_norm(output of the
                  2-layer cross-candidate head) (and the span-pooled encoder vector), plus lwx's own logit.
                  Check: the recomputed val logits must equal lw_lwx/val_scores_k20.npz (PH_FEATS_REPRO).
  --stage heads   GPU or CPU. Builds pairs, trains V1 / V2 / V3, evaluates on val 2k (prints PH_EVAL lines).
                    pairs : (gold, rival) for every top-20 rival of a train query whose gold is in its top-20;
                            optional, default OFF: rival dropped when TF-IDF cosine to the gold >= --tfidf_max;
                            each product used as a rival at most --cap times (default: 99th percentile of its count)
                    V1    : antisymmetric pairwise logit m(vA - vB) - m(vB - vA), BCE, A/B order random
                    V2    : V1 + (rival, rival) pairs with target 0.5 (tie), as many as gold pairs
                    V3    : per-candidate residual c(v); softmax over (lwx logit + c) with the gold as target,
                            near-duplicates of the gold (TF-IDF >= --tfidf_max) left out of the softmax
                  All heads output exactly 0 at the start (last layer zero) -> start = lwx.
                  Val score = neutral prior + 0.5 z(lwx) + lambda z(correction), lambda by 2-fold CV (same folds as
                  listwise_rerank.py). V1/V2 correction_i = sum_j P(i beats j), centered per query.
                  Also XF variants: the same heads trained on val itself, 2-fold cross-fitted (train queries were
                  seen by lwx during its training, so their vectors may be easier than val's).
Outputs: v2_outputs/lw_pairhead/{feats_train.npz, feats_val.npz, head_<V>.pt, pairs_manifest.json, val_corr_<V>.npz, run.log}
Nothing here changes the main pipeline and nothing touches the test set.
"""
import argparse, json, os, sys, time
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
from common import load_all, load_split, set_seed, clean, OUT_DIR

p = argparse.ArgumentParser()
p.add_argument('--stage', required=True, choices=['feats', 'cevecs', 'heads'])
p.add_argument('--ce_ckpt', default=os.path.join(OUT_DIR, 'cross_epoch02_weights.pt'))
p.add_argument('--ce_bs', type=int, default=64)
p.add_argument('--lw_tag', default='lwx')
p.add_argument('--train_lists', default=os.path.join(OUT_DIR, 'train_cross_top50.npz'))
p.add_argument('--val_dump', default=os.path.join(OUT_DIR, 'era_dump_val.npz'))
p.add_argument('--out', default=os.path.join(OUT_DIR, 'lw_pairhead'))
p.add_argument('--k', type=int, default=20)
p.add_argument('--perms', type=int, default=2)
p.add_argument('--bs', type=int, default=16)
p.add_argument('--limit', type=int, default=0, help='smoke: first N train and N val queries')
p.add_argument('--feat', default='cross', choices=['cross', 'pooled', 'both', 'ce', 'cross+ce'],
               help='head input: cross = lwx vector after its cross-candidate head; ce = CE epoch_02 pooled pair vector; cross+ce = both concatenated')
p.add_argument('--tfidf_max', type=float, default=0.0, help='0 = OFF (default). >0: drop a rival whose product-text TF-IDF cosine to the gold is >= this (a blind check on 60 val pairs found the rule does not separate indistinguishable pairs, AUC .50)')
p.add_argument('--cap', type=int, default=0, help='0 = 99th percentile of the per-product rival count')
p.add_argument('--hidden_grid', default='0,64,256,512,256x2', help='train-query heads: capacities tried; 0 = linear, 256x2 = two hidden layers. The pick uses the inner held-out loss of held-out TRAIN queries; val R@10 is reported for every size')
p.add_argument('--hidden_grid_xf', default='0,32,64', help='val cross-fit heads (~1k queries per fold): small capacities only; picked on held-out queries inside the training fold, never on the evaluation fold')
p.add_argument('--ho_frac', type=float, default=0.1, help='inner held-out query share for epoch/capacity choice (train version)')
p.add_argument('--ho_frac_xf', type=float, default=0.2, help='same for the val cross-fit version (only ~1k queries per fold)')
p.add_argument('--dropout', type=float, default=0.1)
p.add_argument('--lr', type=float, default=1e-3)
p.add_argument('--wd', type=float, default=1e-2)
p.add_argument('--epochs', type=int, default=10)
p.add_argument('--batch', type=int, default=1024, help='pairs per step (V1/V2); V3 uses 256 lists per step')
p.add_argument('--epochs_xf', type=int, default=40, help='val cross-fit: ~1k training queries per fold, so more epochs and smaller steps; the inner held-out picks the epoch')
p.add_argument('--batch_xf', type=int, default=128, help='val cross-fit pairs per step (V3XF: 32 lists per step)')
p.add_argument('--lw_w', type=float, default=0.5, help='weight of z(lwx) in the base, as in the lwx val numbers')
p.add_argument('--variants', default='V1,V2,V3,V1XF,V2XF,V3XF')
p.add_argument('--seed', type=int, default=42)
args = p.parse_args()
set_seed(args.seed)
os.makedirs(args.out, exist_ok=True)
LOG = open(os.path.join(args.out, 'run.log'), 'a')
dev = 'cuda' if torch.cuda.is_available() else 'cpu'


def say(*a):
    s = ' '.join(str(x) for x in a)
    print(s, flush=True); LOG.write(s + '\n'); LOG.flush()


cat, train, test = load_all()
N = len(cat)
item_index = {c['item_id']: i for i, c in enumerate(cat)}
tr_ids, va_ids = load_split()
K = args.k
F_TR, F_VA = os.path.join(args.out, 'feats_train.npz'), os.path.join(args.out, 'feats_val.npz')
say(f'==== lw_pairhead {args.stage} {time.strftime("%Y-%m-%d %H:%M:%S")} | {vars(args)}')

# ---------------- lists (identical definition in both stages) ----------------
T = np.load(args.train_lists)
t_q, t_c, t_s = T['qidx'], T['cands'], T['scores']
keep = np.array([train[q]['query_id'] in tr_ids for q in t_q])
t_q, t_c, t_s = t_q[keep], t_c[keep], t_s[keep]
o = np.argsort(-t_s, 1, kind='stable')
t_s20 = np.take_along_axis(t_s, o, 1)[:, :K]
t_c = np.take_along_axis(t_c, o, 1)[:, :K]
t_gold = np.array([item_index[train[q]['item_id']] for q in t_q])
V = np.load(args.val_dump)
vo = np.argsort(-V['score'], 1)
v_q, v_gold = V['qidx'], V['gold']
v_c = np.take_along_axis(V['cands'], vo, 1)[:, :K]
v_neu = np.take_along_axis(V['Z'] + V['L_pred'], vo, 1)[:, :K].astype(np.float64)
v_kn = np.take_along_axis(V['known'], vo, 1)[:, :K].astype(bool)
assert all(train[q]['query_id'] in va_ids for q in v_q), 'val dump must hold only val queries'
assert not (set(v_q.tolist()) & set(t_q.tolist())), 'LEAK: val query inside the train lists'
if args.limit:
    t_q, t_c, t_gold, t_s20 = t_q[:args.limit], t_c[:args.limit], t_gold[:args.limit], t_s20[:args.limit]
    v_q, v_c, v_gold, v_neu, v_kn = v_q[:args.limit], v_c[:args.limit], v_gold[:args.limit], v_neu[:args.limit], v_kn[:args.limit]
t_in = (t_c == t_gold[:, None]).any(1); v_in = (v_c == v_gold[:, None]).any(1)
say(f'PH lists: train {len(t_q)} split-train queries, gold in CE top-{K} {t_in.mean():.4f} | val {len(v_q)} queries, gold in '
    f'final top-{K} {v_in.mean():.4f} | val gold products that are train products {np.isin(v_gold, t_gold).mean():.4f} | '
    f'val top-{K} slots holding a split-train gold product {np.isin(v_c, t_gold).mean():.3f}')

# =====================================================================================================
if args.stage == 'feats':
    from transformers import AutoTokenizer, AutoModel, AutoConfig
    W = os.path.join(OUT_DIR, 'lw_' + args.lw_tag)
    ck = torch.load(os.path.join(W, 'weights.pt'), map_location='cpu', weights_only=False)
    la = ck['args']
    assert la['cross_layers'] > 0, 'lwx must have the cross-candidate head'
    say(f'PH lwx args: k {la["k"]} rev_len {la["rev_len"]} cand_len {la["cand_len"]} cross_layers {la["cross_layers"]} '
        f'heads {la["cross_heads"]} ff {la["cross_ff"]} eval_perms {la["eval_perms"]} eval_bs {la["eval_bs"]}')
    tok = AutoTokenizer.from_pretrained(la['backbone'], use_fast=True)
    CLS, SEP, PAD = tok.cls_token_id, tok.sep_token_id, tok.pad_token_id

    def item_text(c):          # identical to listwise_rerank.py
        parts = [clean(c.get(k_) or '') for k_ in ('title', 'store', 'features', 'description')]
        return ' | '.join(x for x in parts if x) or 'no product text'

    def encode(texts, maxlen):
        out = []
        for i in range(0, len(texts), 2000):
            out += tok(texts[i:i + 2000], add_special_tokens=False, truncation=True, max_length=maxlen)['input_ids']
        return out

    need = np.unique(np.concatenate([t_c.ravel(), v_c.ravel()]))
    c_tok = dict(zip(need.tolist(), encode([item_text(cat[i]) for i in need], la['cand_len'])))
    nq = np.unique(np.concatenate([t_q, v_q]))
    flat = encode([clean(r['text']) or 'empty review' for q in nq for r in train[q]['reviews']], la['rev_len'])
    q_tok, pos = {}, 0
    for q in nq:
        n_r = len(train[q]['reviews']); q_tok[int(q)] = flat[pos:pos + n_r]; pos += n_r

    def build(batch):
        seqs, segs = [], []
        for q, cands in batch:
            ids = [CLS]
            for r in q_tok[int(q)]:
                ids += r + [SEP]
            seg = [0] * len(ids)
            for j, c in enumerate(cands):
                t = c_tok[int(c)]; ids += t + [SEP]; seg += [j + 1] * len(t) + [0]
            seqs.append(ids); segs.append(seg)
        L = max(map(len, seqs))
        I = torch.full((len(seqs), L), PAD, dtype=torch.long); M = torch.zeros((len(seqs), L), dtype=torch.long)
        S = torch.zeros((len(seqs), L), dtype=torch.long)
        for b, (ids, seg) in enumerate(zip(seqs, segs)):
            I[b, :len(ids)] = torch.tensor(ids); M[b, :len(ids)] = 1; S[b, :len(seg)] = torch.tensor(seg)
        return I.to(dev), M.to(dev), S.to(dev)

    class Listwise(nn.Module):    # identical to listwise_rerank.py, forward also returns the vectors
        def __init__(self, backbone, L):
            super().__init__()
            self.encoder = backbone; d = backbone.config.hidden_size
            self.ranking_head = nn.Linear(d, 1); self.cross_layers = L
            layer = nn.TransformerEncoderLayer(d, la['cross_heads'], la['cross_ff'], la['cross_dropout'], activation='gelu',
                                               batch_first=True, norm_first=True)
            self.cross = nn.TransformerEncoder(layer, L, enable_nested_tensor=False)
            self.cross_review_type = nn.Parameter(torch.zeros(d)); self.cross_norm = nn.LayerNorm(d); self.cross_out = nn.Linear(d, 1)

        def forward(self, ids, mask, seg, k):
            h = self.encoder(input_ids=ids, attention_mask=mask, return_dict=True).last_hidden_state
            w = F.one_hot(seg, k + 1)[:, :, 1:].to(h.dtype)
            pooled = torch.einsum('btk,btd->bkd', w.float(), h.float()) / w.float().sum(1).clamp_min(1).unsqueeze(-1)
            s = self.ranking_head(pooled).squeeze(-1)
            rv = ((seg == 0) & (torch.cumsum((seg > 0).long(), 1) == 0) & (mask > 0)).float()
            rvec = torch.einsum('bt,btd->bd', rv, h.float()) / rv.sum(1, keepdim=True).clamp_min(1)
            x = torch.cat([(rvec + self.cross_review_type)[:, None], pooled], 1)
            xn = self.cross_norm(self.cross(x)[:, 1:])
            return s + self.cross_out(xn).squeeze(-1), xn, pooled

    cfg = AutoConfig.from_pretrained(la['backbone'])
    if hasattr(cfg, 'reference_compile'):
        cfg.reference_compile = False
    model = Listwise(AutoModel.from_config(cfg, attn_implementation='sdpa'), la['cross_layers'])
    model.load_state_dict(ck['model_state_dict'])          # strict: every key must match
    model.to(dev).eval()
    amp = dict(device_type=dev, dtype=torch.bfloat16, enabled=(dev == 'cuda'))

    @torch.no_grad()
    def run(qs, cs, path, rng_seed, bs):
        """same procedure as listwise_rerank.score_val: length buckets, rng permutations per order"""
        if os.path.exists(path):
            say(f'PH {path} exists, skipped'); return
        n = len(qs); d = 768
        lg = np.zeros((n, K)); xc = np.zeros((n, K, d), np.float32); xp = np.zeros((n, K, d), np.float32)
        rng = np.random.default_rng(rng_seed)
        order = np.argsort([sum(map(len, q_tok[int(q)])) for q in qs], kind='stable')
        t0 = time.time(); nb = 0
        for pi in range(args.perms):
            perms = np.stack([rng.permutation(K) for _ in range(n)])
            for b in range(0, n, bs):
                idx = order[b:b + bs]
                I, M, S = build([(qs[i], cs[i][perms[i]]) for i in idx])
                with torch.autocast(**amp):
                    l, a, c = model(I, M, S, K)
                l, a, c = l.float().cpu().numpy(), a.float().cpu().numpy(), c.float().cpu().numpy()
                for j, i in enumerate(idx):
                    lg[i, perms[i]] += l[j] / args.perms; xc[i, perms[i]] += a[j] / args.perms; xp[i, perms[i]] += c[j] / args.perms
                nb += 1
                if nb % 200 == 0:
                    say(f'PH feats {os.path.basename(path)} order {pi + 1}/{args.perms} {b + len(idx)}/{n}, ETA '
                        f'{((args.perms - pi) * n - b) * (time.time() - t0) / (nb * bs) / 60:.0f} min')
        tmp = path.replace('.npz', '.tmp.npz')
        np.savez(tmp, qidx=qs, cands=cs, logit=lg.astype(np.float32), x_cross=xc.astype(np.float16), x_pooled=xp.astype(np.float16))
        os.replace(tmp, path)
        say(f'PH wrote {path} ({n} queries, {time.time() - t0:.0f}s)')

    run(v_q, v_c, F_VA, 1234, la['eval_bs'])     # same rng seed and batch size as the lwx val scores
    ref = np.load(os.path.join(W, 'val_scores_k20.npz'))
    fv = np.load(F_VA)
    n = len(v_q)
    assert (ref['cands'][:n] == fv['cands']).all(), 'val top-20 differs from the lwx val scores'
    dl = np.abs(ref['listwise'][:n] - fv['logit'])
    cor = np.corrcoef(ref['listwise'][:n].ravel(), fv['logit'].ravel())[0, 1]
    same_top = (np.argmax(ref['listwise'][:n], 1) == np.argmax(fv['logit'], 1)).mean()
    ok = cor > 0.999 and same_top > 0.98
    say(f'PH_FEATS_REPRO {"OK" if ok else "DIFF"}: recomputed lwx val logits vs lw_{args.lw_tag}/val_scores_k20.npz: corr {cor:.6f}, '
        f'max |diff| {dl.max():.4f}, mean {dl.mean():.5f}, same top-1 {same_top:.4f}')
    if not ok and not args.limit:
        say('PH FAILED: features do not reproduce lwx'); sys.exit(1)
    run(t_q, t_c, F_TR, 4321, la['eval_bs'])
    say('PH FEATS DONE')
    sys.exit(0)

# =====================================================================================================
if args.stage == 'cevecs':
    import subprocess
    for tag, qs, cs in (('val', v_q, v_c), ('train', t_q, t_c)):
        cf = os.path.join(args.out, f'ce_{tag}_cands.npz'); of = os.path.join(args.out, f'ce_{tag}_cross.npz')
        vf = of.replace('.npz', '') + '_vecs.npy'
        if os.path.exists(of) and os.path.exists(vf):
            say(f'PH {of} exists, skipped')
        else:
            np.savez(cf, split=np.array(['train'] * len(qs)), qidx=qs, cands=cs)
            r = subprocess.run([sys.executable, 'cross_rerank.py', '--cands', cf, '--ckpt', args.ce_ckpt, '--topn', str(K), '--bs',
                                str(args.ce_bs), '--save_vec', '1', '--out', of])
            if r.returncode:
                say(f'PH FAILED: cross_rerank.py on {tag}'); sys.exit(1)
        z = np.load(of)
        assert (z['cands'] == cs).all() and (z['qidx'] == qs).all() and z['done'].all()
        if tag == 'train':      # the stored CE scores of the train lists come from the same checkpoint and code
            a, b = z['scores'].astype(np.float64), t_s20.astype(np.float64)
            cor = np.corrcoef(a.ravel(), b.ravel())[0, 1]; md = np.abs(a - b)
            ok = cor > 0.999 and np.median(md) < 0.05
            say(f'PH_CE_REPRO {"OK" if ok else "DIFF"}: recomputed CE scores of the train top-{K} vs train_cross_top50.npz: corr {cor:.6f}, '
                f'median |diff| {np.median(md):.4f}, max {md.max():.4f}, same top-1 {(np.argmax(a, 1) == np.argmax(b, 1)).mean():.4f}')
            if not ok and not args.limit:
                say('PH FAILED: CE vectors do not reproduce the stored CE scores'); sys.exit(1)
    say('PH CEVECS DONE')
    sys.exit(0)

# =====================================================================================================
# stage heads
from sklearn.feature_extraction.text import TfidfVectorizer
fv, ft = np.load(F_VA), np.load(F_TR)
assert (fv['qidx'] == v_q).all() and (fv['cands'] == v_c).all() and (ft['qidx'] == t_q).all() and (ft['cands'] == t_c).all()


def feats(f, tag):
    ce = lambda: np.load(os.path.join(args.out, f'ce_{tag}_cross_vecs.npy'), mmap_mode='r').astype(np.float32)
    if args.feat == 'cross':
        return f['x_cross'].astype(np.float32)
    if args.feat == 'pooled':
        return f['x_pooled'].astype(np.float32)
    if args.feat == 'ce':
        return ce()
    if args.feat == 'cross+ce':     # concatenated, not summed: the two vector spaces differ
        return np.concatenate([f['x_cross'].astype(np.float32), ce()], -1)
    return np.concatenate([f['x_cross'], f['x_pooled']], -1).astype(np.float32)


if args.feat in ('ce', 'cross+ce'):
    for tag, qs, cs in (('val', v_q, v_c), ('train', t_q, t_c)):
        z = np.load(os.path.join(args.out, f'ce_{tag}_cross.npz'))
        assert (z['cands'] == cs).all() and (z['qidx'] == qs).all(), f'CE vectors of {tag} belong to other lists'
Xt, Xv = feats(ft, 'train'), feats(fv, 'val')
FT = {'cross': 'lwx', 'ce': 'CE', 'cross+ce': 'lwx+CE', 'pooled': 'lwxpool', 'both': 'lwx2'}[args.feat]
say(f'PH head input: {FT}, {Xt.shape[-1]} dims')
Lt, Lv = ft['logit'].astype(np.float64), fv['logit'].astype(np.float64)
D = Xt.shape[-1]


def r10(S, C, g):
    return (np.take_along_axis(C, np.argsort(-S, 1, kind='stable')[:, :10], 1) == g[:, None]).any(1)


def top1(S, C, g):
    return (np.take_along_axis(C, np.argmax(S, 1)[:, None], 1)[:, 0] == g)


say(f'PH lwx alone on its own lists: R@1 train {top1(Lt, t_c, t_gold)[t_in].mean():.4f} vs val {top1(Lv, v_c, v_gold)[v_in].mean():.4f} '
    f'(gold-in-list queries) | R@10 train {r10(Lt, t_c, t_gold)[t_in].mean():.4f} vs val {r10(Lv, v_c, v_gold)[v_in].mean():.4f} '
    f'-> a large train > val gap means lwx memorised its training queries')

# ---- TF-IDF near-duplicate rule ----
need = np.unique(np.concatenate([t_c.ravel(), v_c.ravel()]))
txt = lambda c: ' '.join([c.get('title') or '', clean(c.get('features')), clean(c.get('description'))])
tf = TfidfVectorizer(sublinear_tf=True, min_df=2, stop_words='english', dtype=np.float32).fit(txt(c) for c in cat)
Mx = tf.transform(txt(cat[i]) for i in need)
row = {int(i): r for r, i in enumerate(need)}


def cos_to_gold(C, G):
    """(n, K) TF-IDF cosine between each candidate and the gold (rows L2-normalised by the vectorizer)"""
    gi = np.array([row.get(int(g), -1) for g in G])
    out = np.zeros(C.shape, np.float32)
    for qi in range(len(C)):
        if gi[qi] < 0:
            continue
        a = Mx[[row[int(c)] for c in C[qi]]]
        out[qi] = (a @ Mx[gi[qi]].T).toarray()[:, 0]
    return out


def make_pairs(C, G, inlist, rng):
    cs = cos_to_gold(C, G)
    gpos = np.argmax(C == G[:, None], 1)
    gp, dropped = [], 0
    for qi in np.where(inlist)[0]:
        for j in range(K):
            if j == gpos[qi]:
                continue
            if args.tfidf_max > 0 and cs[qi, j] >= args.tfidf_max:
                dropped += 1; continue
            gp.append((qi, gpos[qi], j))
    gp = np.array(gp, np.int64).reshape(-1, 3)
    return gp, dropped, cs


rng = np.random.default_rng(args.seed)
gp_t, drop_t, cos_t = make_pairs(t_c, t_gold, t_in, rng)
cnt = np.bincount(t_c[gp_t[:, 0], gp_t[:, 2]], minlength=N)
cnt_nz = cnt[cnt > 0]
cap = args.cap or int(np.ceil(np.percentile(cnt_nz, 99)))
perm = rng.permutation(len(gp_t)); seen = np.zeros(N, np.int64); keepm = np.zeros(len(gp_t), bool)
for i in perm:
    it = t_c[gp_t[i, 0], gp_t[i, 2]]
    if seen[it] < cap:
        seen[it] += 1; keepm[i] = True
gp_t = gp_t[keepm]
cnt2 = np.bincount(t_c[gp_t[:, 0], gp_t[:, 2]], minlength=N)
man = dict(tfidf_max=args.tfidf_max, cap=cap, seed=args.seed, train_queries=int(len(t_q)), gold_in_top20=float(t_in.mean()),
           rival_slots=int(t_in.sum() * (K - 1)), dropped_tfidf=int(drop_t), dropped_cap=int((~keepm).sum()), pairs=int(len(gp_t)),
           rival_count_before_cap=dict(items=int(len(cnt_nz)), p50=float(np.percentile(cnt_nz, 50)), p90=float(np.percentile(cnt_nz, 90)),
                                       p99=float(np.percentile(cnt_nz, 99)), max=int(cnt_nz.max())),
           rival_count_after_cap_max=int(cnt2.max()),
           share_rivals_that_are_train_gold=float(np.isin(t_c[gp_t[:, 0], gp_t[:, 2]], t_gold).mean()),
           tfidf_cos_quantiles_all_rivals={str(q_): float(np.quantile(cos_t[t_in][np.arange(K)[None] != np.argmax(t_c[t_in] == t_gold[t_in][:, None], 1)[:, None]], q_)) for q_ in (.5, .9, .95, .99)})
json.dump(man, open(os.path.join(args.out, f'pairs_manifest_{FT}.json'), 'w'), indent=1)
say('PH_PAIRS ' + json.dumps(man))


# ---- heads ----
def mlp(h):
    """h: '0' = linear, '256' = one hidden layer, '256x2' = two hidden layers of 256"""
    # no LayerNorm on the input: lwx vectors are already layer-normalised, and normalising a DIFFERENCE would blow up
    # the tiny difference between two near-identical candidates to the same scale as a large one
    w, n = (int(h.split('x')[0]), int(h.split('x')[1])) if 'x' in h else (int(h), 1)
    if w == 0:
        m = nn.Linear(D, 1); last = m
    else:
        layers, d_in = [], D
        for _ in range(n):
            layers += [nn.Linear(d_in, w), nn.GELU(), nn.Dropout(args.dropout)]; d_in = w
        m = nn.Sequential(*layers, nn.Linear(w, 1)); last = m[-1]
    nn.init.zeros_(last.weight); nn.init.zeros_(last.bias)          # correction starts at exactly 0
    return m


nparams = lambda h: sum(p_.numel() for p_ in mlp(h).parameters())


class Pair(nn.Module):
    def __init__(self, h):
        super().__init__(); self.m = mlp(h)

    def forward(self, a, b):                    # antisymmetric: logit(a, b) = -logit(b, a); 0 at the start (linear: 2 w.(a-b))
        d = a - b
        return (self.m(d) - self.m(-d)).squeeze(-1)


class Resid(nn.Module):
    def __init__(self, h):
        super().__init__(); self.m = mlp(h)

    def forward(self, x):                       # (B, K, D) -> (B, K)
        return self.m(x).squeeze(-1)


def tie_pairs(C, G, inlist, n, rng):
    gpos = np.argmax(C == G[:, None], 1)
    qs = rng.choice(np.where(inlist)[0], n)
    out = []
    for qi in qs:
        js = rng.choice([j for j in range(K) if j != gpos[qi]], 2, replace=False)
        out.append((qi, js[0], js[1]))
    return np.array(out, np.int64)


def train_pair(X, C, G, inlist, gp, tie, tag, h, ho_frac, epochs, batch):
    """gp: (q, gold pos, rival pos); tie: (q, j1, j2) with target .5 or None. 10% of queries held out to pick the epoch."""
    torch.manual_seed(args.seed); r_ = np.random.default_rng(args.seed)
    qs = np.unique(gp[:, 0]); ho = set(r_.choice(qs, max(1, int(len(qs) * ho_frac)), replace=False).tolist())
    rows = [(q, a, b, 1.0) for q, a, b in gp] + ([(q, a, b, 0.5) for q, a, b in tie] if tie is not None else [])
    rows = np.array(rows, np.float64)
    is_ho = np.array([int(q) in ho for q in rows[:, 0]])
    tr, va = rows[~is_ho], rows[is_ho]
    Xg = torch.tensor(X, device=dev)
    net = Pair(h).to(dev); opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=args.wd)

    def batch_loss(R, train_mode):
        q, a, b, y = (torch.tensor(R[:, i], device=dev) for i in range(4))
        q, a, b = q.long(), a.long(), b.long()
        flip = torch.rand(len(q), device=dev) < 0.5 if train_mode else torch.zeros(len(q), dtype=torch.bool, device=dev)
        A = torch.where(flip, b, a); B = torch.where(flip, a, b); Y = torch.where(flip, 1 - y, y).float()
        lo = net(Xg[q, A], Xg[q, B])
        return F.binary_cross_entropy_with_logits(lo, Y), lo, Y

    best, best_state, hist = 1e9, None, []
    for ep in range(epochs + 1):
        if ep:
            net.train(); pm = r_.permutation(len(tr))
            for i in range(0, len(tr), batch):
                loss, _, _ = batch_loss(tr[pm[i:i + batch]], True)
                opt.zero_grad(); loss.backward(); opt.step()
        net.eval()
        with torch.no_grad():
            gold_rows = va[va[:, 3] == 1.0]
            l_, lo, _ = batch_loss(gold_rows, False)
            acc = (lo > 0).float().mean().item()
        hist.append((ep, round(l_.item(), 4), round(acc, 4)))
        if l_.item() < best - 1e-4:
            best, best_state = l_.item(), {k_: v.clone() for k_, v in net.state_dict().items()}
    net.load_state_dict(best_state)
    say(f'PH train {tag} hidden {h} ({nparams(h)} params): {len(tr)} pairs ({int((tr[:, 3] == 0.5).sum())} ties) from '
        f'{len(qs) - len(ho)} queries, held-out {len(ho)} queries; gold-pair BCE/acc by epoch {hist} -> epoch {min(hist, key=lambda e: e[1])[0]}')
    return net, best


@torch.no_grad()
def pair_corr(net, X):
    """correction_i = sum_j P(i beats j), centered per query"""
    net.eval(); out = np.zeros(X.shape[:2])
    Xg = torch.tensor(X, device=dev)
    ii, jj = np.meshgrid(np.arange(K), np.arange(K), indexing='ij'); ii, jj = ii.ravel(), jj.ravel()
    for s in range(0, len(X), 256):
        x = Xg[s:s + 256]
        lo = net(x[:, ii], x[:, jj]).view(len(x), K, K)
        pmat = torch.sigmoid(lo) * (1 - torch.eye(K, device=dev))
        out[s:s + 256] = pmat.sum(2).cpu().numpy()
    return out - out.mean(1, keepdims=True)


def train_resid(X, L, C, G, inlist, cosg, tag, h, ho_frac, epochs, batch):
    torch.manual_seed(args.seed); r_ = np.random.default_rng(args.seed)
    qs = np.where(inlist)[0]; ho = r_.choice(qs, max(1, int(len(qs) * ho_frac)), replace=False); trq = np.setdiff1d(qs, ho)
    gpos = torch.tensor(np.argmax(C == G[:, None], 1), device=dev)
    Xg = torch.tensor(X, device=dev)
    Lz = (L - L.mean(1, keepdims=True)) / (L.std(1, keepdims=True) + 1e-9)
    Lg = torch.tensor(Lz, device=dev, dtype=torch.float32)
    mask = torch.tensor((cosg >= args.tfidf_max) if args.tfidf_max > 0 else np.zeros_like(cosg, bool), device=dev)
    mask[torch.arange(len(C), device=dev), gpos] = False             # the gold itself stays
    net = Resid(h).to(dev); opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=args.wd)

    def loss_of(idx):
        idx = torch.tensor(idx, device=dev)
        s = (Lg[idx] + net(Xg[idx])).masked_fill(mask[idx], float('-inf'))
        return F.cross_entropy(s, gpos[idx]), s

    best, best_state, hist = 1e9, None, []
    for ep in range(epochs + 1):
        if ep:
            net.train(); pm = r_.permutation(trq)
            for i in range(0, len(pm), batch):
                l_, _ = loss_of(pm[i:i + batch]); opt.zero_grad(); l_.backward(); opt.step()
        net.eval()
        with torch.no_grad():
            l_, s = loss_of(ho)
            acc = (s.argmax(1) == gpos[torch.tensor(ho, device=dev)]).float().mean().item()
        hist.append((ep, round(l_.item(), 4), round(acc, 4)))
        if l_.item() < best - 1e-4:
            best, best_state = l_.item(), {k_: v.clone() for k_, v in net.state_dict().items()}
    net.load_state_dict(best_state)
    say(f'PH train {tag} hidden {h} ({nparams(h)} params): {len(trq)} lists, held-out {len(ho)} lists; CE/top1 by epoch {hist} '
        f'-> epoch {min(hist, key=lambda e: e[1])[0]}')
    return net, best


@torch.no_grad()
def resid_corr(net, X):
    net.eval()
    return np.concatenate([net(torch.tensor(X[s:s + 512], device=dev)).cpu().numpy() for s in range(0, len(X), 512)])


# ---- evaluation (same folds and neutral prior as listwise_rerank.py) ----
zs = lambda a: (a - a.mean(1, keepdims=True)) / (a.std(1, keepdims=True) + 1e-9)
base = v_neu + args.lw_w * zs(Lv)
lw_ref = np.load(os.path.join(OUT_DIR, 'lw_' + args.lw_tag, 'val_scores_k20.npz'))['listwise'][:len(v_q)].astype(np.float64)
base_ref = v_neu + args.lw_w * zs(lw_ref)
fold = np.random.default_rng(0).permutation(len(v_q)) % 2
share = lambda S: np.take_along_axis(v_kn, np.argsort(-S, 1, kind='stable')[:, :10], 1).mean()
h_base, h_ref = r10(base, v_c, v_gold), r10(base_ref, v_c, v_gold)
say(f'PH base (neutral prior + {args.lw_w} z(lwx)): R@10 {h_base.mean():.4f} with recomputed lwx logits, {h_ref.mean():.4f} with the saved '
    f'lwx val scores (lwx report: .7670) | train-product share of top-10 {share(base):.3f} | in-list misses {int((v_in & ~h_base).sum())}')
LAMS = (0.1, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 5.0)

# ---- cue-type tags of val (gold, rival) pairs: which kind of review evidence could tell the two apart ----
# number/size: a number or size word of the reviews appears in the title+features of exactly one of the two products
# color: a color word of the reviews appears in exactly one of the two; brand: the reviews name the store of one of them
# (stores differ). Tags can overlap; 'none' = no tag. Cheap lexical tags, a description of the pairs, not a model input.
import re as _re
COLORS = set('black white red blue green yellow orange purple pink brown gray grey silver gold beige navy teal ivory cream tan khaki '
             'maroon turquoise aqua charcoal bronze copper rose coral lavender mint olive burgundy clear walnut espresso'.split())
SIZEW = set('small medium large xl xxl queen king twin full inch inches oz ounce quart quarts gallon liter cup cups pack pair piece '
            'pieces ft feet foot cm mm lb lbs pound pounds count'.split())
toks = lambda t: set(_re.findall(r'[a-z]+|\d+(?:\.\d+)?', t.lower()))
_pt = {}
def ptoks(i):
    if i not in _pt:
        _pt[i] = toks((cat[i].get('title') or '') + ' ' + clean(cat[i].get('features')))
    return _pt[i]
store = lambda i: (cat[i].get('store') or '').strip().lower()
pq, pg, pr, tag_num, tag_col, tag_brand = [], [], [], [], [], []
for qi in np.where(v_in)[0]:
    rtext = ' '.join(clean(r['text']) for r in train[v_q[qi]]['reviews']).lower(); rt = toks(rtext)
    rnum = {w for w in rt if w[0].isdigit() or w in SIZEW}; rcol = rt & COLORS
    g = int(np.argmax(v_c[qi] == v_gold[qi])); gi = int(v_gold[qi]); gt = ptoks(gi); sg = store(gi)
    for j in range(K):
        if j == g:
            continue
        ri = int(v_c[qi, j]); xo = gt ^ ptoks(ri); sr = store(ri)
        named = lambda s_: len(s_) >= 3 and _re.search(r'\b' + _re.escape(s_) + r'\b', rtext) is not None
        pq.append(qi); pg.append(g); pr.append(j)
        tag_num.append(bool(rnum & xo)); tag_col.append(bool(rcol & xo)); tag_brand.append(sg != sr and (named(sg) or named(sr)))
pq, pg, pr = map(np.array, (pq, pg, pr))
TAGS = {'number/size': np.array(tag_num), 'color': np.array(tag_col), 'brand': np.array(tag_brand)}
TAGS['none'] = ~(TAGS['number/size'] | TAGS['color'] | TAGS['brand'])
say('PH cue tags of val gold-vs-rival pairs: ' + ', '.join(f'{k_} {int(m_.sum())} ({m_.mean():.1%})' for k_, m_ in TAGS.items()) +
    f' of {len(pq)} pairs; rival above gold in the base: ' + ', '.join(f'{k_} {int((m_ & (base[pq, pr] > base[pq, pg])).sum())}' for k_, m_ in TAGS.items()))


def cue_report(tag, corr, final):
    """pair accuracy per cue type: head alone (gold's correction > rival's) on all pairs; on HARD pairs (rival above gold in the
    base) the share the head orders right, and the share the final CV2 score (base + per-fold lambda * z(corr)) fixes"""
    cg, cr = corr[pq, pg], corr[pq, pr]
    right = (cg > cr) + 0.5 * (cg == cr)
    hard = base[pq, pr] > base[pq, pg]; fixed = final[pq, pg] > final[pq, pr]
    say(f'PH_CUE {tag}: ' + ' | '.join(f'{k_}: head acc {right[m_].mean():.3f} (n {int(m_.sum())}), hard {int((m_ & hard).sum())} '
                                       f'head right {right[m_ & hard].mean() if (m_ & hard).any() else float("nan"):.3f} '
                                       f'fixed {fixed[m_ & hard].mean() if (m_ & hard).any() else float("nan"):.3f}' for k_, m_ in TAGS.items()))


def report(tag, corr):
    zc = zs(corr)
    res = {l: r10(base + l * zc, v_c, v_gold) for l in LAMS}
    cv = np.zeros(len(v_q), bool); picks = []; final = base.copy()
    for f in (0, 1):
        bl = max(res, key=lambda l: res[l][fold != f].mean()); picks.append(bl)
        # lambda = 0 allowed too: pick it when no lambda beats the base on the other fold
        if res[bl][fold != f].mean() <= h_base[fold != f].mean():
            cv[fold == f] = h_base[fold == f]; picks[-1] = 0
        else:
            cv[fold == f] = res[bl][fold == f]; final[fold == f] = (base + bl * zc)[fold == f]
    bl = max(res, key=lambda l: res[l].mean())
    rescued = int((v_in & ~h_base & cv).sum()); broken = int((h_base & ~cv).sum())
    say(f'PH_EVAL {tag}: in-sample ' + ' '.join(f'{l}:{v.mean():.4f}' for l, v in res.items()) +
        f' | CV2 {cv.mean():.4f} ({cv.mean() - h_base.mean():+.4f} vs base {h_base.mean():.4f}) lambda per fold {picks} | won {int((cv & ~h_base).sum())} '
        f'lost {broken} | in-list misses rescued {rescued}/{int((v_in & ~h_base).sum())} | train-product share top-10 {share(base + bl * zc):.3f} '
        f'(base {share(base):.3f}) | R@1 base {top1(base, v_c, v_gold).mean():.4f} -> {top1(base + bl * zc, v_c, v_gold).mean():.4f}')
    cue_report(tag, corr, final)
    np.savez(os.path.join(args.out, f'val_corr_{tag}.npz'.replace('[', '_').replace(']', '').replace(' ', '_').replace('/', '-')), qidx=v_q, cands=v_c, corr=corr.astype(np.float32), gold=v_gold)
    return cv.mean()


GRID, GRID_XF = args.hidden_grid.split(','), args.hidden_grid_xf.split(',')
say('PH capacities (train-query heads): ' + ', '.join(f'hidden {h} = {nparams(h)} params' for h in GRID) + f' (input {D} dims)')
say('PH capacities (val cross-fit heads): ' + ', '.join(f'hidden {h} = {nparams(h)} params' for h in GRID_XF))


def fit(kind, tag, xf, **kw):
    """train every capacity, keep the one with the lowest INNER held-out loss; also return the linear head as baseline"""
    fits = {}
    grid = GRID_XF if xf else GRID
    if xf:
        ho_frac, epochs, batch = args.ho_frac_xf, args.epochs_xf, (args.batch_xf if kind == 'pair' else 32)
    else:
        ho_frac, epochs, batch = args.ho_frac, args.epochs, (args.batch if kind == 'pair' else 256)
    for h in grid:
        fits[h] = (train_pair if kind == 'pair' else train_resid)(tag=tag, h=h, ho_frac=ho_frac, epochs=epochs, batch=batch, **kw)
    hb = min(fits, key=lambda h: fits[h][1])
    say(f'PH_CAPACITY {tag}: inner held-out loss ' + ' '.join(f'h{h}:{fits[h][1]:.4f}' for h in grid) + f' -> hidden {hb}')
    return hb, {h: f_[0] for h, f_ in fits.items()}


def corr_of(kind, net, X):
    return pair_corr(net, X) if kind == 'pair' else resid_corr(net, X)


vars_ = args.variants.split(',')
for vt in [v for v in vars_ if not v.endswith('XF')]:
    kind = 'pair' if vt in ('V1', 'V2') else 'resid'
    if kind == 'pair':
        tie = tie_pairs(t_c, t_gold, t_in, len(gp_t), np.random.default_rng(args.seed + 1)) if vt == 'V2' else None
        hb, nets = fit(kind, vt, False, X=Xt, C=t_c, G=t_gold, inlist=t_in, gp=gp_t, tie=tie)
    else:
        hb, nets = fit(kind, vt, False, X=Xt, L=Lt, C=t_c, G=t_gold, inlist=t_in, cosg=cos_t)
    for h, net in nets.items():               # every size is reported; '*' marks the one the inner held-out picked
        torch.save({'state': net.state_dict(), 'hidden': h, 'args': vars(args), 'D': D}, os.path.join(args.out, f'head_{vt}_{FT}_h{h}.pt'))
        report(f'{vt}[{FT}] h{h}{"*" if h == hb else ""}', corr_of(kind, net, Xv))

# cross-fitted on val: head trained on one val fold, applied to the other (no lwx-training-query bias).
# capacity and epoch are chosen on held-out queries INSIDE the training fold; the evaluation fold is never looked at.
xf = [v for v in vars_ if v.endswith('XF')]
if xf:
    cos_v = cos_to_gold(v_c, v_gold)
    for vt in xf:
        kind = 'pair' if vt in ('V1XF', 'V2XF') else 'resid'
        corr = np.zeros((len(v_q), K)); per = {h: np.zeros((len(v_q), K)) for h in GRID_XF}; hbs = []
        for f in (0, 1):
            sel = np.where(fold != f)[0]
            if kind == 'pair':
                gp, _, _ = make_pairs(v_c[sel], v_gold[sel], v_in[sel], None)
                tie = tie_pairs(v_c[sel], v_gold[sel], v_in[sel], len(gp), np.random.default_rng(args.seed + 1)) if vt == 'V2XF' else None
                hb, nets = fit(kind, f'{vt} fold{f}', True, X=Xv[sel], C=v_c[sel], G=v_gold[sel], inlist=v_in[sel], gp=gp, tie=tie)
            else:
                hb, nets = fit(kind, f'{vt} fold{f}', True, X=Xv[sel], L=Lv[sel], C=v_c[sel], G=v_gold[sel], inlist=v_in[sel], cosg=cos_v[sel])
            for h, net in nets.items():
                per[h][fold == f] = corr_of(kind, net, Xv[fold == f])
                torch.save({'state': net.state_dict(), 'hidden': h, 'args': vars(args), 'D': D}, os.path.join(args.out, f'head_{vt}_{FT}_h{h}_fold{f}.pt'))
            corr[fold == f] = per[hb][fold == f]; hbs.append(hb)
        report(f'{vt}[{FT}] picked h{hbs[0]}/h{hbs[1]}', corr)
        for h in GRID_XF:
            report(f'{vt}[{FT}] h{h}', per[h])
say('PH HEADS DONE')
