"""Per-review / per-sentence CE diagnostic (val only, no pipeline change).

Question: does the decisive cue get diluted when the CE reads the 5 reviews concatenated?  The pointwise CE
(epoch_02, same as the pipeline) scores every val query x top-K candidate (K=30 of the era-reranked list) three ways:
  full  = 5 reviews joined (pipeline input, max_len 1024)
  rev   = each review alone            (max_len 512)
  sent  = each sentence of each review (max_len 512; >MAXS sentences in a review are merged pairwise)
then aggregates (max / mean / soft-OR / shelf-variance weights, sentence->review by max) and adds each aggregate,
z-scored within the list, to the existing val scores with 2-fold CV over the weight.

  python ce_review_diag.py                      # score (GPU, resumable per stage) + evaluate
  python ce_review_diag.py --eval_only 1        # evaluate saved scores (CPU)
  python ce_review_diag.py --limit 8 --k 5      # smoke test
Output: v2_outputs/ce_review_diag/{full,rev,sent}.npz, log lines CRD_*, last line CE_REVIEW_DIAG DONE.
"""
import argparse, os, re, time
import numpy as np
from common import load_all, load_split, clean, OUT_DIR, set_seed

p = argparse.ArgumentParser()
p.add_argument('--dump', default=os.path.join(OUT_DIR, 'era_dump_val.npz'))
p.add_argument('--lw', default=os.path.join(OUT_DIR, 'lw_lwx', 'val_scores_k20.npz'), help='listwise val scores (optional base)')
p.add_argument('--ckpt', default=os.path.join(OUT_DIR, 'cross_epoch02_weights.pt'))
p.add_argument('--backbone', default='answerdotai/ModernBERT-base')
p.add_argument('--be_model', default=os.path.join(OUT_DIR, 'dense_val_rr01_model'), help='bi-encoder for the BE-picks-sentences variant')
p.add_argument('--be_doc', default=os.path.join(OUT_DIR, 'dense_val_rr01.npz'), help='doc_emb of the same bi-encoder')
p.add_argument('--k', type=int, default=30)
p.add_argument('--maxs', type=int, default=10, help='max sentences per review')
p.add_argument('--tok_budget', type=int, default=65536, help='padded tokens per batch')
p.add_argument('--limit', type=int, default=0)
p.add_argument('--eval_only', type=int, default=0)
p.add_argument('--out', default=os.path.join(OUT_DIR, 'ce_review_diag'))
args = p.parse_args()
set_seed(42)
os.makedirs(args.out, exist_ok=True)
say = lambda *a: print(*a, flush=True)

cat, train, test = load_all()
_, va_ids = load_split()
V = np.load(args.dump)
v_q, v_c, v_s, gold = V['qidx'], V['cands'], V['score'], V['gold']
assert all(str(s) == 'train' for s in V['split']) and all(train[q]['query_id'] in va_ids for q in v_q), 'val dump expected'
vo = np.argsort(-v_s, 1)
C = np.take_along_axis(v_c, vo, 1)[:, :args.k]
ERA = np.take_along_axis(v_s, vo, 1)[:, :args.k].astype(np.float64)
NEU = np.take_along_axis(V['Z'] + V['L_pred'], vo, 1)[:, :args.k].astype(np.float64) if 'Z' in V.files and 'L_pred' in V.files else None
KN = np.take_along_axis(V['known'], vo, 1)[:, :args.k].astype(bool) if 'known' in V.files else None
if args.limit:
    v_q, C, ERA, gold = v_q[:args.limit], C[:args.limit], ERA[:args.limit], gold[:args.limit]
    NEU = NEU[:args.limit] if NEU is not None else None
    KN = KN[:args.limit] if KN is not None else None
NQ, K = C.shape
say(f'CRD setup: {NQ} val queries x top-{K} (era order), gold in list {(C == gold[:, None]).any(1).mean():.4f}')


def split_sents(t, maxs):
    s = [x for x in re.split(r'(?<=[.!?])\s+', clean(t)) if x.strip()]
    out = []
    for x in s:                                   # glue fragments of < 3 words to the previous sentence
        if out and len(x.split()) < 3:
            out[-1] += ' ' + x
        else:
            out.append(x)
    out = out or [clean(t) or 'empty review']
    while len(out) > maxs:                        # merge neighbours pairwise until it fits
        out = [' '.join(out[i:i + 2]) for i in range(0, len(out), 2)]
    return out


REVS = [[r['text'].strip() or 'empty review' for r in train[q]['reviews']] for q in v_q]
NR = max(len(r) for r in REVS)
SENTS = [[split_sents(r, args.maxs) for r in rs] for rs in REVS]       # [q][review][sentence]


def metadata_text(item):   # identical to cross_rerank.py
    fields = [('title', 'Product'), ('store', 'Store'), ('features', 'Features'), ('description', 'Description')]
    parts = [f'{label}: {(item.get(key) or "").strip()}' for key, label in fields if (item.get(key) or '').strip()]
    return ' [SEP] '.join(parts) or 'Product metadata not available'


# ---------------- scoring ----------------
def score_stage(name, items, max_len):
    """items: list of (key tuple, query text); every key is scored against all K candidates of its query (key[0])."""
    f = os.path.join(args.out, f'{name}.npz')
    if os.path.exists(f):
        say(f'CRD {name}: reuse {f}'); return dict(np.load(f, allow_pickle=True))
    if os.environ.get('CRD_FAKE'):               # smoke test without a model: noisy scores that favour the gold a little
        rng = np.random.default_rng(len(items))
        S = rng.normal(0, 1, (len(items), K)).astype(np.float32)
        for n, (k_, _) in enumerate(items):
            S[n] += 1.5 * (C[k_[0]] == gold[k_[0]]) * (rng.random() < 0.4)
        out = dict(keys=np.array([k_ for k_, _ in items], dtype=np.int32), S=S, cands=C); np.savez(f, **out); return out
    import torch, torch.nn as nn
    from transformers import AutoConfig, AutoModel, AutoTokenizer
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    global _M
    if '_M' not in globals():
        tok = AutoTokenizer.from_pretrained(args.backbone, use_fast=True); tok.truncation_side = 'right'
        cfg = AutoConfig.from_pretrained(args.backbone)
        if hasattr(cfg, 'reference_compile'):
            cfg.reference_compile = False

        class ModernCross(nn.Module):
            def __init__(self, backbone):
                super().__init__(); self.encoder = backbone; self.ranking_head = nn.Linear(backbone.config.hidden_size, 1)

            def forward(self, ids, mask):
                h = self.encoder(input_ids=ids, attention_mask=mask, return_dict=True).last_hidden_state
                w = mask.unsqueeze(-1).to(h.dtype)
                return self.ranking_head((h * w).sum(1, dtype=torch.float32) / mask.sum(1, keepdim=True).clamp_min(1)).flatten()

        m = ModernCross(AutoModel.from_config(cfg, attn_implementation='sdpa'))
        st = torch.load(args.ckpt, map_location='cpu', weights_only=False)
        st = st.get('model_state_dict', st)
        m.load_state_dict({k_: v for k_, v in st.items() if not k_.startswith('aspect_heads')}, strict=True)
        m.to(dev).eval()
        _M = (tok, m, dev, torch)
    tok, m, dev, torch = _M
    cand_txt = {int(i): metadata_text(cat[int(i)]) for i in np.unique(C)}
    # token lengths for bucketing (one tokenizer pass per text)
    ql = [len(t) for t in tok([t for _, t in items], add_special_tokens=False)['input_ids']]
    cl = {i: len(t) for i, t in zip(cand_txt, tok(list(cand_txt.values()), add_special_tokens=False)['input_ids'])}
    pairs = [(n, j) for n in range(len(items)) for j in range(K)]
    L = np.array([min(max_len, ql[n] + cl[int(C[items[n][0][0], j])] + 3) for n, j in pairs])
    order = np.argsort(L, kind='stable')
    part = f + '.partial.npz'
    S = np.full(len(pairs), np.nan, np.float32)
    if os.path.exists(part):
        zp = np.load(part)
        if len(zp['S']) == len(S):
            S = zp['S'].copy(); say(f'CRD {name}: resume, {int((~np.isnan(S)).sum())} pairs done')
    order = order[np.isnan(S[order])]
    say(f'CRD {name}: {len(items)} query texts x {K} = {len(pairs)} pairs, {len(order)} left, mean len {L.mean():.0f} tok, max_len {max_len}')
    t0, b, nb = time.time(), 0, 0
    with torch.no_grad():
        while b < len(order):
            bs = max(8, min(1024, args.tok_budget // int(L[order[min(b + 1023, len(order) - 1)]])))
            idx = order[b:b + bs]
            A = [items[pairs[i][0]][1] for i in idx]
            B = [cand_txt[int(C[items[pairs[i][0]][0][0], pairs[i][1]])] for i in idx]
            enc = tok(A, text_pair=B, padding=True, truncation='longest_first', max_length=max_len,
                      return_token_type_ids=False, return_tensors='pt').to(dev)
            with torch.autocast(dev, dtype=torch.bfloat16, enabled=(dev == 'cuda')):
                S[idx] = m(enc['input_ids'], enc['attention_mask']).float().cpu().numpy()
            b += len(idx); nb += 1
            if nb % 200 == 0:
                np.savez(part + '.tmp.npz', S=S); os.replace(part + '.tmp.npz', part)
                el = time.time() - t0
                say(f'CRD {name}: {b}/{len(order)} pairs, {b / el:.0f} pairs/s, ETA {(len(order) - b) / (b / el) / 60:.1f} min')
    keys = np.array([k for k, _ in items], dtype=np.int32)
    out = dict(keys=keys, S=S.reshape(len(items), K), cands=C)
    np.savez(f, **out)
    if os.path.exists(part):
        os.remove(part)
    say(f'CRD {name}: done in {(time.time() - t0) / 60:.1f} min -> {f}')
    return out


if True:
    sep = ' [SEP] '
    full = score_stage('full', [((qi, 0, 0), sep.join(REVS[qi])) for qi in range(NQ)], 1024) if not args.eval_only else dict(np.load(os.path.join(args.out, 'full.npz')))
    rev = score_stage('rev', [((qi, r, 0), REVS[qi][r]) for qi in range(NQ) for r in range(len(REVS[qi]))], 512) if not args.eval_only else dict(np.load(os.path.join(args.out, 'rev.npz')))
    sent = score_stage('sent', [((qi, r, s), SENTS[qi][r][s]) for qi in range(NQ) for r in range(len(SENTS[qi]))
                                for s in range(len(SENTS[qi][r]))], 512) if not args.eval_only else dict(np.load(os.path.join(args.out, 'sent.npz')))


def be_stage():
    """cosine of every val sentence ('query: ' + sentence, as the BE encodes queries) with its query's K candidates"""
    f = os.path.join(args.out, 'be_sent.npz')
    if os.path.exists(f):
        return np.load(f)['S']
    if not (os.path.isdir(args.be_model) and os.path.exists(args.be_doc)):
        say(f'CRD note: no bi-encoder at {args.be_model} / {args.be_doc}; BE-pick variant skipped'); return None
    keys = sent['keys']
    if os.environ.get('CRD_FAKE'):
        S = (0.5 * sent['S'] + np.random.default_rng(5).normal(0, 1, sent['S'].shape)).astype(np.float32)
        np.savez(f, S=S); return S
    import torch, torch.nn.functional as Fn
    from transformers import AutoConfig, AutoModel, AutoTokenizer
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    tk = AutoTokenizer.from_pretrained(args.be_model)
    cf = AutoConfig.from_pretrained(args.be_model)
    if hasattr(cf, 'reference_compile'):
        cf.reference_compile = False
    be = AutoModel.from_pretrained(args.be_model, config=cf).to(dev).eval()
    D = np.load(args.be_doc)['doc_emb'].astype(np.float32)
    texts = ['query: ' + SENTS[qi][r][j] for qi, r, j in keys]
    E = np.zeros((len(texts), D.shape[1]), np.float32)
    order = np.argsort([len(t) for t in texts]); t0 = time.time()
    with torch.no_grad():
        for i in range(0, len(texts), 512):
            idx = order[i:i + 512]
            b = tk([texts[j] for j in idx], padding=True, truncation=True, max_length=128, return_tensors='pt').to(dev)
            with torch.autocast(dev, dtype=torch.bfloat16, enabled=(dev == 'cuda')):
                h = be(**b).last_hidden_state
            m_ = b['attention_mask'].unsqueeze(-1).to(h.dtype)
            E[idx] = Fn.normalize(((h * m_).sum(1) / m_.sum(1).clamp(min=1)).float(), dim=-1).cpu().numpy()
    S = np.einsum('nd,nkd->nk', E, D[C[keys[:, 0]]]).astype(np.float32)
    np.savez(f, S=S)
    say(f'CRD be_sent: {len(texts)} sentences encoded in {time.time() - t0:.0f}s -> {f}')
    return S


BE_S = be_stage()

# ---------------- evaluation ----------------
FULL = full['S'].astype(np.float64)
R = np.full((NQ, NR, K), np.nan)
for (qi, r, _), s in zip(rev['keys'], rev['S']):
    R[qi, r] = s
SR = np.full((NQ, NR, K), -np.inf)                 # per review: max over its sentences
SM = np.full((NQ, K), -np.inf)                     # max over all sentences
for (qi, r, _), s in zip(sent['keys'], sent['S']):
    SR[qi, r] = np.maximum(SR[qi, r], s); SM[qi] = np.maximum(SM[qi], s)
SR[np.isinf(SR)] = np.nan


def nanlse(X, ax, tau=1.0):
    m = np.nanmax(X, ax, keepdims=True)
    return (m + tau * np.log(np.nansum(np.exp((X - m) / tau), ax, keepdims=True))).squeeze(ax)


def shelf_w(X):
    """review weights from how unevenly a review scores the K candidates (std over candidates), softmax of its z over reviews"""
    sd = np.nanstd(X, 2)                                   # (NQ, NR)
    zz = (sd - np.nanmean(sd, 1, keepdims=True)) / (np.nanstd(sd, 1, keepdims=True) + 1e-9)
    w = np.where(np.isnan(sd), 0, np.exp(np.nan_to_num(zz)))
    w /= w.sum(1, keepdims=True)
    return np.nansum(w[:, :, None] * np.nan_to_num(X), 1)


def top2mean(X):
    s = -np.sort(-np.nan_to_num(X, nan=-1e9), 1)
    return s[:, :2].mean(1)


FEATS = {
    'full (5 joined)': FULL,
    'rev max': np.nanmax(R, 1), 'rev mean': np.nanmean(R, 1), 'rev softOR': nanlse(R, 1), 'rev top2 mean': top2mean(R),
    'rev shelf-w': shelf_w(R),
    'sent max (all)': SM, 'sent->rev max, mean': np.nanmean(SR, 1), 'sent->rev max, softOR': nanlse(SR, 1),
    'sent->rev max, shelf-w': shelf_w(SR),
}


def z(X):
    return (X - X.mean(1, keepdims=True)) / (X.std(1, keepdims=True) + 1e-9)


def r10(S):
    top = np.take_along_axis(C, np.argsort(-S, 1, kind='stable')[:, :10], 1)
    return (top == gold[:, None]).any(1)


def share(S):
    return np.take_along_axis(KN, np.argsort(-S, 1, kind='stable')[:, :10], 1).mean() if KN is not None else float('nan')


inlist = (C == gold[:, None]).any(1)
gpos = np.where(inlist, np.argmax(C == gold[:, None], 1), -1)

# distribution shift: one review vs the 5-review input
say(f'CRD SHIFT: score mean/std full {FULL.mean():.2f}/{FULL.std():.2f} | one review {np.nanmean(R):.2f}/{np.nanstd(R):.2f} | one sentence '
    f'{np.nanmean(sent["S"]):.2f}/{np.nanstd(sent["S"]):.2f} | corr(full, rev mean) {np.corrcoef(FULL.ravel(), np.nanmean(R, 1).ravel())[0, 1]:.3f}')
per_rev = np.stack([r10(np.nan_to_num(R[:, r], nan=-1e9)) for r in range(NR)], 1)          # (NQ, NR)
say(f'CRD ALONE (CE only, top-{K} list, R@10): full {r10(FULL).mean():.4f} | single review avg {per_rev.mean():.4f} | '
    f'ORACLE any single review {per_rev.any(1).mean():.4f} | queries where full misses but some review hits {(per_rev.any(1) & ~r10(FULL)).mean():.4f}')

# ---- pre-filter simulation (Alex): could a cheap filter keep the decisive sentence so the CE scores only kept ones?
# decisive sentence of a query = the sentence with the largest CE margin (gold - best other candidate); only gold-in-list queries
from collections import Counter
WRD = re.compile(r"[a-z]{3,}")
df = Counter()
for q in test:                                     # document frequency over test reviews (no labels used)
    for r in q['reviews']:
        df.update(set(WRD.findall(clean(r['text']).lower())))
NDOC = 5 * len(test)
idf = lambda t: (lambda w: np.mean([np.log(NDOC / (1 + df[x])) for x in w]) if w else 0.0)(WRD.findall(t.lower()))
skeys, sS = sent['keys'], sent['S'].astype(np.float64)
s_idf = np.array([idf(SENTS[qi][r][j]) for qi, r, j in skeys])
s_len = np.array([len(SENTS[qi][r][j].split()) for qi, r, j in skeys])
s_spread = sS.std(1)                               # CE spread over candidates (needs the CE: upper bound for a learned filter)
s_rand = np.random.default_rng(3).random(len(skeys))
by_q = {}
for n, (qi, r, j) in enumerate(skeys):
    by_q.setdefault(int(qi), []).append(n)
dec = {}
for qi, ns in by_q.items():
    if gpos[qi] < 0 or len(ns) < 2:
        continue
    X = sS[ns]; g = X[:, gpos[qi]]; oth = np.delete(X, gpos[qi], 1).max(1)
    dec[qi] = ns[int(np.argmax(g - oth))]
say(f'\nCRD FILTER: {len(dec)} queries with gold in list and >= 2 sentences; sentences per query median {np.median([len(v) for v in by_q.values()]):.0f}')
for keep in (0.3, 0.5):
    for fname, sc in [('random', s_rand), ('rare words (mean idf)', s_idf), ('length', s_len), ('CE spread (oracle-ish)', s_spread)]:
        surv, SMk = [], np.full((NQ, K), -np.inf)
        for qi, ns in by_q.items():
            ns = np.array(ns); m_ = max(1, int(round(keep * len(ns))))
            kept = ns[np.argsort(-sc[ns], kind='stable')[:m_]]
            if qi in dec:
                surv.append(dec[qi] in set(kept.tolist()))
            SMk[qi] = sS[kept].max(0)
        r_ = r10(SMk)
        say(f'CRD FILTER keep {keep:.0%} by {fname:24s}: decisive sentence kept {np.mean(surv):.3f} | sent max over kept, CE alone R@10 {r_.mean():.4f} (all sentences {r10(SM).mean():.4f})')

# ---- BE picks the sentences (Alex): per (query, candidate) the bi-encoder chooses its top-k sentences, the CE scores only those
BEPICK = {}
if BE_S is not None:
    agree_all, agree_gold, cont3 = [], [], []
    feats = {k_: np.full((NQ, K), -np.inf) for k_ in (1, 2, 3)}
    for qi, ns in by_q.items():
        ns = np.array(ns); ce, bs_ = sS[ns], BE_S[ns]                     # (n_sent, K)
        rk = np.argsort(-bs_, 0, kind='stable')                            # sentences by BE score, per candidate
        best_ce = np.argmax(ce, 0)
        agree_all.append((rk[0] == best_ce).mean())
        if gpos[qi] >= 0:
            agree_gold.append(rk[0, gpos[qi]] == best_ce[gpos[qi]]); cont3.append(best_ce[gpos[qi]] in rk[:3, gpos[qi]])
        for k_ in feats:
            feats[k_][qi] = np.take_along_axis(ce, rk[:k_], 0).max(0)
    nsent = np.median([len(v) for v in by_q.values()])
    say(f'\nCRD BEPICK: BE top-1 sentence = CE best sentence for {np.mean(agree_all):.3f} of (query, candidate) pairs '
        f'(random pick ~{1 / nsent:.3f}); at the gold candidate {np.mean(agree_gold):.3f}; CE best within BE top-3 at gold {np.mean(cont3):.3f}')
    for k_, F_ in feats.items():
        BEPICK[f'BE-picked top-{k_} sent, CE max'] = F_
        say(f'CRD BEPICK k={k_} ({k_ * K} CE pairs per query): CE alone R@10 {r10(F_).mean():.4f} (all sentences {r10(SM).mean():.4f}, full {r10(FULL).mean():.4f})')
    bm = np.full((NQ, K), -np.inf)
    for qi, ns in by_q.items():
        bm[qi] = BE_S[ns].max(0)
    BEPICK['BE sent max (no CE)'] = bm
FEATS.update(BEPICK)

# ---- pick agreement (Alex's pilot): do BE / BM25 / BE+BM25 find the same meaningful sentence as the CE?
# reference = the CE's decisive sentence for the gold (largest CE margin gold - best other candidate), and the CE's top sentence for the gold
WTOK = re.compile(r"[a-z0-9]+")
cand_tok = {int(i): WTOK.findall(metadata_text(cat[int(i)]).lower()) for i in np.unique(C)}
dfc = Counter()
for c_ in cat:
    dfc.update(set(WTOK.findall(metadata_text(c_).lower())))
avgdl = np.mean([len(v) for v in cand_tok.values()])
def bm25(sent_t, doc_t, k1=1.2, b=0.75):
    tf = Counter(doc_t); dl = len(doc_t); sc = 0.0
    for w in set(WTOK.findall(sent_t.lower())):
        if tf[w]:
            idf_ = np.log(1 + (len(cat) - dfc[w] + .5) / (dfc[w] + .5))
            sc += idf_ * tf[w] * (k1 + 1) / (tf[w] + k1 * (1 - b + b * dl / avgdl))
    return sc
BM_S = np.zeros_like(sS)
for n, (qi, r, j) in enumerate(skeys):
    BM_S[n] = [bm25(SENTS[qi][r][j], cand_tok[int(c_)]) for c_ in C[qi]]
def zq(X, ns):                                         # z over a query's (sentence, candidate) block
    B_ = X[ns]; return (B_ - B_.mean()) / (B_.std() + 1e-9)
methods = {'CE (top sentence)': lambda ns: sS[ns], 'BM25': lambda ns: BM_S[ns], 'random': lambda ns: s_rand[ns][:, None] + 0 * sS[ns]}
if BE_S is not None:
    methods['BE'] = lambda ns: BE_S[ns]
    methods['BE+BM25 (z sum)'] = lambda ns: zq(BE_S, ns) + zq(BM_S, ns)
rows_ = []
for qi, ns in by_q.items():
    if qi not in dec:
        continue
    ns = np.array(ns); g = gpos[qi]
    ref_dec = int(np.where(ns == dec[qi])[0][0])
    rev_of = np.array([skeys[n][1] for n in ns])
    out_ = {}
    for mname, fn in methods.items():
        X = fn(ns)
        top_g = np.argsort(-X[:, g], kind='stable')                  # sentences most similar to the gold
        marg = X[:, g] - np.delete(X, g, 1).max(1)                   # sentences that separate gold from the best rival
        top_m = np.argsort(-marg, kind='stable')
        out_[mname] = (ref_dec in top_g[:1], ref_dec in top_g[:3], ref_dec in top_m[:1], ref_dec in top_m[:3],
                       rev_of[top_m[0]] == rev_of[ref_dec])
    rows_.append(out_)
say(f'\nCRD PICK: {len(rows_)} queries (gold in top-{K}), reference = CE decisive sentence (largest CE margin gold vs best rival); '
    f'sentences per query median {np.median([len(by_q[q]) for q in dec]):.0f}')
say('CRD PICK columns: hit@1 / hit@3 when the method ranks sentences by similarity to the gold | hit@1 / hit@3 by its own gold-vs-rival margin | same review as reference (margin pick)')
for mname in methods:
    a = np.array([r_[mname] for r_ in rows_], float).mean(0)
    say(f'CRD PICK {mname:20s} sim-to-gold {a[0]:.3f} / {a[1]:.3f} | margin {a[2]:.3f} / {a[3]:.3f} | same review {a[4]:.3f}')

bases = [('era prior (kde)', ERA)]
if NEU is not None:
    bases.insert(1, ('neutral prior top-20', NEU[:, :20]))
if NEU is not None:
    bases.insert(0, ('neutral prior', NEU))
if os.path.exists(args.lw) and NEU is not None:
    W = np.load(args.lw)
    pos = {int(q): i for i, q in enumerate(W['qidx'])}
    LW = np.full((NQ, K), np.nan)
    for qi in range(NQ):
        i = pos.get(int(v_q[qi]))
        if i is None:
            continue
        mp = dict(zip(W['cands'][i].tolist(), W['listwise'][i].tolist()))
        LW[qi] = [mp.get(int(c), np.nan) for c in C[qi]]
    k20 = ~np.isnan(LW).any(0)
    if k20.sum() >= 10 and not np.isnan(LW[:, k20]).any():
        kk = int(k20.sum())          # evaluated on the top-kk list only (z over those columns; padding would squash the base)
        bases.append((f'neutral + 0.5 lwx (top-{kk})', z(NEU[:, :kk]) + 0.5 * z(LW[:, :kk])))
    else:
        say('CRD note: listwise file does not cover the same top-20; lwx base skipped')
else:
    say(f'CRD note: no {args.lw}; lwx base skipped')

lams = [0.1, 0.2, 0.3, 0.5, 0.8, 1.2, 2.0, 3.0]
fold = np.random.default_rng(0).permutation(NQ) % 2
lams = [0.02, 0.05] + lams
C_all, KN_all = C, KN
for bname, B in bases:
    kc = B.shape[1]; C = C_all[:, :kc]; KN = KN_all[:, :kc] if KN_all is not None else None
    Zb = z(B); r0 = r10(Zb)
    say(f'\nCRD BASE {bname}: R@10 {r0.mean():.4f}  train-product share of top-10 {share(Zb):.3f}')
    for fname, F in FEATS.items():
        F = F[:, :kc]
        Zf = z(np.nan_to_num(F, nan=np.nanmin(F)))
        res = {l: r10(Zb + l * Zf) for l in lams}
        best = max(lams, key=lambda l: res[l].mean())
        cv = np.zeros(NQ, bool)
        for h in (0, 1):
            msk = fold == h
            lb = max(lams, key=lambda l: res[l][~msk].mean()); cv[msk] = res[lb][msk]
        d = cv.astype(float) - r0
        bs_ = np.random.default_rng(1).integers(0, NQ, (1000, NQ))
        ci = np.percentile(d[bs_].mean(1), [2.5, 97.5]) * 100
        say(f'CRD {bname} + {fname:24s} alone {r10(Zf).mean():.4f} | best lam {best} {res[best].mean():.4f} | CV2 {cv.mean():.4f} '
            f'({(cv.mean() - r0.mean()) * 100:+.2f}pt, CI95 [{ci[0]:+.2f},{ci[1]:+.2f}], won {(cv & ~r0).sum()} lost {(~cv & r0).sum()}) '
            f'| train share {share(Zb + best * Zf):.3f}')
say('CE_REVIEW_DIAG DONE')
