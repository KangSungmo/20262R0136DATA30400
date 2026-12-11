"""Val diagnostic: can the different biases of the models be combined in the fusion?  CPU only.

Called from fuse.py --mode val --bias_diag 1 (it reuses fuse.py's candidate union, features and
inverted softmax, so every number is computed exactly like the pipeline's final fusion).

Sections (every fused number = same weight/(a,t) search as fuse.py; CV2 = tuned on one half of the
val queries, scored on the other half, same split as fuse.py --cv; paired against the main fusion):
  S0  how different are the CE versions?  CE-alone R@10, won/lost, oracle, z-blends
  S1  one CE signal = z-average of a subset of CE versions
  S2  CE versions as SEPARATE fused signals (free weights)
  S3  cascade: the second CE only scores the first pass's final top-K (cost K/50 of a full second CE)
  S4  remove ce_r1's known bias: + beta * log(1 + times the item was a training negative)
  S5  hub correction per signal (inverted softmax on each signal before the fusion)
  S6  item-conditional trust: BM25 / BE weight depends on the product text length
  S7  saves union files (main + blends with old + top-20 cascades + debiased) so era_rerank.py can score them after the date rerank
Lines to read start with "BIAS". BIAS_SECTIONS=S3,S4 reruns only those sections.
"""
import json, os
import numpy as np

AT = [(a, t) for a in (0.4, 0.6, 0.8, 1.0) for t in (0.3, 0.5, 0.7, 1.0, 1.5, 2.0)]


def run(g):
    args, feats, valid, Cs, N, n_eval, gold = (g[k] for k in ('args', 'feats', 'valid', 'Cs', 'N', 'n_eval', 'gold'))
    zscore, inv_softmax, cr, has, OUT, val_rows, names = (g[k] for k in ('zscore', 'inv_softmax', 'cr', 'has', 'OUT_DIR',
                                                                        'val_rows', 'names'))
    assert len(feats) == 3 and names[0] == 'bm25' and names[2] == 'cross', f'need bm25 + one BE + cross, got {names}'
    nq, L = Cs.shape
    has = has & valid                                                  # padded columns can alias item 0
    V, Cv = valid[:n_eval], Cs[:n_eval]
    vf = valid.astype(np.float32)
    nval = vf.sum(1, keepdims=True)
    rng = np.random.default_rng(0)
    fold = np.random.default_rng(0).permutation(n_eval) % 2          # same split as fuse.py --cv
    SELS = [np.arange(n_eval), np.where(fold != 0)[0], np.where(fold != 1)[0]]

    def say(*a):
        print('BIAS', *a, flush=True)

    def hits(score):
        s = np.where(V, score[:n_eval], -np.inf)
        o = np.argsort(-s, 1)[:, :10]
        return (np.take_along_axis(Cv, o, 1) == gold[:, None]).any(1)

    def Z(x):
        return zscore(np.where(valid, x, 0)).astype(np.float32)

    class Feats:
        """a feature set; fused(w) = per-row z-score of the weighted sum (as fuse.py's fused())"""
        def __init__(self, fl):
            self.fl = [f.astype(np.float32) for f in fl]
            k = len(fl)
            self.cov = np.zeros((nq, k, k), np.float32)
            for i in range(k):
                for j in range(i, k):
                    self.cov[:, i, j] = self.cov[:, j, i] = (self.fl[i] * self.fl[j] * vf).sum(1) / nval[:, 0]
            self.mu = np.stack([(f * vf).sum(1) / nval[:, 0] for f in self.fl], 1)

        def fused(self, w):
            w = np.asarray(w, np.float32)
            s = sum(wi * f for wi, f in zip(w, self.fl) if wi)
            m = self.mu @ w
            var = np.einsum('i,qij,j->q', w, self.cov, w) - m ** 2
            return np.where(valid, (s - m[:, None]) / np.sqrt(var + 1e-9)[:, None], 0)

    class Fam:
        """family of configs (label, Feats, weight grid); search = fuse.py's two-step search over all configs"""
        def __init__(self, configs):
            self.cfg = configs
            self.cache = {}
            self.last = (None, None)

        def h(self, ci, wi, a, t):
            k = (ci, wi, a, t)
            if k not in self.cache:
                if self.last[0] != (ci, wi):
                    self.last = ((ci, wi), self.cfg[ci][1].fused(self.cfg[ci][2][wi]))
                self.cache[k] = hits(inv_softmax(self.last[1], a, t))
            return self.cache[k]

        def search(self, sel):
            best = (0, None)
            for ci, (_, _, grid) in enumerate(self.cfg):
                for wi in range(len(grid)):
                    rc = self.h(ci, wi, 0.8, 1.0)[sel].mean()
                    if rc > best[0]:
                        best = (rc, (ci, wi, 0.8, 1.0))
            ci, wi = best[1][:2]
            for a, t in AT:
                rc = self.h(ci, wi, a, t)[sel].mean()
                if rc > best[0]:
                    best = (rc, (ci, wi, a, t))
            return best

        def result(self):
            b = self.search(SELS[0])
            oof = np.zeros(n_eval, bool)
            for f in (0, 1):
                bf = self.search(SELS[1 + f])
                oof[fold == f] = self.h(*bf[1])[fold == f]
            ci, wi, a, t = b[1]
            return dict(ins=self.h(*b[1]), cv=oof, label=self.cfg[ci][0], w=[float(x) for x in self.cfg[ci][2][wi]],
                        a=a, t=t, feats=self.cfg[ci][1])

    def paired(a, b):
        d = b.astype(float) - a.astype(float)
        bs = [d[rng.integers(len(d), size=len(d))].mean() for _ in range(2000)]
        lo, hi = np.percentile(bs, [2.5, 97.5])
        return f'{100 * d.mean():+.2f}pt CI95 [{100 * lo:+.2f},{100 * hi:+.2f}] won {int((b & ~a).sum())} lost {int((a & ~b).sum())}'

    SECT = set(os.environ.get('BIAS_SECTIONS', 'S1,S2,S3,S4,S5,S6').split(',')) | {'REPRO'}   # rerun single sections
    MAIN = {}
    RES = {}

    def report(sec, name, configs):
        if sec not in SECT:
            return None
        r = Fam(configs).result()
        RES[name] = r
        ref = f' | CV vs main {paired(MAIN["cv"], r["cv"])}' if MAIN else ''
        say(f'{sec} {name:34s} in-sample {r["ins"].mean():.4f} CV2 {r["cv"].mean():.4f}{ref} | best {r["label"]} '
            f'w {r["w"]} a {r["a"]} t {r["t"]}')
        return r

    steps = np.round(np.arange(0, 1.01, 0.1), 2)
    G3 = [[float(a), float(b), round(float(1 - a - b), 2)] for a in steps for b in steps if a + b <= 1 + 1e-9]

    # ------------------------------------------------------------------ repro of the main fusion
    bm_f, be_f, ce_native = feats
    MAIN.update(report('REPRO', 'main (pipeline features)', [('main', Feats([bm_f, be_f, ce_native]), G3)]))
    # local grid around the main weights (for the families with an extra knob)
    G3L = [w for w in G3 if abs(w[0] - MAIN['w'][0]) < 0.11 and abs(w[1] - MAIN['w'][1]) < 0.11]
    say('REPRO expect in-sample 0.7310 and CV2 0.7255 with the dense_val BE + epoch_02 CE')

    # ------------------------------------------------------------------ CE versions on the val lists
    def load_ce(path):
        z = np.load(path)
        return {(str(sp), int(q)): (c, s) for sp, q, c, s in zip(z['split'], z['qidx'], z['cands'], z['scores'])}

    ce_files = dict(x.split('=', 1) for x in args.ce)
    assert 'old' in ce_files, '--ce old=<val_cross.npz> is required'
    raw = {n: load_ce(f) for n, f in ce_files.items()}
    K = len(raw['old'][('train', int(val_rows[0]))][0])
    LC = np.stack([raw['old'][('train', int(i))][0] for i in val_rows]).astype(np.int64)
    LS = {}
    for n, d in raw.items():
        for i in val_rows:
            assert np.array_equal(d[('train', int(i))][0], raw['old'][('train', int(i))][0]), f'{n}: lists differ from old'
        LS[n] = np.stack([d[('train', int(i))][1] for i in val_rows]).astype(np.float64)
    pos = np.zeros((n_eval, K), np.int64)
    for r in range(n_eval):
        col = {int(c): j for j, c in enumerate(Cs[r]) if valid[r, j]}
        pos[r] = [col[int(c)] for c in LC[r]]
    ar = np.arange(n_eval)[:, None]
    assert has[:n_eval].sum() == n_eval * K and has[ar, pos].all(), 'pipeline cross feature must be the old CE on the same lists'
    assert np.allclose(cr[ar, pos], LS['old'], atol=1e-4), '--cross val file must be the same as --ce old'

    def rowz(S):
        return (S - S.mean(1, keepdims=True)) / (S.std(1, keepdims=True) + 1e-9)

    LZ = {n: rowz(S) for n, S in LS.items()}
    glist = LC == gold[:, None]
    inl = glist.any(1)

    def alone(Zl):
        o = np.argsort(-Zl, 1)[:, :10]
        return np.take_along_axis(glist, o, 1).any(1)

    say(f'S0 lists {n_eval} x {K}; gold in list {inl.mean():.4f}')
    A = {n: alone(z) for n, z in LZ.items()}
    for n in LZ:
        grank = np.where(inl, (LZ[n] > (LZ[n] * glist).sum(1, keepdims=True)).sum(1), np.nan)
        say(f'S0 CE alone {n:8s} R@10 {A[n].mean():.4f} R@1 {np.nanmean(grank == 0):.4f} mean gold rank {np.nanmean(grank):.2f}'
            + ('' if n == 'old' else f' | vs old won {int((A[n] & ~A["old"]).sum())} lost {int((A["old"] & ~A[n]).sum())}'
               f' | z corr with old {np.corrcoef(LZ[n].ravel(), LZ["old"].ravel())[0, 1]:.3f}'
               f' | top-10 overlap with old {np.mean([len(set(a) & set(b)) for a, b in zip(np.argsort(-LZ[n], 1)[:, :10].tolist(), np.argsort(-LZ["old"], 1)[:, :10].tolist())]) / 10:.3f}'))
    nm = list(LZ)
    subsets = [s for r in range(1, len(nm) + 1) for s in __import__('itertools').combinations(nm, r)]
    for s in subsets:
        if len(s) > 1:
            b = alone(sum(LZ[n] for n in s) / len(s))
            say(f'S0 z-blend {"+".join(s):14s} CE alone R@10 {b.mean():.4f} (vs old {paired(A["old"], b)}) | '
                f'oracle any-of {np.any([A[n] for n in s], 0).mean():.4f}')

    # test rows: list z of the old CE (the only CE with test scores); val rows: the requested variant
    hasf = has.astype(np.float64)
    cnt = np.maximum(hasf.sum(1, keepdims=True), 1)
    m_ = (cr * hasf).sum(1, keepdims=True) / cnt
    sd_ = np.sqrt((((cr - m_) ** 2) * hasf).sum(1, keepdims=True) / cnt)
    ZB = np.where(has, (cr - m_) / (sd_ + 1e-9), np.nan)

    def ce_feature(Zl):
        """Zl: (n_eval, K) list scores (z units) for the val rows -> fused feature over the union"""
        X = ZB.copy()
        X[ar, pos] = Zl
        lo = np.nanmin(np.where(has, X, np.nan), 1, keepdims=True) - 1.0
        return Z(np.where(has, X, np.where(np.isnan(lo), 0, lo)))

    CEF = {n: ce_feature(z) for n, z in LZ.items()}
    report('S1', 'old (list-z definition)', [('old', Feats([bm_f, be_f, CEF['old']]), G3)])
    for s in subsets:
        if s != ('old',):
            f = ce_feature(sum(LZ[n] for n in s) / len(s))
            report('S1', 'CE = z-avg ' + '+'.join(s), [('+'.join(s), Feats([bm_f, be_f, f]), G3)])

    # ------------------------------------------------------------------ S2 separate CE signals
    def grid_multi(k):
        out = []
        for a in (0.0, 0.1, 0.2):
            for b in (0.3, 0.4, 0.5, 0.6, 0.7):
                tot = int(round((1 - a - b) * 10))
                for c in __import__('itertools').product(range(tot + 1), repeat=k - 1):
                    if sum(c) <= tot:
                        out.append([a, b] + [x / 10 for x in c] + [(tot - sum(c)) / 10])
        return out
    for s in subsets:
        if len(s) > 1:
            report('S2', 'separate signals ' + '+'.join(s), [('+'.join(s), Feats([bm_f, be_f] + [CEF[n] for n in s]),
                                                              grid_multi(len(s)))])

    # ------------------------------------------------------------------ S3 cascade
    FIN = inv_softmax(Feats([bm_f, be_f, ce_native]).fused(MAIN['w']), MAIN['a'], MAIN['t'])[:n_eval]
    FINl = FIN[ar, pos]
    rank1 = np.argsort(np.argsort(-FINl, 1), 1)                        # first-pass final rank inside the CE list
    say(f'S3 first pass = main final ranking; gold in its top-K: ' +
        ' '.join(f'{k}:{(glist & (rank1 < k)).any(1).mean():.4f}' for k in (10, 15, 20, 30, 50)))
    for n in nm:
        if n == 'old':
            continue
        for k in (10, 15, 20, 30):
            mk = rank1 < k
            zo, zn = LZ['old'], LS[n]
            mo = (zo * mk).sum(1, keepdims=True) / k; so = np.sqrt((((zo - mo) ** 2) * mk).sum(1, keepdims=True) / k)
            mn = (zn * mk).sum(1, keepdims=True) / k; sn = np.sqrt((((zn - mn) ** 2) * mk).sum(1, keepdims=True) / k)
            zn2 = (zn - mn) / (sn + 1e-9) * so + mo                    # new CE mapped onto the old CE's scale inside the top-K
            f = ce_feature(np.where(mk, 0.5 * zo + 0.5 * zn2, zo))
            report('S3', f'cascade old + {n} on top-{k} ({k * 2}% cost)', [(f'{n}@{k}', Feats([bm_f, be_f, f]), G3)])

    # ------------------------------------------------------------------ S4 ce_r1 bias removal
    if args.negs:
        gz = np.load(args.negs)['groups']
        uses = np.bincount(gz[:, 1:1 + args.negs_hard].ravel(), minlength=N)
        ul = uses[LC]
        fl = np.log1p(ul); flc = fl - fl.mean(1, keepdims=True)
        tgt = args.negs_name
        d = LZ[tgt] - LZ['old']
        slope = float((d * flc).sum() / (flc ** 2).sum())
        say(f'S4 {tgt} minus old (list z) by times the item was a hard negative in training: ' +
            ' '.join(f'{lab}:{d[m].mean():+.3f}(n={int(m.sum())})' for lab, m in (('0x', ul == 0), ('1x', ul == 1),
                     ('2-3x', (ul >= 2) & (ul <= 3)), ('4x+', ul >= 4))) + f' | gold {d[glist].mean():+.3f}'
            f' | slope on log1p(uses) {slope:+.3f} -> natural beta {-slope:.2f}')
        betas = sorted({0.05, 0.1, 0.2, 0.3, 0.5, round(-slope, 2)} - {0.0})
        for b in betas:
            say(f'S4 CE alone: {tgt} + {b}*log1p(uses) R@10 {alone(LZ[tgt] + b * flc).mean():.4f} | '
                f'old - {b}*log1p(uses) R@10 {alone(LZ["old"] - b * flc).mean():.4f}   (old {A["old"].mean():.4f}, {tgt} {A[tgt].mean():.4f})')
        report('S4', f'{tgt} debiased (beta in search)',
               [(f'beta {b}', Feats([bm_f, be_f, ce_feature(rowz(LZ[tgt] + b * flc))]), G3) for b in [0.0] + betas])
        report('S4', 'old with popularity penalty',
               [(f'beta {b}', Feats([bm_f, be_f, ce_feature(rowz(LZ['old'] - b * flc))]), G3) for b in [0.0] + betas])
        report('S4', f'z-avg old + debiased {tgt}',
               [(f'beta {b}', Feats([bm_f, be_f, ce_feature(0.5 * LZ['old'] + 0.5 * rowz(LZ[tgt] + b * flc))]), G3)
                for b in [0.0] + betas])

    # ------------------------------------------------------------------ S5 per-signal hub correction
    def pinv(f, a):
        return f if a == 0 else Z(inv_softmax(f, a, 1.0))
    cfg = []
    for ab in (0.0, 0.5):
        for ad in (0.0, 0.5):
            for ac in (0.0, 0.5):
                cfg.append((f'invs bm25 {ab} BE {ad} CE {ac}', Feats([pinv(bm_f, ab), pinv(be_f, ad), pinv(ce_native, ac)]), G3))
    report('S5', 'per-signal inverted softmax', cfg)

    # ------------------------------------------------------------------ S6 item-conditional trust (product text length)
    from common import doc_text
    dl = np.log1p(np.array([len(doc_text(c).split()) for c in g['cat']], np.float32))
    dls = ((dl - dl.mean()) / dl.std())[Cs].astype(np.float32)
    G4 = [w + [0.0] for w in G3L] + [w[:3] + [x] for w in G3L for x in (-0.1, -0.05, 0.05, 0.1)]
    for lab, f4 in (('BM25 x text length', bm_f * dls), ('BE x text length', be_f * dls), ('CE x text length', ce_native * dls),
                    ('text length prior', Z(dls))):
        report('S6', lab, [(lab, Feats([bm_f, be_f, ce_native, np.where(valid, f4, 0)]), G4)])

    # ------------------------------------------------------------------ S7 unions for the date rerank
    def save_union(tag, r):
        sc = inv_softmax(r['feats'].fused(r['w']), r['a'], r['t'])[:n_eval]
        p = os.path.join(OUT, f'union_val_bias_{tag}.npz')
        np.savez(p, split=np.array(['train'] * n_eval), qidx=np.array(val_rows), cands=Cv.astype(np.int32), valid=V,
                 base=np.where(V, sc, 0).astype(np.float32), gold=gold.astype(np.int32))
        say(f'S7 saved {p}  ({tag}: {r["label"]}, in-sample {r["ins"].mean():.4f})')
    save_union('main', MAIN)
    for tag, key in [(k.replace('CE = z-avg ', 'zavg_').replace('+', '_'), k) for k in RES
                     if k.startswith('CE = z-avg old+')] + \
                    [('cascade_' + k.split('old + ')[1].split(' (')[0].replace(' on top-', '_k'), k) for k in RES
                     if k.startswith('cascade') and 'top-20' in k] + \
                    [('debias', k) for k in RES if k.endswith('debiased (beta in search)')]:
        save_union(tag, RES[key])
    json.dump({k: dict(in_sample=r['ins'].astype(int).tolist(), cv=r['cv'].astype(int).tolist(), label=r['label'], w=r['w'],
                       a=r['a'], t=r['t']) for k, r in RES.items()},
              open(os.path.join(OUT, 'bias_diag_hits.json'), 'w'))
    say('wrote', os.path.join(OUT, 'bias_diag_hits.json'))
    say('DIAG DONE')
