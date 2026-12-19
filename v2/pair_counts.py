"""CPU-only counts for the pair-model data composition (no training, no GPU).
Reads the lists and lwx logits saved by lw_pairhead.py --stage feats.
  python pair_counts.py            (run from v2/)
Rankings: CE = CE epoch_02 score. COMB(train) = z(CE) + 0.5 z(lwx) inside the CE top-20 (train has no date prior);
COMB(val) = class-neutral prior + 0.5 z(lwx) on the final top-20 = the .7670 base. Val 'CE' = CE score of the final top-20."""
import json, os, sys
import numpy as np
from common import load_all, load_split, OUT_DIR

K, NP, W = 20, 10, 0.5
cat, train, test = load_all()
item_index = {c['item_id']: i for i, c in enumerate(cat)}
tr_ids, va_ids = load_split()
P = os.path.join(OUT_DIR, 'lw_pairhead')
zs = lambda a: (a - a.mean(1, keepdims=True)) / (a.std(1, keepdims=True) + 1e-9)
say = lambda *a: print(*a, flush=True)

# ---- train ----
T = np.load(os.path.join(OUT_DIR, 'train_cross_top50.npz'))
keep = np.array([train[q]['query_id'] in tr_ids for q in T['qidx']])
tq, tc50, ts50 = T['qidx'][keep], T['cands'][keep], T['scores'][keep]
o = np.argsort(-ts50, 1, kind='stable'); tc50 = np.take_along_axis(tc50, o, 1); ts50 = np.take_along_axis(ts50, o, 1)
tg = np.array([item_index[train[q]['item_id']] for q in tq])
ft = np.load(os.path.join(P, 'feats_train.npz'))
n = len(ft['qidx']); assert (ft['qidx'] == tq[:n]).all() and (ft['cands'] == tc50[:n, :K]).all(), 'feats_train lists differ'
tq, tc50, ts50, tg = tq[:n], tc50[:n], ts50[:n], tg[:n]
valid = (tc50 >= 0).sum(1) if (tc50 < 0).any() else np.full(n, tc50.shape[1])
pos50 = np.where((tc50 == tg[:, None]).any(1), np.argmax(tc50 == tg[:, None], 1), -1)
say(f'1. TRAIN {n} queries: CE-scored candidates per query min {valid.min()} median {int(np.median(valid))} max {valid.max()} (file width {tc50.shape[1]})')
say(f'   gold never in the CE candidate set {np.mean(pos50 < 0):.4f} | scored but rank 21+ {np.mean(pos50 >= K):.4f} | in top-20 {np.mean((pos50 >= 0) & (pos50 < K)):.4f}')

t_c, t_ce, t_lw = tc50[:, :K], ts50[:, :K].astype(np.float64), ft['logit'].astype(np.float64)
t_comb = zs(t_ce) + W * zs(t_lw)

# ---- val ----
V = np.load(os.path.join(OUT_DIR, 'era_dump_val.npz'))
vo = np.argsort(-V['score'], 1)
fv = np.load(os.path.join(P, 'feats_val.npz')); m = len(fv['qidx'])
v_q, v_g = V['qidx'][:m], V['gold'][:m]
v_c = np.take_along_axis(V['cands'], vo, 1)[:m, :K]
v_neu = np.take_along_axis(V['Z'] + V['L_pred'], vo, 1)[:m, :K].astype(np.float64)
assert (fv['qidx'] == v_q).all() and (fv['cands'] == v_c).all(), 'feats_val lists differ'
v_comb = v_neu + W * zs(fv['logit'].astype(np.float64))
cv = np.load(os.path.join(P, 'ce_val_cross.npz'))
assert (cv['cands'] == v_c).all()
v_ce = cv['scores'].astype(np.float64)[:, :K]


def rank_of_gold(S, C, G):
    inl = (C == G[:, None]).any(1); gp = np.argmax(C == G[:, None], 1)
    r = (S > S[np.arange(len(S)), gp][:, None]).sum(1) + 1
    return inl, gp, r


def hist(name, S, C, G):
    inl, gp, r = rank_of_gold(S, C, G); r = r[inl]
    say(f'   {name}: gold in top-20 {inl.mean():.4f} ({int(inl.sum())} q) | of all queries: rank 1 {(r == 1).sum() / len(S):.4f}, '
        f'2-5 {((r >= 2) & (r <= 5)).sum() / len(S):.4f}, 6-10 {((r >= 6) & (r <= 10)).sum() / len(S):.4f}, 11-20 {(r >= 11).sum() / len(S):.4f} '
        f'| counts {int((r == 1).sum())}/{int(((r >= 2) & (r <= 5)).sum())}/{int(((r >= 6) & (r <= 10)).sum())}/{int((r >= 11).sum())}')


say('2. gold rank inside the top-20 list (share of ALL queries of the set)')
hist('TRAIN CE  ', t_ce, t_c, tg); hist('TRAIN COMB', t_comb, t_c, tg)
hist('VAL   CE  ', v_ce, v_c, v_g); hist('VAL   COMB', v_comb, v_c, v_g)


def buckets(name, S, C, G):
    inl, gp, _ = rank_of_gold(S, C, G)
    d = (S - S[np.arange(len(S)), gp][:, None]) / (S.std(1, keepdims=True) + 1e-9)       # rival minus gold, in within-query std
    mk = inl[:, None] & (np.arange(K)[None] != gp[:, None]); d = d[mk]
    b = [(d > 1).sum(), ((d > 0) & (d <= 1)).sum(), ((d <= 0) & (d >= -1)).sum(), (d < -1).sum()]
    say(f'   {name}: pairs {len(d)} | rival ABOVE by > 1 std {b[0]} ({b[0] / len(d):.3f}) | above within 1 std {b[1]} ({b[1] / len(d):.3f}) | '
        f'below within 1 std {b[2]} ({b[2] / len(d):.3f}) | below beyond 1 std {b[3]} ({b[3] / len(d):.3f}) | per gold-in-list query: '
        f'{b[0] / inl.sum():.2f} / {b[1] / inl.sum():.2f} / {b[2] / inl.sum():.2f} / {b[3] / inl.sum():.2f}')


say('3. gold-vs-rival pairs by margin (rival score - gold score, unit = std of the 20 scores of that query)')
buckets('TRAIN CE  ', t_ce, t_c, tg); buckets('TRAIN COMB', t_comb, t_c, tg)
buckets('VAL   CE  ', v_ce, v_c, v_g); buckets('VAL   COMB', v_comb, v_c, v_g)


def rule(name, S, C, G, seed=0):
    """all rivals above gold first (nearest first if > 10), then nearest below, 10 per query; per-product cap = p99 of the uncapped
    counts; a capped slot is refilled by the next-nearest unused rank (never random)"""
    inl, gp, _ = rank_of_gold(S, C, G); qs = np.where(inl)[0]
    pref = {}
    for q in qs:
        order = np.argsort(-S[q], kind='stable'); gi = int(np.where(order == gp[q])[0][0])
        above = list(order[:gi][::-1]); below = list(order[gi + 1:])      # nearest to the gold first
        pref[q] = [(int(j), True) for j in above] + [(int(j), False) for j in below]
    cnt0 = np.zeros(len(cat), np.int64); n_above0 = 0; tot0 = 0
    for q in qs:
        for j, ab in pref[q][:NP]:
            cnt0[C[q, j]] += 1; n_above0 += ab; tot0 += 1
    nz = cnt0[cnt0 > 0]; cap = int(np.ceil(np.percentile(nz, 99)))
    say(f'   {name} UNCAPPED: {len(qs)} queries, {tot0} pairs ({tot0 / len(qs):.2f}/query), above-pairs {n_above0} ({n_above0 / tot0:.3f}); queries with > 10 rivals above '
        f'{sum(1 for q in qs if sum(a for _, a in pref[q]) > NP)}; with 0 above {sum(1 for q in qs if not pref[q] or not pref[q][0][1])} | '
        f'5. rival count per product: items {len(nz)} p50 {np.percentile(nz, 50):.0f} p90 {np.percentile(nz, 90):.0f} p99 {np.percentile(nz, 99):.0f} max {nz.max()} -> cap {cap}')
    cnt = np.zeros(len(cat), np.int64); tot = n_above = moved = lost = 0
    for q in np.random.default_rng(seed).permutation(qs):
        took = 0; skipped = 0
        for idx, (j, ab) in enumerate(pref[q]):
            if took == NP:
                break
            if cnt[C[q, j]] >= cap:
                skipped += idx < NP; continue
            cnt[C[q, j]] += 1; took += 1; tot += 1; n_above += ab; moved += idx >= NP
        lost += max(0, min(NP, len(pref[q])) - took)
    nz = cnt[cnt > 0]
    say(f'   {name} CAPPED at {cap}: {tot} pairs, above-pairs {n_above} ({n_above / tot:.3f}); slots moved to a farther rank {moved}; slots lost (list exhausted) {lost} | '
        f'5. rival count per product: items {len(nz)} p50 {np.percentile(nz, 50):.0f} p90 {np.percentile(nz, 90):.0f} p99 {np.percentile(nz, 99):.0f} max {nz.max()}')


say('4./5. rule: all rivals above the gold first (nearest first), then nearest below, 10 pairs per query, cap p99, refill by next-nearest rank')
rule('TRAIN by CE  ', t_ce, t_c, tg); rule('TRAIN by COMB', t_comb, t_c, tg)
rule('VAL   by CE  ', v_ce, v_c, v_g); rule('VAL   by COMB', v_comb, v_c, v_g)
say('PAIR_COUNTS DONE')
