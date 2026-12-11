"""GPT-4o mini pilot 2: short "search notes" for products, from METADATA ONLY (no review text is ever sent),
and a fair val test of whether BM25 / the bi-encoder (BE) / the cross-encoder (CE) rank the gold product higher
when the notes are added to the product text.

Why a second pilot: pilot 1 (gpt_pilot.py) asked for a launch year (GPT has no such information) and a generic
buyer/complaint line (came back as a paraphrase of the title), 150 products per request (the answers stopped early
or ran to the output limit). Here GPT is asked ONLY for what it can add: other names and abbreviations, facts that
can be worked out from the text, places/occasions of use, and what separates a product from the similar products
sent next to it. Requests are small, the answer is one line per product, missing products are sent again.

Fairness of the test: for every chosen val query ALL of its top-K candidates get a note, so the gold product has
no advantage over its rivals. A second condition removes the notes of a random part of the products (as in a final
pipeline that cannot afford a note for every product) and checks that "has a note" does not shift scores by itself.

  python gpt_memo.py --mode plan   # choose queries / products / requests, no API            (CPU, seconds)
  python gpt_memo.py --mode dry    # print the requests' sizes and the first request in full (nothing is sent)
  python gpt_memo.py --mode call   # send; products that did not come back are sent again    (OPENAI_API_KEY in env)
  python gpt_memo.py --mode eval   # BM25 on CPU; BE and CE need the GPU (about 5 minutes)

Every request, raw answer and attempt is appended to v2_outputs/gpt_memo/llm_memo_{inputs,outputs,attempts}.jsonl
BEFORE / right after it is sent. Nothing is retried silently: a failed request stops the run.
"""
import argparse, json, os, re, sys, time, urllib.request, urllib.error
import numpy as np
from common import load_all, load_split, clean, doc_text, doc_text_dense, query_text, review_texts, OUT_DIR

p = argparse.ArgumentParser()
p.add_argument('--mode', required=True, choices=['plan', 'dry', 'call', 'eval', 'coverage'])
p.add_argument('--style', default='full', choices=['full', 'compact'], help='full: note of up to 30 words, requests of 40/80/120 '
               'products. compact: keyword note of up to 15 words (names, facts, where used, difference), requests of 215/120/160 products (215 x 215 final calls = the whole test top-30: does a '
               'request of 215 come back complete? can a final run afford '
               'far more products per call?). Each style has its own folder and logs; both use the same queries and products')
p.add_argument('--test_dump', default='', help='coverage mode: era_rerank.py --dump of the TEST ranking')
p.add_argument('--dump', default=os.path.join(OUT_DIR, 'era_dump_val.npz'), help='era_rerank.py --dump of the val ranking')
p.add_argument('--dir', default='')
p.add_argument('--k', type=int, default=20, help='candidates per query that get a note and are rescored')
p.add_argument('--n_contested', type=int, default=90, help='val queries whose gold is at rank 6..k of the current ranking')
p.add_argument('--n_safe', type=int, default=30, help='val queries whose gold is at rank 1..5 (can only lose: measures harm)')
p.add_argument('--arms', default='', help='request sizes, used in turn over blocks of similar products (default by style)')
p.add_argument('--resend_size', type=int, default=0)
p.add_argument('--max_calls', type=int, default=90, help='hard cap on requests sent by this pilot, resends included')
p.add_argument('--prev_calls', type=int, default=795, help='calls logged before this pilot (785 + 10 of pilot 1)')
p.add_argument('--model', default='gpt-4o-mini')
p.add_argument('--mock', type=int, default=0, help='test only: fabricate the answers instead of calling the API')
p.add_argument('--be_model', default=os.path.join(OUT_DIR, 'dense_val_rr01_model'))
p.add_argument('--ce_ckpt', default=os.path.join(OUT_DIR, 'cross_epoch02_weights.pt'))
p.add_argument('--backbone', default='answerdotai/ModernBERT-base')
p.add_argument('--partial', type=float, default=0.35, help='eval: share of products that keep their note in the partial condition')
p.add_argument('--skip_gpu', type=int, default=0, help='eval: 1 = BM25 only')
args = p.parse_args()
args.dir = args.dir or os.path.join(OUT_DIR, 'gpt_memo' if args.style == 'full' else 'gpt_memo_compact')
args.arms = args.arms or ('40,40,40,80,40,120' if args.style == 'full' else '215,120,215,160')
args.resend_size = args.resend_size or (40 if args.style == 'full' else 80)
os.makedirs(args.dir, exist_ok=True)
F_PLAN = os.path.join(args.dir, 'plan.json')
F_IN, F_OUT, F_ATT = (os.path.join(args.dir, f'llm_memo_{k}.jsonl') for k in ('inputs', 'outputs', 'attempts'))

SYSTEM = """You write short search notes for products of an online marketplace (home, kitchen, furniture, decor).

You receive PRODUCT METADATA only: id, title, store, features, description. No customer reviews are provided, and you must not claim to have seen any.

Purpose: customers later describe a product in their own words, and those words often differ from the words of the listing. Your note adds the missing words and facts, so that a customer's description can be matched to the right listing among several very similar listings. The products in a request are ordered so that similar products are next to each other.

For EVERY product write exactly ONE line in this form:
<id> | <note>

The note has at most 30 words: short phrases separated by semicolons. Use these five kinds of content, in this order, and skip a kind when you have nothing certain to add:
1. NAMES - other everyday names, abbreviations, spelling variants or Spanish words that customers use for this type of item; what an abbreviation or brand in the title stands for (only if you are sure). Only words that are NOT already in the title.
2. FACTS that can be worked out from the text - counts (pieces, letters, shelves, seats), size class ("small, fits on a desk", "for a queen bed", "about 12 cups"), power source and number of batteries, whether it must be assembled, hung or installed.
3. WHERE and WHEN it is used, when that follows from the text but is not written there - specific places, events and occasions (camper or RV, dorm room, wedding proposal, renaissance fair, baby shower, nursery).
4. WHO it is for, only if specific (left-handed, toddlers, renters).
5. DIFFERENT - the concrete attribute that separates this product from the similar products next to it in this request ("the only round one", "has a lid", "set of 6, the others are sets of 4", "taller").

Rules
- Write only what follows from the metadata or from general knowledge about the brand or the product type. Never invent measurements, materials or features.
- No opinions and no filler: no quality words (great, durable, sturdy, stylish, perfect, easy), no guessed complaints, and "gift" only for a product that is clearly sold as a gift.
- Do not repeat the title.
- One line per product, in the input order, every id copied exactly. Never skip or merge products. No blank lines, no headings, no other text.
- The first line of the request gives the number of products. Write exactly that many lines, however long the list is. Never stop early and never summarise the rest.
- After the last product write one final line: END <number of product lines you wrote>

Example
input:
id: X01 | title: Light Up Letters MARRY ME Sign, Warm White LED Marquee | store: GlowParty | features: Each letter 9 inches tall. Each letter uses 2 AA batteries (not included). Plastic.
id: X02 | title: LED Neon Sign Will You Marry Me, USB Powered, Pink | store: GlowParty | features: One piece acrylic back board 16 x 10 in. USB cable with switch. Hanging chain.
id: X03 | title: Medieval Goblets, Set of 12, Plastic Jewel Chalice | store: OTC | features: 6 oz. Assorted colors. Hand wash.
output:
X01 | marquee letters; 7 separate letters, 14 AA batteries in total, battery powered, stands on floor or table; wedding proposal, engagement party; separate letters, not one board
X02 | neon light, wall sign; one piece, plugs into USB, hangs on a wall; wedding proposal, engagement; single pink board with a cord, not separate letters
X03 | chalice, wine cups, copas; OTC = Oriental Trading Company; 12 small plastic cups; renaissance fair, ren fest, costume party, medieval or pirate themed birthday; party props, not real glass
END 3"""


SYSTEM_COMPACT = """You write very short search keywords for products of an online marketplace (home, kitchen, furniture, decor).

You receive PRODUCT METADATA only: id, title, store, features, description. No customer reviews are provided, and you must not claim to have seen any.

Purpose: customers later describe a product in their own words, which often differ from the words of the listing. Your keywords add the missing words and facts, so that a customer's description can be matched to the right listing among very similar listings. Similar products are next to each other in the request.

For EVERY product write exactly ONE line in this form:
<id> | <keywords>

At most 15 words, separated by semicolons, no sentences. Four kinds of content, in this order, skipping a kind when you cannot say it with certainty:
1. NAMES - other everyday names, abbreviations or Spanish words for this item that are NOT in the title; what a brand abbreviation stands for;
2. FACTS - one or two facts worked out from the text: a count, the size class, the power source, whether it is assembled, hung or installed;
3. WHERE - the specific place, event or occasion where it is used, when that follows from the text but is not written there (camper or RV, dorm room, wedding proposal, renaissance fair, nursery);
4. DIFFERENT - the one attribute that separates it from the similar products next to it.

Rules
- Only what follows from the metadata or from general knowledge of the brand or product type. Never invent measurements, materials or features.
- No quality words, no opinions, no repetition of the title.
- One line per product, in the input order, every id copied exactly. Never skip or merge products. No blank lines and no other text.
- The first line of the request gives the number of products. Write exactly that many lines, however long the list is. Never stop early and never summarise the rest.
- After the last product write one final line: END <number of product lines you wrote>

Example
input:
id: X01 | title: Light Up Letters MARRY ME Sign, Warm White LED Marquee | store: GlowParty | features: Each letter 9 inches tall. Each letter uses 2 AA batteries (not included). Plastic.
id: X02 | title: LED Neon Sign Will You Marry Me, USB Powered, Pink | store: GlowParty | features: One piece acrylic back board 16 x 10 in. USB cable with switch. Hanging chain.
id: X03 | title: Medieval Goblets, Set of 12, Plastic Jewel Chalice | store: OTC | features: 6 oz. Assorted colors. Hand wash.
output:
X01 | marquee letters; 7 letters, 14 AA batteries; wedding proposal, engagement party; separate letters
X02 | neon wall light; one piece, USB plug, hangs; wedding proposal; one pink board
X03 | chalice, copas, Oriental Trading; 12 small cups; ren fest, costume party; plastic party props
END 3"""


def product_line(c):
    parts = [f"id: {c['item_id']}", 'title: ' + clean(c.get('title') or '')[:300]]
    for key, n in (('store', 60), ('features', 400), ('description', 200)):
        v = clean(c.get(key) or '')[:n]
        if v:
            parts.append(f'{key}: {v}')
    return ' | '.join(parts)


def read_jsonl(path):
    return [json.loads(l) for l in open(path)] if os.path.exists(path) else []


if args.style == 'compact':
    SYSTEM = SYSTEM_COMPACT
TOK_PER_ITEM = 70 if args.style == 'full' else 45
cat, train, _ = load_all()
N = len(cat)
item_index = {c['item_id']: i for i, c in enumerate(cat)}

# ---------------------------------------------------------------- plan
if args.mode == 'plan' or not os.path.exists(F_PLAN):
    assert args.mode == 'plan', f'{F_PLAN} is missing: run --mode plan first'
    assert not os.path.exists(F_ATT), f'{F_ATT} exists: requests of this plan were already sent, a new plan would not match them'
    D = np.load(args.dump)
    order = np.argsort(-D['score'], 1)
    top = np.take_along_axis(D['cands'], order, 1)[:, :args.k]
    gold, qidx = D['gold'], D['qidx']
    rank = np.array([(np.where(t == g)[0][0] + 1) if (t == g).any() else 0 for t, g in zip(top, gold)])
    rng = np.random.default_rng(42)
    contested = np.where((rank >= 6) & (rank <= args.k))[0]; safe = np.where((rank >= 1) & (rank <= 5))[0]
    rows = np.r_[rng.permutation(contested)[:args.n_contested], rng.permutation(safe)[:args.n_safe]]
    items = np.unique(top[rows])
    # order the products so that similar ones are neighbours: greedy nearest-neighbour chain on TF-IDF cosine
    from sklearn.feature_extraction.text import TfidfVectorizer
    X = TfidfVectorizer(sublinear_tf=True, min_df=1, ngram_range=(1, 2)).fit_transform(
        [cat[i]['title'] + ' ' + clean(cat[i].get('features') or '')[:300] for i in items])
    S = (X @ X.T).toarray(); np.fill_diagonal(S, -1)
    left = np.ones(len(items), bool); cur = 0; chain = []
    for _ in range(len(items)):
        chain.append(cur); left[cur] = False
        if left.any():
            cur = int(np.argmax(np.where(left, S[cur], -2)))
    chain = items[chain]
    sizes = [int(s) for s in args.arms.split(',')]
    batches, st, b = [], 0, 0
    while st < len(chain):          # walk the similarity chain, taking the request sizes in turn
        sz = sizes[b % len(sizes)]; batches.append({'arm': sz, 'items': chain[st:st + sz].tolist()}); st += sz; b += 1
    json.dump({'k': args.k, 'rows': rows.tolist(), 'qidx': qidx[rows].tolist(), 'gold': gold[rows].tolist(), 'rank': rank[rows].tolist(),
               'top': top[rows].tolist(), 'prior': np.take_along_axis(D['score'], order, 1)[rows, :args.k].tolist(),
               'batches': batches, 'arms': args.arms, 'share_contested': float(len(contested) / len(rank)), 'share_safe': float(len(safe) / len(rank))},
              open(F_PLAN, 'w'))
    print(f'MEMO plan: {len(rows)} val queries ({min(args.n_contested, len(contested))} with gold at rank 6-{args.k} [{len(contested) / len(rank):.3f} of val], '
          f'{min(args.n_safe, len(safe))} with gold at rank 1-5 [{len(safe) / len(rank):.3f} of val]), {len(items)} distinct products in their top-{args.k}')
    print('MEMO plan: requests by size ' + ', '.join(f'{sz}: {sum(b["arm"] == sz for b in batches)}' for sz in sorted(set(sizes))) +
          f' -> {len(batches)} first-round requests (+ resends of missing products, cap --max_calls {args.max_calls})')
    print('wrote', F_PLAN)
    if args.mode == 'plan':
        print('MEMO PLAN DONE'); sys.exit(0)
if args.mode == 'coverage':
    # how much of the TEST candidate lists a final run could cover with notes, for a given number of products per call
    D = np.load(args.test_dump); o_ = np.argsort(-D['score'], 1); T = np.take_along_axis(D['cands'], o_, 1)
    sc_ = np.take_along_axis(D['score'], o_, 1)
    calls_left = 1000 - 785
    for K_, lo in ((20, 0), (30, 0), (20, 4)):
        slots = T[:, lo:K_]; ids_, cnt = np.unique(slots, return_counts=True)
        cs = np.sort(cnt)[::-1].cumsum() / cnt.sum()
        print(f'MEMO_COVER test ranks {lo + 1}-{K_}: {len(ids_)} distinct products in {slots.size} slots | slots covered when the most frequent M products get a note: ' +
              ' '.join(f'{per}/call (M={calls_left * per}): {cs[min(len(cs), calls_left * per) - 1]:.3f}' for per in (40, 80, 120, 160, 200, 215)))
    # contested slots: candidates within 1 score unit of the 10th place, ranks 4-20
    near = (np.abs(sc_[:, :20] - sc_[:, 9:10]) < 1.0) & (np.arange(20)[None, :] >= 3)
    ids_, cnt = np.unique(T[:, :20][near], return_counts=True); cs = np.sort(cnt)[::-1].cumsum() / cnt.sum()
    print(f'MEMO_COVER contested slots (ranks 4-20 within 1.0 of the 10th score): {int(near.sum())} slots ({near.sum() / len(T):.1f} per query), {len(ids_)} distinct products | covered: ' +
          ' '.join(f'{per}/call: {cs[min(len(cs), calls_left * per) - 1]:.3f}' for per in (40, 80, 120, 160, 200, 215)))
    print('MEMO COVERAGE DONE'); sys.exit(0)
P = json.load(open(F_PLAN))
assert args.mode not in ('dry', 'call') or os.path.exists(F_ATT) or P.get('arms') == args.arms, \
    f'{F_PLAN} was made with request sizes {P.get("arms", "of an older version")}, now {args.arms}: run --mode plan --style {args.style} again (nothing was sent yet)'
pool = sorted({i for b in P['batches'] for i in b['items']})
ID = lambda i: cat[i]['item_id']
LINE = re.compile(r'^\s*([A-Za-z0-9_\-]+)\s*\|\s*(.+?)\s*$')


def parse(raw, sent):
    """raw answer -> {item index: note} for the ids that were in this request"""
    ok = {ID(i): i for i in sent}; out = {}
    for line in raw.splitlines():
        m = LINE.match(line)
        if m and m.group(1) in ok and len(m.group(2)) >= 3:
            out.setdefault(ok[m.group(1)], m.group(2))
    return out


def notes_so_far():
    sent = {a['call']: [item_index[x] for x in a['ids']] for a in read_jsonl(F_ATT)}
    got, per_call = {}, {}
    for o in read_jsonl(F_OUT):
        g = parse(o.get('raw_output', ''), sent.get(o['call'], []))
        per_call[o['call']] = (len(sent.get(o['call'], [])), len(g), o.get('usage', {}))
        for i, n in g.items():
            got.setdefault(i, n)
    return got, per_call


# ---------------------------------------------------------------- dry / call
if args.mode in ('dry', 'call'):
    key = os.environ.get('OPENAI_API_KEY', '')
    if args.mode == 'call' and not args.mock:
        assert key, 'set OPENAI_API_KEY in the environment: read -s OPENAI_API_KEY && export OPENAI_API_KEY'
        assert key.startswith('sk-') and len(key) >= 40 and ' ' not in key and '\n' not in key, \
            'OPENAI_API_KEY does not look like an OpenAI key (sk-..., no spaces): nothing was sent'
    for rnd in (1, 2, 3):
        att = read_jsonl(F_ATT); got, _ = notes_so_far()
        tried = {}
        for a in att:
            for x in a['ids']:
                tried[x] = tried.get(x, 0) + 1
        if rnd == 1:   # first round: the planned requests whose products were never sent
            todo = [b for b in P['batches'] if not any(ID(i) in tried for i in b['items'])]
        else:          # resend rounds: products sent before that did not come back (at most 3 attempts per product)
            miss = [i for b in P['batches'] for i in b['items'] if i not in got and 0 < tried.get(ID(i), 0) < 3]
            todo = [{'arm': 0, 'items': miss[j:j + args.resend_size]} for j in range(0, len(miss), args.resend_size)]
        left = args.max_calls - len(att)
        print(f'MEMO round {rnd}: {len(todo)} requests to send ({sum(len(b["items"]) for b in todo)} products), notes so far {len(got)}/{len(pool)}, '
              f'requests already logged {len(att)}, cap left {left}')
        if not todo:
            continue
        for b_i, b in enumerate(todo):
            if len(read_jsonl(F_ATT)) >= args.max_calls and args.mode == 'call':
                print('MEMO stop: --max_calls reached'); break
            call_no = args.prev_calls + len(read_jsonl(F_ATT)) + 1 if args.mode == 'call' else args.prev_calls + len(att) + b_i + 1
            user = (f'{len(b["items"])} products:\n' + '\n'.join(product_line(cat[i]) for i in b['items']) +
                    f'\n\nWrite {len(b["items"])} lines, one for each product above in the same order (first id {ID(b["items"][0])}, last id {ID(b["items"][-1])}), then END {len(b["items"])}.')
            body = {'model': args.model, 'temperature': 0, 'seed': 42, 'max_tokens': TOK_PER_ITEM * len(b['items']) + 300,
                    'messages': [{'role': 'system', 'content': SYSTEM}, {'role': 'user', 'content': user}]}
            if args.mode == 'dry':
                if b_i < 3 or b_i == len(todo) - 1:
                    print(f'  request {b_i + 1}: call #{call_no}, {len(b["items"])} products (size arm {b["arm"]}), ~{(len(SYSTEM) + len(user)) // 4} input tokens, '
                          f'answer capped at {body["max_tokens"]} tokens')
                if b_i == 0:
                    print('----- system prompt -----\n' + SYSTEM + '\n----- first request, first 6 products as sent -----\n' + '\n'.join(user.splitlines()[:7]) + '\n...\n' + user.splitlines()[-1] + '\n-----')
                continue
            with open(F_ATT, 'a') as f:   # logged BEFORE sending: a request that fails on the way still counts
                f.write(json.dumps({'call': call_no, 'ids': [ID(i) for i in b['items']], 'arm': b['arm'], 'round': rnd, 'timestamp': time.time()}) + '\n')
            with open(F_IN, 'a') as f:
                f.write(json.dumps({'call': call_no, 'model': args.model, 'messages': body['messages']}, ensure_ascii=False) + '\n')
            t0 = time.time()
            if args.mock:
                r_ = np.random.default_rng(call_no); keep = b['items'][:max(1, int(len(b['items']) * (1.0 if len(b['items']) <= 40 else 0.6)))]
                raw = '\n'.join(f'{ID(i)} | mock name {r_.integers(99)}; {" ".join(cat[i]["title"].split()[:2]).lower()} thing; used at home' for i in keep) + f'\nEND {len(keep)}'
                usage = {'finish_reason': 'stop'}
            else:
                req = urllib.request.Request(os.environ.get('OPENAI_BASE', 'https://api.openai.com') + '/v1/chat/completions',
                                             data=json.dumps(body).encode(), headers={'Content-Type': 'application/json', 'Authorization': 'Bearer ' + key})
                try:
                    with urllib.request.urlopen(req, timeout=600) as resp:
                        R = json.loads(resp.read())
                    assert R.get('choices'), 'response without choices: ' + json.dumps(R)[:300]
                except Exception as e:
                    msg = (f'HTTP {e.code}: ' + e.read().decode(errors='replace')[:500]) if isinstance(e, urllib.error.HTTPError) else f'{type(e).__name__}: {e}'
                    with open(F_OUT, 'a') as f:
                        f.write(json.dumps({'call': call_no, 'raw_output': '', 'error': msg}) + '\n')
                    print(f'MEMO call #{call_no} FAILED: {msg}')
                    print('MEMO stopped: nothing is retried by itself. Run --mode call again to go on; the products of this request are sent again in the resend round.')
                    sys.exit(1)
                raw = R['choices'][0]['message']['content'] or ''
                usage = R.get('usage', {}); usage['finish_reason'] = R['choices'][0].get('finish_reason')
            with open(F_OUT, 'a') as f:
                f.write(json.dumps({'call': call_no, 'raw_output': raw, 'usage': usage}, ensure_ascii=False) + '\n')
            g = parse(raw, b['items'])
            print(f'MEMO call #{call_no} (round {rnd}, size {len(b["items"])}): {len(g)}/{len(b["items"])} notes back, {time.time() - t0:.0f}s, '
                  f'finish {usage.get("finish_reason")}, tokens in/out {usage.get("prompt_tokens")}/{usage.get("completion_tokens")}', flush=True)
        if args.mode == 'dry':
            break
    if args.mode == 'call':
        got, per_call = notes_so_far(); att = read_jsonl(F_ATT)
        print(f'MEMO notes: {len(got)}/{len(pool)} products | requests logged {len(att)} | all pilot-2 logs in {args.dir}')
        for arm in sorted({a.get('arm', 0) for a in att}):
            cs = [per_call[a['call']] for a in att if a.get('arm', 0) == arm and a['call'] in per_call]
            if cs:
                print(f'MEMO completeness, request size {arm if arm else "resend"}: {sum(c[1] for c in cs)}/{sum(c[0] for c in cs)} = '
                      f'{sum(c[1] for c in cs) / max(1, sum(c[0] for c in cs)):.3f} over {len(cs)} requests; full answers {sum(c[0] == c[1] for c in cs)}/{len(cs)}')
        print('MEMO CALL DONE')
    sys.exit(0)

# ---------------------------------------------------------------- eval
got, per_call = notes_so_far()
top = np.array(P['top']); gold = np.array(P['gold']); prior = np.array(P['prior']); qidx = np.array(P['qidx']); rank0 = np.array(P['rank'])
nq, K = top.shape
full = np.array([all(i in got for i in row) for row in top])
print(f'MEMO_EVAL notes for {len(got)}/{len(pool)} products; queries with a note for every candidate: {int(full.sum())}/{nq} (only these are scored)')
att = read_jsonl(F_ATT)
for arm in sorted({a.get('arm', 0) for a in att}):
    cs = [per_call[a['call']] for a in att if a.get('arm', 0) == arm and a['call'] in per_call]
    if cs:
        print(f'MEMO_EVAL completeness, request size {arm if arm else "resend"}: {sum(c[1] for c in cs)}/{sum(c[0] for c in cs)} = '
              f'{sum(c[1] for c in cs) / max(1, sum(c[0] for c in cs)):.3f}; full answers {sum(c[0] == c[1] for c in cs)}/{len(cs)}')
wl = [len(n.split()) for n in got.values()]
print(f'MEMO_EVAL note length: mean {np.mean(wl):.1f} words (min {min(wl)}, max {max(wl)}); words not in the product title: '
      f'{np.mean([np.mean([w.strip(";,.").lower() not in cat[i]["title"].lower() for w in n.split()]) for i, n in got.items()]):.2f}')
assert full.sum() >= 20, 'too few fully covered queries'
top, gold, prior, qidx, rank0 = top[full], gold[full], prior[full], qidx[full], rank0[full]
nq = len(top)
gpos = np.array([int(np.where(t == g)[0][0]) for t, g in zip(top, gold)])
contested = rank0 >= 6
rngp = np.random.default_rng(7)
keep = {i: bool(rngp.random() < args.partial) for i in pool}          # partial condition: which products keep their note
NOTE = {'full': lambda i: got.get(i, ''), 'part': lambda i: got.get(i, '') if keep[i] else ''}
uniq = np.unique(top); col = {int(i): j for j, i in enumerate(uniq)}
cix = np.vectorize(lambda i: col[int(i)])(top)                         # (nq, K) column of each candidate in the pool matrices
queries = [train[i] for i in qidx]
zs = lambda M: (M - M.mean(1, keepdims=True)) / (M.std(1, keepdims=True) + 1e-9)
grank = lambda M: 1 + (M > M[np.arange(nq), gpos][:, None]).sum(1)   # gold rank inside the list by this score


def boot(d):
    bs = np.random.default_rng(1).integers(0, len(d), (4000, len(d)))
    return np.percentile(d[bs].mean(1), [2.5, 97.5])


SUMMARY = {}


def report(sig, S0, variants):
    """S0: (nq, K) score with the original text; variants: {name: (nq, K) score with notes}"""
    r0 = grank(S0)
    print(f'MEMO_EVAL [{sig}] original text: gold mean rank in the {K} {r0.mean():.2f}, top-10 {np.mean(r0 <= 10):.3f}, top-1 {np.mean(r0 == 1):.3f}')
    for nm, S1 in variants.items():
        r1 = grank(S1); d = (r0 - r1).astype(float); lo, hi = boot(d)
        SUMMARY[(sig, nm)] = (d.mean(), lo, hi, np.mean(r1 <= 10) - np.mean(r0 <= 10))
        print(f'MEMO_EVAL [{sig}] {nm:24s}: mean rank {r1.mean():.2f} (gain {d.mean():+.2f}, CI {lo:+.2f}..{hi:+.2f}), top-10 {np.mean(r1 <= 10):.3f} '
              f'(won {int(((r1 <= 10) & (r0 > 10)).sum())} lost {int(((r0 <= 10) & (r1 > 10)).sum())}), top-1 {np.mean(r1 == 1):.3f} | gold moved up {int((d > 0).sum())} down {int((d < 0).sum())}')


def combo(sig, deltas):
    """final ranking = current ranking + w * (z(score with notes) - z(score without)): what the notes change, nothing else"""
    h0 = grank(prior) <= 10
    fold = np.random.default_rng(0).permutation(nq) % 2
    for nm, D_ in deltas.items():
        res = {w: grank(prior + w * D_) <= 10 for w in (0.0, 0.25, 0.5, 1.0, 1.5, 2.0, 3.0)}   # 0 = leave the ranking as it is
        cv = np.zeros(nq, bool)
        for f in (0, 1):
            bw = max(res, key=lambda w: res[w][fold != f].mean()); cv[fold == f] = res[bw][fold == f]
        dc, ds = (cv[contested].mean() - h0[contested].mean()), ((cv[~contested].mean() - h0[~contested].mean()) if (~contested).any() else 0.0)
        est = dc * P['share_contested'] + ds * P['share_safe']
        print(f'MEMO_EVAL combo [{sig}] {nm:24s}: R@10 ' + ' '.join(f'{w}:{v.mean():.3f}' for w, v in res.items()) +
              f' | now {h0.mean():.3f} -> CV2 {cv.mean():.3f} (won {int((cv & ~h0).sum())} lost {int((h0 & ~cv).sum())}) | gold rank 6-{K}: {dc * 100:+.1f}pt, '
              f'rank 1-5: {ds * 100:+.1f}pt -> whole val about {est * 100:+.2f}pt')


def bias(sig, S0, S1):
    """partial condition: do candidates WITH a note move against candidates WITHOUT one, regardless of being gold?"""
    has = np.vectorize(lambda i: keep[int(i)])(top); ng = top != gold[:, None]
    d = zs(S1) - zs(S0)
    print(f'MEMO_EVAL bias [{sig}] mean z change of non-gold candidates: with a note {d[has & ng].mean():+.3f}, without {d[~has & ng].mean():+.3f} '
          f'(a gap far from 0 = the note itself shifts the score and needs a correction)')


DELTAS = {'full': [], 'part': []}
# ---- BM25 (index = the pool of products, so both arms share the same statistics apart from the notes) ----
import bm25s, Stemmer
stem = Stemmer.Stemmer('english')
tk = lambda L: bm25s.tokenize(L, stopwords='en', stemmer=stem, show_progress=False)
qtok = tk([query_text(q) for q in queries])


def bm25(texts):
    ret = bm25s.BM25(k1=1.2, b=0.75); ret.index(tk(texts), show_progress=False)
    res, sc = ret.retrieve(qtok, k=len(texts), show_progress=False)
    M = np.zeros((nq, len(texts)), np.float32); np.put_along_axis(M, res, sc, 1)
    return np.take_along_axis(M, cix, 1)


B0 = bm25([doc_text(cat[i]) for i in uniq])
Bv = {c: bm25([doc_text(cat[i]) + ' ' + NOTE[c](int(i)) for i in uniq]) for c in ('full', 'part')}
report('BM25', B0, {'notes on all': Bv['full'], f'notes on {args.partial:.0%}': Bv['part']})
bias('BM25', B0, Bv['part'])
for c in DELTAS:
    DELTAS[c].append(('BM25', zs(Bv[c]) - zs(B0)))

if not args.skip_gpu:
    import torch, torch.nn as nn, torch.nn.functional as Fn
    from transformers import AutoConfig, AutoModel, AutoTokenizer
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    amp = torch.bfloat16 if dev == 'cuda' else torch.float32
    # ---- BE: same text building as dense_encode.py; the note goes right after the title (documents are cut at 256 tokens) ----
    tok = AutoTokenizer.from_pretrained(args.be_model); cfg = AutoConfig.from_pretrained(args.be_model)
    if hasattr(cfg, 'reference_compile'):
        cfg.reference_compile = False
    be = AutoModel.from_pretrained(args.be_model, config=cfg).to(dev).eval()
    SEP = tok.sep_token or ' | '

    def build_query(revs, qlen=512):
        ids = [tok(r, add_special_tokens=False)['input_ids'] for r in revs]
        budget = qlen - 2 - len(ids) - 2; lens = [len(x) for x in ids]; alloc = [0] * len(ids)
        remaining, order = budget, sorted(range(len(ids)), key=lambda i: lens[i])
        for k_, i in enumerate(order):
            share = remaining // (len(ids) - k_); alloc[i] = min(lens[i], share); remaining -= alloc[i]
        return 'query: ' + f' {SEP} '.join(tok.decode(x[:a]) for x, a in zip(ids, alloc))

    @torch.no_grad()
    def enc(texts, maxlen, bs=64):
        E = []
        for i in range(0, len(texts), bs):
            b = tok(texts[i:i + bs], padding=True, truncation=True, max_length=maxlen, return_tensors='pt').to(dev)
            with torch.autocast(device_type=dev, dtype=amp, enabled=dev == 'cuda'):
                h = be(**b).last_hidden_state
            m = b['attention_mask'].unsqueeze(-1).to(h.dtype)
            E.append(Fn.normalize(((h * m).sum(1) / m.sum(1).clamp(min=1)).float(), dim=-1).cpu().numpy())
        return np.concatenate(E)

    def be_doc(i, note):
        c = dict(cat[i]); c['title'] = c['title'] + (' (' + note + ')' if note else '')
        return 'product: ' + doc_text_dense(c)

    QE = enc([build_query(review_texts(q)) for q in queries], 512)
    be_s = lambda note: np.take_along_axis(QE @ enc([be_doc(int(i), note(int(i))) for i in uniq], 256).T, cix, 1)
    E0 = be_s(lambda i: ''); Ev = {c: be_s(NOTE[c]) for c in ('full', 'part')}
    report('BE', E0, {'notes on all': Ev['full'], f'notes on {args.partial:.0%}': Ev['part']})
    bias('BE', E0, Ev['part'])
    for c in DELTAS:
        DELTAS[c].append(('BE', zs(Ev[c]) - zs(E0)))
    del be
    # ---- CE: input format of cross_rerank.py; two placements of the note (after the title / as its own field after the title) ----
    tokc = AutoTokenizer.from_pretrained(args.backbone, use_fast=True); tokc.truncation_side = 'right'; tokc.padding_side = 'right'
    cfgc = AutoConfig.from_pretrained(args.backbone)
    if hasattr(cfgc, 'reference_compile'):
        cfgc.reference_compile = False

    class ModernCross(nn.Module):
        def __init__(self, backbone):
            super().__init__(); self.encoder = backbone; self.ranking_head = nn.Linear(backbone.config.hidden_size, 1)

        def forward(self, ids, mask):
            h = self.encoder(input_ids=ids, attention_mask=mask, return_dict=True).last_hidden_state
            w = mask.unsqueeze(-1).to(h.dtype)
            return self.ranking_head((h * w).sum(1, dtype=torch.float32) / mask.sum(1, keepdim=True).clamp_min(1)).flatten()

    ce = ModernCross(AutoModel.from_config(cfgc, attn_implementation='sdpa'))
    state = torch.load(args.ce_ckpt, map_location='cpu', weights_only=False)
    state = state.get('model_state_dict', state)
    ce.load_state_dict({k: v for k, v in state.items() if not k.startswith('aspect_heads')}, strict=True)
    ce.to(dev).eval()

    def meta(i, note, place):
        it = cat[i]; out = []
        for key, label in (('title', 'Product'), ('store', 'Store'), ('features', 'Features'), ('description', 'Description')):
            v = (it.get(key) or '').strip()
            if key == 'title' and note and place == 'title':
                v = v + ' (' + note + ')'
            if v:
                out.append(f'{label}: {v}')
            if key == 'title' and note and place == 'field':
                out.append(f'Notes: {note}')
        return ' [SEP] '.join(out) or 'Product metadata not available'

    QA = [f' {tokc.sep_token} '.join(r['text'].strip() for r in q['reviews']) for q in queries]

    @torch.no_grad()
    def ce_s(note, place):
        S = np.zeros((nq, K), np.float32)
        pairs = [(r, k_) for r in range(nq) for k_ in range(K)]
        docs = {int(i): meta(int(i), note(int(i)), place) for i in uniq}
        order = np.argsort([len(QA[r]) + len(docs[int(top[r, k_])]) for r, k_ in pairs], kind='stable')
        for b in range(0, len(order), 32):
            idx = order[b:b + 32]
            e = tokc([QA[pairs[j][0]] for j in idx], text_pair=[docs[int(top[pairs[j]])] for j in idx], padding=True,
                     truncation='longest_first', max_length=1024, return_token_type_ids=False, return_tensors='pt').to(dev)
            with torch.autocast(dev, dtype=torch.bfloat16, enabled=dev == 'cuda'):
                s = ce(e['input_ids'], e['attention_mask']).float().cpu().numpy()
            for j, v in zip(idx, s):
                S[pairs[j]] = v
        return S

    C0 = ce_s(lambda i: '', 'title')
    Cv = {('full', 'title'): ce_s(NOTE['full'], 'title'), ('full', 'field'): ce_s(NOTE['full'], 'field'), ('part', 'title'): ce_s(NOTE['part'], 'title')}
    report('CE', C0, {'notes on all, in title': Cv[('full', 'title')], 'notes on all, own field': Cv[('full', 'field')],
                      f'notes on {args.partial:.0%}, in title': Cv[('part', 'title')]})
    bias('CE', C0, Cv[('part', 'title')])
    DELTAS['full'].append(('CE', zs(Cv[('full', 'title')]) - zs(C0))); DELTAS['full'].append(('CE own field', zs(Cv[('full', 'field')]) - zs(C0)))
    DELTAS['part'].append(('CE', zs(Cv[('part', 'title')]) - zs(C0)))
    np.savez(os.path.join(args.dir, 'memo_eval_scores.npz'), top=top, gold=gold, prior=prior, qidx=qidx, rank0=rank0,
             bm25_0=B0, bm25_full=Bv['full'], bm25_part=Bv['part'], be_0=E0, be_full=Ev['full'], be_part=Ev['part'],
             ce_0=C0, ce_full_title=Cv[('full', 'title')], ce_full_field=Cv[('full', 'field')], ce_part_title=Cv[('part', 'title')])

print(f'MEMO_EVAL current ranking on these {nq} queries: R@10 {np.mean(grank(prior) <= 10):.3f} ({int(contested.sum())} with gold at rank 6-{K}, {int((~contested).sum())} at rank 1-5)')
for c, lab in (('full', 'notes on all'), ('part', f'notes on {args.partial:.0%}')):
    d = dict(DELTAS[c])
    main = [v for k_, v in d.items() if k_ in ('BM25', 'BE', 'CE')]
    combo(lab, {**d, 'all signals together': sum(main) / len(main)})
print('MEMO_EVAL summary, notes on every candidate (gain = places the gold moves up inside the list; CI = 95% interval):')
for (sig, nm), (g, lo, hi, d10) in SUMMARY.items():
    if nm.startswith('notes on all'):
        verdict = 'helps' if lo > 0 else ('hurts' if hi < 0 else 'no clear change')
        print(f'MEMO_EVAL summary [{sig:4s}] {nm:24s}: gain {g:+.2f} places (CI {lo:+.2f}..{hi:+.2f}), top-10 {d10 * 100:+.1f}pt -> {verdict}')
if ('CE', 'notes on all, in title') in SUMMARY:
    ce_best = max((SUMMARY[('CE', n)] for n in ('notes on all, in title', 'notes on all, own field')), key=lambda t: t[0])
    others = [SUMMARY[(s_, 'notes on all')] for s_ in ('BM25', 'BE')]
    if any(o[1] > 0 for o in others) and ce_best[1] <= 0:
        print('MEMO_EVAL CE_CHECK: FLAG - BM25 or BE gain from the notes but the CE (trained without notes) does not: the CE cannot use the notes as they are '
              '-> candidates: notes as a separate fusion feature, or a short CE fine-tune with notes')
    elif ce_best[1] > 0:
        print('MEMO_EVAL CE_CHECK: ok - the CE gains from the notes without retraining')
    else:
        print('MEMO_EVAL CE_CHECK: no signal gains clearly from the notes, so the CE result says nothing about retraining')
print('MEMO_EVAL sample notes:')
for i in list(got)[:12]:
    print('   ', cat[i]['title'][:70], '=>', got[i][:200])
print('MEMO EVAL DONE')
