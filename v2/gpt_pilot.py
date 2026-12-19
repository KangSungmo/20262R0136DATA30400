"""GPT-4o mini pilot: product augmentation from METADATA ONLY (no review text is ever sent).

For each product the model returns
  y : estimated year the product was first sold online (feeds the review-date "era" signal)
  n : one short line on who buys it / when / how it is used / likely praise or complaints (review-bridging text)

  python gpt_pilot.py --mode call   # sends at most --max_calls requests (default 10 x 150 val products), logs everything
  python gpt_pilot.py --mode eval   # CPU: error of the GPT year vs the real review dates, alone and blended with the era model
  python gpt_pilot.py --mode dry    # builds the requests, prints sizes, sends nothing

Every request (prompt), raw output and attempt is appended to v2_outputs/gpt_pilot/llm_pilot_{inputs,outputs,attempts}.jsonl
in the same format as data304_outputs/llm (these files go into the submission). Call numbers continue after the
785 calls of the first run. A failed request is NOT retried automatically: it still counts as a call.
"""
import argparse, json, os, sys, time, urllib.request, urllib.error
import numpy as np
from common import load_all, load_split, clean, OUT_DIR

p = argparse.ArgumentParser()
p.add_argument('--mode', required=True, choices=['call', 'eval', 'dry'])
p.add_argument('--max_calls', type=int, default=10)
p.add_argument('--per_call', type=int, default=150)
p.add_argument('--prev_calls', type=int, default=785, help='calls already used before this pilot')
p.add_argument('--budget', type=int, default=1000)
p.add_argument('--model', default='gpt-4o-mini')
p.add_argument('--dir', default=os.path.join(OUT_DIR, 'gpt_pilot'))
p.add_argument('--era_pred', default=os.path.join(OUT_DIR, 'era_pred_val.npz'), help='eval: era model predictions (era_rerank.py, val mode)')
p.add_argument('--mock', type=int, default=0, help='test only: fabricate the responses instead of calling the API')
args = p.parse_args()
os.makedirs(args.dir, exist_ok=True)
F_IN, F_OUT, F_ATT = (os.path.join(args.dir, f'llm_pilot_{k}.jsonl') for k in ('inputs', 'outputs', 'attempts'))

SYSTEM = """You annotate products of an online marketplace (home, kitchen, furniture, decor). You are given PRODUCT METADATA only: item_id, title, store, features, description. No customer reviews are provided, and you must not claim to have seen any.

For EVERY input product output one JSON object with exactly these four keys:

"id": the item_id, copied exactly.

"y": integer year (2000-2023) in which this exact listing most likely FIRST went on sale online. Reason from concrete evidence, in this order:
  1. explicit clues in the text: a year, "new/upgraded 20xx version", a model generation, a standard or technology with a known start (USB-C, app or voice-assistant control, air fryer, LED strips, memory-foam-in-a-box, BPA-free claims, CertiPUR/LFGB/FSC certificates);
  2. listing style: short plain manufacturer bullets and long-established brands are typical of older listings; bracketed or emoji headers (e.g. "[EASY TO CLEAN]", check marks), keyword-stuffed titles and unfamiliar invented brand names are typical of listings from the late 2010s onward;
  3. design and trend cues: styles, colors, materials and product types that were popular in a specific period.
  Use the whole range of years. Do not default to one year for everything. If evidence is weak, still give your single best estimate.

"c": confidence in "y": 3 = explicit clue, 2 = several consistent style or trend cues, 1 = mostly a guess.

"n": one line, at most 30 words, of comma-separated phrases written the way a customer would talk about the product in a review, NOT marketing language and NOT a copy of the title. Cover, in this order:
  a) who typically buys or receives it and for what occasion;
  b) one or two concrete situations of use that follow from the metadata but are not stated literally in it;
  c) the one or two attributes that most distinguish THIS product from similar products of the same type (shape, size, number of pieces, color, material, a special part or mechanism);
  d) the complaint a disappointed buyer of this kind of product would most likely make.
  Never use empty words such as "great quality", "durable", "perfect gift", "easy to use", "stylish".

Output format: a single JSON object {"items": [ ... ]} with one object per input product, in the input order. Never skip a product, never merge products, no text outside the JSON.

Example
input product: {"item_id": "X00001", "title": "Stainless Steel Garlic Press with Cleaning Brush", "store": "KitchPro", "features": "Heavy-duty zinc alloy handles. Presses unpeeled cloves. Dishwasher safe. Includes silicone peeler tube.", "description": ""}
output object: {"id": "X00001", "y": 2016, "c": 1, "n": "home cooks, gift for someone moving out, mincing garlic or ginger for stir fry without peeling, heavy solid handles with brush and peeler tube, hard to squeeze and garlic sticks in the holes"}"""


def product(c):
    return {'item_id': c['item_id'], 'title': clean(c.get('title') or '')[:300], 'store': clean(c.get('store') or '')[:60],
            'features': clean(c.get('features') or '')[:500], 'description': clean(c.get('description') or '')[:250]}


cat, train, _ = load_all()
item_index = {c['item_id']: i for i, c in enumerate(cat)}
tr_ids, va_ids = load_split()
val_rows = [i for i, q in enumerate(train) if q['query_id'] in va_ids]
rng = np.random.default_rng(42)
pick = [val_rows[j] for j in rng.permutation(len(val_rows))[:args.max_calls * args.per_call]]
pilot_items = [item_index[train[i]['item_id']] for i in pick]              # val products: unseen by the era model
year = lambda q: float(np.median([r['timestamp'] for r in q['reviews']]) / 864e5 / 365.25 + 1970)
true_year = {item_index[train[i]['item_id']]: year(train[i]) for i in pick}


def read_jsonl(path):
    return [json.loads(l) for l in open(path)] if os.path.exists(path) else []


def parse(raw):
    """raw model output -> {item index: (year, note)}; tolerant of a cut-off answer"""
    out = {}
    try:
        items = json.loads(raw).get('items', [])
    except Exception:
        items = []
        for chunk in raw.split('{')[2:]:
            try:
                items.append(json.loads('{' + chunk[:chunk.rindex('}') + 1]))
            except Exception:
                pass
    for it in items:
        try:
            i = item_index[str(it['id'])]; y = float(it['y'])
        except Exception:
            continue
        if 1995 <= y <= 2024:
            try:
                c_ = int(it.get('c', 0))
            except Exception:
                c_ = 0
            out[i] = (y, str(it.get('n', '')), c_)
    return out


if args.mode in ('call', 'dry'):
    done = read_jsonl(F_ATT)
    done_ids = {i for a in done for i in a['ids']}
    todo = [i for i in pilot_items if cat[i]['item_id'] not in done_ids]
    batches = [todo[b:b + args.per_call] for b in range(0, len(todo), args.per_call)]
    left = args.max_calls - len(done)
    print(f'GPT_PILOT plan: {len(pilot_items)} val products, {len(done)} pilot calls already logged, {len(batches)} requests to send, '
          f'pilot calls left {left}, total used so far {args.prev_calls + len(done)}/{args.budget}')
    assert args.prev_calls + len(done) + min(len(batches), left) <= args.budget, 'over the API budget'
    key = os.environ.get('OPENAI_API_KEY', '')
    if args.mode == 'call' and not args.mock:
        assert key, 'set OPENAI_API_KEY in the environment (do not put it on the command line or in a file in the repo)'
        # a mistyped key would burn a call: check its shape before anything is sent
        assert key.startswith('sk-') and len(key) >= 40 and ' ' not in key and '\n' not in key, \
            'OPENAI_API_KEY does not look like an OpenAI key (sk-..., no spaces): nothing was sent'
    for b, batch in enumerate(batches):
        if b >= left:
            print('GPT_PILOT stop: --max_calls reached'); break
        call_no = args.prev_calls + len(done) + b + 1
        user = json.dumps({'products': [product(cat[i]) for i in batch]}, ensure_ascii=False)
        body = {'model': args.model, 'temperature': 0, 'seed': 42, 'max_tokens': 14000, 'response_format': {'type': 'json_object'},
                'messages': [{'role': 'system', 'content': SYSTEM}, {'role': 'user', 'content': user}]}
        if args.mode == 'dry':
            print(f'  request {b + 1}: call #{call_no}, {len(batch)} products, {len(user)} chars (~{len(user) // 4} tokens)')
            if b == 0:
                print('  first product as sent:', json.dumps(product(cat[batch[0]]), ensure_ascii=False)[:400])
            continue
        # log the attempt and the prompt BEFORE sending: a request that fails on the way still counts as a call
        with open(F_ATT, 'a') as f:
            f.write(json.dumps({'call': call_no, 'ids': [cat[i]['item_id'] for i in batch], 'timestamp': time.time(), 'retry_depth': 0}) + '\n')
        with open(F_IN, 'a') as f:
            f.write(json.dumps({'call': call_no, 'model': args.model, 'messages': body['messages']}, ensure_ascii=False) + '\n')
        t0 = time.time()
        if args.mock:
            r_ = np.random.default_rng(call_no)
            raw = json.dumps({'items': [{'id': cat[i]['item_id'], 'y': int(np.clip(round(true_year[i] - 1 + r_.normal(0, 2)), 2000, 2023)),
                                         'c': int(r_.integers(1, 4)), 'n': 'mock note, second phrase'} for i in batch[:len(batch) - 3]]})
            usage = {}
        else:
            req = urllib.request.Request(os.environ.get('OPENAI_BASE', 'https://api.openai.com') + '/v1/chat/completions',
                                         data=json.dumps(body).encode(),
                                         headers={'Content-Type': 'application/json', 'Authorization': 'Bearer ' + key})
            try:
                with urllib.request.urlopen(req, timeout=900) as resp:
                    R = json.loads(resp.read())
                assert R.get('choices'), 'response without choices: ' + json.dumps(R)[:300]
            except Exception as e:   # HTTP error, network error, timeout, broken response: log it, stop, never retry by itself
                msg = (f'HTTP {e.code}: ' + e.read().decode(errors='replace')[:500]) if isinstance(e, urllib.error.HTTPError) \
                    else f'{type(e).__name__}: {e}'
                with open(F_OUT, 'a') as f:
                    f.write(json.dumps({'call': call_no, 'raw_output': '', 'error': msg}) + '\n')
                print(f'GPT_PILOT call #{call_no} FAILED: {msg}')
                print(f'GPT_PILOT stopped. This request is counted as a call ({args.prev_calls + len(done) + b + 1}/{args.budget} used). '
                      'Nothing is retried automatically. Its products are skipped if you run --mode call again; '
                      'the remaining batches would then be sent.')
                sys.exit(1)
            raw = R['choices'][0]['message']['content'] or ''
            usage = R.get('usage', {})
            usage['finish_reason'] = R['choices'][0].get('finish_reason')
        with open(F_OUT, 'a') as f:
            f.write(json.dumps({'call': call_no, 'raw_output': raw, 'usage': usage}, ensure_ascii=False) + '\n')
        got = parse(raw)
        if usage.get('finish_reason') == 'length':
            print(f'GPT_PILOT call #{call_no} WARNING: the answer was cut at the output limit; the parsed part is kept')
        print(f'GPT_PILOT call #{call_no}: {len(batch)} products sent, {len(set(got) & set(batch))} parsed, '
              f'{time.time() - t0:.0f}s, usage {usage}')
    n_att = len(read_jsonl(F_ATT))
    print(f'GPT_PILOT calls logged in this pilot: {n_att} | total used {args.prev_calls + n_att}/{args.budget} | logs in {args.dir}')
    print('GPT_PILOT CALL DONE')
    sys.exit(0)

# ---------------- eval ----------------
got = {}
for o in read_jsonl(F_OUT):
    got.update(parse(o.get('raw_output', '')))
ids = np.array([i for i in pilot_items if i in got])
print(f'GPT_EVAL coverage: {len(ids)}/{len(pilot_items)} pilot products have a GPT year '
      f'({len(read_jsonl(F_ATT))} calls logged)')
assert len(ids) >= 200, 'too few parsed items'
y = np.array([true_year[i] for i in ids]); g = np.array([got[i][0] for i in ids])
E = np.load(args.era_pred); r = E['pred'][ids].astype(np.float64)        # era model never saw the val products
mae = lambda a: float(np.abs(y - a).mean())
corr = lambda a, b: float(np.corrcoef(a, b)[0, 1])
print(f'GPT_EVAL target = median review year, mean {y.mean():.2f}, MAE of predicting the mean {mae(np.full(len(y), y.mean())):.3f}')
print(f'GPT_EVAL era model (ridge on product text): MAE {mae(r):.3f}, corr {corr(r, y):.3f}')
print(f'GPT_EVAL GPT year raw: MAE {mae(g):.3f}, mean offset {float((g - y).mean()):+.2f} years, corr {corr(g, y):.3f}; '
      f'corr with the era model {corr(g, r):.3f}')
fold = np.random.default_rng(0).permutation(len(ids)) % 5
oof_g, oof_b = np.zeros(len(ids)), np.zeros(len(ids))
for f in range(5):
    a, b = fold != f, fold == f
    X1 = np.c_[g[a], np.ones(a.sum())]; w1 = np.linalg.lstsq(X1, y[a], rcond=None)[0]; oof_g[b] = np.c_[g[b], np.ones(b.sum())] @ w1
    X2 = np.c_[r[a], g[a], np.ones(a.sum())]; w2 = np.linalg.lstsq(X2, y[a], rcond=None)[0]; oof_b[b] = np.c_[r[b], g[b], np.ones(b.sum())] @ w2
cf = np.array([got[i][2] for i in ids])
for c_ in (1, 2, 3):
    m = cf == c_
    if m.sum() >= 20:
        print(f'GPT_EVAL confidence {c_}: {int(m.sum())} products, GPT calibrated MAE {float(np.abs(y[m] - oof_g[m]).mean()):.3f}, '
              f'era model MAE {float(np.abs(y[m] - r[m]).mean()):.3f}')
w_all = np.linalg.lstsq(np.c_[r, g, np.ones(len(ids))], y, rcond=None)[0]
d = np.abs(y - r) - np.abs(y - oof_b)
bs = np.random.default_rng(1).integers(0, len(ids), (2000, len(ids)))
lo, hi = np.percentile(d[bs].mean(1), [2.5, 97.5])
print(f'GPT_EVAL GPT year calibrated (5-fold): MAE {mae(oof_g):.3f}')
print(f'GPT_EVAL BLEND era model + GPT year (5-fold): MAE {mae(oof_b):.3f} vs era model {mae(r):.3f} -> gain {mae(r) - mae(oof_b):+.3f} years '
      f'(95% CI {lo:+.3f} .. {hi:+.3f}); weights era {w_all[0]:.2f}, gpt {w_all[1]:.2f}')
print('GPT_EVAL rule of thumb from the earlier era-accuracy simulation: every 0.25 year of MAE is about +1pt val R@10')
notes = [got[i][1] for i in ids]
print(f'GPT_EVAL notes: mean {np.mean([len(n.split()) for n in notes]):.1f} words; examples:')
for i in ids[:8]:
    print('   ', cat[i]['title'][:70], '=>', got[i][0], '|', got[i][1][:160], '| true', round(true_year[i], 1))
print('GPT_PILOT EVAL DONE')
