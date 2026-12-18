#!/usr/bin/env bash
# VAL check without training: a trained probe bi-encoder (BE) re-encodes the products with another token limit.
# Question (12-19): the large BE was trained with products cut at 256 tokens (60% of the catalog is cut). Does it already
# gain when it reads 512 tokens at inference time?  New arm name: <ARM>i<DLEN> (e.g. mbLi512); queries are unchanged.
#   ARM=mbL DLEN=512 bash pod_be_xlen.sh
# log /workspace/logs/be_xlen_<ARM>i<DLEN>.log ; lines BE_XLEN_RESULT ; last line "BE_XLEN DONE". Pushes dense_probe_<new>.npz.
set -uo pipefail
export PYTHONUNBUFFERED=1
cd "$(dirname "$0")"
W=${W:-/workspace}; mkdir -p $W/logs
: "${ARM:?set ARM (trained probe arm)}"; DLEN=${DLEN:-512}; NEW=${ARM}i$DLEN
LOG=$W/logs/be_xlen_$NEW.log
[ -n "${GH_TOKEN:-}" ] || export GH_TOKEN=$(cat $W/.gh_token 2>/dev/null || true)
if [ -z "${POD_INNER:-}" ]; then
  [ -n "${GH_TOKEN:-}" ] || { echo "GH_TOKEN is not set"; exit 1; }
  export ARM DLEN
  [ -f $LOG ] && mv $LOG $LOG.$(date +%m%d_%H%M%S)
  POD_INNER=1 setsid nohup bash "$0" > $LOG 2>&1 < /dev/null &
  sleep 1; echo "started (pid $!), log: $LOG     (done = BE_XLEN DONE)"
  exit 0
fi
V2=$(pwd); [ -f $W/pod_env.sh ] && . $W/pod_env.sh; cd $V2
O=${OUT_DIR:-$(cd ../v2_outputs && pwd)}; export OUT_DIR=$O
fail() { echo "BE_XLEN FAILED: $* $(date)"; exit 1; }
echo "pod_be_xlen | arm $ARM re-encodes the products with $DLEN tokens -> $NEW | $(git log --oneline -1) | $(date)"
M=$O/dense_probe_${ARM}_model; mkdir -p $M
for f in config.json model.safetensors tokenizer.json tokenizer_config.json; do
  [ -f $M/$f ] || python pod_io.py pull dense_probe_${ARM}_model/$f || fail "model file $f of arm $ARM"
done
[ -f $O/dense_probe_$ARM.npz ] || python pod_io.py pull dense_probe_$ARM.npz || fail "embeddings of arm $ARM"
python pod_fetch_backup.py bm25_topk.npz || fail "bm25_topk.npz"
if [ ! -f $O/dense_probe_$NEW.npz ]; then
  M=$M DLEN=$DLEN OLD=$O/dense_probe_$ARM.npz OUT=$O/dense_probe_$NEW.npz python - <<'PY' || fail "encoding"
import os, time, numpy as np, torch, torch.nn.functional as F
from transformers import AutoConfig, AutoModel, AutoTokenizer
from common import load_all, doc_text_dense
M, DLEN = os.environ['M'], int(os.environ['DLEN'])
cat, _, _ = load_all()
tok = AutoTokenizer.from_pretrained(M); cfg = AutoConfig.from_pretrained(M)
if hasattr(cfg, 'reference_compile'):
    cfg.reference_compile = False
model = AutoModel.from_pretrained(M, config=cfg).cuda().eval()
texts = ['product: ' + doc_text_dense(c) for c in cat]
order = np.argsort([len(t) for t in texts]); E = None; t0 = time.time()
with torch.no_grad():
    for i in range(0, len(texts), 128):
        idx = order[i:i + 128]
        b = tok([texts[j] for j in idx], padding=True, truncation=True, max_length=DLEN, return_tensors='pt').to('cuda')
        with torch.autocast('cuda', dtype=torch.bfloat16):
            h = model(**b).last_hidden_state
        m = b['attention_mask'].unsqueeze(-1).to(h.dtype)
        e = F.normalize(((h * m).sum(1) / m.sum(1).clamp(min=1)).float(), dim=-1).cpu().half().numpy()
        if E is None:
            E = np.zeros((len(texts), e.shape[1]), np.float16)
        E[idx] = e
        if (i // 128) % 50 == 0:
            print(f'encoded {i + len(idx)}/{len(texts)} {time.time() - t0:.0f}s', flush=True)
old = np.load(os.environ['OLD'])
assert E.shape == old['doc_emb'].shape
np.savez(os.environ['OUT'], doc_emb=E, train_emb=old['train_emb'], test_emb=old['test_emb'])
print('saved', os.environ['OUT'])
PY
fi
python fuse.py --mode val --dense $O/dense_probe_$NEW.npz --params $O/fuse_params_probe_${NEW}_stage1.json > $O/probe_${NEW}_alone.log 2>&1 \
  || { tail -5 $O/probe_${NEW}_alone.log; fail "fuse"; }
echo "BE_XLEN_RESULT $NEW | BM25 + this BE:"; grep -E "inv-softmax|^BEST|^FUNNEL" $O/probe_${NEW}_alone.log | cut -c1-330
python pod_io.py push $O/dense_probe_$NEW.npz $O/probe_${NEW}_alone.log $O/fuse_params_probe_${NEW}_stage1.json || echo "WARNING: push failed"
echo "BE_XLEN DONE $(date)"
