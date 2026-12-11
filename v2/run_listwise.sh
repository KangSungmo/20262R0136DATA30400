#!/usr/bin/env bash
# Listwise reranker, VAL EXPERIMENT ONLY (nothing in the main pipeline changes). acct2, one GPU job at a time.
#   bash v2/job.sh lw1 bash run_listwise.sh
# Steps: 1) era dump of the val final ranking (CPU ~10 min, must print 1.0:0.7685)
#        2) smoke test on 64 queries (GPU ~2 min, catches out-of-memory before the long run)
#        3) training on the 18k split-train lists with val evaluations on the way (LW_EVAL lines), final LW_FINAL
# Resumable: training restarts from v2_outputs/lw_<TAG>/last.pt. Out of memory -> LW_ARGS="--micro 1 --accum 4".
set -euo pipefail
cd "$(dirname "$0")"
O=${OUT_DIR:-../v2_outputs}
TAG=${TAG:-lw1}
ERA=${ERA:-era_lw.py}
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
ls -l $O/union_val_final.npz $O/train_cross_top50.npz $O/cross_epoch02_weights.pt listwise_rerank.py $ERA
df -h $O | tail -1
python -c "import sklearn, scipy" || pip install -q scikit-learn scipy
echo "== 1/3 era dump of the val final ranking $(date)"
if [ ! -f $O/era_dump_val.npz ]; then
  python $ERA --union $O/union_val_final.npz --mode val --known 1 --known_feat kde --lam 1.0 --lam_known 1.0 \
    --dump $O/era_dump_val.npz.tmp.npz 2>&1 | grep -E "^ERA val|^wrote|Error|Traceback" || true
  [ -f $O/era_dump_val.npz.tmp.npz ] || { echo "era dump failed"; exit 1; }
  mv $O/era_dump_val.npz.tmp.npz $O/era_dump_val.npz
fi
python - <<PY
import numpy as np
z = np.load('$O/era_dump_val.npz')
top = np.take_along_axis(z['cands'], np.argsort(-z['score'], 1)[:, :10], 1)
r = float((top == z['gold'][:, None]).any(1).mean())
print(f'LW_PRIOR val R@10 of the era-reranked final ranking: {r:.4f} (expected 0.7685)')
assert abs(r - 0.7685) < 0.003, 'the era dump does not reproduce the known val number: stop and report'
PY
echo "== 2/3 smoke test (64 queries) $(date)"
[ -f $O/lw_${TAG}_smoke/weights.pt ] || python listwise_rerank.py --tag ${TAG}_smoke --limit 64 --eval_every 8 --save_every 4 --eval_k 20 ${LW_ARGS:-}
echo "== 3/3 training + val evaluation (watch the ETA in the 'LW step' lines) $(date)"
[ -f $O/lw_$TAG/weights.pt ] || python listwise_rerank.py --tag $TAG --eval_every ${EVAL_EVERY:-750} ${LW_ARGS:-}
grep -E "LW_EVAL|LW_FINAL" $O/lw_$TAG/train.log | tail -12
echo "RUN_LISTWISE DONE $(date)"
