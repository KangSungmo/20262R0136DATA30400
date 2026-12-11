#!/usr/bin/env bash
# lwx + small correction head (val only, no test): smoke -> features (GPU ~20 min) -> heads (GPU few min)
#   bash pod_pairhead.sh     log /workspace/logs/pairhead.log, ends PAIRHEAD DONE (or PAIRHEAD FAILED)
set -uo pipefail
cd "$(dirname "$0")"
fail() { echo "PAIRHEAD FAILED: $* $(date)"; exit 1; }
O=../v2_outputs
for f in lw_lwx/weights.pt lw_lwx/val_scores_k20.npz era_dump_val.npz train_cross_top50.npz; do [ -f $O/$f ] || fail "missing $O/$f"; done
echo "pairhead | $(git log --oneline -1 2>/dev/null) | $(date)"
python lw_pairhead.py --stage feats --limit 64 --out $O/lw_pairhead_smoke || fail smoke-feats
python lw_pairhead.py --stage heads --limit 64 --out $O/lw_pairhead_smoke --epochs 1 || fail smoke-heads
rm -rf $O/lw_pairhead_smoke
python lw_pairhead.py --stage feats || fail feats
python lw_pairhead.py --stage heads || fail heads
grep -E "PH_FEATS_REPRO|PH lists|PH lwx alone|PH_PAIRS|PH base|PH train|PH_EVAL" $O/lw_pairhead/run.log
echo "PAIRHEAD DONE $(date)"
