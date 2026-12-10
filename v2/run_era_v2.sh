#!/usr/bin/env bash
# CPU only (~5 min). Era rerank variants on the saved final unions (run_era_diag.sh must have finished).
#   cd v2 && nohup bash run_era_v2.sh > ~/SageMaker/logs/era_v2.log 2>&1 &
set -euo pipefail
cd "$(dirname "$0")"
O=${OUT_DIR:-../v2_outputs}
ls -l $O/union_val_final.npz $O/union_test_final.npz
echo "== val check (unseen-gold case): median vs kde"
python era_rerank.py --union $O/union_val_final.npz --mode val --known_feat median 2>&1 | grep -E "^ERA val|^ERA known"
python era_rerank.py --union $O/union_val_final.npz --mode val --known_feat kde 2>&1 | grep -E "^ERA val|^ERA known"
echo "== test A: kde (all 5 dates), lam 1.0 / lam_known 1.0"
python era_rerank.py --union $O/union_test_final.npz --mode test --known 1 --known_feat kde --lam 1.0 --lam_known 1.0 \
  --out $O/submission_final_era_kde.csv 2>&1 | grep -E "^ERA test|wrote"
echo "== test B: median (as the 0.81901 run) with lam 1.0 / lam_known 1.0"
python era_rerank.py --union $O/union_test_final.npz --mode test --known 1 --known_feat median --lam 1.0 --lam_known 1.0 \
  --out $O/submission_final_era_known_l10.csv 2>&1 | grep -E "^ERA test|wrote"
ls -l $O/submission_final_era_kde.csv $O/submission_final_era_known_l10.csv
echo "RUN_ERA_V2 DONE $(date)"
