#!/usr/bin/env bash
# Arm SCV on the pod: further training of the SC pair model on val-query couples only (3 epochs), then test scoring with the lambda fixed
# from the SC val run (pair_SC/val_summary.json). No val check is possible for this model; it is judged on Kaggle only.
# setsid nohup bash pod_pair_scv.sh > /workspace/logs/pair_scv.log 2>&1 < /dev/null &      ends PAIR_SCV DONE / PAIR_SCV FAILED, then a last sync
set -uo pipefail
cd /workspace/20262R0136DATA30400/v2; source /workspace/venv/bin/activate; export HF_HOME=/workspace/hf
W=/workspace; O=../v2_outputs
export GH_TOKEN=$(cat $W/.gh_token)
main() {
 python pod_io.py pull lw_pairhead/ce_val_cross.npz era_dump_test_cutB.npz lwx_test_scores_cutB.npz submission_lwx_cutB_w0.5.csv || return 1
 [ -f $O/pair_SC/weights.pt ] && [ -f $O/pair_SC/val_summary.json ] || { echo "no pair_SC model"; return 1; }
 python pair_model.py --stage train --tag SCV --init $O/pair_SC/weights.pt || return 1
 cp $O/pair_SC/val_summary.json $O/pair_SCV/val_summary.json
 python pod_sync.py | tail -1
 python pair_model.py --stage test --tag SCV --test_dump $O/era_dump_test_cutB.npz --test_lw $O/lwx_test_scores_cutB.npz --test_base $O/submission_lwx_cutB_w0.5.csv || return 1
}
main; RC=$?
[ $RC = 0 ] && echo "PAIR_SCV DONE $(date)" || echo "PAIR_SCV FAILED $(date)"
cp $W/logs/pair_scv.log $W/logs/pair_scv_final.log
python pod_sync.py | tail -1
echo "PAIR_SCV WRAPPED $(date)"
