#!/usr/bin/env bash
# Pod queue after pod_soup_test.sh (all inputs from the work-backup restore in /workspace/sm, so acct2 can be stopped):
#  1) soup file for Kaggle (CPU, run_soup_b.sh with acct2's exact fuse_cutab.py / era_cutab.py from the backup)
#  2) val rehearsal of predict.sh (GPU, worktree /workspace/pred of branch 2gdjz7)
#  3) listwise test scores on arm B for lw2, lw2mix (GPU)
#   setsid nohup bash pod_chain2.sh > /workspace/logs/chain2.log 2>&1 < /dev/null &     ends CHAIN2 DONE
set -uo pipefail
cd "$(dirname "$0")"; V=$(pwd)
S=/workspace/sm/20262R0136DATA30400/v2_outputs; L=/workspace/logs
echo "chain2 start $(date)"
until grep -q "POD_SOUP DONE" $L/soup.log 2>/dev/null; do
  grep -q "POD_SOUP FAILED" $L/soup.log 2>/dev/null && { echo "CHAIN2: soup failed, skipping step 1"; break; }; sleep 60; done
if grep -q "POD_SOUP DONE" $L/soup.log; then
  echo "== 1 soup file $(date)"
  cp /workspace/sm/20262R0136DATA30400/v2/fuse_cutab.py /workspace/sm/20262R0136DATA30400/v2/era_cutab.py $V/
  OUT_DIR=$S SOUP=$V/../v2_outputs/cutab/test_cross_cut_soup.npz bash run_soup_b.sh > $L/soupb.log 2>&1 \
    && OUT_DIR=$S python pod_io.py push $S/submission_soup_B_r0.2.csv
  grep -E "SOUP_REPRO|SOUP_B|RUN_SOUP_B|Error" $L/soupb.log
fi
echo "== 2 rehearsal $(date)"
if [ ! -d /workspace/pred ]; then
  git -C /workspace/20262R0136DATA30400 fetch -q origin claude/project-thread-2gdjz7 \
    && git -C /workspace/20262R0136DATA30400 worktree add /workspace/pred FETCH_HEAD; fi
( export ROOT_O=$S HF_HOME=/workspace/hf PYTHONDONTWRITEBYTECODE=1
  ls -ld $S/dense_val_rr01_model $S/dense_val_rr01.npz $S/bm25_topk.npz $S/fuse_params_final.json $S/cross_epoch02_weights.pt /workspace/pred/data304_outputs/split.json
  cd /workspace/pred/v2 && CROSS_CKPT=$S/cross_epoch02_weights.pt bash run_rehearsal.sh > $L/rehearsal.log 2>&1 )
grep -E "REHEARSAL|RUN_REHEARSAL|Traceback" $L/rehearsal.log | tail -8
echo "== 3 listwise test scores (arm B) $(date)"
for T in lw2 lw2mix; do POD_INNER=1 ARM=B TAG=$T bash pod_score_test.sh > $L/pod_score_$T.log 2>&1; tail -1 $L/pod_score_$T.log; done
echo "CHAIN2 DONE $(date)"
