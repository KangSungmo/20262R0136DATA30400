#!/usr/bin/env bash
# Waits for the B1 reranker job (log ~/SageMaker/logs/b1.log) to finish, then starts the MoE job (K=50).
#   nohup bash v2/moe_after_b1.sh > ~/SageMaker/logs/moe_wait.out 2>&1 &
# Safe to start before or after B1: it first waits until b1.log has a JOB_EXIT line (written when B1 ends).
# (kept in its own file so the text "job.sh" never appears in this waiter's command line: job.sh refuses to
#  start while another command line matches it)
cd "$(dirname "$0")/.."
L=$HOME/SageMaker/logs/b1.log
echo "waiting for JOB_EXIT in $L $(date)"
until grep -q JOB_EXIT "$L" 2>/dev/null; do sleep 60; done
echo "B1 done: $(grep JOB_EXIT "$L" | tail -1)"
sleep 60
K=${K:-50} bash v2/job.sh moe bash run_moe.sh
echo "waiter done $(date)"
