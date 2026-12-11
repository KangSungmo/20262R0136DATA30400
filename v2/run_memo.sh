#!/usr/bin/env bash
# GPT search-note pilot on val (pilot 2): sends the requests of both styles, then scores BM25 / BE / CE with and without notes.
#   read -s OPENAI_API_KEY && export OPENAI_API_KEY      (the key is typed hidden, never written to a file or a log)
#   bash v2/job.sh memo bash run_memo.sh                 log: ~/SageMaker/logs/memo.log, ends with RUN_MEMO DONE
# Needs plan.json of both styles (python gpt_memo.py --mode plan [--style compact]), v2_outputs/era_dump_val.npz,
# dense_val_rr01_model and cross_epoch02_weights.pt. Product metadata only is sent, never review text.
# A failed request stops the script; starting it again continues (requests already answered are not sent again).
set -euo pipefail
O=${O:-../v2_outputs}
for f in "$O/era_dump_val.npz" "$O/gpt_memo/plan.json" "$O/gpt_memo_compact/plan.json" "$O/cross_epoch02_weights.pt" "$O/dense_val_rr01_model/config.json"; do
  [ -e "$f" ] || { echo "RUN_MEMO missing $f"; exit 2; }
done
[ -n "${OPENAI_API_KEY:-}" ] || { echo "RUN_MEMO: OPENAI_API_KEY is not set in this shell (read -s OPENAI_API_KEY && export OPENAI_API_KEY)"; exit 2; }
echo "== 1) requests, full notes (40/80/120 products per request)";       python gpt_memo.py --mode call
echo "== 2) requests, compact keywords (215/120/160 products per request)"; python gpt_memo.py --mode call --style compact
echo "== 3) scoring, full notes";       python gpt_memo.py --mode eval
echo "== 4) scoring, compact keywords"; python gpt_memo.py --mode eval --style compact
echo "RUN_MEMO DONE"
