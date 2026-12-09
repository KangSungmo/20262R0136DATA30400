#!/usr/bin/env bash
# Run a long job from the TERMINAL, safely, on SageMaker.
#   bash v2/job.sh NAME COMMAND...            e.g. bash v2/job.sh shard0 python cross_rerank.py --cands ../v2_outputs/test_cands.npz --shard 0/2
#   STOP=1 bash v2/job.sh NAME COMMAND...     same, and stop the notebook instance if the command succeeds
# What it does:
#   * runs COMMAND in v2/ in the background (survives closing the terminal), log -> ~/SageMaker/logs/NAME.log
#   * picks a python that has torch (installs transformers>=4.48 if missing) and puts it first on PATH
#   * refuses to start while another job.sh job is running (never two GPU jobs on one instance)
#   * last log line: JOB_EXIT <code> <date>
# SageMaker's idle auto-stop only sees notebook kernels, not terminals: job.sh therefore starts keepalive.py,
# which keeps a Jupyter kernel busy while any job.sh job runs (look for "KEEPALIVE OK"; no notebook cell needed).
set -u
NAME=$1; shift
LOGDIR=$HOME/SageMaker/logs; mkdir -p "$LOGDIR"; LOG=$LOGDIR/$NAME.log
if [ -z "${JOB_INNER:-}" ]; then
  if pgrep -f "[j]ob.sh" | grep -vq "^$$\$"; then echo "another job.sh job is running:"; pgrep -af "[j]ob.sh" | grep -v "^$$ "; exit 1; fi
  JOB_INNER=1 nohup bash "$0" "$NAME" "$@" > "$LOG" 2>&1 &
  sleep 1; echo "started $NAME (pid $!), log: $LOG"; echo "watch: tail -f $LOG"
  # keep the instance from idle-stopping while the job runs (busy Jupyter kernel; KEEPALIVE=0 to skip)
  if [ "${KEEPALIVE:-1}" = 1 ]; then
    for kp in $HOME/anaconda3/envs/JupyterSystemEnv/bin/python $(which -a python3 python 2>/dev/null) $HOME/anaconda3/envs/*/bin/python; do
      [ -x "$kp" ] && "$kp" -c "import tornado" 2>/dev/null && { "$kp" "$(dirname "$0")/keepalive.py"; break; }
    done
  fi
  exit 0
fi
PY=""
# prefer a python that already has torch; packages installed with pip are lost when the instance stops,
# so transformers>=4.48 (ModernBERT) is installed into it here if missing
for p in $HOME/anaconda3/envs/pytorch*/bin/python $(which -a python python3 2>/dev/null) $HOME/anaconda3/envs/*/bin/python; do
  [ -x "$p" ] && "$p" -c "import torch" 2>/dev/null && PY=$p && break
done
[ -z "$PY" ] && { echo "no python with torch"; echo "JOB_EXIT 99 $(date)"; exit 99; }
"$PY" -c "import transformers as t; assert tuple(map(int, t.__version__.split('.')[:2])) >= (4, 48)" 2>/dev/null || {
  echo "installing transformers>=4.48 into $PY"; "$PY" -m pip install -q "transformers>=4.48" scipy bm25s PyStemmer; }
"$PY" -c "import transformers as t; print('transformers', t.__version__)" || { echo "JOB_EXIT 98 $(date)"; exit 98; }
export PATH="$(dirname "$PY"):$PATH"
echo "job $NAME | python $PY | $(date)"; echo "cmd: $*"
nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader 2>/dev/null
cd "$(dirname "$0")" && "$@"
rc=$?
echo "JOB_EXIT $rc $(date)"
if [ "$rc" = 0 ] && [ "${STOP:-0}" = 1 ]; then
  NB=$(python -c "import json;print(json.load(open('/opt/ml/metadata/resource-metadata.json'))['ResourceName'])")
  echo "stopping notebook instance $NB"; aws sagemaker stop-notebook-instance --notebook-instance-name "$NB"
fi
