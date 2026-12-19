#!/usr/bin/env bash
# Stop this notebook instance once a job.sh job has ended, whether it succeeded or failed.
#   nohup bash v2/stop_after.sh moe > ~/SageMaker/logs/stop_after_moe.out 2>&1 &
# It waits for a JOB_EXIT line in ~/SageMaker/logs/<name>.log (job.sh writes it when the command ends, any exit code),
# then waits 2 minutes and stops the instance. Killing the job.sh wrapper writes no JOB_EXIT, so no stop happens.
# Cancel with: pkill -f "stop_after[.]sh"
NAME=${1:?job name, e.g. moe}
L=$HOME/SageMaker/logs/$NAME.log
NB=$(python3 -c "import json;print(json.load(open('/opt/ml/metadata/resource-metadata.json'))['ResourceName'])" 2>/dev/null)
echo "instance $NB | waiting for JOB_EXIT in $L | $(date)"
aws sagemaker describe-notebook-instance --notebook-instance-name "$NB" --query NotebookInstanceStatus --output text \
  && echo "describe OK (permission check)"
until grep -q JOB_EXIT "$L" 2>/dev/null; do sleep 60; done
echo "job ended: $(grep JOB_EXIT "$L" | tail -1) | stopping in 2 min | $(date)"
sleep 120
aws sagemaker stop-notebook-instance --notebook-instance-name "$NB" && echo "stop requested $(date)"
