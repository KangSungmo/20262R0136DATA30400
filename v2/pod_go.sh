#!/usr/bin/env bash
# Pod launcher: checks the GitHub token, then (in the background) waits for a setup that is still running, runs
# pod_setup.sh with the token and starts one job from v2/.
#   read -s GH_TOKEN && export GH_TOKEN          (or the token is in /workspace/.gh_token)
#   JOB='ARMS="mbm ctr" bash pod_be_probe.sh' bash pod_go.sh
# log /workspace/logs/pod_go.log ; last line "POD_GO STARTED" (the job then writes its own log) or "POD_GO FAILED".
set -uo pipefail
W=${W:-/workspace}; BR=${BR:-claude/project-thread-dofnls}; mkdir -p $W/logs
INPUTS=${INPUTS:-"train_cross_top50.npz era_dump_val.npz"}
[ -n "${GH_TOKEN:-}" ] || export GH_TOKEN=$(cat $W/.gh_token 2>/dev/null || true)
[ -n "${GH_TOKEN:-}" ] || { echo "POD_GO FAILED: no token (read -s GH_TOKEN && export GH_TOKEN)"; exit 1; }
[ -n "${JOB:-}" ] || { echo "POD_GO FAILED: JOB is not set"; exit 1; }
if [ -z "${POD_GO_INNER:-}" ]; then
  CODE=$(curl -s -o /dev/null -w "%{http_code}" -H "Authorization: Bearer $GH_TOKEN" \
    https://api.github.com/repos/KangSungmo/20262R0136DATA30400/releases/477846825)
  [ "$CODE" = 200 ] || { echo "TOKEN BAD (GitHub answered $CODE for the draft release): enter it again"; rm -f $W/.gh_token; exit 1; }
  echo "TOKEN OK"
  export BR INPUTS JOB
  POD_GO_INNER=1 setsid nohup bash "$0" > $W/logs/pod_go.log 2>&1 < /dev/null &
  sleep 1; echo "started in the background (pid $!), log: $W/logs/pod_go.log"
  exit 0
fi
echo "pod_go | job: $JOB | $(date)"
while pgrep -f "[p]od_setup.sh" > /dev/null; do sleep 5; done
[ -f $W/pod_setup.sh ] || curl -sSfL https://raw.githubusercontent.com/KangSungmo/20262R0136DATA30400/$BR/v2/pod_setup.sh -o $W/pod_setup.sh
BR=$BR INPUTS="$INPUTS" bash $W/pod_setup.sh > $W/pod_setup.log 2>&1
tail -1 $W/pod_setup.log | grep -q "POD_SETUP OK" || { tail -20 $W/pod_setup.log; echo "POD_GO FAILED: setup $(date)"; exit 1; }
tail -3 $W/pod_setup.log
. $W/pod_env.sh
eval "$JOB" || { echo "POD_GO FAILED: job did not start $(date)"; exit 1; }
echo "POD_GO STARTED $(date)"
