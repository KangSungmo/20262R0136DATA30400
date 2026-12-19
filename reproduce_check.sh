#!/usr/bin/env bash
# QUICK CHECK WITHOUT A GPU (about 2 minutes on a CPU, no download, no weights).
#
#   bash reproduce_check.sh
#
# Re-runs the last four stages of the submitted system (stages 7-10 of REPRODUCE.md section F0) on the score files that
# the GPU stages of our test run wrote (v2/final_scores/, in git) and compares the sha256 of the result with the file
# that was submitted to Kaggle (public 0.90341). Last line: CHECK_FINAL OK.
# Needs only: pip install -r requirements.txt
set -euo pipefail
exec bash "$(cd "$(dirname "$0")" && pwd)/v2/check_final.sh" "$@"
