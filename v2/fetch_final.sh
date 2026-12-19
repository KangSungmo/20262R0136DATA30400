#!/usr/bin/env bash
# Trained weights of the FINAL system (Kaggle public 0.89596) -> v2_outputs/, from the GitHub release of this repository.
# One line per file in params/final_weights.sha256:  <sha256>  <release asset>  <path under v2_outputs/>
#   bash v2/fetch_final.sh               download what is missing, sha256-check every file
#   VERIFY_ONLY=1 bash v2/fetch_final.sh  only check the files that are already there
# Env: TAG (release tag, default v1.0), WEIGHTS_BASE (any static host with the same file names), OUT_DIR (default <repo>/v2_outputs),
#      MANIFEST (default params/final_weights.sha256).
# About 7.5 GB. The fusion parameters (params/*.json) are copied next to the weights. Last line: FETCH_FINAL DONE.
set -euo pipefail
cd "$(dirname "$0")"
O=${OUT_DIR:-$(mkdir -p ../v2_outputs && cd ../v2_outputs && pwd)}; mkdir -p "$O"
REPO=KangSungmo/20262R0136DATA30400
BASE=${WEIGHTS_BASE:-https://github.com/$REPO/releases/download/${TAG:-v1.0}}
ok=1
while read -r sum asset target; do
  case "$sum" in ''|'#'*) continue;; esac
  f=$O/$target; mkdir -p "$(dirname "$f")"
  if [ -f "$f" ] && [ "$(sha256sum "$f" | cut -d' ' -f1)" = "$sum" ]; then echo "have $target"; continue; fi
  if [ "${VERIFY_ONLY:-0}" = 1 ]; then echo "MISSING or different: $target"; ok=0; continue; fi
  echo "downloading $asset -> $target"
  curl -sSfL --retry 4 "$BASE/$asset" -o "$f.part"
  [ "$(sha256sum "$f.part" | cut -d' ' -f1)" = "$sum" ] || { echo "SHA256 MISMATCH: $asset"; rm -f "$f.part"; exit 1; }
  mv "$f.part" "$f"
done < "${MANIFEST:-params/final_weights.sha256}"
for f in params/*.json; do [ -f "$O/$(basename "$f")" ] || cp "$f" "$O/"; done
[ $ok = 1 ] || { echo "FETCH_FINAL: files are missing or differ"; exit 1; }
echo "FETCH_FINAL DONE (weights in $O)"
