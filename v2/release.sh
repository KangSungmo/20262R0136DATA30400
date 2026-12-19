#!/usr/bin/env bash
# Trained weights are too large for git. They are published as GitHub Release assets of this repository
# (public, <2 GB per file) and fetched into v2_outputs/ with the names predict.sh expects.
#
#   bash v2/release.sh fetch              # anyone: download + sha256-check the weights into v2_outputs/
#   bash v2/release.sh verify             # check files already in v2_outputs/ against SHA256SUMS
#   bash v2/release.sh pack               # owner, on the training instance: build the upload folder
#   GH_TOKEN=... bash v2/release.sh upload   # owner: upload the packed files to the release tagged $TAG (draft is fine)
#
# Env: WEIGHTS_BASE  download base URL (default: this repo's release $TAG). Any static host works, e.g.
#                    https://huggingface.co/<user>/<repo>/resolve/main
#      TAG           release tag (default v1.0)
#      PACK_DIR      where pack writes (default ~/SageMaker/release)
set -euo pipefail
cd "$(dirname "$0")"
O=$(mkdir -p ../v2_outputs && cd ../v2_outputs && pwd)
REPO=KangSungmo/20262R0136DATA30400
TAG=${TAG:-v1.0}
WEIGHTS_BASE=${WEIGHTS_BASE:-https://github.com/$REPO/releases/download/$TAG}
PACK_DIR=${PACK_DIR:-$HOME/SageMaker/release}
CMD=${1:-fetch}

# release asset            -> path in v2_outputs/ (what predict.sh / cross_rerank.py read)
#   be_rr01_model.tar      -> dense_val_rr01_model/   (bi-encoder "BE": weights + tokenizer, save_pretrained format)
#   be_rr01_doc_emb.npz    -> dense_val_rr01.npz      (doc_emb of the 50k catalog under that BE; optional, saves ~5 min)
#   ce_epoch02.pt          -> cross_epoch02_weights.pt (cross-encoder "CE", inference weights: encoder + ranking head)
#   ce_r2.pt               -> ce_r2/weights.pt        (retrained CE ablation, only with SHIP_CE_R2=1 at pack time)
#   fuse params / era     -> committed in git: v2/params/*.json (copied to v2_outputs/ by fetch)

copy_params() {
  for f in params/*.json; do
    [ -e "$f" ] || continue
    [ -f "$O/$(basename "$f")" ] || cp "$f" "$O/"
  done
}

case "$CMD" in
pack)
  mkdir -p "$PACK_DIR"; P=$PACK_DIR
  [ -d "$O/dense_val_rr01_model" ] && [ -n "$(ls -A "$O/dense_val_rr01_model")" ] || { echo "missing $O/dense_val_rr01_model"; exit 1; }
  tar -C "$O" -cf "$P/be_rr01_model.tar" dense_val_rr01_model
  python - "$O/dense_val_rr01.npz" "$P/be_rr01_doc_emb.npz" <<'PY'
import sys, numpy as np
np.savez(sys.argv[2], doc_emb=np.load(sys.argv[1])['doc_emb'])   # doc side only: no train/test query embeddings
PY
  cp "$O/cross_epoch02_weights.pt" "$P/ce_epoch02.pt"
  # retrained CEs (ce_r1/ce_r2) lost to epoch_02 on val; ship them only as ablation artifacts when asked
  if [ "${SHIP_CE_R2:-0}" = 1 ] && [ -f "$O/ce_r2/weights.pt" ]; then cp "$O/ce_r2/weights.pt" "$P/ce_r2.pt"; fi
  # small files: fusion params and run manifests (configs, seeds, library versions) -> also go to git (v2/params/)
  mkdir -p "$P/params" "$P/manifests"
  for f in fuse_params_rr01_stage1.json fuse_params_final.json fuse_params_final_rr01.json; do [ -f "$O/$f" ] && cp "$O/$f" "$P/params/"; done
  cp "$O"/*_manifest.json "$P/manifests/" 2>/dev/null || true
  if [ "${SHIP_CE_R2:-0}" = 1 ] && [ -f "$O/ce_r2/negs.npz" ]; then cp "$O/ce_r2/negs.npz" "$P/ce_r2_negs.npz"; fi
  (cd "$P" && sha256sum *.tar *.npz *.pt > SHA256SUMS)
  tar -C "$P" -czf "$P/small_files.tgz" params manifests SHA256SUMS
  ls -l "$P"; cat "$P/SHA256SUMS"
  echo "PACK DONE -> $P   (upload every *.tar *.npz *.pt + SHA256SUMS; send small_files.tgz so params/manifests go into git)"
  ;;
upload)
  : "${GH_TOKEN:?a GitHub token with contents:write on $REPO}"
  if [ -z "${RELEASE_ID:-}" ]; then   # find the release (draft included) whose tag is $TAG
    RELEASE_ID=$(curl -sSf -H "Authorization: Bearer $GH_TOKEN" "https://api.github.com/repos/$REPO/releases?per_page=100" |
      python -c "import json,sys; print(next((str(r['id']) for r in json.load(sys.stdin) if r['tag_name'] == '$TAG'), ''))")
    [ -n "$RELEASE_ID" ] || { echo "no release with tag $TAG: create it on GitHub first (Releases -> Draft a new release)"; exit 1; }
  fi
  echo "release $TAG id $RELEASE_ID"
  for f in "$PACK_DIR"/*.tar "$PACK_DIR"/*.npz "$PACK_DIR"/*.pt "$PACK_DIR"/SHA256SUMS; do
    [ -f "$f" ] || continue
    echo "uploading $(basename "$f") ($(du -h "$f" | cut -f1))"
    curl -sSf -X POST -H "Authorization: Bearer $GH_TOKEN" -H "Content-Type: application/octet-stream" \
      -T "$f" "https://uploads.github.com/repos/$REPO/releases/$RELEASE_ID/assets?name=$(basename "$f")" \
      -o /dev/null && echo "  ok"
  done
  echo "UPLOAD DONE"
  ;;
fetch)
  T=$O/_download; mkdir -p "$T"
  curl -sSfL "$WEIGHTS_BASE/SHA256SUMS" -o "$T/SHA256SUMS"
  while read -r sum name; do
    if [ -f "$T/$name" ] && echo "$sum  $T/$name" | sha256sum -c --quiet - 2>/dev/null; then echo "have $name"; continue; fi
    echo "downloading $name"; curl -sSfL --retry 4 "$WEIGHTS_BASE/$name" -o "$T/$name"
  done < "$T/SHA256SUMS"
  (cd "$T" && sha256sum -c SHA256SUMS)
  [ -d "$O/dense_val_rr01_model" ] || tar -C "$O" -xf "$T/be_rr01_model.tar"
  [ -f "$O/dense_val_rr01.npz" ] || cp "$T/be_rr01_doc_emb.npz" "$O/dense_val_rr01.npz"
  [ -f "$O/cross_epoch02_weights.pt" ] || cp "$T/ce_epoch02.pt" "$O/cross_epoch02_weights.pt"
  [ -f "$T/ce_r2.pt" ] && { mkdir -p "$O/ce_r2"; [ -f "$O/ce_r2/weights.pt" ] || cp "$T/ce_r2.pt" "$O/ce_r2/weights.pt"; }
  copy_params
  ls -l "$O"
  echo "FETCH DONE (weights in $O; download cache $T can be deleted)"
  ;;
verify)
  copy_params
  T=$O/_download
  [ -f "$T/SHA256SUMS" ] || curl -sSfL "$WEIGHTS_BASE/SHA256SUMS" -o "$T/SHA256SUMS" --create-dirs
  ok=1
  check() { [ -f "$2" ] || { echo "MISSING $2"; ok=0; return; }
            s=$(grep " $1\$" "$T/SHA256SUMS" | cut -d' ' -f1); [ -z "$s" ] && return
            [ "$(sha256sum "$2" | cut -d' ' -f1)" = "$s" ] && echo "OK $2" || { echo "SHA MISMATCH $2"; ok=0; }; }
  check ce_epoch02.pt "$O/cross_epoch02_weights.pt"
  [ -f "$O/dense_val_rr01_model/config.json" ] && echo "OK $O/dense_val_rr01_model" || { echo "MISSING $O/dense_val_rr01_model"; ok=0; }
  for f in params/*.json; do [ -e "$f" ] && echo "OK $O/$(basename "$f")"; done
  [ $ok = 1 ] && echo "VERIFY OK" || { echo "VERIFY FAILED"; exit 1; }
  ;;
*) echo "usage: release.sh fetch|verify|pack|upload"; exit 2;;
esac
