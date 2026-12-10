Fusion parameters tuned on the 2k validation split (`fuse.py --mode val` writes them; `fuse.py --mode test` and
`predict.sh` read them). They are small, so they live in git; `release.sh fetch` copies them to `v2_outputs/`.

| file | written by | used by |
|---|---|---|
| `fuse_params_rr01_stage1.json` | `run_rr01.sh` step 1 (BM25 + BE, val) | `predict.sh` step 3 (top-50 cut) |
| `fuse_params_final.json` (or a rr01-tuned successor) | `fuse.py --mode val` with BE + CE on val | `predict.sh` step 5 (final fusion) |
