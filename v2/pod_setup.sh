#!/usr/bin/env bash
# One-time setup of a rented GPU pod (RunPod, PyTorch template, volume mounted at /workspace).
#   read -s GH_TOKEN && export GH_TOKEN
#   curl -sSfL https://raw.githubusercontent.com/KangSungmo/20262R0136DATA30400/claude/project-thread-tbm4q6/v2/pod_setup.sh -o /workspace/pod_setup.sh
#   bash /workspace/pod_setup.sh 2>&1 | tee /workspace/pod_setup.log            last line: POD_SETUP OK
# Safe to run again (every step skips what is already done). About 5-10 min (pip ~3 GB, model + inputs ~1 GB).
# What it does:
#   1. clone the repo into /workspace/20262R0136DATA30400, branch claude/project-thread-tbm4q6 (= bpwns6 + pod scripts)
#   2. python venv /workspace/venv with the versions used on acct2: torch 2.10.0 (CUDA 12.8 build), transformers 5.20.2,
#      numpy 2.2.6, scipy 1.15.2, scikit-learn 1.7.2, bm25s 0.3.17 (numpy alone was seen to change results)
#   3. GPU check (driver must support CUDA 12.8, bf16 matmul on the GPU)
#   4. ModernBERT-base download into /workspace/hf
#   5. inputs from the draft release pod-io (pushed from acct2), each sha256-checked against the release
#   6. checks: data files, val dump fields, free disk
# Writes /workspace/pod_env.sh (source it in every new terminal).
set -euo pipefail
W=${W:-/workspace}
R=$W/20262R0136DATA30400
BR=${BR:-claude/project-thread-tbm4q6}
INPUTS=${INPUTS:-"lw_lw1/weights.pt train_cross_top50.npz era_dump_val.npz"}
[ -n "${GH_TOKEN:-}" ] || { echo "GH_TOKEN is not set: run  read -s GH_TOKEN && export GH_TOKEN  first"; exit 1; }
mkdir -p $W/logs $W/hf

echo "== 1/6 repo ($BR) $(date)"
command -v git >/dev/null || { apt-get update -qq && apt-get install -y -qq git; }
[ -d $R/.git ] || git clone -q https://github.com/KangSungmo/20262R0136DATA30400 $R
cd $R
if pgrep -f "[l]istwise_rerank.py" >/dev/null; then
  echo "a listwise job is running: not touching the checkout"
else
  git fetch -q origin $BR && git checkout -q -B $BR FETCH_HEAD
fi
git log --oneline -1

echo "== 2/6 python environment $(date)"
PYB=$(command -v python3.12 || command -v python3.11 || command -v python3.10 || command -v python3)
"$PYB" -c "import sys; assert sys.version_info >= (3, 10), sys.version" || { echo "need python >= 3.10"; exit 1; }
[ -x $W/venv/bin/python ] || "$PYB" -m venv $W/venv || { apt-get update -qq && apt-get install -y -qq python3-venv && "$PYB" -m venv $W/venv; }
. $W/venv/bin/activate
python -m pip install -q --upgrade pip
python -m pip install -q torch==2.10.0 transformers==5.20.2 numpy==2.2.6 scipy==1.15.2 scikit-learn==1.7.2 \
    bm25s==0.3.17 PyStemmer
python - <<'PY'
import numpy, torch, transformers, scipy, sklearn, bm25s
v = dict(numpy=numpy.__version__, torch=torch.__version__, transformers=transformers.__version__, scipy=scipy.__version__,
         sklearn=sklearn.__version__, bm25s=bm25s.__version__)
print('versions', v)
want = dict(numpy='2.2.6', transformers='5.20.2', scipy='1.15.2', sklearn='1.7.2', bm25s='0.3.17')
bad = {k: v[k] for k in want if v[k] != want[k]}
assert not bad and v['torch'].startswith('2.10.0') and torch.version.cuda == '12.8', f'version mismatch {bad} torch {v["torch"]} cuda {torch.version.cuda}'
PY

cat > $W/pod_env.sh <<EOF
. $W/venv/bin/activate
export HF_HOME=$W/hf
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd $R/v2
EOF
. $W/pod_env.sh

echo "== 3/6 GPU $(date)"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
python - <<'PY'
import torch
assert torch.cuda.is_available(), 'torch sees no GPU: the driver is too old for CUDA 12.8 (deploy with the CUDA 12.8+ filter)'
x = torch.randn(4096, 4096, device='cuda', dtype=torch.bfloat16)
torch.cuda.synchronize(); print('GPU OK', torch.cuda.get_device_name(0), float((x @ x).float().abs().mean()))
PY

echo "== 4/6 ModernBERT-base download $(date)"
python -c "from transformers import AutoTokenizer, AutoModel; AutoTokenizer.from_pretrained('answerdotai/ModernBERT-base'); AutoModel.from_pretrained('answerdotai/ModernBERT-base'); print('ModernBERT-base OK')"

echo "== 5/6 inputs from the draft release pod-io $(date)"
python pod_io.py pull $INPUTS

echo "== 6/6 checks $(date)"
python - <<'PY'
import json, os, numpy as np
from common import load_all, load_split, OUT_DIR
cat, train, test = load_all(); tr, va = load_split()
print(f'data: catalog {len(cat)}, train {len(train)}, test {len(test)}, split-train {len(tr)}, val {len(va)}')
V = np.load(os.path.join(OUT_DIR, 'era_dump_val.npz'))
miss = [k for k in ('qidx', 'cands', 'score', 'gold', 'split', 'Z', 'L_pred', 'known') if k not in V.files]
assert not miss, f'era_dump_val.npz lacks {miss}'
T = np.load(os.path.join(OUT_DIR, 'train_cross_top50.npz'))
print('val dump', V['cands'].shape, '| train lists', T['cands'].shape)
PY
df -h $W | tail -1
FREE=$(df -Pk $W | tail -1 | awk '{print int($4/1048576)}')
[ "$FREE" -ge 10 ] || { echo "only ${FREE} GB free under $W: give the pod a bigger volume (each run needs ~5 GB)"; exit 1; }
echo "POD_SETUP OK $(date)"
