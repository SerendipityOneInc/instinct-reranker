#!/usr/bin/env bash
# Official Qwen first stage, then candidate export. Requires git, git-lfs,
# Python 3.10/3.11, CUDA toolkit/compiler (for flash-attn), and a CUDA GPU.
# WORK holds checkout/venv/predictions; OUT is the final mteb_r family directory.
# GPU options: CUDA_VISIBLE_DEVICES=0 (or 0,1), BATCH_SIZE=8, OMP_NUM_THREADS=8.
set -euo pipefail
set -x
B=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
WORK=${WORK:-.cache/qwen-first-stage}
OUT=${OUT:-data-from-source/mteb_r}
CACHE=${CACHE:-.cache/source-builders}
PYTHON=${PYTHON:-python}
mkdir -p "$WORK" "$OUT" "$CACHE"
WORK=$(cd "$WORK" && pwd)
OUT=$(cd "$OUT" && pwd)
CACHE=$(cd "$CACHE" && pwd)
export HF_HOME="$CACHE" HF_HUB_CACHE="$CACHE/hub" HF_DATASETS_CACHE="$CACHE/datasets"
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-8}
export OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-8}
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
REPO="$WORK/Qwen3-Embedding"
COMMIT=44548aa5f0a0aed1c76d64e19afe47727a325b8f
if [[ ! -d $REPO/.git ]]; then
    GIT_LFS_SKIP_SMUDGE=1 git clone https://github.com/QwenLM/Qwen3-Embedding "$REPO"
fi
git -C "$REPO" checkout --detach "$COMMIT"
git -C "$REPO" lfs pull
[[ -f $WORK/venv/bin/python ]] || "$PYTHON" -m venv "$WORK/venv"
P="$WORK/venv/bin/python"
# Install torch before flash-attn builds; constraints keep upstream requirements
# and subsequent installs on the released evaluation stack.
cat > "$WORK/constraints.txt" <<'PINS'
mteb==1.38.9
sentence-transformers==4.1.0
transformers==4.51.3
torch==2.6.0
PINS
"$P" -m pip install --upgrade pip wheel setuptools packaging ninja
"$P" -m pip install -c "$WORK/constraints.txt" torch==2.6.0
"$P" -m pip install --no-build-isolation -c "$WORK/constraints.txt" -r "$REPO/evaluation/requirements.txt" sentence-transformers==4.1.0
"$P" -m pip check
cd "$REPO/evaluation"
"$P" -c 'import json; json.load(open("task_prompts.json"))' # Detect an unhydrated LFS pointer.
TASKS=ArguAna,CQADupstackGamingRetrieval,CQADupstackUnixRetrieval,ClimateFEVERHardNegatives,FEVERHardNegatives,FiQA2018,HotpotQAHardNegatives,SCIDOCS,TRECCOVID,Touche2020Retrieval.v3
# --tasks is a comma-separated string. Do NOT pass --benchmark: that takes
# precedence over --tasks in upstream get_tasks(). Preload the selected sources.
"$P" run_mteb.py --tasks "$TASKS" --only_load true
RESULTS="$WORK/results"
# Upstream catches task failures. Refuse stale predictions so the check below
# cannot mistake an earlier run for a successful evaluation. Resume with new WORK.
if [[ -d $RESULTS ]] && find "$RESULTS" -name '*_predictions.json' -print -quit | grep -q .; then
    echo "Predictions already exist in $RESULTS; use a fresh WORK for a new evaluation" >&2
    exit 1
fi
"$P" run_mteb.py \
    --model Qwen/Qwen3-Embedding-0.6B --model_name Qwen3-Embedding-0.6B \
    --precision fp16 \
    --model_kwargs '{"max_length":8192,"attn_type":"causal","pooler_type":"last","do_norm":true,"use_instruction":true,"instruction_template":"Instruct: {}\nQuery:","instruction_dict_path":"task_prompts.json","attn_implementation":"flash_attention_2"}' \
    --run_kwargs '{"save_predictions":true}' \
    --output_dir "$RESULTS" --batch_size "${BATCH_SIZE:-8}" --tasks "$TASKS"
# MTEB may nest model/revision result folders. Collect exactly one prediction
# file per task, and fail if upstream silently skipped any selected task.
"$P" - "$RESULTS" "$WORK/predictions" "$TASKS" <<'PY'
import json
from pathlib import Path
import shutil
import sys
root, dest = map(Path, sys.argv[1:3])
dest.mkdir(parents=True, exist_ok=True)
for task in sys.argv[3].split(','):
    name = f'{task}_default_predictions.json'
    paths = list(root.rglob(name))
    if len(paths) != 1:
        raise RuntimeError(f'{task}: expected one prediction file, found {paths}')
    data = json.loads(paths[0].read_text())
    if not data or any(not hits for hits in data.values()):
        raise RuntimeError(f'{task}: empty predictions')
    shutil.copyfile(paths[0], dest / name)
PY
"$P" "$B/mteb_r.py" --predictions_dir "$WORK/predictions" \
    --task_prompts "$REPO/evaluation/task_prompts.json" --depth 100 --out "$OUT" --cache_dir "$CACHE"
