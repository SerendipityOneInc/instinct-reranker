#!/usr/bin/env bash
# Run from the repository root after pip install -e '.[eval]'.
set -euo pipefail
MODEL=${MODEL:-srpone/zoowork-instinct-reranker-0.8b}
DATA=${DATA:-data}
OUT=${OUT:-outputs/0.8b}
FAMILIES=${FAMILIES:-"beir mteb_r bright rteb miracl structir stark coreb shoprank"}
BACKEND=${BACKEND:-hf}
BATCH_SIZE=${BATCH_SIZE:-16}
DOWNLOAD=${DOWNLOAD:-1}
COMPARE=${COMPARE:-}
while [[ $# -gt 0 ]]; do
    case "$1" in
        --model) MODEL=$2; shift 2 ;;
        --data) DATA=$2; shift 2 ;;
        --out) OUT=$2; shift 2 ;;
        --families) FAMILIES=$2; shift 2 ;;
        --backend) BACKEND=$2; shift 2 ;;
        --batch_size) BATCH_SIZE=$2; shift 2 ;;
        --compare) COMPARE=$2; shift 2 ;;
        --no-download) DOWNLOAD=0; shift ;;
        *) echo "Unknown argument: $1" >&2; exit 2 ;;
    esac
done
read -r -a family_list <<< "$FAMILIES"
if [[ "$DOWNLOAD" == 1 ]]; then
    python -m eval.download --families "${family_list[@]}" --out "$DATA"
fi
# Every rerank invocation passes --family explicitly; no directory inference.
# Manifest selects precisely the released sets. Local Route B dirs need no manifest.
python - "$DATA" "$OUT" "$MODEL" "$BACKEND" "$BATCH_SIZE" "${family_list[@]}" <<'PY'
import json
from pathlib import Path
import subprocess
import sys
from eval.families import FAMILIES, SHOP_SETS

data, out, model, backend, batch, *families = sys.argv[1:]
manifest = Path(data) / "manifest.jsonl"
if manifest.exists():
    rows = [json.loads(line) for line in manifest.read_text().splitlines() if line]
else:
    rows = [{"family": family, "set": path.name}
            for family in families for path in sorted((Path(data) / family).glob("*"))
            if path.is_dir() and not path.name.startswith(".")]
for family in families:
    if family not in FAMILIES:
        raise SystemExit(f"Unknown family: {family}")
    selected = [row for row in rows if row["family"] == family]
    if not selected:
        raise SystemExit(f"No datasets for {family}")
    for row in selected:
        name = row["set"]
        if family == "shoprank" and name not in SHOP_SETS:
            raise SystemExit(f"Unknown ShopRank track: {name}")
        depth = 200 if family == "structir" else 20 if family == "shoprank" else 100
        subprocess.run([sys.executable, "-m", "eval.run_rerank",
                        "--data_dir", str(Path(data) / family / name),
                        "--out_dir", str(Path(out) / family / name),
                        "--model", model, "--backend", backend, "--batch_size", batch,
                        "--family", family, "--depth", str(depth), "--doc_tokens", "2048"], check=True)
PY
compare_args=()
if [[ -n "$COMPARE" ]]; then compare_args=(--compare "$COMPARE"); fi
python -m eval.make_table --out_dir "$OUT" --model "$MODEL" "${compare_args[@]}"
