#!/usr/bin/env bash
# From the repository root: SRC=sources OUT=data-from-source bash builders/build_eval_set.sh
set -euo pipefail
B=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
PYTHON=${PYTHON:-python}
SRC=${SRC:-sources}
OUT=${OUT:-data-from-source}
CACHE=${CACHE:-.cache/source-builders}
MODEL=${MODEL:-jinaai/jina-embeddings-v5-text-small}
FAMILIES=${FAMILIES:-all}
FAMILIES=${FAMILIES//,/ }
run() { printf '+ '; printf '%q ' "$@"; printf '\n'; "$@"; }
# Validate all families before downloading; paths remain valid when Qwen changes cwd.
mkdir -p "$SRC" "$OUT" "$CACHE"
SRC=$(cd "$SRC" && pwd)
OUT=$(cd "$OUT" && pwd)
CACHE=$(cd "$CACHE" && pwd)
export HF_HOME="$CACHE" HF_HUB_CACHE="$CACHE/hub" HF_DATASETS_CACHE="$CACHE/datasets"
read -r -a families <<< "$FAMILIES"
run "$PYTHON" "$B/download_sources.py" --families "${families[@]}" --src "$SRC" --cache_dir "$CACHE"
if [[ $FAMILIES == all ]]; then
    families=(beir mteb_r bright rteb miracl structir stark coreb shoprank)
fi
for family in "${families[@]}"; do
    case "$family" in
        beir)
            for name in arguana climate-fever dbpedia-entity fever fiqa hotpotqa nfcorpus nq quora scidocs scifact trec-covid webis-touche2020; do
                run "$PYTHON" "$B/beir.py" --src "$SRC/beir" --dataset "$name" --model "$MODEL" --embedder v5 --depth 100 --max_length 1024 --out "$OUT/beir/$name" --cache_dir "$CACHE"
            done ;;
        rteb)
            for name in AILA_casedocs AILA_statutes AppsRetrieval FreshStackRetrieval WikiSQLRetrieval legal_summarization ChatDoctor_HealthCareMagic DS1000 FinQA FinanceBench HC3Finance HumanEval LegalQuAD MBPP; do
                case "$name" in
                    AILA_casedocs|AILA_statutes|AppsRetrieval|FreshStackRetrieval|WikiSQLRetrieval|legal_summarization) source_name=mteb_$name ;;
                    *) source_name=$name ;;
                esac
                run "$PYTHON" "$B/domain.py" --family rteb --src "$SRC/rteb/$source_name" --name "$name" --model "$MODEL" --out "$OUT/rteb/$name" --max_length 8192 --query_max_length 8192 --depth 100 --cache_dir "$CACHE"
            done
            for lang in en es fr; do
                run "$PYTHON" "$B/domain.py" --family mteb_cure --src "$SRC/rteb/mteb_CUREv1" --lang "$lang" --name "CUREv1_$lang" --model "$MODEL" --out "$OUT/rteb/CUREv1_$lang" --max_length 8192 --query_max_length 8192 --depth 100 --cache_dir "$CACHE"
            done ;;
        structir)
            for name in Academic Finance_and_Economics human_resources llm_agent_and_tool product_search resume_search; do
                run "$PYTHON" "$B/domain.py" --family structir --src "$SRC/struct-ir/$name" --name "$name" --model "$MODEL" --out "$OUT/structir/$name" --distractors 30 --depth 100 --max_length 8192 --query_max_length 8192 --cache_dir "$CACHE"
            done ;;
        miracl)
            for lang in ar bn fa fi hi id ko sw te th yo zh; do
                for step in queries shard merge; do
                    run "$PYTHON" "$B/miracl.py" --step "$step" --lang "$lang" --miracl_root "$SRC/miracl/topics" --corpus_root "$SRC/miracl/corpus" --model "$MODEL" --work "$OUT/checkpoints/miracl" --out "$OUT/miracl" --shard 0 --num_shards 1 --depth 100 --max_length 1024 --cache_dir "$CACHE"
                done
            done ;;
        stark)
            # Renderer stubs optional dependencies, so locate the package without importing it.
            if [[ -z ${STARK_LIB:-} ]]; then
                if ! "$PYTHON" -m pip show stark-qa | grep -q '^Version: 1\.1\.0$'; then
                    run "$PYTHON" -m pip install stark-qa==1.1.0
                fi
                STARK_LIB=$("$PYTHON" -c 'import importlib.util; from pathlib import Path; print(Path(importlib.util.find_spec("stark_qa").origin).parent.parent)')
            fi
            for kb in amazon mag prime; do
                run "$PYTHON" "$B/stark_render.py" --src "$SRC/stark" --name "$kb" --stark_lib "$STARK_LIB" --out "$OUT/rendered/stark/$kb" --cache_dir "$CACHE"
                run "$PYTHON" "$B/domain.py" --family generic --src "$OUT/rendered/stark/$kb" --instruction "$(cat "$OUT/rendered/stark/$kb/instruction.txt")" --name "STARK_$kb" --model "$MODEL" --out "$OUT/stark/$kb" --depth 100 --max_length 1024 --query_max_length 512 --cache_dir "$CACHE"
            done ;;
        coreb)
            run "$PYTHON" "$B/coreb.py" --src "$SRC/coreb" --version release_v2603 --out "$OUT/normalized/coreb" --cache_dir "$CACHE"
            for task in code2code code2text text2code; do
                run "$PYTHON" "$B/domain.py" --family generic --src "$OUT/normalized/coreb/coreb_$task" --name "coreb_$task" --model "$MODEL" --out "$OUT/coreb/coreb_$task" --depth 100 --max_length 1024 --query_max_length 512 --cache_dir "$CACHE"
            done ;;
        mteb_r) run env WORK="${WORK:-$OUT/checkpoints/qwen}" OUT="$OUT/mteb_r" CACHE="$CACHE" bash "$B/mteb_r_first_stage.sh" ;;
        bright) run "$PYTHON" "$B/bright.py" --src "$SRC/bright" --out "$OUT/bright" --depth 100 --cache_dir "$CACHE" ;;
        shoprank) run "$PYTHON" "$B/shoprank.py" --src "$SRC/shoprank" --out "$OUT/shoprank" --cache_dir "$CACHE" ;;
        *) echo "Unknown family: $family" >&2; exit 2 ;;
    esac
done
