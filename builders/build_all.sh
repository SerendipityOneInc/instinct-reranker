#!/usr/bin/env bash
# Example: prepared source snapshots, local models and Qwen predictions.
set -euo pipefail
B=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
: "${SRC:?Set SRC to the prepared source root}"
: "${OUT:?Set OUT to the candidate output root}"
: "${MODEL:?Set MODEL to the local Jina v5 model}"
: "${CACHE:?Set CACHE to a prepared Hugging Face cache}"
: "${STARK_LIB:?Set STARK_LIB to the directory containing stark_qa 1.1.0}"
: "${QWEN_VENV:?Set QWEN_VENV to the mteb 1.38.9 environment}"
: "${QWEN_REPO:?Set QWEN_REPO to Qwen3-Embedding checkout}"
: "${PREDICTIONS_DIR:?Set PREDICTIONS_DIR to saved Qwen top-100 predictions}"
PYTHON=${PYTHON:-python}
export HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1}
export HF_DATASETS_OFFLINE=${HF_DATASETS_OFFLINE:-1}
for set in arguana climate-fever dbpedia-entity fever fiqa hotpotqa nfcorpus nq quora scidocs scifact trec-covid webis-touche2020; do
    "$PYTHON" "$B/beir.py" --src "$SRC/beir" --dataset "$set" --model "$MODEL" --embedder v5 --out "$OUT/beir/$set" --cache_dir "$CACHE"
done
for set in AILA_casedocs AILA_statutes legal_summarization LegalQuAD FinanceBench HC3Finance FinQA AppsRetrieval DS1000 HumanEval MBPP WikiSQLRetrieval FreshStackRetrieval ChatDoctor_HealthCareMagic; do
    "$PYTHON" "$B/domain.py" --family rteb --src "$SRC/rteb/$set" --name "$set" --model "$MODEL" --out "$OUT/rteb/$set" --max_length 8192 --query_max_length 8192 --cache_dir "$CACHE"
done
for lang in en es fr; do
    "$PYTHON" "$B/domain.py" --family mteb_cure --src "$SRC/rteb/CUREv1" --lang "$lang" --name "CUREv1_$lang" --model "$MODEL" --out "$OUT/rteb/CUREv1_$lang" --max_length 8192 --query_max_length 8192 --cache_dir "$CACHE"
done
for set in Academic Finance_and_Economics human_resources llm_agent_and_tool product_search resume_search; do
    "$PYTHON" "$B/domain.py" --family structir --src "$SRC/struct-ir/$set" --name "$set" --model "$MODEL" --out "$OUT/structir/$set" --depth 200 --distractors 30 --cache_dir "$CACHE"
done
for lang in ar bn fa fi hi id ko sw te th yo zh; do
    for step in queries shard merge; do
        "$PYTHON" "$B/miracl.py" --step "$step" --lang "$lang" --src "$SRC/miracl" --model "$MODEL" --work "$OUT/checkpoints/miracl" --out "$OUT/miracl" --shard 0 --num_shards 1 --cache_dir "$CACHE"
    done
done
for kb in prime mag amazon; do
    "$PYTHON" "$B/stark_render.py" --src "$SRC/stark" --name "$kb" --stark_lib "$STARK_LIB" --out "$OUT/rendered/stark/$kb" --cache_dir "$CACHE"
    "$PYTHON" "$B/domain.py" --family generic --src "$OUT/rendered/stark/$kb" --instruction "$(cat "$OUT/rendered/stark/$kb/instruction.txt")" --name "$kb" --model "$MODEL" --out "$OUT/stark/$kb" --depth 100 --max_length 1024 --query_max_length 512 --cache_dir "$CACHE"
done
"$PYTHON" "$B/coreb.py" --src "$SRC/coreb" --version v202603_v2 --out "$OUT/normalized/coreb" --cache_dir "$CACHE"
for task in text2code code2code code2text; do
    "$PYTHON" "$B/domain.py" --family generic --src "$OUT/normalized/coreb/coreb_$task" --name "coreb_$task" --model "$MODEL" --out "$OUT/coreb/$task" --depth 100 --max_length 1024 --query_max_length 512 --cache_dir "$CACHE"
done
"$QWEN_VENV/bin/python" "$B/mteb_r.py" --src "$PREDICTIONS_DIR" --task_prompts "$QWEN_REPO/evaluation/task_prompts.json" --out "$OUT/mteb_r" --cache_dir "$CACHE"
"$PYTHON" "$B/bright.py" --src "$SRC/bright" --out "$OUT/bright" --cache_dir "$CACHE"
"$PYTHON" "$B/shoprank.py" --src "$SRC/shoprank" --out "$OUT/shoprank" --cache_dir "$CACHE"
