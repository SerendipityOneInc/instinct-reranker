# Route B: build the evaluation set from source

## Quick start

From the repository root, in a dedicated source-building Python environment:

```bash
pip install torch transformers peft datasets huggingface_hub pandas pyarrow bm25s PyStemmer numpy
export SRC="$PWD/sources" OUT="$PWD/data-from-source" CACHE="$PWD/.cache/source-builders"
python builders/download_sources.py --src "$SRC" --cache_dir "$CACHE" && bash builders/build_eval_set.sh
```

Preview without downloads: `python builders/download_sources.py --src sources --dry_run`.
Select families with `--families beir rteb` on the downloader and
`FAMILIES="beir rteb" bash builders/build_eval_set.sh` on the driver (commas also work).
The driver repeats the idempotent download step, then runs every selected builder;
`build_all.sh` is a compatibility wrapper. Commands are logged and errors stop the build.
`PYTHON` selects the builder interpreter. `MODEL` defaults to
`jinaai/jina-embeddings-v5-text-small`; a local model path also works.
`CUDA_VISIBLE_DEVICES=0` selects a GPU. `STARK_LIB` optionally names the directory
containing `stark_qa` 1.1.0; otherwise the driver installs `stark-qa==1.1.0`.
MTEB-R automatically creates a separate pinned environment under `WORK`
(default `$OUT/checkpoints/qwen`); see its requirements below.

Plan substantial disk space for raw snapshots, rendered corpora, checkpoints,
models and final candidates: **STaRK raw data alone is about 109 GB**, and
Struct-IR is about 37 GB. Use a large CUDA GPU and ample host RAM; large BEIR
corpora retain embeddings on GPU. Full runs can take many GPU-hours or days;
**MIRACL full-corpus embedding is the slowest step**. BRIGHT and ShopRank use CPU.
Lowering batch sizes/token budgets can reduce memory and affect numeric rounding.
BEIR/domain reject an existing `run.trec`; use a fresh OUT for another build.
MIRACL reuses checkpoints; use a fresh checkpoint directory when changing settings.
Download retries reuse Hugging Face local snapshot metadata. Network is needed
for a real build; offline help/dry-run needs only Python's standard library.

Final directories are `$OUT/<family>/<set>/` with `corpus.jsonl`, `queries.jsonl`,
`qrels.jsonl`, `run.trec`, and `meta.json`; ShopRank also writes `pairs.jsonl`.
Intermediate files live in `rendered/`, `normalized/`, and `checkpoints/`.
All dense families except MTEB-R use Jina v5 (`task="retrieval"`, query/document
prefixes and last-token pooling), bf16 weights, float32 L2 normalization and fp16
embedding storage. BEIR/domain use fp16 dot products; MIRACL uses float32 dot
products. Their original batching and tie behavior are preserved. Upstream data
and Jina model revisions are not pinned; record revisions and runtime versions
for reproducibility. Full GPU candidate parity has not been validated here.

## BEIR

Sources: `BeIR/<set>` and `BeIR/<set>-qrels`; licence **CC BY-SA 4.0**.
Downloaded to `$SRC/beir/<set>` and `<set>-qrels`, read with `beir.py --src "$SRC/beir"`.
The 13 test sets are `arguana climate-fever dbpedia-entity fever fiqa hotpotqa
nfcorpus nq quora scidocs scifact trec-covid webis-touche2020`.
The driver explicitly selects v5, document max length 1024, depth 100;
queries use the reference's fixed 512 tokens. ArguAna and Quora ignore identical
IDs, retrieving an extra hit before exclusion. Only candidates are exported.

## RTEB

All 17 sets use depth 100 and **8192 document / 8192 query tokens**.
The source-to-output mapping and card licences are:

| HF source | Local source under `$SRC/rteb/` | Output set | Licence |
|---|---|---|---|
| `mteb/AILA_casedocs` | `mteb_AILA_casedocs` | `AILA_casedocs` | CC BY 4.0 |
| `mteb/AILA_statutes` | `mteb_AILA_statutes` | `AILA_statutes` | CC BY 4.0 |
| `mteb/AppsRetrieval` | `mteb_AppsRetrieval` | `AppsRetrieval` | Unstated on card |
| `mteb/FreshStackRetrieval` | `mteb_FreshStackRetrieval` | `FreshStackRetrieval` | MIT |
| `mteb/WikiSQLRetrieval` | `mteb_WikiSQLRetrieval` | `WikiSQLRetrieval` | BSD-3-Clause |
| `mteb/legal_summarization` | `mteb_legal_summarization` | `legal_summarization` | Apache 2.0 |
| `embedding-benchmark/ChatDoctor_HealthCareMagic` | `ChatDoctor_HealthCareMagic` | `ChatDoctor_HealthCareMagic` | Unstated on card |
| `embedding-benchmark/DS1000` | `DS1000` | `DS1000` | Unstated on card |
| `embedding-benchmark/FinQA` | `FinQA` | `FinQA` | Unstated on card |
| `embedding-benchmark/FinanceBench` | `FinanceBench` | `FinanceBench` | Unstated on card |
| `embedding-benchmark/HC3Finance` | `HC3Finance` | `HC3Finance` | Unstated on card |
| `embedding-benchmark/HumanEval` | `HumanEval` | `HumanEval` | Unstated on card |
| `embedding-benchmark/LegalQuAD` | `LegalQuAD` | `LegalQuAD` | Unstated on card |
| `embedding-benchmark/MBPP` | `MBPP` | `MBPP` | Unstated on card |
| `mteb/CUREv1` | `mteb_CUREv1` | `CUREv1_en`, `CUREv1_es`, `CUREv1_fr` | CC BY-NC 4.0 |

`mteb/LegalQuAD` is not used (licence n/a for this build).
CURE downloads only `README.md` and `*/all-*`, then uses family `mteb_cure`
with `--lang en|es|fr`. Other sets use family `rteb`. MTEB AILA/legal copies
preserve all relevant documents. Positive qrels are retained and queries without
positive qrels removed. Title and text are stripped and joined with a space.

## Struct-IR

Sources: `vec-ai/struct-ir` and `vec-ai/struct-ir-qrels`; **Apache 2.0**.
Snapshots go to `$SRC/struct-ir` and `$SRC/struct-ir-qrels`; the downloader copies
`*.qrels.test.jsonl` beside matching `<subset>.corpus.jsonl` files for the builder.
Sets: `Academic Finance_and_Economics human_resources llm_agent_and_tool
product_search resume_search` under `$OUT/structir/`.
Family `structir`, **8192/8192 tokens, depth 100, distractors 30**.
Retrieval runs separately per sub-corpus. Pools contain all available gold plus
30 highest-scoring non-gold documents; depth is metadata, not a truncation of gold.
Overlapping IDs retain the reference overwrite semantics.

## MIRACL

Sources: `miracl/miracl` and `miracl/miracl-corpus`; **Apache 2.0**.
Languages: `ar bn fa fi hi id ko sw te th yo zh`, dev queries/qrels.
Downloaded patterns are `miracl-v1.0-<lang>/topics/*dev*`,
`miracl-v1.0-<lang>/qrels/*dev*`, and `miracl-corpus-v1.0-<lang>/*`.
The driver supplies `--miracl_root "$SRC/miracl/topics"` and
`--corpus_root "$SRC/miracl/corpus"` to read official TSV/JSONL shards directly.
It runs `queries`, `shard`, then `merge` for each language with one shard,
1024 document / fixed 512 query tokens, depth 100. Outputs are `$OUT/miracl/<lang>`.
Streaming exact retrieval preserves corpus ordering; changing shard count may
change boundary ties. Text is unstripped title + space + body.

## STaRK

Source: `snap-stanford/stark`; **CC BY 4.0**. Download patterns:
`qa/*`, `skb/amazon/*`, `skb/mag/*`, `skb/prime/processed.zip`, `README.md`.
The downloader extracts processed ZIPs beside the archives. `stark_render.py`
uses **stark-qa==1.1.0**, `get_doc_info(add_rel=True, compact=True)`, test queries,
and 40,000-character truncation. Rendered sources go to `$OUT/rendered/stark/<kb>`.
Then `domain.py --family generic` uses the rendered `instruction.txt`,
1024/512 tokens and depth 100. Output sets are `amazon`, `mag`, `prime` under
`$OUT/stark/`, with tasks `STARK_amazon`, `STARK_mag`, `STARK_prime`.

## CoREB

Source: **`hq-bench/CoREB`**, **Apache 2.0**, folder `release_v2603`.
Downloaded to `$SRC/coreb/release_v2603`; this public release matches the internal
v202603_v2 evaluation (queries 1123/278/1200, qrels 5950/1457/4610 for
text2code/code2code/code2text). `coreb.py` reads sorted Parquet shards named
`<task>_{queries,qrels}-*.parquet`, `code_corpus-*.parquet`, `text_corpus-*.parquet`.
Queries require `query_id,query`; qrels require `query_id,doc_id,relevance`.
Corpus IDs accept `<kind>_id`, `doc_id`, `_id`, `id`, or `corpus-id`; text accepts
`<kind>`, `text`, `code`, or `content`. Missing columns fail explicitly.
text2code/code2code use code_corpus (1744 docs); code2text uses text_corpus (875).
Normalization writes `$OUT/normalized/coreb/coreb_<task>`; generic retrieval uses
1024/512 tokens, depth 100, and its metadata instruction. Final set directories:
`$OUT/coreb/coreb_code2code`, `coreb_code2text`, `coreb_text2code`.
code2code excludes every corpus item with text exactly equal to the query.

## BRIGHT

Source: `xlangai/BRIGHT`; **CC BY 4.0**; local `$SRC/bright`.
`bright.py` runs self-contained BM25 top-100 on original queries, k1=0.9,
b=0.4, English stopwords and Snowball stemming. Excluded IDs are removed.
Sets: biology, earth_science, economics, psychology, robotics, stackoverflow,
sustainable_living, leetcode, pony, aops, theoremqa_theorems, theoremqa_questions.
Run scores are 1/rank; candidate and available gold documents are exported.

## ShopRank-Bench

Source: `srpone/zoowork-shoprank-bench`; **CC BY-NC 4.0**; local `$SRC/shoprank`.
`shoprank.py` reads preference.jsonl, ahp.jsonl and budget.jsonl, retaining all
products in preferred/rejected pairs without embedding or top-k retrieval.
Sets: preference_structured, preference_natural, ahp_structured, ahp_natural,
budget_structured. Product IDs and deduplication follow the reference exporter.

## MTEB-R

First stage uses the official **Qwen/Qwen3-Embedding-0.6B** evaluation at
`https://github.com/QwenLM/Qwen3-Embedding`, commit
`44548aa5f0a0aed1c76d64e19afe47727a325b8f`. The launcher clones, checks out that
commit and runs `git lfs pull` to hydrate `evaluation/task_prompts.json`.
Task sources and their licences are defined by the selected MTEB 1.38.9 tasks;
retain each upstream dataset's licence. This family has no substituted Jina stage.

```bash
WORK="$PWD/.cache/qwen-first-stage" OUT="$PWD/data-from-source/mteb_r" \
  CUDA_VISIBLE_DEVICES=0 BATCH_SIZE=8 bash builders/mteb_r_first_stage.sh
```

Requires git-lfs, a CUDA GPU, CUDA build tools for flash-attn, and Python 3.10/3.11.
The separate venv pins **mteb==1.38.9, sentence-transformers==4.1.0,
transformers==4.51.3, torch==2.6.0**, plus upstream evaluation/requirements.txt
(including datasets 2.21.0, vllm 0.8.5.post1, flash-attn 2.7.4.post1).
It first runs `--only_load true` for the ten tasks, then this exact evaluation
command from the upstream `evaluation/` directory (`P` is the venv Python):

```bash
TASKS=ArguAna,CQADupstackGamingRetrieval,CQADupstackUnixRetrieval,ClimateFEVERHardNegatives,FEVERHardNegatives,FiQA2018,HotpotQAHardNegatives,SCIDOCS,TRECCOVID,Touche2020Retrieval.v3
"$P" run_mteb.py \
  --model Qwen/Qwen3-Embedding-0.6B --model_name Qwen3-Embedding-0.6B \
  --precision fp16 \
  --model_kwargs '{"max_length":8192,"attn_type":"causal","pooler_type":"last","do_norm":true,"use_instruction":true,"instruction_template":"Instruct: {}\nQuery:","instruction_dict_path":"task_prompts.json","attn_implementation":"flash_attention_2"}' \
  --run_kwargs '{"save_predictions":true}' \
  --output_dir "$WORK/results" --batch_size "${BATCH_SIZE:-8}" --tasks "$TASKS"
```

`--tasks` takes comma-separated names; omit `--benchmark`, which would override
selection. The launcher checks that all ten `<Task>_default_predictions.json`
files exist, gathers them under `$WORK/predictions`, then runs `mteb_r.py
--predictions_dir ... --task_prompts .../evaluation/task_prompts.json --depth 100`.
Final set names are exactly those ten task names under `$OUT/mteb_r` when using
the main driver. Use a fresh WORK for a new evaluation to prevent stale predictions
from masking upstream task failures.

## Offline validation

```bash
python -m compileall -q builders
for script in builders/*.sh; do bash -n "$script"; done
python builders/download_sources.py --help
python builders/download_sources.py --src /tmp/source-preview --dry_run
```

These validate syntax and the download plan; full downloads and GPU retrieval
are required to measure candidate parity against the released sets.
