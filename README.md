# Instinct-Reranker: From Ranking to Decisions in Retrieval

[![arXiv](https://img.shields.io/badge/arXiv-2612.00868-b31b1b.svg)](https://arxiv.org/abs/2612.00868)
[![Models](https://img.shields.io/badge/🤗_Models-ZooWork--Instinct--Reranker-yellow)](https://huggingface.co/collections/srpone/zoowork-instinct-reranker-6afa7412c0f1dc548bbf02be)
[![Eval data](https://img.shields.io/badge/🤗_Eval_data-instinct--reranker--eval-yellow)](https://huggingface.co/datasets/srpone/zoowork-instinct-reranker-eval)
[![PyPI](https://img.shields.io/pypi/v/instinct-reranker.svg)](https://pypi.org/project/instinct-reranker/)
[![Downloads](https://img.shields.io/pepy/dt/instinct-reranker?label=downloads)](https://pepy.tech/project/instinct-reranker)
[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![License](https://img.shields.io/badge/License-Apache_2.0-green.svg)](LICENSE)
[![ZooWork](https://img.shields.io/badge/ZooWork-zoowork.ai-ff6a00)](https://zoowork.ai/)

## News

- **[2026-12]** Paper and merged full-weight **0.8B / 2B / 4B** models released.

## Overview

Instinct-Reranker is a generalist reranker and decision model for retrieval.
Its score `P(yes | yes or no)` ranks candidates, while `P(yes) >= 0.5` selects which documents to keep without per-task threshold tuning.
Scoring takes one forward pass per query/document pair and supports documents up to 2,048 model tokens; queries are also truncated to 2,048 tokens.
The released checkpoints are fine-tuned Qwen3.5 models with merged full weights, ready to load without adapters.

## Models

| Size | Hugging Face | Base |
|---|---|---|
| 0.8B | [zoowork-instinct-reranker-0.8b](https://huggingface.co/srpone/zoowork-instinct-reranker-0.8b) | Qwen/Qwen3.5-0.8B |
| 2B | [zoowork-instinct-reranker-2b](https://huggingface.co/srpone/zoowork-instinct-reranker-2b) | Qwen/Qwen3.5-2B |
| 4B | [zoowork-instinct-reranker-4b](https://huggingface.co/srpone/zoowork-instinct-reranker-4b) | Qwen/Qwen3.5-4B |

## Results

nDCG@10 ×100, except STaRK (hit@1) and ShopRank (pairwise accuracy on **preference_structured**).
Each family is an equal-weight mean of its sets, using official qrels and all queries; MTEB-R is the official ten-task mean.
Avg is the mean of all nine family columns. Rows and peer groups reproduce the model cards:
bold marks the best among displayed models of the same size or smaller within each block, and larger reference models are italic.
All models rerank the same candidate pools through their own interfaces. Ours use 2,048-token documents;
baseline interfaces and token budgets follow their paper protocols (Qwen uses 8,192 tokens for BEIR/MTEB-R/BRIGHT and 2,048 for domain sets).

**0.8B:** **Highest average among rerankers up to 0.8B** (63.14 vs 57.49 for `Qwen3-Reranker-0.6B`), best on 7 of 9 benchmarks.

**2B:** **Highest average among rerankers up to 2B** (64.84 vs 57.49 for `Qwen3-Reranker-0.6B`), best on 7 of 9 benchmarks; also above the larger `Qwen3-Reranker-4B` (63.49) and `Qwen3-Reranker-8B` (64.22).

**4B:** **Highest average among rerankers up to 4B** (66.98 vs 63.49 for `Qwen3-Reranker-4B`), best on 6 of 9 benchmarks; also above the larger `Qwen3-Reranker-8B` (64.22).

| Model | Avg | BEIR | MTEB-R | BRIGHT | RTEB | MIRACL | Struct-IR | STaRK | CoREB | ShopRank |
|---|---|---|---|---|---|---|---|---|---|---|
| **0.8B block** |  |  |  |  |  |  |  |  |  |  |
| **zoowork-instinct-reranker-0.8b** | **63.14** | **63.72** | 64.95 | **24.62** | **73.07** | 72.56 | **57.75** | **62.07** | **70.05** | **79.51** |
| `jina-reranker-v3.5 (0.6B)` | 53.65 | 63.62 | 63.73 | 15.74 | 67.97 | 69.57 | 31.41 | 46.01 | 48.09 | 76.67 |
| `jina-reranker-v3 (0.6B)` | 55.50 | 62.99 | 63.77 | 20.69 | 67.02 | **74.14** | 28.40 | 46.28 | 58.33 | 77.90 |
| `Qwen3-Reranker-0.6B` | 57.49 | 62.95 | **66.01** | 19.13 | 70.44 | **74.14** | 39.83 | 43.30 | 67.03 | 74.61 |
| `mxbai-rerank-base-v2 (0.5B)` | 49.44 | 60.42 | 61.40 | 17.53 | 58.77 | 63.37 | 28.56 | 44.17 | 40.53 | 70.25 |
| `Qwen3-Reranker-4B` *(larger)* | *63.49* | *66.68* | *69.85* | *23.32* | *79.43* | *75.43* | *57.86* | *48.32* | *71.03* | *79.49* |
| **2B block** |  |  |  |  |  |  |  |  |  |  |
| **zoowork-instinct-reranker-2b** | **64.84** | **64.93** | 65.75 | **25.27** | **76.13** | 73.99 | **59.66** | **63.58** | **70.83** | **83.43** |
| `jina-reranker-v3.5 (0.6B)` | 53.65 | 63.62 | 63.73 | 15.74 | 67.97 | 69.57 | 31.41 | 46.01 | 48.09 | 76.67 |
| `Qwen3-Reranker-0.6B` | 57.49 | 62.95 | **66.01** | 19.13 | 70.44 | **74.14** | 39.83 | 43.30 | 67.03 | 74.61 |
| `mxbai-rerank-large-v2 (1.5B)` | 55.54 | 62.62 | 63.19 | 16.14 | 64.08 | 65.70 | 40.08 | 45.71 | 65.36 | 77.02 |
| `Qwen3-Reranker-4B` *(larger)* | *63.49* | *66.68* | *69.85* | *23.32* | *79.43* | *75.43* | *57.86* | *48.32* | *71.03* | *79.49* |
| `Qwen3-Reranker-8B` *(larger)* | *64.22* | *67.97* | *69.37* | *23.16* | *80.15* | *75.18* | *60.39* | *48.09* | *72.10* | *81.55* |
| **4B block** |  |  |  |  |  |  |  |  |  |  |
| **zoowork-instinct-reranker-4b** | **66.98** | **66.81** | 68.65 | **27.57** | 79.23 | 74.82 | **62.96** | **65.18** | **71.18** | **86.44** |
| `Qwen3-Reranker-4B` | 63.49 | 66.68 | **69.85** | 23.32 | **79.43** | **75.43** | 57.86 | 48.32 | 71.03 | 79.49 |
| `Qwen3-Reranker-8B` *(larger)* | *64.22* | *67.97* | *69.37* | *23.16* | *80.15* | *75.18* | *60.39* | *48.09* | *72.10* | *81.55* |

## Installation

From the repository root, with Python 3.10+:

```bash
pip install instinct-reranker  # scorer only
# or from a clone, for eval/ and builders/:
pip install -e .
pip install -e '.[eval]'        # evaluation data, metrics, progress support
pip install -e '.[eval,vllm]'   # optional stock vLLM backend
pip install -e '.[test]'       # CPU-only release checks
```

Requires `torch` and `transformers>=5.12` for Qwen3.5. HF scoring defaults to CUDA when available, otherwise CPU, and bfloat16; pass `dtype="float32"` for CPU environments that need it.

## Quick start

```python
from instinct_reranker import InstinctReranker

reranker = InstinctReranker("srpone/zoowork-instinct-reranker-0.8b")
query = "what causes the northern lights"
docs = [
    "Solar particles collide with oxygen and nitrogen in Earth's upper atmosphere, emitting light.",
    "The Northern Line is part of the London Underground.",
]
instruction = "Given a web search query, retrieve relevant passages that answer the query"
print(reranker.score(query, docs, instruction))          # list[float], input order
print(reranker.rerank(query, docs, instruction, top_k=1)) # [(input_index, score)]
print(reranker.decide(query, docs, instruction))         # kept indices, P(yes) >= 0.5
```

Instructions describe the task, for example: `Given a claim, find documents that refute the claim`.
Equal scores retain input order. `decide` returns indices in input order.
For a raw Transformers snippet, see [Usage in the model card](https://huggingface.co/srpone/zoowork-instinct-reranker-0.8b#usage).

For stock vLLM, import `VLLMInstinctReranker` from `instinct_reranker.vllm_backend`; it has the same score/rerank/decide interface.
It reads each label's exact logprob after the prompt by appending the label and reading its prompt logprob.
This portable stock readout uses multiple prefix-sharing requests per pair; it needs no server patch and does not normalize a filtered yes/no vocabulary.

## Reproducing the paper table

### Route A: Start from our first-stage results

The [evaluation dataset](https://huggingface.co/datasets/srpone/zoowork-instinct-reranker-eval) provides the **exact candidates** used in the paper.
Its `manifest.jsonl` lists `{family,set,path,raw_bytes,packed_bytes,sha256,n_queries,files}`.
Archives are `<family>/<set>.tar.zst`; each extracts to `<set>/` with `corpus.jsonl`, `queries.jsonl`, `qrels.jsonl`, `run.trec`, and `meta.json` (task instruction).
ShopRank additionally includes `pairs.jsonl` with `qid`, `preferred`, and `rejected` product IDs, plus optional `tier`/`slice` labels.
The downloader checks SHA256 before extraction and refuses absolute paths, traversal, links, and special files.
Allow roughly 14 GB for extracted data plus archive cache space; its cache stays under `--out/.cache`.

```bash
# Optional small subset; --sets also accepts family/set.
python -m eval.download --families beir --sets scifact --out data
python -m eval.run_rerank --family beir --data_dir data/beir/scifact \
  --model srpone/zoowork-instinct-reranker-0.8b --backend hf \
  --out_dir outputs/0.8b/beir/scifact --doc_tokens 2048 --batch_size 16

# Complete table: download selected families, score each set, aggregate.
MODEL=srpone/zoowork-instinct-reranker-0.8b DATA=data OUT=outputs/0.8b \
  COMPARE=ours-0.8b bash eval/run_all.sh
# Repeat with 2b / 4b and separate OUT directories. For the paper scorer family:
MODEL=srpone/zoowork-instinct-reranker-2b OUT=outputs/2b BACKEND=vllm \
  COMPARE=ours-2b bash eval/run_all.sh

# Selected families (partial columns remain marked missing):
FAMILIES="beir bright" bash eval/run_all.sh --out outputs/subset
python -m eval.make_table --out_dir outputs/0.8b --compare ours-0.8b
```

Run commands from this repository root after installation. `run_all.sh` also accepts `--model`, `--data`, `--out`, `--families "beir bright"`, `--backend`, `--batch_size`, `--compare`, and `--no-download`.
`DOWNLOAD=0` skips downloads when local data is ready. It recomputes outputs, so use one OUT directory per model/configuration.

The runner scores the original query against every candidate retained at the paper depth:
100 for BEIR/MTEB-R/BRIGHT/RTEB/MIRACL/STaRK/CoREB, 200 for Struct-IR's controlled pools, and 20 for ShopRank.
Candidates are sorted by first-stage score, deduplicated, and filtered by query `exclude` lists before the depth limit.
Only per-query `exclude` fields remove candidates; metadata flags do not add exclusions.
Corpus `text` is used verbatim, without prepending `title`. Supply `--family` explicitly or set `family` in `meta.json`; directory names are not used to infer it.
Task instructions come from `meta.json` (`instruction.query` for dictionary instructions).
Final ties use original first-stage order; BRIGHT document IDs containing spaces are escaped as `%20` in TREC files.

Each set writes `run.trec` (integer scores preserving final order), `scores.jsonl` (actual probabilities), and `metrics.json`.
Metrics use linear graded gains with log2 discounts; aggregate metrics are percentages and per-query metrics are fractions.
BEIR/MTEB-R/BRIGHT include every input query, as the reference general evaluator does; domain metrics skip queries without positive qrels or without run entries.
STaRK uses hit@1. ShopRank counts strict preferred-score wins, with ties and missing products wrong; `shoprank.py` also provides the reference 10,000-resample query-clustered bootstrap CI.
The table requires every set of each family, uses official qrels, and leaves incomplete families and Avg blank rather than changing their definitions.
Only ShopRank `preference_structured` contributes to the paper column, although all five tracks are scored.

Paper numbers were produced with a vLLM-based scorer (including native and stock runs).
The HF path implements the same prompt and probability readout; **sample HF/vLLM parity verification is pending** in this offline release build.
The HF path batches per query; bf16 padding can move scores by ~1e-3 relative to the paper's vLLM scorer.
<!-- PARITY: fill after sample check -->
Record the checked sample, model/retriever versions, and score/metric deltas here after verification; the offline CPU tests do not establish numerical model parity.

### Route B: Start from the source datasets

Follow the [source-builder quick start](builders/README.md#quick-start) to download
all sources and run first-stage retrieval, including the pinned official Qwen
MTEB-R evaluation. The driver writes `data-from-source/<family>/<set>/`:

```bash
SRC=sources OUT=data-from-source bash builders/build_eval_set.sh
MODEL=srpone/zoowork-instinct-reranker-0.8b DATA=data-from-source \
  OUT=outputs/source-0.8b DOWNLOAD=0 bash eval/run_all.sh
```

See the builder guide for family selection, dependencies, licences, GPU and disk
requirements. Runtime/model revisions can affect numeric ties; Route A provides
the exact released candidate pools.

## Citation

```bibtex
@article{xue2026instinct,
  title   = {Instinct-Reranker: From Ranking to Decisions in Retrieval},
  author  = {Xue, Siqiao and Zhang, Zexian and Hu, Ning},
  journal = {arXiv preprint arXiv:2612.00868},
  year    = {2026},
  url     = {https://arxiv.org/abs/2612.00868}
}
```

## License

Code: [Apache-2.0](LICENSE). Evaluation data is derived from public datasets, each under its own licence; see the [dataset card](https://huggingface.co/datasets/srpone/zoowork-instinct-reranker-eval).
