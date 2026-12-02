# Route B: start from source datasets

Run these scripts directly, e.g. `python work/builders/beir.py --help`. No imports
from `ref`, scheduler, container, internal training code, or credentials are needed.
Every final set contains `corpus.jsonl` (`doc_id,text`), `queries.jsonl`
(`qid,query`, sometimes `exclude`), `qrels.jsonl` (`qid,doc_id,score`), a six-column
`run.trec`, and `meta.json`. Corpus membership follows each reference, rather than
silently adding missing gold documents. ShopRank also writes `pairs.jsonl`.
CoREB normalization and STaRK rendering produce intermediate source directories;
**run `domain.py --family generic` afterwards to obtain final candidate sets**.

Examples below assume commands run from the directory containing this README.
`SRC` is the local source snapshot root, `OUT` the output root, `MODEL` the Jina
model directory or `jinaai/jina-embeddings-v5-text-small`, and `CACHE` the HF cache.
Each script supports `--cache_dir`; source and model paths are arguments only where
used (BM25, exporters and normalizers do not accept an unused `--model`). Existing
BEIR/domain runs are rejected. MIRACL checkpoints are reused: use a new `--work`
directory when changing encoding, queries, corpus, depth or shard assignment.

Dependencies: Python 3, PyTorch with CUDA, transformers compatible with the Jina
remote model code, peft, datasets, huggingface_hub; parquet readers additionally
need pandas and pyarrow. BRIGHT needs `bm25s` and `PyStemmer`. STaRK needs numpy
and a local **stark-qa 1.1.0** installation via `--stark_lib`. MTEB-R needs its
separate **mteb==1.38.9** environment. Versions of bm25s, Torch, and the Jina
remote-code revision were not pinned in the supplied references; retain the
original environment/revisions when byte-level candidate parity matters.
For cached inputs, set `HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1`; model remote code
must also already be cached. No downloads or model inference were run during this
port. `build_all.sh` is an example driver for prepared local inputs.

## Encoding and candidate invariants

Jina v5 uses `task="retrieval"`, `prompt_name="query"/"document"` (the model's
`Query: `/`Document: ` prefixes and last-token pooling), bf16 model weights,
float32 L2 normalization, then fp16 embedding storage. BEIR/domain calculate
fp16 dot products before converting scores to float32; MIRACL converts embeddings
to float32 **before** dot products. Keep these distinctions. BEIR/MIRACL use
length-sorted batches (default 256); domain uses the reference character-based
estimated token budget (131072, capped at 512 texts). These are not interchangeable
implementations. Whole-corpus exact dense retrieval requires a CUDA GPU. Lowering
batches/token budgets reduces activation memory; it may change numeric rounding.

BEIR/domain retain Torch `topk` tie order. MIRACL retains within-shard score-desc,
corpus-row-index-asc and merge score-desc, docid-asc ties; changing shard count can
change boundary ties. MTEB uses stable Python score sorting in prediction insertion
order. BRIGHT retains bm25s retrieval order and first-occurrence query-token dedup.
Domain/BEIR/MIRACL drop queries with no positive qrels; MTEB/BRIGHT/ShopRank retain
the reference query populations. Generic exclusions are applied before selection.
There is no new global deduplication: reference dict overwrites, Struct-IR subset
merging, and ShopRank product deduplication are preserved.

## BEIR (13 test sets)

Sources: `BeIR/<set>` (corpus/queries configs) and `BeIR/<set>-qrels` (test).
Optional extra CQADupStack loaders use `mteb/cqadupstack-<subforum>` raw JSONL;
the supplied TASK dict including those extra entries is retained verbatim.

```sh
python beir.py --dataset nq --embedder v5 --model "$MODEL" --out "$OUT/beir/nq" --cache_dir "$CACHE"
# Local datasets-compatible snapshots can instead be selected with --src "$SRC/beir":
# <src>/nq and <src>/nq-qrels; CQADupStack expects <src>/<dataset>/{corpus,queries}.jsonl and qrels/test.jsonl.
```

Expected sets: arguana, climate-fever, dbpedia-entity, fever, fiqa, hotpotqa,
nfcorpus, nq, quora, scidocs, scifact, trec-covid, webis-touche2020.
The default embedder is intentionally **v5**, as used by the paper runs
(`--embedder v5`); select `--embedder v3` explicitly for the v3 protocol.
Top-100, document max 1024, query max **512** (the reference code is explicit,
despite the inventory's abbreviated “max_length 1024”). Title/text individually
stripped and joined with one space, then stripped. ArguAna/Quora retrieve one
extra hit then remove identical IDs. Other sets do not remove identical IDs.
Only candidates are exported. Instructions come from the full TASK dict.
Runtime: full corpus embeddings stay on GPU; NQ/FEVER/HotpotQA are large. Inventory
output estimate: 2.7 GB, 33234 queries. Source licences vary per BEIR set; the
inventory supplies no individual licence list. Jina weights: CC-BY-NC as stated
in the inventory; record the specific upstream model licence with your snapshot.

## RTEB (17 test sets, domain.py)

Sources: `embedding-benchmark/<Name>` HF snapshots with corpus.jsonl,
queries.jsonl, relevance.jsonl; MTEB copies use qrels/test.jsonl or
corpus/, queries/, qrels/ parquet directories. Use **MTEB AILA and legal
summarization copies**: embedding-benchmark copies retain only one gold per query.
The inventory identifies `mteb/<name>` copies for AILA, LegalSummarization,
Apps, WikiSQL and FreshStack, but does not supply their exact HF repository IDs
or revisions. These task names are not asserted to be repository slugs.
`mteb/CUREv1` is named explicitly. Use the prepared snapshot layout rather than
guessing a replacement dataset.

```sh
python domain.py --family rteb --src "$SRC/rteb/FinQA" --name FinQA --model "$MODEL" --out "$OUT/rteb/FinQA" --max_length 8192 --query_max_length 8192 --cache_dir "$CACHE"
python domain.py --family mteb_cure --src "$SRC/rteb/CUREv1" --lang es --name CUREv1_es --model "$MODEL" --out "$OUT/rteb/CUREv1_es" --max_length 8192 --query_max_length 8192 --cache_dir "$CACHE"
```

Expected sets: AILA_casedocs, AILA_statutes, legal_summarization, LegalQuAD,
FinanceBench, HC3Finance, FinQA, AppsRetrieval, DS1000, HumanEval, MBPP,
WikiSQLRetrieval, FreshStackRetrieval, ChatDoctor_HealthCareMagic, CUREv1_en,
CUREv1_es, CUREv1_fr. RTEB/CURE default to **8192/8192**, matching the inventory
launch protocol rather than the standalone reference's 1024/512 defaults.
Explicit `--max_length` and `--query_max_length` flags override family defaults.
Top-100; positive qrels only, queries without them removed; stripped title+text.
Parquet loader reads all sorted shards under each part, as the reference does;
supply a test-only snapshot where applicable. CURE retains its first matched
`<lang>-<part>/all-*.parquet` behavior. Runtime: long documents are expensive;
reduce `--token_budget` for smaller GPUs. Estimate: 1.1 GB, 23493 queries.
Source licences: not specified individually in the inventory.

## Struct-IR (6 test domains, domain.py)

Source: HF `vec-ai/struct-ir` (SSRB), local `<Domain>/<sub>.corpus.jsonl`,
`<sub>.queries.test.jsonl`, `<sub>.qrels.test.jsonl`.

```sh
python domain.py --family structir --src "$SRC/struct-ir/Academic" --name Academic --model "$MODEL" --out "$OUT/structir/Academic" --distractors 30 --depth 200 --max_length 1024 --query_max_length 512 --cache_dir "$CACHE"
```

Expected domains: Academic, Finance_and_Economics, human_resources,
llm_agent_and_tool, product_search, resume_search. Retrieve separately within
each sub-corpus. Pool = **all available gold + 30 highest-scoring non-gold**;
gold is not capped at depth 200, and missing/excluded gold is not fabricated.
Negatives precede gold before stable score sorting, retaining that tie behavior.
The `--depth 200` value records the evaluation depth, not a pool truncation.
Overlapping IDs across subsets retain reference overwrite semantics. Default
lengths are 1024 docs / 512 queries. Runtime: 37 GB raw per inventory versus
827 MB candidate output, 8015 queries; `--max_subsets` is for smoke runs only.
Source licence: not specified in the inventory.

## MIRACL (12 languages, dev)

Sources: HF `miracl/miracl` (dev) and `miracl/miracl-corpus` (train corpus).
Local `--src` expects topics/<lang>/{queries,qrels}.jsonl and
corpus/<lang>/*.jsonl[.gz]; topics use qid/query and qid/doc_id/score, corpus
uses docid or doc_id plus title/text. Alternatively pass `--miracl_root` for
official miracl-v1.0-<lang> TSV topics/qrels and `--corpus_root` for official
miracl-corpus-v1.0-<lang> JSONL directories. Natural filename shard order is kept.

```sh
python miracl.py --step queries --lang ar --src "$SRC/miracl" --model "$MODEL" --work "$OUT/checkpoints/miracl" --out "$OUT/miracl" --cache_dir "$CACHE"
python miracl.py --step shard --lang ar --src "$SRC/miracl" --model "$MODEL" --work "$OUT/checkpoints/miracl" --out "$OUT/miracl" --shard 0 --num_shards 1 --cache_dir "$CACHE"
python miracl.py --step merge --lang ar --src "$SRC/miracl" --model "$MODEL" --work "$OUT/checkpoints/miracl" --out "$OUT/miracl" --num_shards 1 --cache_dir "$CACHE"
```

Expected languages: ar bn fa fi hi id ko sw te th yo zh. Other MIRACL languages
remain accepted by the script but are excluded from this evaluation.
Exact streaming whole-corpus top-100, 512 query / 1024 doc tokens; unstripped
`(title or '') + ' ' + (text or '')`. Dropped queries without positive qrels
are counted in metadata. Candidate-only corpus is re-streamed in corpus order,
keeping the first occurrence of each candidate ID. Runtime: multiple corpus
passes; `--block 32768` bounds document embedding memory. Shards can be run
separately with a shared checkpoint directory, then merged; use identical
num_shards/model/depth/length/source across steps. Estimate: 1.9 GB, 9288 queries.
Source licences: not specified in the inventory.

## STaRK (3 KBs, test)

Source: public STaRK processed SKBs and QA, via `stark-qa==1.1.0`.
The inventory does not name a canonical HF dataset ID; do not substitute an
unverified HF mirror. Supply processed local data with skb/<kb>/processed/ and
qa/<kb>/{stark_qa/stark_qa.csv,split/test.index}.

```sh
python stark_render.py --src "$SRC/stark" --name prime --stark_lib "$STARK_LIB" --out "$OUT/rendered/stark/prime" --max_chars 40000 --workers 16 --cache_dir "$CACHE"
python domain.py --family generic --src "$OUT/rendered/stark/prime" --instruction "$(cat "$OUT/rendered/stark/prime/instruction.txt")" --name prime --model "$MODEL" --out "$OUT/stark/prime" --depth 100 --max_length 1024 --query_max_length 512 --cache_dir "$CACHE"
```

Expected KBs: prime, mag, amazon. Renderer preserves SKB candidate_ids order,
`get_doc_info(add_rel=True, compact=True)`, relation-free/error-text fallback,
40,000-character default truncation, test-index selection and official answers.
Generic domain builds require `--instruction` or an instruction in `meta.json`;
otherwise they exit with an error. Pass the rendered STaRK instruction explicitly
as above. Generic defaults (STaRK and CoREB) are 1024 doc / 512 query tokens.
Reference optional-dependency stubs and CSR neighbor acceleration are retained;
raw SKB construction is unsupported. Use the supplied processed SKBs and a local
package path, not a remote service. Runtime: fork workers and large host RAM;
raw data 109 GB, final candidate output 3.9 GB / 7108 queries. Inventory permits
rendered candidate publication but says to use the render script for raw KBs.
Source licence: not otherwise specified in the inventory.

## CoREB (3 tasks, v202603_v2 test)

Source: public CoREB v202603_v2 benchmark; the inventory does not provide its
HF ID or download command. Supply the local release with
<version>/corpus/{code,text}_corpus.jsonl and
<version>/tasks/<task>/<task>_{queries,qrels}.jsonl.

```sh
python coreb.py --src "$SRC/coreb" --version v202603_v2 --out "$OUT/normalized/coreb" --cache_dir "$CACHE"
python domain.py --family generic --src "$OUT/normalized/coreb/coreb_code2code" --name coreb_code2code --model "$MODEL" --out "$OUT/coreb/code2code" --depth 100 --max_length 1024 --query_max_length 512 --cache_dir "$CACHE"
```

Expected tasks: text2code, code2code, code2text (normalizer prefixes set names
with coreb_). Only eval normalization is included; no training, decontamination,
mining, or scoring dependencies. Missing qrel documents fail validation. Positive
float qrels survive normalization, then generic loading retains the reference
integer conversion. code2code excludes **every corpus item with text exactly
equal to the query**, even if its ID differs. Query fallback to `code`, dict
insertion order, duplicate-ID overwrites and instructions are unchanged.
Runtime: small, 86 MB final candidates / 2601 queries. Licence: unspecified in
the inventory (benchmark is described as public and publishable).

## MTEB-R (10 tasks, test)

Source: each task loaded by **mteb 1.38.9**, plus saved **Qwen3-Embedding-0.6B**
`<Task>_default_predictions.json` and Qwen3-Embedding/evaluation/task_prompts.json.
Dataset HF IDs/revisions are resolved by that pinned MTEB implementation; the
inventory does not enumerate them. Do not substitute Jina candidates or rerun
using a newer task implementation.

The exact export command corresponding to the provided reference is:

```sh
"$QWEN_VENV/bin/python" mteb_r.py --src "$PREDICTIONS_DIR" --task_prompts "$QWEN_REPO/evaluation/task_prompts.json" --out "$OUT/mteb_r" --split test --depth 100 --cache_dir "$CACHE"
```

`QWEN_VENV` must be the separate Qwen reproduction environment with
`mteb==1.38.9` (Qwen's reproduction stack also pins `vllm==0.8.5`). The reference
names an external `qwen_mteb_repro.sh` launcher, but neither its contents nor its
argument syntax nor Qwen's prediction-generation command are supplied. **That
exact upstream retrieval command cannot be reconstructed from these files.**
Obtain the original launcher/environment and generated prediction files before
running this exporter. No guessed prediction command is included.

Expected sets: ArguAna, CQADupstackGamingRetrieval, CQADupstackUnixRetrieval,
ClimateFEVERHardNegatives, FEVERHardNegatives, FiQA2018, HotpotQAHardNegatives,
SCIDOCS, TRECCOVID, Touche2020Retrieval.v3. Stable saved-score sort, top-100;
no new self-filtering (queries carry exclude=[qid] where MTEB requests it).
Queries without predictions still export with an empty run. All integer graded
qrels, including nonpositive entries, are retained. Instructions may be dicts:
preserve task_prompts verbatim; evaluator uses their query instruction. Candidate
corpus title/text joining matches MTEB. Spaces in TREC doc IDs become %20.
Metadata has exactly the reference keys: instruction, task, split, and
ignore_identical_ids.
Runtime: CPU export, pinned environment and task data/cache required, 2.9 GB /
8820 queries. Source licences: public datasets, individual licences not listed.

## BRIGHT (12 subsets, test)

Source: HF `xlangai/BRIGHT`, examples and documents configs. No long documents or
query rewrites are used. `--src` can select a local datasets-compatible snapshot.

```sh
python bright.py --src xlangai/BRIGHT --out "$OUT/bright" --depth 100 --cache_dir "$CACHE"
```

Expected subsets: biology, earth_science, economics, psychology, robotics,
stackoverflow, sustainable_living, leetcode, pony, aops, theoremqa_theorems,
theoremqa_questions. Self-contained load_bright/bm25_topk preserve Lucene
BM25 k1=0.9, b=0.4, English stopwords, Snowball English stemming, each query
term counted once, over-retrieval by maximum excluded count, excluded_ids
removal (except N/A sentinel), and depth 100. **run scores are 1/rank**, as in
the exporter; BM25 scores are used only for candidate selection. Corpus includes
candidate + gold documents that exist in source. TREC doc IDs are written raw, including spaces, exactly as in the reference
exporter. Subset
instructions, including math/coding special cases, are unchanged.
Runtime: CPU sparse index in memory, 375 MB final output / 1384 queries.
Source licence: not specified in the inventory.

## ShopRank-Bench (5 sets)

Source HF `srpone/zoowork-shoprank-bench`; local snapshot must contain
preference.jsonl, ahp.jsonl, budget.jsonl. A HF ID uses snapshot_download.

```sh
python shoprank.py --src "$SRC/shoprank" --out "$OUT/shoprank" --cache_dir "$CACHE"
# Or --src srpone/zoowork-shoprank-bench with prepared HF cache.
```

Expected sets: preference_structured, preference_natural, ahp_structured,
ahp_natural, budget_structured. No retriever or top-k cap: every product in a
query's preferred/rejected pairs is kept, ordered by first appearance. Product
IDs are p + first 12 hex digits of MD5(text); query IDs follow first appearance.
Qrels mark unique preferred products and are sorted by query ID then document
ID for deterministic output. Row order may differ from the original file;
contents are identical.
Pair metadata tier/slice/hierarchy_high/hierarchy_low is retained. Depth metadata
is the actual largest query pool; the reranker uses depth 20. The paper column
uses preference_structured only, pairwise accuracy with ties wrong.
Runtime: CPU, 50 MB output, 2991 main-split pairs. Source licence: **CC BY-NC 4.0**.

## Port limits and validation

Candidate selection, source text handling and tie behavior are ported directly.
No full source datasets, Jina GPU inference, STaRK processed SKBs, or pinned Qwen
prediction stack were available for full-data parity validation. Local diagnostic nDCG/recall/hit/MRR helpers follow `ref/domain_metrics.py`,
including membership-based hits/MRR for retained zero grades; these metrics
never affect candidates. Intentional inventory defaults (BEIR v5 and RTEB/CURE
lengths) and deterministic ShopRank qrel ordering are documented above. Data/model
revision hashes and the Qwen upstream command remain external prerequisites.

Syntax validation: `python -m compileall -q work/builders` from workspace root.

Offline checks also passed reference-AST comparisons of selection/tie routines,
CPU dense-selection fixtures, and reference-versus-port CoREB, ShopRank and
MTEB export fixtures (including ties, exclusions, duplicate products and IDs
with spaces). BRIGHT BM25 dependencies are absent here, so its unchanged
selection routine was checked structurally rather than executed.
