"""Pointwise reranking of exported JSONL pools; no retrieval is performed."""
import argparse
import json
from pathlib import Path

from instinct_reranker.scorer import DEFAULT, DEFAULT_MODEL
from eval.metrics import evaluate, load_qrels, load_run
from eval.families import FAMILIES


def read_jsonl(path):
    with Path(path).open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]


def load_data(data_dir, depth=None):
    data_dir = Path(data_dir)
    meta_path = data_dir / "meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    instruction = meta.get("instruction", DEFAULT)
    if isinstance(instruction, dict):
        instruction = instruction.get("query", next(iter(instruction.values())))
    queries, excluded = {}, {}
    for row in read_jsonl(data_dir / "queries.jsonl"):
        qid = str(row["qid"])
        queries[qid] = row["query"]
        excluded[qid] = {str(x) for x in row.get("exclude", [])}
    corpus = {str(row["doc_id"]): row["text"]
              for row in read_jsonl(data_dir / "corpus.jsonl")}
    candidates = {}
    with (data_dir / "run.trec").open(encoding="utf-8") as stream:
        for line in stream:
            parts = line.split()
            if len(parts) >= 5 and parts[0] in queries:
                candidates.setdefault(parts[0], []).append((float(parts[4]), parts[2].replace("%20", " ")))
    first = {}
    for qid in queries:
        # Reference :293-304: stable descending SCORE, dedupe/filter, then depth.
        docs = dict.fromkeys(d for _, d in sorted(candidates.get(qid, []), key=lambda r: -r[0]))
        first[qid] = [d for d in docs if d in corpus and d not in excluded[qid]][:depth]
    return queries, corpus, first, instruction, meta


def resolve_family(data_dir, family=None):
    if family is None:
        meta_path = Path(data_dir) / "meta.json"
        meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
        family = meta.get("family")
    if family not in FAMILIES:
        raise ValueError("Provide --family {" + ",".join(FAMILIES) +
                         "} or a valid 'family' in meta.json; parent directories are not used.")
    return family


def rerank(data_dir, out_dir, scorer, depth=None, family=None):
    data_dir, out_dir = Path(data_dir), Path(out_dir)
    family = resolve_family(data_dir, family)
    depth = depth if depth is not None else (200 if family == "structir" else 20 if family == "shoprank" else 100)
    queries, corpus, first, instruction, meta = load_data(data_dir, depth)
    out_dir.mkdir(parents=True, exist_ok=True)
    final = {}
    with (out_dir / "run.trec").open("w", encoding="utf-8") as run, \
            (out_dir / "scores.jsonl").open("w", encoding="utf-8") as scores_file:
        for qid, query in queries.items():
            docs = first[qid]
            scores = scorer.score(query, [corpus[d] for d in docs], instruction)
            if len(scores) != len(docs):
                raise RuntimeError("Scorer returned an incomplete candidate list")
            ranked = sorted(range(len(docs)), key=lambda i: (-scores[i], i))
            final[qid] = [docs[i] for i in ranked]
            # As reference :1504-1508: decreasing integer scores ensure ties in
            # model scores cannot be re-sorted by downstream TREC readers.
            for rank, index in enumerate(ranked, 1):
                docid = docs[index].replace(" ", "%20")
                run.write(f"{qid} Q0 {docid} {rank} {len(docs) - rank + 1} instinct\n")
            scores_file.write(json.dumps({"qid": qid, "candidates": list(zip(docs, scores))}) + "\n")
    if family == "shoprank":
        from eval.shoprank import score
        summary = score(data_dir, out_dir / "scores.jsonl")
    else:
        general = family in ("beir", "mteb_r", "bright")
        qrels = load_qrels(data_dir, positive_only=not general)
        if general:
            # JSONL reference :229 casts gains to int, and :1423 includes all queries.
            qrels = {q: {d: int(g) for d, g in rel.items()} for q, rel in qrels.items()}
        metric_run = final if general else load_run(out_dir / "run.trec")
        summary, per = evaluate(metric_run, qrels, queries, include_empty=general)
        summary["per_query"] = per
    summary.update(family=family, set=data_dir.name, depth=depth, instruction=instruction,
                   model=getattr(scorer, "model_id", None), doc_tokens=scorer.max_doc_tokens,
                   backend=type(scorer).__name__, split="all", scale="percent")
    (out_dir / "metrics.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data_dir", required=True)
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--backend", choices=["hf", "vllm"], default="hf")
    parser.add_argument("--doc_tokens", type=int, default=2048)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--depth", type=int)
    parser.add_argument("--family", choices=["beir", "mteb_r", "bright", "rteb", "miracl", "structir", "stark", "coreb", "shoprank"])
    args = parser.parse_args()
    try:
        args.family = resolve_family(args.data_dir, args.family)
    except ValueError as exc:
        parser.error(str(exc))
    if args.backend == "vllm":
        from instinct_reranker.vllm_backend import VLLMInstinctReranker as Scorer
    else:
        from instinct_reranker import InstinctReranker as Scorer
    scorer = Scorer(args.model, max_doc_tokens=args.doc_tokens, batch_size=args.batch_size)
    scorer.model_id = args.model
    result = rerank(args.data_dir, args.out_dir, scorer, args.depth, args.family)
    print(json.dumps({k: v for k, v in result.items() if k != "per_query"}, indent=2))


if __name__ == "__main__":
    main()
