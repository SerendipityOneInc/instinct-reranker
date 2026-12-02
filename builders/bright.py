#!/usr/bin/env python3
"""Self-contained BRIGHT short-document BM25 export, original queries."""
import argparse
import json
import os
from common import configure_cache
BRIGHT_SUBSETS = ["biology", "earth_science", "economics", "psychology", "robotics",
                  "stackoverflow", "sustainable_living", "leetcode", "pony", "aops",
                  "theoremqa_theorems", "theoremqa_questions"]

INSTRUCTIONS = {
    "bright": "Given a post about {domain}, retrieve relevant passages that help answer the post",
    "bright_code": "Given a coding problem, retrieve relevant examples that help solve the problem",
    "bright_math": "Given a math problem, retrieve relevant examples or theorems that help solve the problem",
}
def instruction_for(benchmark, dataset):
    if dataset == "leetcode":
        return INSTRUCTIONS["bright_code"]
    if dataset in ("aops", "theoremqa_theorems", "theoremqa_questions"):
        return INSTRUCTIONS["bright_math"]
    return INSTRUCTIONS["bright"].format(domain=dataset.replace("_", " "))

def load_bright(dataset, long_docs, first_stage_query, src="xlangai/BRIGHT"):
    """Queries, corpus, qrels, excluded ids and first-stage queries for one BRIGHT subset.

    first_stage_query selects the text BM25 searches with: the original post, or a
    reasoning-expanded rewrite (e.g. gpt4_reason). The reranker always sees the original.
    """
    from datasets import load_dataset
    ex = load_dataset(src, "examples", split=dataset)
    docs = load_dataset(src, "long_documents" if long_docs else "documents",
                        split=dataset)
    corpus = {str(d["id"]): d["content"] for d in docs}
    gold_key = "gold_ids_long" if long_docs else "gold_ids"
    queries, qrels, excluded = {}, {}, {}
    for e in ex:
        qid = str(e["id"])
        queries[qid] = e["query"]
        qrels[qid] = {str(g): 1 for g in e[gold_key]}
        excluded[qid] = {str(x) for x in (e.get("excluded_ids") or []) if str(x) != "N/A"}
    bm25_queries = dict(queries)
    if first_stage_query != "original":
        for e in load_dataset(src, first_stage_query, split=dataset):
            bm25_queries[str(e["id"])] = e["query"]
    return queries, corpus, qrels, excluded, bm25_queries

def bm25_topk(queries, corpus, excluded, depth):
    """Top-`depth` BM25 candidates per query over the whole corpus, excluded ids removed."""
    # Lucene BM25 (k1=0.9, b=0.4, the Anserini/BRIGHT setting) with English stopwords and
    # Snowball stemming, each query term counted once. This reproduces BRIGHT's published
    # BM25 (biology 0.188 vs 0.189); bm25s defaults (k1=1.5, b=0.75, repeated query terms
    # counted) give 0.078 on BRIGHT's long posts.
    import bm25s
    import Stemmer
    stemmer = Stemmer.Stemmer("english")
    doc_ids = list(corpus)
    retriever = bm25s.BM25(method="lucene", k1=0.9, b=0.4)
    retriever.index(bm25s.tokenize([corpus[d] for d in doc_ids], stopwords="en",
                                   stemmer=stemmer, show_progress=False), show_progress=False)
    qids = list(queries)
    k = min(len(doc_ids), depth + max((len(excluded.get(q, ())) for q in qids), default=0))
    q_tokens = [list(dict.fromkeys(t)) for t in bm25s.tokenize(
        [queries[q] for q in qids], stopwords="en", stemmer=stemmer, show_progress=False,
        return_ids=False)]
    hits, scores = retriever.retrieve(q_tokens, k=k, show_progress=False)
    run = {}
    for row, qid in enumerate(qids):
        picked = []
        for i, s in zip(hits[row], scores[row]):
            if doc_ids[i] not in excluded.get(qid, ()):
                picked.append(doc_ids[i])
            if len(picked) == depth:
                break
        run[qid] = picked
    return run

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--src", default="xlangai/BRIGHT", help="HF id or local datasets-compatible snapshot")
    ap.add_argument("--out", required=True)
    ap.add_argument("--cache_dir")
    ap.add_argument("--depth", type=int, default=100)
    ap.add_argument("--subsets", nargs="*", default=BRIGHT_SUBSETS)
    a = ap.parse_args()
    configure_cache(a.cache_dir)
    for s in a.subsets:
        queries, corpus, qrels, excluded, bm25_queries = load_bright(s, False, "original", a.src)
        first = bm25_topk({q: bm25_queries[q] for q in queries}, corpus, excluded, a.depth)
        d = os.path.join(a.out, s); os.makedirs(d, exist_ok=True)
        keep = set()
        with open(f"{d}/run.trec", "w") as f:
            for q, cands in first.items():
                for r, c in enumerate(cands, 1):
                    did = c[0] if isinstance(c, (list, tuple)) else c
                    sc = c[1] if isinstance(c, (list, tuple)) and len(c) > 1 else 1.0 / r
                    keep.add(did); f.write(f"{q} Q0 {did} {r} {float(sc):.6f} bm25\n")
        for q in qrels: keep |= set(qrels[q])
        with open(f"{d}/queries.jsonl", "w") as f:
            for q, t in queries.items(): f.write(json.dumps({"qid": q, "query": t, "exclude": sorted(excluded.get(q, ()))}) + "\n")
        with open(f"{d}/corpus.jsonl", "w") as f:
            for did in sorted(keep):
                if did in corpus: f.write(json.dumps({"doc_id": did, "text": corpus[did]}) + "\n")
        with open(f"{d}/qrels.jsonl", "w") as f:
            for q, g in qrels.items():
                for did, sc in g.items(): f.write(json.dumps({"qid": q, "doc_id": did, "score": sc}) + "\n")
        json.dump({"instruction": instruction_for("bright", s), "task": f"BRIGHT_{s}", "split": "test", "ignore_identical_ids": False,
                   "first_stage": "Lucene BM25 (eval_general_rerank.bm25_topk), original query", "depth": a.depth}, open(f"{d}/meta.json", "w"), indent=1)
        print(s, len(queries), "queries", len(keep), "docs kept", flush=True)

if __name__ == "__main__":
    main()
