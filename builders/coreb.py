#!/usr/bin/env python3
"""Normalize CoREB evaluation only; run domain.py afterwards for candidates."""
import argparse
from collections import defaultdict
from pathlib import Path
from common import read_jsonl, write_jsonl, write_json, configure_cache
TASKS = ("text2code", "code2code", "code2text")
INSTRUCTIONS = {
    "text2code": "Given a programming problem description, retrieve code that solves it",
    "code2code": "Given a piece of code, retrieve other code that solves the same problem",
    "code2text": "Given a piece of code, retrieve the problem description it solves",
}


def load_version(root, version):
    base = Path(root) / version
    corpora = {}
    for kind in ("code", "text"):
        corpora[kind] = {str(r[kind + "_id"]): dict(r, doc_id=str(r[kind + "_id"]), text=r[kind])
                         for r in read_jsonl(base / "corpus" / f"{kind}_corpus.jsonl")}
    tasks = {}
    for task in TASKS:
        prefix = base / "tasks" / task / task
        # c2t_match rows carry the query text in `code` (anchor code paired with one text; graded by qrels as usual)
        queries = [r if "query" in r else dict(r, query=r["code"]) for r in read_jsonl(str(prefix) + "_queries.jsonl")]
        docs = corpora["text" if task == "code2text" else "code"]
        rel = defaultdict(dict)
        for r in read_jsonl(str(prefix) + "_qrels.jsonl"):
            q, d = str(r["query_id"]), str(r["doc_id"])
            if d not in docs:
                raise ValueError(f"{version}/{task}: missing qrels doc {d}")
            rel[q][d] = float(r["relevance"])
        tasks[task] = (queries, docs, dict(rel))
    return tasks

def build_eval(root, version, out_src):
    for task, (queries, docs, rel) in load_version(root, version).items():
        dest = Path(out_src) / f"coreb_{task}"
        write_jsonl(dest / "queries.jsonl", (
            {"qid": str(q["query_id"]), "query": q["query"],
             "exclude": [d for d, r in docs.items() if task == "code2code" and r["text"] == q["query"]]}
            for q in queries))
        write_jsonl(dest / "corpus.jsonl", ({"doc_id": d, "text": r["text"]} for d, r in docs.items()))
        write_jsonl(dest / "qrels.jsonl", ({"qid": q, "doc_id": d, "score": v}
                    for q, rs in rel.items() for d, v in rs.items() if v > 0))
        write_json(dest / "meta.json", {"instruction": INSTRUCTIONS[task], "task": f"coreb_{task}",
                   "family": "coreb_v5", "version": version, "split": "test", "ignore_identical_ids": False})

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--src", required=True, help="Root containing the version directory")
    ap.add_argument("--version", default="v202603_v2")
    ap.add_argument("--out", required=True)
    ap.add_argument("--cache_dir")
    args = ap.parse_args()
    configure_cache(args.cache_dir)
    build_eval(args.src, args.version, args.out)

if __name__ == "__main__":
    main()
