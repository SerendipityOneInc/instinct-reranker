#!/usr/bin/env python3
"""Normalize CoREB evaluation only; run domain.py afterwards for candidates."""
import argparse
from collections import defaultdict
from pathlib import Path
from common import write_jsonl, write_json, configure_cache
TASKS = ("text2code", "code2code", "code2text")
INSTRUCTIONS = {
    "text2code": "Given a programming problem description, retrieve code that solves it",
    "code2code": "Given a piece of code, retrieve other code that solves the same problem",
    "code2text": "Given a piece of code, retrieve the problem description it solves",
}


def read_part(base, part, required=()):
    import pandas as pd
    files = sorted(base.glob(f"{part}-*.parquet"))
    if not files:
        raise FileNotFoundError(f"No {part}-*.parquet in {base}")
    frame = pd.concat([pd.read_parquet(p) for p in files], ignore_index=True)
    missing = set(required) - set(frame.columns)
    if missing:
        raise ValueError(f"{part}: missing columns {sorted(missing)}; found {list(frame.columns)}")
    return frame


def load_version(root, version):
    base = Path(root) / version
    corpora = {}
    for kind in ("code", "text"):
        frame = read_part(base, f"{kind}_corpus")
        id_col = next((c for c in (kind + "_id", "doc_id", "_id", "id", "corpus-id") if c in frame), None)
        text_col = next((c for c in (kind, "text", "code", "content") if c in frame), None)
        if id_col is None or text_col is None:
            raise ValueError(f"{kind}_corpus requires an ID and text/code column; found {list(frame.columns)}")
        if frame[[id_col, text_col]].isna().any().any():
            raise ValueError(f"{kind}_corpus contains null IDs/text")
        corpora[kind] = {str(i): {"text": t} for i, t in frame[[id_col, text_col]].itertuples(index=False, name=None)}
        if any(not isinstance(r["text"], str) for r in corpora[kind].values()):
            raise ValueError(f"{kind}_corpus text/code values must be strings")
    tasks = {}
    for task in TASKS:
        qframe = read_part(base, f"{task}_queries", ("query_id", "query"))
        if qframe[["query_id", "query"]].isna().any().any():
            raise ValueError(f"{task}: null query IDs/text")
        queries = qframe.to_dict("records")
        docs = corpora["text" if task == "code2text" else "code"]
        qids = {str(q["query_id"]) for q in queries}
        rel = defaultdict(dict)
        for r in read_part(base, f"{task}_qrels", ("query_id", "doc_id", "relevance")).to_dict("records"):
            q, d = str(r["query_id"]), str(r["doc_id"])
            if d not in docs or q not in qids:
                raise ValueError(f"{version}/{task}: unknown qrels query/doc {q}/{d}")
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
    ap.add_argument("--version", default="release_v2603")
    ap.add_argument("--out", required=True)
    ap.add_argument("--cache_dir")
    args = ap.parse_args()
    configure_cache(args.cache_dir)
    build_eval(args.src, args.version, args.out)

if __name__ == "__main__":
    main()
