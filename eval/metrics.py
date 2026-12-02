"""Linear graded nDCG@10, recall@5, hit@1, hit@5 and MRR, ported from domain_metrics.py:26-69.

Aggregate values are percentages; per-query values are fractions. Domain families
skip queries with no positive qrel and queries absent from the run. The general
JSONL evaluator instead includes all input queries (including empty runs).
"""
import json
import math
from pathlib import Path


def load_qrels(dataset, positive_only=True):
    qrels = {}
    with (Path(dataset) / "qrels.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            gain = float(row["score"])
            if not positive_only or gain > 0:
                qrels.setdefault(str(row["qid"]), {})[str(row["doc_id"])] = gain
    return qrels


def load_run(path):
    run = {}
    with Path(path).open(encoding="utf-8") as stream:
        for line in stream:
            parts = line.split()
            if len(parts) >= 5:
                run.setdefault(parts[0], []).append(
                    (int(parts[3]), float(parts[4]), parts[2]))
    return {qid: [d for _, _, d in sorted(rows, key=lambda x: (x[0], -x[1]))]
            for qid, rows in run.items()}


def query_metrics(ranked, rel):
    dcg = sum(rel.get(d, 0) / math.log2(i + 2) for i, d in enumerate(ranked[:10]))
    ideal = sum(g / math.log2(i + 2) for i, g in enumerate(sorted(rel.values(), reverse=True)[:10]))
    first = next((i for i, d in enumerate(ranked) if d in rel), None)
    return {"ndcg@10": dcg / ideal if ideal > 0 else 0.0,
            "recall@5": len(set(ranked[:5]) & set(rel)) / len(rel) if rel else 0.0,
            "hit@1": float(first is not None and first < 1),
            "hit@5": float(first is not None and first < 5),
            "mrr": 1.0 / (first + 1) if first is not None else 0.0}


def evaluate(run, qrels, query_ids=None, include_empty=False):
    ids = list(query_ids) if query_ids is not None else list(run)
    if not include_empty:
        ids = [q for q in ids if run.get(q) and any(g > 0 for g in qrels.get(q, {}).values())]
    per = {q: query_metrics(run.get(q, []), qrels.get(q, {})) for q in ids}
    summary = {m: 100 * sum(v[m] for v in per.values()) / len(per) if per else None
               for m in ("ndcg@10", "recall@5", "hit@1", "hit@5", "mrr")}
    summary.update(n_queries=len(per), n_qrels_queries=len(qrels))
    return summary, per


def score(dataset, run_path=None):
    return evaluate(load_run(run_path or Path(dataset) / "run.trec"), load_qrels(dataset))
