#!/usr/bin/env python3
"""Export saved Qwen3-Embedding MTEB 1.38.9 predictions; see README.md."""
import argparse
import json
import os

from common import configure_cache

TASKS = ["ArguAna", "CQADupstackGamingRetrieval", "CQADupstackUnixRetrieval",
         "ClimateFEVERHardNegatives", "FEVERHardNegatives", "FiQA2018",
         "HotpotQAHardNegatives", "SCIDOCS", "TRECCOVID", "Touche2020Retrieval.v3"]
# Qwen3RerankerInferenceModel's default, used when a task has no task_prompts.json entry.
DEFAULT_INSTRUCTION = "Given the user query, retrieval the relevant passages"


def split_view(data, split):
    return data[split] if split in data else data["default"][split]


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", "--predictions_dir", dest="predictions_dir", required=True,
                    help="directory holding <Task>_default_predictions.json from the first stage")
    ap.add_argument("--task_prompts", required=True, help="Qwen3-Embedding task_prompts.json")
    ap.add_argument("--out", "--out_dir", dest="out_dir", required=True)
    ap.add_argument("--depth", type=int, default=100)
    ap.add_argument("--split", default="test")
    ap.add_argument("--cache_dir", help="Hugging Face cache directory")
    args = ap.parse_args()
    configure_cache(args.cache_dir)
    import mteb
    prompts = json.load(open(args.task_prompts))

    for name in TASKS:
        task = mteb.get_task(name)
        task.load_data()
        corpus = split_view(task.corpus, args.split)
        queries = split_view(task.queries, args.split)
        qrels = split_view(task.relevant_docs, args.split)
        preds = json.load(open(os.path.join(args.predictions_dir, f"{name}_default_predictions.json")))
        ignore_self = bool(getattr(task, "ignore_identical_ids", False))

        out = os.path.join(args.out_dir, name)
        os.makedirs(out, exist_ok=True)
        cand = set()
        with open(os.path.join(out, "run.trec"), "w", encoding="utf-8") as f:
            for qid in queries:
                ranked = sorted(preds.get(qid, {}).items(), key=lambda kv: -kv[1])[:args.depth]
                for rank, (doc_id, score) in enumerate(ranked, 1):
                    f.write(f"{qid} Q0 {doc_id.replace(' ', '%20')} {rank} {score} qwen3emb06\n")
                    cand.add(doc_id)
        with open(os.path.join(out, "queries.jsonl"), "w", encoding="utf-8") as f:
            for qid, q in queries.items():
                f.write(json.dumps({"qid": qid, "query": q,
                                    "exclude": [qid] if ignore_self else []}) + "\n")
        with open(os.path.join(out, "corpus.jsonl"), "w", encoding="utf-8") as f:
            for doc_id in sorted(cand):
                doc = corpus[doc_id]
                text = (doc.get("title", "") + " " + doc["text"]).strip() if isinstance(doc, dict) else doc
                f.write(json.dumps({"doc_id": doc_id, "text": text}) + "\n")
        n_rel = 0
        with open(os.path.join(out, "qrels.jsonl"), "w", encoding="utf-8") as f:
            for qid, rels in qrels.items():
                if qid in queries:
                    for doc_id, score in rels.items():
                        f.write(json.dumps({"qid": qid, "doc_id": doc_id, "score": int(score)}) + "\n")
                        n_rel += 1
        instruction = prompts.get(name, DEFAULT_INSTRUCTION)
        json.dump({"instruction": instruction, "task": name, "split": args.split,
                   "ignore_identical_ids": ignore_self}, open(os.path.join(out, "meta.json"), "w"))
        print(f"{name}: {len(queries)} queries, {len(cand)} candidate docs, {n_rel} qrels, "
              f"ignore_self={ignore_self}, instruction={'task' if name in prompts else 'DEFAULT'}",
              flush=True)


if __name__ == "__main__":
    main()
