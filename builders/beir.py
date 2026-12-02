#!/usr/bin/env python3
"""BEIR test top-100 candidates; Jina v5 by default. See README.md."""
import argparse
import json
import math
import os
from common import configure_cache, ndcg10, embed, load_model

TASK = {  # BeIR name -> (output task name, Qwen3-Embedding MTEB instruction)
    "arguana": ("ArguAna", "Given a claim, find documents that refute the claim"),
    "climate-fever": ("ClimateFEVER", "Given a claim about climate change, retrieve documents that support or "
                                      "refute the claim"),
    "dbpedia-entity": ("DBPedia", "Given a query, retrieve relevant entity descriptions from DBPedia"),
    "fever": ("FEVER", "Given a claim, retrieve documents that support or refute the claim"),
    "fiqa": ("FiQA2018", "Given a financial question, retrieve user replies that best answer the question"),
    "hotpotqa": ("HotpotQA", "Given a multi-hop question, retrieve documents that can help answer the question"),
    "nfcorpus": ("NFCorpus", "Given a question, retrieve relevant documents that best answer the question"),
    "nq": ("NQ", "Given a question, retrieve Wikipedia passages that answer the question"),
    "quora": ("QuoraRetrieval", "Given a question, retrieve questions that are semantically equivalent to the "
                                "given question"),
    "scidocs": ("SCIDOCS", "Given a scientific paper title, retrieve paper abstracts that are cited by the given "
                           "paper"),
    "scifact": ("SciFact", "Given a scientific claim, retrieve documents that support or refute the claim"),
    "trec-covid": ("TRECCOVID", "Given a query on COVID-19, retrieve documents that answer the query"),
    "webis-touche2020": ("Touche2020", "Given a question, retrieve detailed and persuasive arguments that answer "
                                       "the question"),
}
CQADUPSTACK_SUBFORUMS = (
    "android", "english", "gis", "mathematica", "physics", "programmers", "stats", "tex", "webmasters", "wordpress",
)
TASK.update({
    f"cqadupstack-{sub}": (
        f"CQADupstack{sub.capitalize()}Retrieval",
        "Given a question, retrieve detailed question descriptions from Stackexchange that are duplicates to the given question",
    ) for sub in CQADUPSTACK_SUBFORUMS
})
IGNORE_IDENTICAL = {"arguana", "quora"}








def load_beir(dataset, src=None):
    """Load the original BEIR test split and title-plus-text corpus."""
    from datasets import load_dataset

    qrels = {}
    for r in load_dataset(os.path.join(src, dataset + "-qrels") if src else f"BeIR/{dataset}-qrels", split="test"):
        if int(r["score"]) > 0:
            qrels.setdefault(str(r["query-id"]), {})[str(r["corpus-id"])] = int(r["score"])
    queries = {str(q["_id"]): q["text"] for q in load_dataset(os.path.join(src, dataset) if src else f"BeIR/{dataset}", "queries", split="queries")
               if str(q["_id"]) in qrels}
    ids, texts = [], []
    for d in load_dataset(os.path.join(src, dataset) if src else f"BeIR/{dataset}", "corpus", split="corpus"):
        title, text = (d.get("title") or "").strip(), (d.get("text") or "").strip()
        ids.append(str(d["_id"]))
        texts.append(f"{title} {text}".strip())
    return queries, qrels, ids, texts


def load_cqadupstack(dataset, src=None):
    """Read MTEB's raw CQADupStack JSONL files, rejecting unexpected schemas."""
    from huggingface_hub import hf_hub_download

    def rows(filename, fields):
        path = os.path.join(src, dataset, filename) if src else hf_hub_download(
            repo_id=f"mteb/{dataset}", filename=filename, repo_type="dataset",
            cache_dir=os.environ.get("HF_HUB_CACHE"),
        )
        with open(path, encoding="utf-8") as source:
            for line_number, line in enumerate(source, 1):
                try:
                    row = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"{filename}:{line_number}: invalid JSON: {exc}") from exc
                if not isinstance(row, dict) or set(row) != fields:
                    actual = sorted(row) if isinstance(row, dict) else type(row).__name__
                    raise ValueError(
                        f"{filename}:{line_number}: expected fields {sorted(fields)}, got {actual}"
                    )
                yield row

    qrels = {}
    for r in rows("qrels/test.jsonl", {"query-id", "corpus-id", "score"}):
        if int(r["score"]) > 0:
            qrels.setdefault(str(r["query-id"]), {})[str(r["corpus-id"])] = int(r["score"])
    queries = {str(q["_id"]): q["text"] for q in rows("queries.jsonl", {"_id", "text"})
               if str(q["_id"]) in qrels}
    ids, texts = [], []
    for d in rows("corpus.jsonl", {"_id", "title", "text"}):
        title, text = (d["title"] or "").strip(), (d["text"] or "").strip()
        ids.append(str(d["_id"]))
        texts.append(f"{title} {text}".strip())
    return queries, qrels, ids, texts


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True, choices=sorted(TASK))
    ap.add_argument("--model", required=True, help="Jina model directory or HF id (v5 by default)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--depth", type=int, default=100)
    ap.add_argument("--max_length", type=int, default=1024, help="tokens per document (queries: 512)")
    ap.add_argument("--batch", type=int, default=256)
    # Intentional v5 default: the paper runs used --embedder v5 (ref/eval_inventory.md:56).
    ap.add_argument("--embedder", choices=["v3", "v5"], default="v5",
                    help="v3: jina-embeddings-v3 (jina-reranker-v3 protocol); v5: jina-embeddings-v5-text-small "
                         "(jina-reranker-v3.5 protocol)")
    ap.add_argument("--query_task", default=None, help="adapter for queries (v3 default retrieval.query, v5 retrieval)")
    ap.add_argument("--doc_task", default=None,
                    help="adapter for documents; symmetric tasks (ArguAna, Quora) may need text-matching on both sides")
    ap.add_argument("--src", help="Local snapshot root: <src>/<dataset> and <src>/<dataset>-qrels; CQADupStack uses <src>/<dataset>")
    ap.add_argument("--cache_dir", help="Hugging Face cache directory")
    args = ap.parse_args()
    configure_cache(args.cache_dir)
    v5 = args.embedder == "v5"
    args.query_task = args.query_task or ("retrieval" if v5 else "retrieval.query")
    args.doc_task = args.doc_task or ("retrieval" if v5 else "retrieval.passage")
    first_stage = "jina-embeddings-v5-text-small" if v5 else "jina-embeddings-v3"
    if os.path.exists(os.path.join(args.out, "run.trec")):
        raise SystemExit(f"{args.out} already built")
    name, instruction = TASK[args.dataset]
    loader = load_cqadupstack if args.dataset.startswith("cqadupstack-") else load_beir
    queries, qrels, ids, texts = loader(args.dataset, args.src)
    print(f"{args.dataset}: {len(queries)} test queries, {len(ids)} docs", flush=True)

    model = load_model(args.model, v5=v5)
    D = embed(model, texts, args.doc_task, args.batch, args.max_length, "document" if v5 else None)
    qids = sorted(queries)
    Q = embed(model, [queries[q] for q in qids], args.query_task, args.batch, 512, "query" if v5 else None)
    k = args.depth + (1 if args.dataset in IGNORE_IDENTICAL else 0)
    run = {}
    for s in range(0, len(qids), 1024):
        sc, ix = (Q[s:s + 1024] @ D.T).float().topk(k, dim=1)
        for qi, (row_s, row_i) in enumerate(zip(sc.tolist(), ix.tolist())):
            q = qids[s + qi]
            hits = [(ids[i], v) for i, v in zip(row_i, row_s)
                    if not (args.dataset in IGNORE_IDENTICAL and ids[i] == q)]
            run[q] = hits[:args.depth]

    os.makedirs(args.out, exist_ok=True)
    pos = {d: i for i, d in enumerate(ids)}
    cand = sorted({d for hits in run.values() for d, _ in hits})
    with open(os.path.join(args.out, "queries.jsonl"), "w", encoding="utf-8") as f:
        for q in qids:
            f.write(json.dumps({"qid": q, "query": queries[q], "exclude": []}) + "\n")
    with open(os.path.join(args.out, "corpus.jsonl"), "w", encoding="utf-8") as f:
        for d in cand:
            f.write(json.dumps({"doc_id": d, "text": texts[pos[d]]}) + "\n")
    with open(os.path.join(args.out, "qrels.jsonl"), "w", encoding="utf-8") as f:
        for q in qids:
            for d, g in qrels[q].items():
                f.write(json.dumps({"qid": q, "doc_id": d, "score": g}) + "\n")
    with open(os.path.join(args.out, "run.trec"), "w", encoding="utf-8") as f:
        for q in qids:
            for r, (d, v) in enumerate(run[q], 1):
                f.write(f"{q} Q0 {d} {r} {v:.6f} {'jinaembv5s' if v5 else 'jinaembv3'}\n")
    json.dump({"instruction": instruction, "task": name, "split": "test",
               "ignore_identical_ids": args.dataset in IGNORE_IDENTICAL, "first_stage": first_stage,
               "depth": args.depth, "max_length": args.max_length,
               "query_task": args.query_task, "doc_task": args.doc_task},
              open(os.path.join(args.out, "meta.json"), "w"), indent=2)
    nd = sum(ndcg10([d for d, _ in run[q]], qrels[q]) for q in qids) / len(qids)
    rec = sum(len({d for d, _ in run[q]} & set(qrels[q])) / len(qrels[q]) for q in qids) / len(qids)
    print(f"{name}: first-stage nDCG@10 {100 * nd:.2f}, recall@{args.depth} {100 * rec:.1f}, "
          f"{len(cand)} candidate docs -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
