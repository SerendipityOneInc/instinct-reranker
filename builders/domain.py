#!/usr/bin/env python3
"""RTEB, CURE, Struct-IR controlled pools, and generic STaRK/CoREB retrieval."""
import argparse
import glob
import json
import os
import sys

import torch

from common import configure_cache, query_metrics, jl, doc_text, embed_budget as embed, load_model

# RTEB / CURE task instructions (reranker prompts only; the embedder uses its own retrieval prompts)
INSTRUCTIONS = {
    "AILA_casedocs": None, "AILA_statutes": None, "legal_summarization": None,  # filled below (MTEB copies)
    "AILACasedocs": "Given a description of a legal situation, retrieve the Indian Supreme Court case documents "
                    "that are relevant to it",
    "AILAStatutes": "Given a description of a legal situation, retrieve the Indian statutes that apply to it",
    "LegalSummarization": "Given a summary of terms of service or a legal contract clause, retrieve the original "
                          "legal text it summarizes",
    "LegalQuAD": "Given a question about German law, retrieve the court decision passage that answers it",
    "FinanceBench": "Given a question about a company's finances, retrieve the passage of its financial filings "
                    "that answers it",
    "HC3Finance": "Given a personal finance question, retrieve the answer that best responds to it",
    "FinQA": "Given a financial question, retrieve the earnings report passage that contains the data needed to "
             "answer it",
    "APPS": "Given a programming problem description, retrieve the code that solves it",
    "DS1000": "Given a data science coding question, retrieve the code that answers it",
    "HumanEval": "Given a description of a Python function, retrieve the code that implements it",
    "MBPP": "Given a description of a programming task, retrieve the Python code that solves it",
    "WikiSQL": "Given a question about a table, retrieve the SQL query that answers it",
    "FreshStack": "Given a programming question, retrieve the documentation and code passages that help answer it",
    "ChatDoctor_HealthCareMagic": "Given a patient's health question, retrieve the doctor's answer to it",
    "CUREv1": "Given a clinical question, retrieve passages from the medical literature that answer it",
    "structir": "Given a search request with requirements, retrieve the structured records that satisfy it",
}
INSTRUCTIONS.update({"AILA_casedocs": INSTRUCTIONS["AILACasedocs"], "AILA_statutes": INSTRUCTIONS["AILAStatutes"],
                     "legal_summarization": INSTRUCTIONS["LegalSummarization"], "AppsRetrieval": INSTRUCTIONS["APPS"],
                     "WikiSQLRetrieval": INSTRUCTIONS["WikiSQL"], "FreshStackRetrieval": INSTRUCTIONS["FreshStack"]})
STRUCTIR_DOMAIN = {"Academic": "academic records", "Finance_and_Economics": "finance and economics records",
                   "human_resources": "human resources records", "llm_agent_and_tool": "LLM agent and tool records",
                   "product_search": "product records", "resume_search": "resumes"}




def rid(r):
    return str(r.get("id", r.get("_id")))




def load_relevance(path):
    qrels = {}
    for r in jl(path):
        if "query-id" in r or "query_id" in r:
            q, d = str(r.get("query-id", r.get("query_id"))), str(r.get("corpus-id", r.get("corpus_id")))
            s = r.get("score", r.get("label", 1))
            if float(s) > 0:
                qrels.setdefault(q, {})[d] = int(float(s))
        else:  # {qid: {doc_id: score}}
            for q, docs in r.items():
                for d, s in docs.items():
                    if float(s) > 0:
                        qrels.setdefault(str(q), {})[str(d)] = int(float(s))
    return qrels


def load_parquet_split(src):
    """MTEB parquet layout: corpus/, queries/, qrels/ each with <split>-*.parquet."""
    import pandas as pd
    rd = lambda part: pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(os.path.join(src, part, "*.parquet")))])
    qrels = {}
    for q, d, sc in rd("qrels")[["query-id", "corpus-id", "score"]].itertuples(index=False):
        if float(sc) > 0:
            qrels.setdefault(str(q), {})[str(d)] = int(sc)
    qdf = rd("queries")
    idc = "_id" if "_id" in qdf.columns else "id"
    queries = {str(q): t for q, t in qdf[[idc, "text"]].itertuples(index=False) if str(q) in qrels}
    c = rd("corpus")
    idc = "_id" if "_id" in c.columns else "id"
    titles = c["title"] if "title" in c.columns else [""] * len(c)
    ids = [str(x) for x in c[idc]]
    texts = [f"{(t or '').strip()} {(x or '').strip()}".strip() for t, x in zip(titles, c["text"])]
    return queries, ids, texts, qrels


def load_rteb(src):
    if os.path.isdir(os.path.join(src, "corpus")):
        return load_parquet_split(src)
    rel = os.path.join(src, "relevance.jsonl")  # embedding-benchmark/<Name>; mteb/<name> ships qrels/test.jsonl
    qrels = load_relevance(rel if os.path.exists(rel) else os.path.join(src, "qrels", "test.jsonl"))
    queries = {rid(r): r["text"] for r in jl(os.path.join(src, "queries.jsonl")) if rid(r) in qrels}
    ids, texts = [], []
    for r in jl(os.path.join(src, "corpus.jsonl")):
        ids.append(rid(r))
        texts.append(doc_text(r))
    return queries, ids, texts, qrels


def load_mteb_cure(src, lang):
    import pandas as pd
    rd = lambda part: pd.read_parquet(glob.glob(os.path.join(src, f"{lang}-{part}", "all-*.parquet"))[0])
    qrels = {}
    for q, d, s in rd("qrels")[["query-id", "corpus-id", "score"]].itertuples(index=False):
        if float(s) > 0:
            qrels.setdefault(str(q), {})[str(d)] = int(s)
    queries = {str(q): t for q, t in rd("queries")[["_id", "text"]].itertuples(index=False) if str(q) in qrels}
    c = rd("corpus")
    ids = [str(x) for x in c["_id"]]
    texts = [f"{(t or '').strip()} {(x or '').strip()}".strip() for t, x in zip(c["title"], c["text"])]
    return queries, ids, texts, qrels


def load_generic(src):
    qrels = {}
    for r in jl(os.path.join(src, "qrels.jsonl")):
        if float(r["score"]) > 0:
            qrels.setdefault(str(r["qid"]), {})[str(r["doc_id"])] = int(float(r["score"]))
    queries = {str(r["qid"]): r["query"] for r in jl(os.path.join(src, "queries.jsonl")) if str(r["qid"]) in qrels}
    ids, texts = [], []
    for r in jl(os.path.join(src, "corpus.jsonl")):
        ids.append(str(r["doc_id"]))
        texts.append(r["text"])
    return queries, ids, texts, qrels


def structir_parts(src):
    for cp in sorted(glob.glob(os.path.join(src, "*.corpus.jsonl"))):
        sub = cp[:-len(".corpus.jsonl")]
        qrels = load_relevance(sub + ".qrels.test.jsonl")
        queries = {rid(r): r["text"] for r in jl(sub + ".queries.test.jsonl") if rid(r) in qrels}
        ids, texts = [], []
        for r in jl(cp):
            ids.append(rid(r))
            texts.append(doc_text(r))
        yield os.path.basename(sub), queries, ids, texts, qrels




def retrieve(model, queries, ids, texts, qrels, args, exclude=None):
    """Top-depth run, or the controlled pool (all gold + top non-gold distractors) when --distractors > 0."""
    exclude = exclude or {}
    D = embed(model, texts, "document", args.max_length, args.token_budget)
    qids = sorted(queries)
    Q = embed(model, [queries[q] for q in qids], "query", args.query_max_length, args.token_budget)
    pos = {d: i for i, d in enumerate(ids)}
    run = {}
    k = min(len(ids), args.depth if not args.distractors else args.distractors + max(len(qrels[q]) for q in qids))
    for s in range(0, len(qids), 1024):
        S = (Q[s:s + 1024] @ D.T).float()
        for qi, q in enumerate(qids[s:s + 1024]):
            blocked = [pos[d] for d in exclude.get(q, []) if d in pos]
            S[qi, blocked] = -float("inf")
        sc, ix = S.topk(k, dim=1)
        for qi, (row_s, row_i) in enumerate(zip(sc.tolist(), ix.tolist())):
            q = qids[s + qi]
            if not args.distractors:
                run[q] = [(ids[i], v) for i, v in zip(row_i, row_s) if v != -float("inf")][:args.depth]
                continue
            gold = qrels[q]
            neg = [(ids[i], v) for i, v in zip(row_i, row_s) if ids[i] not in gold and v != -float("inf")][:args.distractors]
            g = [(d, S[qi, pos[d]].item()) for d in gold if d in pos and d not in exclude.get(q, [])]
            run[q] = sorted(neg + g, key=lambda x: -x[1])
    del D, Q
    torch.cuda.empty_cache()
    return run


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--family", required=True, choices=["rteb", "mteb_cure", "structir", "generic"])
    ap.add_argument("--src", required=True, help="raw dataset dir")
    ap.add_argument("--name", required=True, help="task name (meta.json 'task'; RTEB name selects the instruction)")
    ap.add_argument("--lang", default="en", help="mteb_cure: query language")
    ap.add_argument("--instruction", default=None, help="override the reranker instruction")
    ap.add_argument("--model", required=True, help="jina-embeddings-v5-text-small directory")
    ap.add_argument("--out", required=True)
    ap.add_argument("--depth", type=int, default=100)
    ap.add_argument("--distractors", type=int, default=0, help="controlled pool: gold + this many hardest non-gold")
    ap.add_argument("--max_length", type=int, default=None, help="document tokens for the embedder")
    ap.add_argument("--query_max_length", type=int, default=None)
    ap.add_argument("--token_budget", type=int, default=131072, help="estimated tokens per embedding batch")
    ap.add_argument("--max_subsets", type=int, default=0, help="structir: only the first n sub-datasets (smoke)")
    ap.add_argument("--cache_dir", help="Hugging Face cache directory")
    args = ap.parse_args()
    configure_cache(args.cache_dir)
    # Paper RTEB/CURE lengths: ref/eval_inventory.md:85 (8192/8192).
    # Other families retain 1024 doc / 512 query reference defaults; see
    # inventory lines 98-102 (Struct-IR), 109 (STaRK), 117-118 (CoREB).
    # Explicit CLI lengths override these family defaults.
    if args.max_length is None:
        args.max_length = 8192 if args.family in ("rteb", "mteb_cure") else 1024
    if args.query_max_length is None:
        args.query_max_length = 8192 if args.family in ("rteb", "mteb_cure") else 512
    if os.path.exists(os.path.join(args.out, "run.trec")):
        raise SystemExit(f"{args.out} already built")
    if args.family == "structir" and not args.distractors:
        args.distractors = 30
    instruction = args.instruction or (
        INSTRUCTIONS["structir"].replace("structured records", STRUCTIR_DOMAIN.get(args.name, "structured records"))
        if args.family == "structir" else INSTRUCTIONS.get(args.name.split("_")[0] if args.family == "mteb_cure"
                                                          else args.name))
    if instruction is None and args.family == "generic":
        meta = os.path.join(args.src, "meta.json")
        if os.path.exists(meta):
            with open(meta) as f:
                instruction = json.load(f).get("instruction")
    if instruction is None:
        raise SystemExit(f"no instruction for {args.name}: pass --instruction")

    model = load_model(args.model)

    if args.family == "structir":
        parts = structir_parts(args.src)
        if args.max_subsets:
            parts = (p for i, p in enumerate(parts) if i < args.max_subsets)
    else:
        loader = {"rteb": lambda: load_rteb(args.src), "mteb_cure": lambda: load_mteb_cure(args.src, args.lang),
                  "generic": lambda: load_generic(args.src)}[args.family]
        parts = [(args.name,) + loader()]

    exclude = ({str(r["qid"]): list(map(str, r.get("exclude", [])))
                for r in jl(os.path.join(args.src, "queries.jsonl"))}
               if args.family == "generic" else {})
    queries, qrels, run, cand_text, subsets = {}, {}, {}, {}, {}
    for sub, q, ids, texts, qr in parts:
        print(f"{args.name}/{sub}: {len(q)} queries with qrels, {len(ids)} docs", flush=True)
        if not q:
            continue
        r = retrieve(model, q, ids, texts, qr, args, exclude)
        pos = {d: i for i, d in enumerate(ids)}
        for qid, hits in r.items():
            for d, _ in hits:
                cand_text[d] = texts[pos[d]]
        missing = sum(1 for qid in q for d in qr[qid] if d not in pos)
        if missing:
            print(f"  warning: {missing} qrels docs not in the corpus", flush=True)
        queries.update(q)
        qrels.update({qid: qr[qid] for qid in q})
        run.update(r)
        subsets[sub] = len(q)

    os.makedirs(args.out, exist_ok=True)
    qids = sorted(queries)
    with open(os.path.join(args.out, "queries.jsonl"), "w", encoding="utf-8") as f:
        for q in qids:
            f.write(json.dumps({"qid": q, "query": queries[q], "exclude": exclude.get(q, [])}, ensure_ascii=False) + "\n")
    with open(os.path.join(args.out, "corpus.jsonl"), "w", encoding="utf-8") as f:
        for d in sorted(cand_text):
            f.write(json.dumps({"doc_id": d, "text": cand_text[d]}, ensure_ascii=False) + "\n")
    with open(os.path.join(args.out, "qrels.jsonl"), "w", encoding="utf-8") as f:
        for q in qids:
            for d, g in qrels[q].items():
                f.write(json.dumps({"qid": q, "doc_id": d, "score": g}) + "\n")
    with open(os.path.join(args.out, "run.trec"), "w", encoding="utf-8") as f:
        for q in qids:
            for r, (d, v) in enumerate(run[q], 1):
                f.write(f"{q} Q0 {d} {r} {v:.6f} jinaembv5s\n")
    per = {q: query_metrics([d for d, _ in run[q]], qrels[q]) for q in qids}
    fs = {m: round(100 * sum(v[m] for v in per.values()) / len(per), 2)
          for m in ("ndcg@10", "recall@5", "hit@1", "hit@5", "mrr")}
    fs["recall@pool"] = round(100 * sum(len({d for d, _ in run[q]} & set(qrels[q])) / len(qrels[q])
                                        for q in qids) / len(qids), 2)
    pool = (f"controlled: all gold + {args.distractors} hardest first-stage distractors" if args.distractors
            else f"top-{args.depth}")
    json.dump({"instruction": instruction, "task": args.name, "split": "test", "family": args.family,
               "source": os.path.abspath(args.src), "lang": args.lang if args.family == "mteb_cure" else None,
               "ignore_identical_ids": False, "first_stage": "jina-embeddings-v5-text-small", "pool": pool,
               "depth": args.depth, "distractors": args.distractors, "max_pool": max(len(v) for v in run.values()),
               "max_length": args.max_length, "query_max_length": args.query_max_length,
               "query_task": "retrieval", "doc_task": "retrieval", "subsets": subsets,
               "first_stage_metrics": fs, "n_queries": len(qids), "n_candidate_docs": len(cand_text)},
              open(os.path.join(args.out, "meta.json"), "w"), indent=2)
    print(f"{args.name}: {len(qids)} queries, {len(cand_text)} candidate docs, first stage "
          + " ".join(f"{k} {v}" for k, v in fs.items()) + f" -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
