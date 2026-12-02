#!/usr/bin/env python3
"""Render processed STaRK 1.1.0 SKBs with relational context; then run domain.py."""
import argparse
import ast
import csv
import json
import multiprocessing as mp
import os
import sys
import time
import types

import numpy as np
from common import configure_cache

INSTRUCTION = {
    "amazon": "Given a product search request, retrieve the products that satisfy it",
    "mag": "Given a request for academic papers, retrieve the papers that satisfy it",
    "prime": "Given a biomedical question, retrieve the knowledge base entities (diseases, drugs, genes, pathways, "
             "phenotypes, anatomy and other biomedical concepts) that answer it",
}
SKB = None
# optional stark_qa dependencies, only used to build an SKB from raw data or by LLM / text-splitting helpers
STUB_TOP = {"ogb", "tdc", "gdown", "langdetect", "bs4", "nltk", "langchain", "langchain_text_splitters"}


class _Stub(types.ModuleType):
    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        return _Stub(f"{self.__name__}.{name}")

    def __call__(self, *a, **k):
        raise RuntimeError(f"stub {self.__name__} called: raw-data processing is not supported here")


def to_undirected(edge_index, edge_attr=None, num_nodes=None, reduce="add"):
    """torch_geometric.utils.to_undirected for a 1-d edge_attr: add reversed edges, coalesce duplicates (sorted by
    row, col), reduce their attributes ('mean' as STaRK calls it, or 'add')."""
    import torch
    n = num_nodes if num_nodes is not None else int(edge_index.max()) + 1
    row = torch.cat([edge_index[0], edge_index[1]])
    col = torch.cat([edge_index[1], edge_index[0]])
    key = row.long() * n + col.long()
    uniq, inv = torch.unique(key, sorted=True, return_inverse=True)
    out = torch.stack([uniq // n, uniq % n])
    if edge_attr is None:
        return out
    attr = torch.cat([edge_attr, edge_attr]).double()
    s = torch.zeros(len(uniq), dtype=torch.double).index_add_(0, inv, attr)
    if reduce == "mean":
        s = s / torch.zeros(len(uniq), dtype=torch.double).index_add_(0, inv, torch.ones_like(attr))
    return out, s.to(edge_attr.dtype) if edge_attr.dtype.is_floating_point else s


def install_stubs(stark_lib):
    import importlib.abc
    import importlib.machinery

    class StubFinder(importlib.abc.MetaPathFinder, importlib.abc.Loader):
        def find_spec(self, name, path=None, target=None):
            if name.split(".")[0] in STUB_TOP:
                return importlib.machinery.ModuleSpec(name, self, is_package=True)
            return None

        def create_module(self, spec):
            m = _Stub(spec.name)
            m.__path__ = []
            return m

        def exec_module(self, module):
            pass
    sys.meta_path.insert(0, StubFinder())
    # torch_geometric: only is_undirected / to_undirected (SKB init) and maybe_num_nodes (an import) are used
    tg, tgu, tgn = (types.ModuleType(m) for m in ("torch_geometric", "torch_geometric.utils",
                                                   "torch_geometric.utils.num_nodes"))
    tgu.is_undirected = lambda edge_index, *a, **k: False  # always symmetrise; to_undirected is idempotent
    tgu.to_undirected = to_undirected
    tgn.maybe_num_nodes = lambda edge_index, num_nodes=None: (int(edge_index.max()) + 1 if num_nodes is None
                                                              else num_nodes)
    tg.utils, tgu.num_nodes = tgu, tgn
    sys.modules.update({"torch_geometric": tg, "torch_geometric.utils": tgu, "torch_geometric.utils.num_nodes": tgn})
    pkg = types.ModuleType("stark_qa")  # skip stark_qa/__init__.py (it imports every model and LLM client)
    pkg.__path__ = [os.path.join(stark_lib, "stark_qa")]
    sys.modules["stark_qa"] = pkg
    sys.path.insert(0, stark_lib)


def fast_neighbors(skb):
    """CSR neighbour lists per edge type; same result as SKB.get_neighbor_nodes (coalesced = sorted, unique) but
    O(degree) instead of a sparse-row slice over all edges."""
    ei = skb.edge_index.numpy()
    et = skb.edge_types.numpy()
    n = skb.num_nodes()
    tables = {}
    for tid, name in skb.edge_type_dict.items():
        m = et == tid
        key = np.unique(ei[0, m].astype(np.int64) * n + ei[1, m])
        src, dst = key // n, key % n
        indptr = np.zeros(n + 1, dtype=np.int64)
        np.add.at(indptr, src + 1, 1)
        tables[name] = (np.cumsum(indptr), dst)
    key = np.unique(ei[0].astype(np.int64) * n + ei[1])
    indptr = np.zeros(n + 1, dtype=np.int64)
    np.add.at(indptr, key // n + 1, 1)
    tables["*"] = (np.cumsum(indptr), key % n)

    def get_neighbor_nodes(idx, edge_type="*"):
        p, d = tables[edge_type]
        return d[p[idx]:p[idx + 1]].tolist()
    skb.get_neighbor_nodes = get_neighbor_nodes


def render(idx):
    try:
        return idx, SKB.get_doc_info(idx, add_rel=True, compact=True)
    except Exception as e:  # a node the official renderer cannot format: keep it, without relations
        try:
            return idx, SKB.get_doc_info(idx, add_rel=False, compact=True)
        except Exception:
            return idx, f"[render error: {type(e).__name__}]"


def main():
    global SKB
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", required=True, choices=sorted(INSTRUCTION))
    ap.add_argument("--skb", help="dir holding the extracted processed/ (and category_list.json / schema)")
    ap.add_argument("--qa", help="qa/<name> dir (stark_qa/stark_qa.csv, split/*.index)")
    ap.add_argument("--stark_lib", required=True, help="dir containing the stark_qa package")
    ap.add_argument("--out", required=True)
    ap.add_argument("--split", default="test", help="test | test-0.1 | val | train")
    ap.add_argument("--max_chars", type=int, default=40000)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--limit", type=int, default=0, help="render only the first n candidates (smoke)")
    ap.add_argument("--cache_dir", help="Hugging Face cache directory")
    ap.add_argument("--src", help="Root containing skb/<name> and qa/<name>")
    args = ap.parse_args()
    configure_cache(args.cache_dir)
    args.skb = args.skb or (os.path.join(args.src, "skb", args.name) if args.src else None)
    args.qa = args.qa or (os.path.join(args.src, "qa", args.name) if args.src else None)
    if not args.skb or not args.qa:
        ap.error("supply --src or both --skb and --qa")
    install_stubs(args.stark_lib)
    t0 = time.time()
    if args.name == "amazon":
        from stark_qa.skb.amazon import AmazonSKB as C
    elif args.name == "mag":
        from stark_qa.skb.mag import MagSKB as C
    else:
        from stark_qa.skb.prime import PrimeSKB as C
    SKB = C(root=args.skb, download_processed=False)
    fast_neighbors(SKB)
    import torch
    torch.set_num_threads(1)  # forked workers: torch's intra-op thread pool does not survive fork()
    t1 = time.time()
    for i in list(SKB.candidate_ids)[:200]:
        SKB.get_doc_info(i, add_rel=True, compact=True)
    print(f"render speed: {200 / (time.time() - t1):.0f} docs/s per process", flush=True)
    cands = list(SKB.candidate_ids)[:args.limit or None]
    print(f"{args.name}: {SKB.num_nodes()} nodes, {len(cands)} candidates, loaded in {time.time() - t0:.0f}s",
          flush=True)

    split_ids = {int(x) for x in open(os.path.join(args.qa, "split", f"{args.split}.index")).read().split()}
    queries, qrels = {}, {}
    with open(os.path.join(args.qa, "stark_qa", "stark_qa.csv"), encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if int(row["id"]) in split_ids:
                queries[row["id"]] = row["query"]
                qrels[row["id"]] = [int(a) for a in ast.literal_eval(row["answer_ids"])]
    cset = set(cands)
    off = sum(1 for q in qrels for a in qrels[q] if a not in cset)
    print(f"{len(queries)} {args.split} queries, {sum(map(len, qrels.values()))} answers "
          f"({off} outside the candidate set)", flush=True)

    os.makedirs(args.out, exist_ok=True)
    cut = 0
    with open(os.path.join(args.out, "corpus.jsonl.part"), "w", encoding="utf-8") as f, \
            mp.get_context("fork").Pool(args.workers) as pool:
        for i, (idx, text) in enumerate(pool.imap(render, cands, chunksize=256)):
            if len(text) > args.max_chars:
                text, cut = text[:args.max_chars], cut + 1
            f.write(json.dumps({"doc_id": str(idx), "text": text}, ensure_ascii=False) + "\n")
            if i % 20000 == 0:
                print(f"  rendered {i}/{len(cands)} ({time.time() - t0:.0f}s)", flush=True)
    os.replace(os.path.join(args.out, "corpus.jsonl.part"), os.path.join(args.out, "corpus.jsonl"))
    with open(os.path.join(args.out, "queries.jsonl"), "w", encoding="utf-8") as f:
        for q in sorted(queries, key=int):
            f.write(json.dumps({"qid": q, "query": queries[q]}, ensure_ascii=False) + "\n")
    with open(os.path.join(args.out, "qrels.jsonl"), "w", encoding="utf-8") as f:
        for q in sorted(qrels, key=int):
            for a in qrels[q]:
                f.write(json.dumps({"qid": q, "doc_id": str(a), "score": 1}) + "\n")
    open(os.path.join(args.out, "instruction.txt"), "w").write(INSTRUCTION[args.name])
    json.dump({"name": args.name, "split": args.split, "n_queries": len(queries), "n_candidates": len(cands),
               "render": "stark_qa 1.1.0 SKB.get_doc_info(idx, add_rel=True, compact=True)",
               "max_chars": args.max_chars, "truncated_docs": cut, "answers_outside_candidates": off},
              open(os.path.join(args.out, "meta.json"), "w"), indent=2)
    print(f"done in {time.time() - t0:.0f}s, {cut} docs cut at {args.max_chars} chars -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
