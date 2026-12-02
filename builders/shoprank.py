#!/usr/bin/env python3
"""ShopRank-Bench pairs -> candidate sets (all products per query)."""
import collections, hashlib, json, os, sys
import argparse
from common import configure_cache

INSTR = "Given a product search query, retrieve products that match the query"
FMTS = {"preference": ("structured", "natural"), "ahp": ("structured", "natural"), "budget": ("structured",)}

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--src", default="srpone/zoowork-shoprank-bench", help="Local snapshot or HF dataset id")
    ap.add_argument("--out", required=True)
    ap.add_argument("--cache_dir")
    args = ap.parse_args()
    configure_cache(args.cache_dir)
    SRC, OUT = args.src, args.out
    if not os.path.isdir(SRC):
        from huggingface_hub import snapshot_download
        SRC = snapshot_download(repo_id=SRC, repo_type="dataset", cache_dir=args.cache_dir)

    for track, fmts in FMTS.items():
        rows = [json.loads(l) for l in open(f"{SRC}/{track}.jsonl")]
        for fmt in fmts:
            d = f"{OUT}/{track}_{fmt}"; os.makedirs(d, exist_ok=True)
            qid = {}; docs = {}; cands = collections.defaultdict(list); pairs = []
            for i, r in enumerate(rows):
                q = r["query"]; qid.setdefault(q, f"q{len(qid):05d}")
                ids = []
                for side in ("preferred", "rejected"):
                    t = r[f"{side}_{fmt}"]; did = "p" + hashlib.md5(t.encode()).hexdigest()[:12]
                    docs[did] = t; ids.append(did)
                    if did not in cands[qid[q]]: cands[qid[q]].append(did)
                extra = {k: r[k] for k in ("tier", "slice", "hierarchy_high", "hierarchy_low") if k in r}
                pairs.append({"pair": i, "qid": qid[q], "preferred": ids[0], "rejected": ids[1], **extra})
            with open(f"{d}/queries.jsonl", "w") as f:
                for q, k in qid.items(): f.write(json.dumps({"qid": k, "query": q, "exclude": []}) + "\n")
            with open(f"{d}/corpus.jsonl", "w") as f:
                for k, t in docs.items(): f.write(json.dumps({"doc_id": k, "text": t}) + "\n")
            pref = {(p["qid"], p["preferred"]) for p in pairs}
            with open(f"{d}/qrels.jsonl", "w") as f:
                for q, dd in sorted(pref): f.write(json.dumps({"qid": q, "doc_id": dd, "score": 1}) + "\n")
            with open(f"{d}/run.trec", "w") as f:
                for q, ds in cands.items():
                    for r_, dd in enumerate(ds, 1): f.write(f"{q} Q0 {dd} {r_} {1.0 / r_:.6f} pairs\n")
            with open(f"{d}/pairs.jsonl", "w") as f:
                for p in pairs: f.write(json.dumps(p) + "\n")
            json.dump({"instruction": INSTR, "task": f"ShopRankBench_{track}_{fmt}", "split": "test", "ignore_identical_ids": False,
                       "first_stage": "pairs (all products of a query)", "depth": max(len(v) for v in cands.values()),
                       "source": "HF srpone/zoowork-shoprank-bench (CC BY-NC 4.0)"}, open(f"{d}/meta.json", "w"), indent=1)
            print(f"{track}_{fmt}: {len(pairs)} pairs, {len(qid)} queries, {len(docs)} products, max cands {max(len(v) for v in cands.values())}")


if __name__ == "__main__":
    main()
