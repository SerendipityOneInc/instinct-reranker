"""ShopRank pairwise accuracy (ties/missing scores wrong), query bootstrap CI."""
import argparse
from collections import defaultdict
import json
from pathlib import Path


def score(dataset, scores_path, bootstrap=10000):
    scores = {}
    with Path(scores_path).open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            for candidate in row["candidates"]:
                scores[(str(row["qid"]), str(candidate[0]))] = float(candidate[1])
    with (Path(dataset) / "pairs.jsonl").open(encoding="utf-8") as stream:
        pairs = [json.loads(line) for line in stream]
    if not pairs:
        raise ValueError("ShopRank pairs.jsonl is empty")
    credits, missing = [], 0
    byq = defaultdict(list)
    for pair in pairs:
        qid = str(pair["qid"])
        a = scores.get((qid, str(pair["preferred"])))
        b = scores.get((qid, str(pair["rejected"])))
        missing += int(a is None or b is None)
        credit = float(a is not None and b is not None and a > b)
        credits.append(credit)
        byq[qid].append(credit)
    out = {"set": Path(dataset).name, "pairs": len(pairs), "missing": missing,
           "acc": 100 * sum(credits) / len(credits)}
    if bootstrap:
        import numpy as np
        qs = list(byq)
        rng = np.random.default_rng(0)
        means = []
        for _ in range(bootstrap):
            sample = [qs[i] for i in rng.integers(0, len(qs), len(qs))]
            means.append(np.mean([c for q in sample for c in byq[q]]))
        out["ci95"] = [float(v) for v in 100 * np.percentile(means, [2.5, 97.5])]
    for key in ("tier", "slice"):
        groups = defaultdict(list)
        for pair, credit in zip(pairs, credits):
            if key in pair:
                groups[pair[key]].append(credit)
        if groups:
            out[key] = {k: 100 * sum(v) / len(v) for k, v in sorted(groups.items())}
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data_dir", required=True)
    parser.add_argument("--scores", required=True)
    parser.add_argument("--out")
    args = parser.parse_args()
    output = json.dumps(score(args.data_dir, args.scores), indent=2)
    print(output)
    if args.out:
        Path(args.out).write_text(output + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
