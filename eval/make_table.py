"""Aggregate official all-query paper columns from run_all outputs.

Each family needs every official set; missing/empty results produce an em dash,
not an average over a smaller benchmark. Avg requires all nine columns.
"""
import argparse
import json
from pathlib import Path
import sys

from eval.families import FAMILIES
from eval.paper import COLS, ROWS


def aggregate(out_dir, families=FAMILIES):
    result, missing = {}, []
    for family, sets in families.items():
        values = []
        for name in sets:
            path = Path(out_dir) / family / name / "metrics.json"
            # Historical CoREB exports include a coreb_ prefix in set names.
            if not path.exists() and family == "coreb":
                path = Path(out_dir) / family / name.removeprefix("coreb_") / "metrics.json"
            if not path.exists():
                missing.append(f"{family}/{name}")
                continue
            metrics = json.loads(path.read_text(encoding="utf-8"))
            if metrics.get("split", "all") != "all":
                raise ValueError(f"Expected all-query results: {path}")
            if metrics.get("scale", "percent") != "percent":
                raise ValueError(f"Expected percentage metrics: {path}")
            metric = "acc" if family == "shoprank" else "hit@1" if family == "stark" else "ndcg@10"
            value = metrics.get(metric)
            if value is None:
                missing.append(f"{family}/{name} ({metric} empty)")
            else:
                values.append(float(value))
        result[family] = sum(values) / len(sets) if len(values) == len(sets) else None
    return result, missing


def markdown(result, model="run", paper_row=None):
    values = [result.get(family) for family in FAMILIES]
    average = sum(values) / len(values) if all(v is not None for v in values) else None
    render = lambda v: "—" if v is None else f"{v:.2f}"
    lines = ["| Model | Avg | " + " | ".join(COLS) + " |",
             "|---|" + "---|" * (len(COLS) + 1),
             f"| {model} | " + " | ".join(map(render, [average] + values)) + " |"]
    if paper_row:
        paper = ROWS[paper_row]
        paper_avg = sum(paper) / len(paper)
        lines.append(f"| Paper ({paper_row}) | " + " | ".join(map(render, [paper_avg] + paper)) + " |")
        deltas = [None if v is None else v - p for v, p in zip([average] + values, [paper_avg] + paper)]
        lines.append("| Δ run − paper | " + " | ".join("—" if v is None else f"{v:+.2f}" for v in deltas) + " |")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--model", default="run")
    parser.add_argument("--compare", choices=["ours-0.8b", "ours-2b", "ours-4b"])
    parser.add_argument("--markdown", help="also write markdown to this path")
    args = parser.parse_args()
    result, missing = aggregate(args.out_dir)
    table = markdown(result, args.model, args.compare)
    print(table)
    if args.markdown:
        Path(args.markdown).write_text(table + "\n", encoding="utf-8")
    if missing:
        print("Incomplete columns; missing: " + ", ".join(missing), file=sys.stderr)


if __name__ == "__main__":
    main()
