"""Score food-name matching: right row for foods in the table, rejection for foods that are not.

  python evaluate_matching.py --names matching/tune.csv --details   # choose the method and cutoff here
  python evaluate_matching.py --names matching/test.csv             # report this one; do not tune on it

An empty `expected_food_id` means the food is not in the table and must be left unmatched.
"""
import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "backend"))

from app.config import Settings  # noqa: E402
from app.knowledge import load_foods  # noqa: E402
from app.rag import build_retriever, resolve  # noqa: E402


def evaluate(retriever, rows, cutoff):
    out = []
    for row in rows:
        best, cands = resolve(retriever, row["name"], cutoff)
        got = best.record.food_id if best else ""
        top = cands[0] if cands else None
        out.append({**row, "got": got, "ok": got == row["expected_food_id"],
                    "top": f"{top.record.name} {top.score:.2f}" if top else "-"})
    return out


def summary(results):
    known = [r for r in results if r["expected_food_id"]]
    missing = [r for r in results if not r["expected_food_id"]]
    hit = lambda rs: f"{sum(r['ok'] for r in rs)}/{len(rs)}"  # noqa: E731
    return f"in table, matched correctly {hit(known)} | not in table, rejected {hit(missing)} | overall {hit(results)}"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--names", required=True)
    ap.add_argument("--cutoff", type=float, default=Settings.min_match_score)
    ap.add_argument("--sweep", action="store_true", help="show the score at a range of cutoffs")
    ap.add_argument("--details", action="store_true", help="list every wrong answer")
    a = ap.parse_args()
    with open(a.names, newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    # Seed table only, so the score does not depend on locally ingested IFCT/USDA files.
    retriever = build_retriever(load_foods(Settings.food_files[:1]))
    for c in ([i / 20 for i in range(4, 20)] if a.sweep else [a.cutoff]):
        results = evaluate(retriever, rows, c)
        print(f"cutoff {c:.2f}: {summary(results)}")
        if a.details:
            for r in results:
                if not r["ok"]:
                    print(f"  WRONG {r['name']}: expected {r['expected_food_id'] or 'no match'}, "
                          f"got {r['got'] or 'no match'} (top: {r['top']})")


if __name__ == "__main__":
    main()
