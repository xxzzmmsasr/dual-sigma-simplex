"""Replay A and C against short-test.jsonl, then group by reference actions.

Each problem is counted once per distinct action in its reference output.
Groups overlap. All rates and differences are conditional on group membership.
Uses only the Python standard library and the repository's original scorer.
"""
import argparse
import csv
import json
import math
import sys
from collections import Counter
from pathlib import Path


def same(got, expected):
    if isinstance(got, float) and isinstance(expected, (float, int)):
        return math.isclose(got, expected, abs_tol=1e-12, rel_tol=1e-12)
    return got == expected


def main(root, out):
    sys.path.insert(0, str(root.resolve()))
    from simplex.checker import check_trace
    from simplex.scoring import score, TOL
    from simplex.solver import PREFIX, ACTIONS

    by_action = {action: Counter() for action in ACTIONS}
    seen = set()
    with (root / "data/short-test.jsonl").open(encoding="utf-8") as tests, \
            (out / "A/predictions.jsonl").open(encoding="utf-8") as a, \
            (out / "C/predictions.jsonl").open(encoding="utf-8") as c:
        for idx, lines in enumerate(zip(tests, a, c, strict=True), 1):
            ref, pa, pc = map(json.loads, lines)
            seq = ref["sequence"]
            key = json.dumps(seq[:PREFIX])
            if ref["prefix_length"] != PREFIX or key in seen:
                raise ValueError(f"Test row {idx}: invalid prefix length or duplicate input")
            seen.add(key)
            check_trace(seq, atol=1e-10)
            pair = {}
            for model, pred in (("A", pa), ("C", pc)):
                if pred["sequence"][:PREFIX] != seq[:PREFIX]:
                    raise ValueError(f"{model} row {idx}: test input mismatch")
                new = score(pred["sequence"], seq)
                for field, val in new.items():
                    # Exception messages include platform-specific floating-point formatting.
                    if field == "replay_error":
                        equal = (val or {}).get("position") == (pred[field] or {}).get("position")
                    else:
                        equal = same(val, pred[field])
                    if not equal:
                        raise ValueError(f"{model} row {idx}: score mismatch for {field}")
                new["answer"] = new["parseable"] and max(new["point_error"], new["value_error"]) < TOL
                pair[model] = new
            output = seq[PREFIX:]
            for action, count in by_action.items():
                if action not in output:
                    continue
                count["n"] += 1
                for model, result in pair.items():
                    for metric in ("answer", "legal", "joint"):
                        count[f"{model}_{metric}"] += int(result[metric])
                x, y = pair["A"]["joint"], pair["C"]["joint"]
                count["A_only"] += int(x and not y)
                count["C_only"] += int(y and not x)
                count["both"] += int(x and y)
                count["neither"] += int(not (x or y))
    if len(seen) != 5000:
        raise ValueError(f"Expected 5,000 paired test rows, found {len(seen)}")
    fields = ("action", "n", "A_answer", "C_answer", "A_legal", "C_legal",
              "A_joint", "C_joint", "A_only", "C_only", "both", "neither",
              "A_joint_pct", "C_joint_pct", "joint_delta_pp")
    with (out / "branches.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for action, count in by_action.items():
            n = count["n"]
            x, y = count["A_joint"], count["C_joint"]
            row = {k: count[k] for k in fields}
            row["action"] = action
            for key, num in (("A_joint_pct", x), ("C_joint_pct", y), ("joint_delta_pp", y-x)):
                row[key] = f"{100*num/n:.6f}" if n else ""
            writer.writerow(row)
    print(f"Replayed {len(seen):,} test inputs and {2*len(seen):,} predictions. Wrote {out / 'branches.csv'}.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True, help="Outer simplex/ folder with data/ and simplex/")
    p.add_argument("--out", type=Path, required=True, help="Results folder containing A/ and C/")
    args = p.parse_args()
    main(args.root, args.out)
