"""Regenerate a separate copy of the three splits and compare to canonical data.

The archived examples remain untouched. Official training/evaluation always uses
the original splits, whose SHA-256 hashes are checked by fetch.py.
"""
import argparse
from collections import Counter
from contextlib import nullcontext
import json
import math
from pathlib import Path
import sys

ATOL = 1e-10  # tolerance of the project's independent reference checker


def difference(x, y):
    if isinstance(x, list) and isinstance(y, list):
        return max(difference(a, b) for a, b in zip(x, y, strict=True))
    if type(x) in (int, float) and type(y) in (int, float):
        return abs(x - y)
    return 0.0 if x == y else math.inf


def main(root, out):
    sys.path.insert(0, str(root / "simplex"))
    from simplex.data import training_rows
    from simplex.checker import check_trace, TraceError
    from simplex.solver import PREFIX, solve
    from simplex.scoring import score

    base = root / "simplex"
    spec = json.loads((base / "data/splits.json").read_text(encoding="utf-8"))
    out.mkdir(exist_ok=False, parents=True)
    seen, summary = set(), {}
    for split, cfg in spec["splits"].items():
        n = cfg["samples"]
        name = cfg["filename"]
        src = base / "data" / name
        if not src.exists() and split != "train":
            raise FileNotFoundError(src)
        canonical = src.open(encoding="utf-8") if src.exists() else nullcontext([None] * n)
        diffs, maxerr, depths = 0, 0., Counter()
        seqs = training_rows(n, cfg["seed"])  # calls solve and check_trace
        with canonical as refs, (out / name).open("x", encoding="utf-8", newline="\n") as stream:
            for i, (seq, ref) in enumerate(zip(seqs, refs, strict=True), 1):
                seen.add((seq[1], seq[2]))
                depths[str(seq.count("REFLECT"))] += 1
                if ref is not None:
                    row = json.loads(ref)
                    target = row["sequence"]
                    check_trace(target, atol=ATOL)
                    error = difference(seq, target)
                    if row["prefix_length"] != PREFIX or seq[7] != target[7] or not error <= ATOL:
                        raise ValueError((split, i, error))
                    maxerr = max(maxerr, error)
                    diffs += int(error != 0)
                rec = {"prefix_length": PREFIX, "sequence": seq}
                sep = (",", ":") if split == "train" else None
                print(json.dumps(rec, allow_nan=False, separators=sep), file=stream)
        if dict(depths) != cfg["updates"]:
            raise ValueError((split, dict(depths)))
        summary[split] = dict(n=n, seed=cfg["seed"], depth=dict(depths),
                              archive_compared=src.exists(),
                              nonidentical_rows=diffs if src.exists() else None,
                              max_abs_diff=maxerr if src.exists() else None)
    if len(seen) != spec["distinct_objective_pairs"]:
        raise ValueError("Unexpected duplicate objective pairs")
    summary["distinct_pairs"] = len(seen)
    main_dir = base / "runs/3.16m"
    if main_dir.exists():
        sample = json.loads((base / "trace-statistics.json").read_text(encoding="utf-8"))["sample"]
        example = solve(sample[:PREFIX])
        check_trace(example)
        if difference(example, sample) > ATOL:
            raise ValueError("Example differs")
        # Same intentional modifications and expected first errors as verify_report.py.
        positions = []
        for pos, obj in [(12, [1, 0]), (13, 2), (14, "ACCEPT_REFLECT"),
                         (17, "ACCEPT_REFLECT"), (23, [0, 0]), (25, "REFLECT")]:
            try:
                check_trace(example[:pos] + [obj] + example[pos + 1:], atol=.1)
            except TraceError as e:
                if e.position != pos:
                    raise
                positions.append(pos)
            else:
                raise ValueError(f"Undetected edit at position {pos}")
        summary["injected_errors_detected"] = positions
        for split in ("validation", "test"):
            folder = main_dir / split
            recorded = json.loads((folder / "metrics.json").read_text(encoding="utf-8"))["free"]
            counts = Counter()
            with (base / "data" / f"short-{split}.jsonl").open(encoding="utf-8") as refs, \
                 (folder / "predictions.jsonl").open(encoding="utf-8") as preds:
                for i, (ref, pred) in enumerate(zip(refs, preds, strict=True), 1):
                    seq, given = json.loads(ref)["sequence"], json.loads(pred)
                    if seq[:PREFIX] != given["sequence"][:PREFIX]:
                        raise ValueError((split, i, "prefix"))
                    result = score(given["sequence"], seq)
                    for key in ("parseable", "legal", "joint"):
                        if given[key] != result[key]:
                            raise ValueError((split, i, key))
                        counts[key] += int(result[key])
                    counts["answer"] += int(result["parseable"] and
                                            max(result["point_error"], result["value_error"]) < .1)
            if any(counts[k] != recorded[k] for k in ("parseable", "legal", "joint")) or \
               counts["answer"] != recorded["thresholds"]["0.1"]["both"]:
                raise ValueError((split, counts))
            summary["main_" + split] = dict(counts)
    report = json.dumps(summary, indent=2, allow_nan=False) + "\n"
    (out / "checks.json").write_text(report, encoding="utf-8")
    print(report)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path, help="Project directory created by fetch.py")
    p.add_argument("--out", type=Path, required=True, help="New directory for regenerated files")
    args = p.parse_args()
    main(args.root.resolve(), args.out.resolve())
