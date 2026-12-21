"""Standalone audit, Python 3.11+. No network, weights, NumPy or project imports.

Regenerates exact targets from paired eight-object inputs and replays each
prediction in its own state. Audits decoded objects, not training, timing,
B's token-to-object conversion or the provenance of the input examples.
"""
import argparse
from collections import Counter
from contextlib import ExitStack
from itertools import zip_longest
import json
import math
from pathlib import Path
import re

TOL = 0.1
CODES = dict(REFLECT="r", EXPAND="e", CONTRACT_IN="i", CONTRACT_OUT="o",
             SHRINK="h", ACCEPT_REFLECT="R", ACCEPT_EXPAND="E",
             ACCEPT_CONTRACT="C", RETURN="f")
CODES["<EOS>"] = "$"
GRAMMAR = re.compile(r"sss(?:rps(?:R|eps[ER]|[io]ps(?:C|hpsps)))*fps\$")


def tag(x):
    if isinstance(x, str):
        return CODES.get(x, "?")
    if type(x) in (int, float) and math.isfinite(x):
        return "s"
    if isinstance(x, list) and len(x) == 2 and all(tag(v) == "s" for v in x):
        return "p"
    return "?"


def layout(tokens):
    return "".join(map(tag, tokens[8:]))


class Mismatch(Exception):
    pass


def trace(prefix, prediction=None):
    """Write exact objects, or consume and validate proposed objects before using them."""
    start, a, b, p0, p1, p2, eps, cap = prefix
    if (start != "<BOS>" or list(map(tag, prefix[1:])) != list("sspppss")
            or b <= 0 or eps < 0 or type(cap) is not int or cap < 0):
        raise ValueError("Invalid input")
    u, v = complex(*p1)-complex(*p0), complex(*p2)-complex(*p0)
    if (u.conjugate()*v).imag == 0:
        raise ValueError("Degenerate triangle")
    history = list(prefix)

    def emit(expected):
        index = len(history)
        x = expected
        if prediction is not None:
            if index >= len(prediction) or tag(prediction[index]) != tag(expected):
                raise Mismatch(index)
            x = prediction[index]
            if isinstance(expected, list):
                ok = math.dist(x, expected) <= TOL
            elif isinstance(expected, str):
                ok = x == expected
            else:
                ok = abs(x - expected) <= TOL
            if not ok:
                raise Mismatch(index)
        history.append(x)
        return x

    def evaluate(pt):
        x, y = pt
        return emit((x - a)**2 + b * (y - x*x)**2)

    def trial(pt):
        z = emit([pt.real, pt.imag])
        return complex(*z), evaluate(z)

    vertices = [(complex(*p), evaluate(p)) for p in (p0, p1, p2)]
    for step in range(cap + 1):
        i, j, k = sorted(range(3), key=lambda ix: (vertices[ix][1], ix))
        best, good, worst = (vertices[ix] for ix in (i, j, k))
        if step == cap or best[1] <= eps:
            emit("RETURN")
            emit([best[0].real, best[0].imag])
            emit(best[1])
            emit("<EOS>")
            if prediction is not None and len(prediction) != len(history):
                raise Mismatch(len(history))
            return history
        center = (best[0] + good[0]) / 2
        emit("REFLECT")
        r = trial(2 * center - worst[0])
        if r[1] >= good[1]:
            outer = r[1] < worst[1]
            emit("CONTRACT_OUT" if outer else "CONTRACT_IN")
            c = trial((center + (r if outer else worst)[0]) / 2)
            passed = (c[1] <= r[1]) if outer else (c[1] < worst[1])
            if passed:
                emit("ACCEPT_CONTRACT")
                vertices[k] = c
            else:
                emit("SHRINK")
                for idx in (j, k):
                    vertices[idx] = trial((best[0] + vertices[idx][0]) / 2)
        else:
            choice = r
            if r[1] < best[1]:
                emit("EXPAND")
                e = trial(2 * r[0] - center)
                if e[1] < r[1]:
                    choice = e
            emit("ACCEPT_REFLECT" if choice is r else "ACCEPT_EXPAND")
            vertices[k] = choice


def audit(record, ref):
    pred = record["sequence"]
    if pred[:8] != ref[:8]:
        raise ValueError("Unequal paired inputs")
    fmt, want = layout(pred), layout(ref)
    parsed = GRAMMAR.fullmatch(fmt) is not None
    mismatch = next((i for i, (a, b) in enumerate(zip_longest(fmt, want), 8)
                     if a != b), None)
    replay = None
    try:
        trace(ref[:8], pred)
    except Mismatch as err:
        replay = err.args[0]
    valid = replay is None and fmt == want
    point = math.dist(pred[-3], ref[-3]) if parsed else None
    value = abs(pred[-2] - ref[-2]) if parsed else None
    answer = parsed and max(point, value) < TOL
    actual = dict(parseable=parsed, matched=fmt == want, legal=valid, joint=valid and answer,
                  reference_updates=want.count("r"), updates=fmt.count("r"),
                  point_error=point, value_error=value, reference_value=ref[-2])
    for field, x in actual.items():
        y = record[field]
        if x != y and not (type(x) is float and isinstance(y, (int,float))
                           and math.isclose(x, y, abs_tol=1e-10, rel_tol=1e-12)):
            raise ValueError((field, x, y))
    if math.dist(ref[-3], record["reference_point"]) > 1e-10:
        raise ValueError("Reference point mismatch")
    for field, x in (("first_layout_error", mismatch), ("replay_error", replay)):
        if x != (record[field] or {}).get("position"):
            raise ValueError((field, x, record[field]))
    return dict(parseable=int(parsed), answer=int(answer), legal=int(valid), joint=int(valid and answer))


def main(folders):
    stats = {key: Counter() for key in "ABC"}
    seen = set()
    with ExitStack() as stack:
        files = [stack.enter_context((p / "predictions.jsonl").open(encoding="utf8")) for p in folders]
        for i, rows in enumerate(zip(*files, strict=True), 1):
            records = [json.loads(row) for row in rows]
            prefix = records[0]["sequence"][:8]
            if json.dumps(prefix) in seen:
                raise ValueError(f"Repeated input at {i}")
            seen.add(json.dumps(prefix))
            ref = trace(prefix)
            for k, r in zip("ABC", records, strict=True):
                try:
                    stats[k].update(audit(r, ref))
                except Exception as exc:
                    raise ValueError(f"Error in {k}, row {i}: {exc}") from exc
    if len(seen) != 5000:
        raise ValueError(f"Expected 5000 rows, read {len(seen)}")
    print(json.dumps(dict(n_per_model=len(seen), passed_audit=True, counts=stats), indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--outputs", type=Path, default=Path(__file__).resolve().parents[1] / "outputs")
    p.add_argument("--folders", type=Path, nargs=3, metavar=("A", "B", "C"))
    arg = p.parse_args()
    main(arg.folders or [arg.outputs / name for name in "ABC"])
