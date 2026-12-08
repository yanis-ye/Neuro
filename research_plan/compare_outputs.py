"""Compare regenerated study outputs with the committed ones, within numerical tolerance.

SHA-256 equality only holds on one platform and library build: BLAS, SciPy's
SLSQP and HiGHS can legitimately differ in the last digits elsewhere. This
checker compares CSV cells and JSON leaves numerically instead:

    |a - b| <= atol + rtol * scale

where scale is the largest magnitude in the same CSV column (so near-zero
entries of a column are judged against that column's size) or, for a JSON
leaf, the larger of |a| and |b|. The default atol of 1e-7 (in each file's own
units: mm, um, deg, mT or dimensionless) absorbs solver-residual diagnostics.
Text must match exactly, and so must the CSV headers, row counts and JSON
structure. Figures are compared by pixel size only; PDFs are not compared.
Only files the regeneration wrote are compared.

Usage, from the repository root:
    python -B research_plan/compare_outputs.py REFERENCE_ROOT CANDIDATE_ROOT
"""

import argparse
import csv
import json
import math
from pathlib import Path
import struct
import sys

FOLDERS = ("setback_design/results", "design_screening/results",
           "mechanics_benchmarks/results", "inverse_design/results", "dimensionless_window/results")


def number(text):
    try:
        return float(text)
    except (TypeError, ValueError):
        return None


def close(a, b, scale, rtol, atol):
    if math.isnan(a) or math.isnan(b):
        return math.isnan(a) and math.isnan(b), 0.
    if math.isinf(a) or math.isinf(b):
        return a == b, 0.
    difference = abs(a-b)
    return difference <= atol + rtol*scale, difference


def compare_csv(reference, candidate, rtol, atol):
    with reference.open(encoding="utf-8-sig", newline="") as stream:
        left = list(csv.reader(stream))
    with candidate.open(encoding="utf-8-sig", newline="") as stream:
        right = list(csv.reader(stream))
    if not left or not right or left[0] != right[0]:
        return dict(equal=False, reason="header differs")
    if len(left) != len(right):
        return dict(equal=False, reason=f"row count {len(left)-1} vs {len(right)-1}")
    columns = len(left[0])
    scales = [0.]*columns
    for row in left[1:]:
        for j, cell in enumerate(row[:columns]):
            value = number(cell)
            if value is not None and math.isfinite(value):
                scales[j] = max(scales[j], abs(value))
    worst, values, failures = 0., 0, []
    for i, (a_row, b_row) in enumerate(zip(left[1:], right[1:]), start=2):
        if len(a_row) != len(b_row):
            return dict(equal=False, reason=f"line {i} has a different number of cells")
        for j, (a, b) in enumerate(zip(a_row, b_row)):
            x, y = number(a), number(b)
            if x is None or y is None:
                if a != b:
                    failures.append(f"line {i}, {left[0][j]}: {a!r} vs {b!r}")
                continue
            values += 1
            ok, difference = close(x, y, scales[j], rtol, atol)
            worst = max(worst, difference/(atol+rtol*scales[j]))
            if not ok:
                failures.append(f"line {i}, {left[0][j]}: {a} vs {b}")
    return dict(equal=not failures, numbers=values, worst_fraction_of_tolerance=worst,
                failures=failures[:5], failure_count=len(failures))


def compare_json(reference, candidate, rtol, atol):
    left = json.loads(reference.read_text(encoding="utf-8"))
    right = json.loads(candidate.read_text(encoding="utf-8"))
    state = dict(worst=0., values=0, failures=[])

    def walk(a, b, where):
        if isinstance(a, dict) and isinstance(b, dict):
            if set(a) != set(b):
                state["failures"].append(f"{where}: keys differ")
                return
            for key in a:
                walk(a[key], b[key], f"{where}/{key}")
        elif isinstance(a, list) and isinstance(b, list):
            if len(a) != len(b):
                state["failures"].append(f"{where}: length {len(a)} vs {len(b)}")
                return
            for k, (x, y) in enumerate(zip(a, b)):
                walk(x, y, f"{where}[{k}]")
        elif isinstance(a, bool) or isinstance(b, bool) or a is None or b is None or isinstance(a, str):
            if a != b:
                state["failures"].append(f"{where}: {a!r} vs {b!r}")
        elif isinstance(a, (int, float)) and isinstance(b, (int, float)):
            state["values"] += 1
            scale = max(abs(a), abs(b)) if math.isfinite(a) and math.isfinite(b) else 0.
            ok, difference = close(float(a), float(b), scale, rtol, atol)
            state["worst"] = max(state["worst"], difference/(atol+rtol*scale))
            if not ok:
                state["failures"].append(f"{where}: {a} vs {b}")
        elif a != b:
            state["failures"].append(f"{where}: {a!r} vs {b!r}")

    walk(left, right, "")
    return dict(equal=not state["failures"], numbers=state["values"],
                worst_fraction_of_tolerance=state["worst"], failures=state["failures"][:5],
                failure_count=len(state["failures"]))


def png_size(path):
    with path.open("rb") as stream:
        header = stream.read(24)
    if header[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError(f"{path} is not a PNG file")
    return struct.unpack(">II", header[16:24])


def compare(reference_root, candidate_root, rtol=1e-4, atol=1e-7, folders=FOLDERS):
    """Compare every file the regeneration wrote; older files in the folders are ignored."""
    report = []
    for folder in folders:
        for candidate in sorted((candidate_root/folder).glob("*")):
            if not candidate.is_file():
                continue
            reference = reference_root/folder/candidate.name
            entry = dict(path=f"{folder}/{candidate.name}")
            if not reference.is_file():
                entry.update(equal=False, reason="not in the committed results")
            elif reference.suffix == ".csv":
                entry.update(kind="csv", **compare_csv(reference, candidate, rtol, atol))
            elif reference.suffix == ".json":
                entry.update(kind="json", **compare_json(reference, candidate, rtol, atol))
            elif reference.suffix == ".png":
                entry.update(kind="png", equal=png_size(reference) == png_size(candidate),
                             note="pixel size only")
            else:
                entry.update(kind="bytes", equal=reference.read_bytes() == candidate.read_bytes())
            report.append(entry)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("reference_root", type=Path)
    parser.add_argument("candidate_root", type=Path)
    parser.add_argument("--rtol", type=float, default=1e-4)
    parser.add_argument("--atol", type=float, default=1e-7)
    parser.add_argument("--json", type=Path, help="Also write the full report here")
    args = parser.parse_args()
    report = compare(args.reference_root, args.candidate_root, args.rtol, args.atol)
    failed = [entry for entry in report if not entry["equal"]]
    worst = max((entry.get("worst_fraction_of_tolerance", 0.) for entry in report), default=0.)
    summary = dict(rtol=args.rtol, atol=args.atol, artifacts_compared=len(report),
                   numbers_compared=sum(entry.get("numbers", 0) for entry in report),
                   all_within_tolerance=not failed, worst_fraction_of_tolerance=worst,
                   failed=[entry["path"] for entry in failed])
    print(json.dumps(summary, indent=2))
    for entry in failed:
        print(entry["path"], entry.get("reason") or entry.get("failures"), file=sys.stderr)
    if args.json:
        args.json.write_text(json.dumps(dict(summary=summary, artifacts=report), indent=2)+"\n", encoding="utf-8")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
