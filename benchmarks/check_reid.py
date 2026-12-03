"""Fail when a SoloCrop re-identification benchmark falls below 80%."""
import argparse
import csv
from pathlib import Path


def rows(path):
    with path.open(encoding="utf-8", newline="") as data:
        yield from csv.DictReader(data)


def rate(label, cases, field, passing, expected_trials):
    values = [case[field] for case in cases]
    count = len(values)
    passed = values.count(passing)
    meets_goal = count == expected_trials and 5 * passed >= 4 * count
    result = "PASS" if meets_goal else "FAIL"
    print(f"{result}  {label}  {passed}/{count} ({passed / max(1, count):.1%})")
    if count != expected_trials:
        print(f"      Expected {expected_trials} trials")
    return meets_goal


def verify(folder):
    results = []
    for name, expected in [("deepface", 5), ("face-recognition", 4)]:
        cases = [case for case in rows(folder / f"{name}.csv") if case["reference_count"] == "2"]
        results.extend([
            rate(f"{name}, target present", (r for r in cases if r["present"] == "1"),
                 "crop", "correct", expected),
            rate(f"{name}, target absent", (r for r in cases if r["present"] == "0"),
                 "crop", "skip", expected),
        ])
    for split, expected in [(0, 36), (2, 46), (5, 48)]:
        results.append(rate(f"Penn-Fudan, split {split}", rows(folder / f"penn-{split}.csv"),
                            "result", "pass", expected))
    for name, present, absent in [
        ("davis-headshots", 37, 27),
        ("davis-body-references", 37, 27),
        ("davis-holdout", 24, 16),
    ]:
        cases = list(rows(folder / f"{name}.csv"))
        results.extend([
            rate(f"{name}, target present", (r for r in cases if r["present"] == "1"), "result", "pass", present),
            rate(f"{name}, target absent", (r for r in cases if r["present"] == "0"), "result", "skip", absent),
        ])
    return all(results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path, help="Directory containing the scored benchmark CSVs")
    args = parser.parse_args()
    raise SystemExit(0 if verify(args.results) else 1)
