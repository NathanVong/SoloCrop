"""Fail if a benchmark has missing trials or an individual rate below 80%."""
import argparse
import csv
from pathlib import Path

# README order, number of positive trials, number of negative trials.
BENCHMARKS = (
    ("deepface", 5, 5),
    ("face-recognition", 4, 4),
    ("deepface-single", 5, 5),
    ("face-recognition-single", 4, 4),
    ("penn-0", 36, 0),
    ("penn-5", 48, 0),
    ("penn-2", 46, 0),
    ("davis-headshots", 37, 27),
    ("davis-body-references", 37, 27),
    ("davis-holdout", 24, 16),
    ("davis-motion", 68, 68),
    ("mot17-02", 36, 32),
    ("mot17-09", 56, 56),
)


def rows(path):
    with path.open(encoding="utf-8", newline="") as data:
        yield from csv.DictReader(data)


def trial_key(row):
    if "track" in row:
        return row["track"], row["frame"]
    if "sequence" in row:
        return row["sequence"], row["frame"], row["reference_sequence"], row["instance"]
    if "reference" in row:
        return row["photo"], row["reference"]
    return row["photo"], row["instance"]


def counts(folder, name):
    """Score each trial once, including misses and unusable references."""
    seen = set()
    passed = [0, 0]
    total = [0, 0]
    dataset = name.removesuffix("-single")
    expected_references = "1" if dataset != name else "2"
    for case in rows(folder / f"{dataset}.csv"):
        # The group photo CSVs contain two independent runs for each trial.
        if "reference_count" in case:
            if case["reference_count"] not in ("1", "2"):
                raise ValueError(f"Invalid reference count in {name}")
            if case["reference_count"] != expected_references:
                continue
        key = trial_key(case)
        if key in seen:
            raise ValueError(f"Duplicate trial in {name} {key}")
        seen.add(key)
        present = case.get("present", "1")
        if present not in ("0", "1"):
            raise ValueError(f"Invalid presence label in {name} {key}")
        group = 0 if present == "1" else 1
        result = case.get("crop", case.get("result"))
        success = "correct" if "crop" in case else "pass"
        total[group] += 1
        passed[group] += result == (success if group == 0 else "skip")
    return tuple(zip(passed, total))


def verify(folder, benchmarks=None):
    valid = True
    if benchmarks is None:
        benchmarks = BENCHMARKS
    for name, positives, negatives in benchmarks:
        try:
            observed = counts(folder, name)
        except (OSError, KeyError, ValueError, csv.Error) as error:
            print(f"FAIL  {name}, unable to score trials ({error})")
            valid = False
            continue
        for label, expected, (passed, total) in zip(("present", "absent"), (positives, negatives), observed):
            if expected == total == 0:
                continue
            meets_goal = total == expected and 5 * passed >= 4 * total
            status = "PASS" if meets_goal else "FAIL"
            print(f"{status}  {name}, target {label}  {passed}/{total} ({passed / max(1, total):.1%})")
            if total != expected:
                print(f"      Expected {expected} trials")
            valid &= meets_goal
    return valid


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path, help="Directory containing the scored benchmark CSVs")
    args = parser.parse_args()
    raise SystemExit(0 if verify(args.results) else 1)
