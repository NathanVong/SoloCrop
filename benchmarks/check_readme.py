"""Check the English and Traditional Chinese README tables against the recorded trials."""
import re
from pathlib import Path

from check_reid import rows


def expected_cells(results):
    benchmarks = (
        ("deepface", "crop", "correct"),
        ("face-recognition", "crop", "correct"),
        ("penn-0", "result", "pass"),
        ("penn-5", "result", "pass"),
        ("penn-2", "result", "pass"),
        ("davis-headshots", "result", "pass"),
        ("davis-body-references", "result", "pass"),
        ("davis-holdout", "result", "pass"),
    )
    for name, field, success in benchmarks:
        cases = [
            case for case in rows(results / f"{name}.csv")
            if case.get("reference_count", "2") == "2"
        ]
        present = [case for case in cases if case.get("present", "1") == "1"]
        absent = [case for case in cases if case.get("present") == "0"]
        values = [(sum(case[field] == success for case in present), len(present))]
        if absent:
            values.append((sum(case[field] == "skip" for case in absent), len(absent)))
        yield [(f"{passed}/{total}", f"{passed / total:.1%}") for passed, total in values]


def verify(readme, expected):
    markdown = readme.read_text(encoding="utf-8")
    table = markdown.split("<!-- benchmark-table:start -->", 1)[1].split("<!-- benchmark-table:end -->", 1)[0]
    data_rows = table.strip().splitlines()[2:]
    actual = [
        re.findall(r"(\d+/\d+)\s*[（(](\d+\.\d+%)[）)]", row)
        for row in data_rows
    ]
    if actual != expected:
        raise SystemExit(f"{readme.name}: update its benchmark table to match benchmarks/reid")
    print(f"PASS  {readme.name} benchmark table")


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    expected = list(expected_cells(root / "benchmarks/reid"))
    for filename in ("README.md", "README.zh-Hant.md"):
        verify(root / filename, expected)
