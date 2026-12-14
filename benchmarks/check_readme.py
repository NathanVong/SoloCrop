"""Check both languages against the current benchmark results and package version."""
import re
from pathlib import Path

if __package__:
    from .check_reid import BENCHMARKS, counts
else:
    from check_reid import BENCHMARKS, counts


def expected_cells(results):
    for name, _, _ in BENCHMARKS:
        yield [(f"{passed}/{total}", f"{passed / total:.1%}")
               for passed, total in counts(results, name) if total]


def verify(readme, expected, version):
    markdown = readme.read_text(encoding="utf-8")
    summary, start, remainder = markdown.partition("<!-- benchmark-table:start -->")
    table, end, _ = remainder.partition("<!-- benchmark-table:end -->")
    if not start or not end:
        raise SystemExit(f"{readme.name} needs a marked benchmark table")
    summary = summary.rstrip().split("\n\n")[-1]
    cells = [cell for row in expected for cell in row]
    checks = len(cells)
    trials = sum(int(ratio.split("/")[1]) for ratio, _ in cells)
    if f"SoloCrop v{version} " not in summary:
        raise SystemExit(f"{readme.name} needs benchmark results for v{version}")
    if not re.search(rf"\b{checks} (?:checks|項)", summary):
        raise SystemExit(f"{readme.name} needs the current number of benchmark checks ({checks})")
    if not re.search(rf"\b{trials} (?:trials|次)", summary):
        raise SystemExit(f"{readme.name} needs the current trial count ({trials})")
    if readme.name.startswith("README"):
        minimum = min((percent for _, percent in cells), key=lambda p: float(p[:-1]))
        if f"**{minimum}**" not in summary:
            raise SystemExit(f"{readme.name} needs the current lowest rate ({minimum})")
    data_rows = table.strip().splitlines()[2:]
    actual = [
        re.findall(r"(\d+/\d+)\s*[（(](\d+\.\d+%)[）)]", row)
        for row in data_rows
    ]
    if actual != expected:
        raise SystemExit(f"{readme.name} needs the current benchmark table from benchmarks/reid")
    print(f"PASS  {readme.name} benchmark table")


def check_commands(root, page, version):
    files = [root / f"{page}{suffix}.md" for suffix in ("", ".zh-Hant")]
    texts = [file.read_text(encoding="utf-8") for file in files]
    commands = [re.findall(r"```sh\n(.*?)\n```", text, re.DOTALL) for text in texts]
    if not commands[0] or commands[0] != commands[1]:
        raise SystemExit(f"English and Traditional Chinese commands differ in {page}")
    headings = [re.findall(r"^(#+) ", text, re.MULTILINE) for text in texts]
    if headings[0] != headings[1]:
        raise SystemExit(f"English and Traditional Chinese sections differ in {page}")
    for pattern in (r"`(solocrop [^`\n]+|-[A-Za-z][^`\n]*)`", r"\]\((https://[^)]+)\)", r'src="([^"]+)"'):
        en, zh = [sorted(re.findall(pattern, text)) for text in texts]
        if en != zh:
            raise SystemExit(f"Example commands, external links or images differ in {page}")
    for file, text in zip(files, texts):
        for target in re.findall(r'\]\(([^)]+)\)|src="([^"]+)"', text):
            path = (target[0] or target[1]).split("#", 1)[0]
            if path and not path.startswith("https://") and not (file.parent / path).exists():
                raise SystemExit(f"Missing {path} linked from {file.name}")
        urls = re.findall(r"/releases/download/v([\d.]+)/solocrop_cli-([\d.]+)-", text)
        if page in {"README", "docs/usage"} and not urls:
            raise SystemExit(f"Missing wheel URL in {file.name}")
        for tag, wheel in urls:
            if tag != version or wheel != version:
                raise SystemExit(f"Update the wheel URL in {file.name} for {version}")
    print(f"PASS  {page} bilingual commands and wheel URLs")


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    expected = list(expected_cells(root / "benchmarks/reid"))
    config = (root / "pyproject.toml").read_text(encoding="utf-8")
    version = re.search(r'^version = "([^"]+)"', config, re.MULTILINE)[1]
    for filename in ("README.md", "README.zh-Hant.md", "docs/reid-study.md", "docs/reid-study.zh-Hant.md"):
        verify(root / filename, expected, version)
    for page in ("README", "docs/usage", "docs/reid-study"):
        check_commands(root, page, version)
