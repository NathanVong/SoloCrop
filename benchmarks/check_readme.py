"""Check both languages against the current benchmark results and package version."""
import argparse
import re
from pathlib import Path

if __package__:
    from .check_reid import BENCHMARKS, counts, verify as verify_results
else:
    from check_reid import BENCHMARKS, counts, verify as verify_results


def expected_cells(results):
    for name, _, _ in BENCHMARKS:
        yield [(f"{passed}/{total}", f"{passed / total:.1%}")
               for passed, total in counts(results, name) if total]


# Keys follow the CSV identifiers. The same translation is used in both the
# project overview and the detailed study, even when the row order changes.
TITLES = {
    "deepface": ("DeepFace groups · 2 portraits", "DeepFace 合照 · 2 張人像照"),
    "face-recognition": ("face_recognition groups · 2 portraits", "face_recognition 合照 · 2 張人像照"),
    "deepface-single": ("DeepFace groups · 1 portrait", "DeepFace 合照 · 1 張人像照"),
    "face-recognition-single": ("face_recognition groups · 1 portrait", "face_recognition 合照 · 1 張人像照"),
    "lfw-portraits": ("LFW · portraits", "LFW · 人像照"),
    "lfw-sheets": ("LFW · five-person panels", "LFW · 五人拼圖"),
    "lfw-held-out-portraits": ("LFW · held-out portraits", "LFW · 保留組人像照"),
    "lfw-held-out-sheets": ("LFW · held-out five-person panels", "LFW · 保留組五人拼圖"),
    "penn-0": ("Penn-Fudan · development", "Penn-Fudan · 開發組"),
    "penn-5": ("Penn-Fudan · second split", "Penn-Fudan · 第二組"),
    "penn-2": ("Penn-Fudan · additional split", "Penn-Fudan · 追加組"),
    "davis-headshots": ("DAVIS · portraits", "DAVIS · 臉部參考照"),
    "davis-body-references": ("DAVIS · portraits + body shots", "DAVIS · 臉部及全身參考照"),
    "davis-holdout": ("DAVIS · 4 other clips", "DAVIS · 另外 4 段影片"),
    "davis-motion": ("DAVIS · 17 motion clips", "DAVIS · 17 段動作影片"),
    **{f"mot17-{n}": (f"MOT17-{n} · street scene", f"MOT17-{n} · 街景") for n in ("02", "04", "09", "11")},
}


def benchmark_section(readme, expected, version):
    zh = readme.name.endswith(".zh-Hant.md")
    cells = [cell for row in expected for cell in row]
    checks = len(cells)
    trials = sum(int(ratio.split("/")[1]) for ratio, _ in cells)
    minimum = min((percent for _, percent in cells), key=lambda p: float(p[:-1]))
    if readme.name.startswith("README"):
        summary = (
            f"SoloCrop v{version} passed **all {checks} checks** across {trials} trials in `-b` mode. "
            f"Each rate must reach 80% independently. The lowest was **{minimum}**. "
            "A missed match counts as a failure when the target is present.",
            f"SoloCrop v{version} 的 `-b` 模式完成 {trials} 次測試，通過全部 **{checks} 項檢查**。"
            f"各項比率須獨立達到 80%，最低一項為 **{minimum}**。目標在場但未輸出也算失敗。",
        )
    else:
        summary = (
            f"The [per-trial results](../benchmarks/reid/) use SoloCrop v{version} in `-b` mode "
            f"with the default face distance of `0.52` and padding of `0.04`. The {trials} trials are scored "
            f"in **{checks} checks**. Each must reach 80% independently. Skipping a present target, producing an "
            "output for an absent target or having no usable references counts as a failure.",
            f"[逐次測試結果](../benchmarks/reid/)使用 SoloCrop v{version} 的 `-b` 模式，臉孔距離上限為預設的 "
            f"`0.52`，留白比例為 `0.04`。{trials} 次測試分為 **{checks} 項檢查**，每項均須獨立達到 80%。"
            "略過在場目標、目標缺席時仍有輸出，或沒有可用參考照，均算失敗。",
        )
    header = ("| Benchmark | Target present · success | Target absent · correct skip |",
              "| 測試 | 目標在場時成功 | 目標缺席時正確略過 |")
    lines = [summary[zh], "", "<!-- benchmark-table:start -->", header[zh], "| --- | ---: | ---: |"]
    for (key, _, _), row in zip(BENCHMARKS, expected, strict=True):
        present, *absent = [f"{a}（{b}）" if zh else f"{a} ({b})" for a, b in row]
        lines.append(f"| {TITLES[key][zh]} | **{present}** | {absent[0] if absent else '—'} |")
    lines.append("<!-- benchmark-table:end -->")
    return "\n".join(lines)


def verify(readme, expected, version, *, write=False):
    markdown = readme.read_text(encoding="utf-8")
    before, start, remainder = markdown.partition("<!-- benchmark-table:start -->")
    _, end, after = remainder.partition("<!-- benchmark-table:end -->")
    prefix, separator, old_summary = before.rstrip().rpartition("\n\n")
    if not start or not end or start in after or end in after or "SoloCrop v" not in old_summary:
        raise SystemExit(f"{readme.name} needs one marked benchmark table with a summary")
    updated = prefix + separator + benchmark_section(readme, expected, version) + after
    if updated != markdown:
        if not write:
            raise SystemExit(f"{readme.name} is stale. Run python benchmarks/check_readme.py --write")
        readme.write_text(updated, encoding="utf-8")
        print(f"WROTE {readme.name} benchmark table")
    else:
        print(f"PASS  {readme.name} benchmark table")


def check_commands(root, page, version):
    files = [root / f"{page}{suffix}.md" for suffix in ("", ".zh-Hant")]
    texts = [file.read_text(encoding="utf-8") for file in files]
    examples = [re.findall(r"```(sh|text)\n(.*?)\n```", text, re.DOTALL) for text in texts]
    if not any(lang == "sh" for lang, _ in examples[0]) or examples[0] != examples[1]:
        raise SystemExit(f"English and Traditional Chinese examples differ in {page}")
    headings = [re.findall(r"^(#+) ", text, re.MULTILINE) for text in texts]
    if headings[0] != headings[1]:
        raise SystemExit(f"English and Traditional Chinese sections differ in {page}")
    for pattern in (r"`(solocrop [^`\n]+|-[A-Za-z][^`\n]*)`", r"\]\((https://[^)]+)\)",
                    r"\]\(((?:\.\./)?(?:docs/)?(?:gallery|benchmarks)/[^)]+)\)", r'src="([^"]+)"'):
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
        for tag in re.findall(r"(?:NathanVong/SoloCrop/(?:releases/tag/)?v|\bSoloCrop )([0-9.]+\d)", text):
            if tag != version:
                raise SystemExit(f"Update the version or example links in {file.name} for {version}")
    print(f"PASS  {page} bilingual commands and wheel URLs")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="Refresh both languages from validated CSVs")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    results = root / "benchmarks/reid"
    if not verify_results(results, quiet=True):
        raise SystemExit("The published scores must pass all checks before updating documentation")
    expected = list(expected_cells(results))
    config = (root / "pyproject.toml").read_text(encoding="utf-8")
    version = re.search(r'^version = "([^"]+)"', config, re.MULTILINE)[1]
    for filename in ("README.md", "README.zh-Hant.md", "docs/reid-study.md", "docs/reid-study.zh-Hant.md"):
        verify(root / filename, expected, version, write=args.write)
    for page in ("README", "docs/usage", "docs/reid-study"):
        check_commands(root, page, version)
