"""Local review page linking to the original photos and saved crops."""
from html import escape
from itertools import count

LABELS = {
    "saved": "Saved / 已輸出",
    "existing": "Existing output / 現有輸出",
    "skipped": "Skipped / 已略過",
    "error": "Errors / 錯誤",
}

HEADER = """<!doctype html>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; img-src file:; style-src 'unsafe-inline'">
<title>SoloCrop · Review / 核對相片</title>
<style>
body{background:#f4f6f8;color:#172535;font:16px system-ui;margin:3vw}
h1{font-size:1.5rem}label{display:inline-block;margin:0 1em 1em 0;cursor:pointer}
main{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,440px),1fr));gap:16px}
article{background:white;border-radius:12px;padding:16px;overflow-wrap:anywhere}
section{display:flex;gap:12px;margin-top:12px}
a{flex:1;min-width:0;color:#205789}
img{display:block;width:100%;height:230px;object-fit:contain;background:#e6ebef;margin-top:6px}
.saved b{color:#14694d}.error b{color:#a43224}
#saved:not(:checked)~main .saved,#existing:not(:checked)~main .existing,
#skipped:not(:checked)~main .skipped,
#error:not(:checked)~main .error{display:none}
</style>
<h1>SoloCrop · Review / 核對相片</h1>
"""


def preview(path, label):
    url = escape(path.as_uri())
    return (f'<a href="{url}">{label}'
            f'<img loading="lazy" src="{url}" alt="{label}"></a>')


def write_review(output, rows, *, source_root=None):
    for number in count(1):
        report = output / ("review.html" if number == 1 else f"review-{number}.html")
        try:
            stream = report.open("x", encoding="utf-8")
            break
        except FileExistsError:
            continue
    try:
        with stream:
            stream.write(HEADER)
            for status, label in LABELS.items():
                total = sum(row[0] == status for row in rows)
                stream.write(f'<input type="checkbox" checked id="{status}">'
                             f'<label for="{status}">{label} ({total})</label>')
            stream.write("<main>")
            for status, source, crop, reason in rows:
                name = str(source.relative_to(source_root)) if source_root else source.name
                stream.write(f'<article class="{status}"><b>{LABELS[status]}</b> · {escape(name)}')
                if reason and status != "existing":
                    stream.write(f'<p>{escape(reason)}</p>')
                stream.write("<section>" + preview(source, "Original / 原圖"))
                if crop:
                    stream.write(preview(crop, "Crop / 裁圖"))
                stream.write("</section></article>")
            stream.write("</main>")
    except BaseException:
        report.unlink(missing_ok=True)
        raise
    return report
