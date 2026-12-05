"""Rebuild the static report page with Python-Markdown installed."""

from pathlib import Path

from markdown import markdown


def main():
    folder = Path(__file__).resolve().parent
    report = (folder / "report.md").read_text(encoding="utf-8")
    body = markdown(report, extensions=["tables", "toc"])
    body = body.replace("<table>", '<div class="table-wrap"><table>')
    body = body.replace("</table>", "</table></div>")
    page = f"""<!doctype html>
<!-- Generated from report.md by build_site.py. -->
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>SYDE 572 — Homework 5</title>
  <link rel="stylesheet" href="../HW1/docs/style.css">
  <link rel="canonical" href="https://ayaaniqbal.github.io/SYDE572/HW5/">
  <style>main img {{ max-width: 720px; }}</style>
</head>
<body>
  <header>
    <a href="../">All homework</a>
    <a href="https://github.com/AyaanIqbal/SYDE572/tree/main/HW5">GitHub repository ↗</a>
  </header>
  <main>
{body}
  </main>
  <footer>SYDE 572</footer>
</body>
</html>
"""
    (folder / "index.html").write_text(page, encoding="utf-8")


if __name__ == "__main__":
    main()
