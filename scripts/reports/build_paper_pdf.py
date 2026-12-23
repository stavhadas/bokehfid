"""reports/paper.md -> reports/paper.pdf. No LaTeX: HTML with KaTeX formulas, printed by headless Chrome or Edge.

    python scripts/reports/build_paper_pdf.py [--html]     # --html also keeps reports/paper.html, to look at
Needs markdown-it-py, Chrome or Edge, and the internet once per run (KaTeX comes from a CDN).
"""
import argparse
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

from markdown_it import MarkdownIt

ROOT = Path(__file__).resolve().parents[2]
PAPER = ROOT / "reports/paper.md"
BROWSERS = ("C:/Program Files/Google/Chrome/Application/chrome.exe",
            "C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe", "google-chrome", "chromium")
KATEX = "https://cdn.jsdelivr.net/npm/katex@0.16.11/dist"
CSS = """
@page { size: A4; margin: 17mm 16mm 18mm; @bottom-center { content: counter(page); font: 9pt "Segoe UI"; color: #777; } }
body { font: 10.3pt/1.5 "Segoe UI", Arial, sans-serif; color: #1c1c1c; margin: 0; }
h1 { font-size: 21pt; line-height: 1.2; margin: 0 0 4pt; }
h2 { font-size: 15pt; margin: 20pt 0 6pt; padding-bottom: 3pt; border-bottom: 1px solid #ccc; }
h3 { font-size: 12.2pt; margin: 15pt 0 4pt; }  h4 { font-size: 10.8pt; margin: 12pt 0 3pt; }
h2, h3, h4 { break-after: avoid; }  p { margin: 0 0 7pt; orphans: 3; widows: 3; }
li { margin-bottom: 2.5pt; }  ul, ol { margin: 0 0 8pt; padding-left: 18pt; }
a { color: #1c5fb0; text-decoration: none; }  code { font: 9pt Consolas, monospace; background: #f3f3f3; padding: 0 2pt; }
figure { margin: 9pt 0 11pt; text-align: center; break-inside: avoid; }
figure img { max-width: 100%; max-height: 112mm; }
figcaption { font-size: 9pt; line-height: 1.4; color: #444; text-align: left; margin-top: 4pt; }
table { border-collapse: collapse; margin: 4pt 0 11pt; font-size: 9pt; line-height: 1.35; width: 100%; break-inside: avoid; }
th, td { padding: 3pt 6pt; border-bottom: 1px solid #ddd; text-align: left; vertical-align: top; }
th { border-bottom: 1.3px solid #555; }
blockquote { margin: 8pt 0 11pt; padding: 7pt 11pt; border-left: 3.5pt solid #6a4ce2; background: #f5f3fd; font-size: 9.6pt;
  break-inside: avoid; }
blockquote.tip { border-color: #008a17; background: #f0f8f1; }  blockquote p { margin: 0; }
:is(h3, h4) + p:has(+ figure), p:has(+ .math) { break-after: avoid; }
.math { text-align: center; margin: 8pt 0; break-inside: avoid; }
"""


def to_html(text: str) -> str:
    formulas = []

    def keep(match):  # markdown must not touch the formulas
        formulas.append(match[1].strip())
        return f"\n\nFORMULA{len(formulas) - 1}END\n\n"

    text = re.sub(r"\$\$(.+?)\$\$", keep, text, flags=re.S)
    body = MarkdownIt("commonmark", {"html": False}).enable("table").render(text)
    escape = {"&": "&amp;", "<": "&lt;", ">": "&gt;"}
    body = re.sub(r"<p>FORMULA(\d+)END</p>", lambda m: '<div class="math">' + "".join(
        escape.get(c, c) for c in formulas[int(m[1])]) + "</div>", body)
    # An image and the "Figure N." paragraph after it become one figure that is never split.
    body = re.sub(r"<p>(<img [^>]*>)</p>\s*<p>(<strong>Figure \d+\.</strong>.*?)</p>",
                  r"<figure>\1<figcaption>\2</figcaption></figure>", body, flags=re.S)
    body = re.sub(r"<blockquote>\s*<p>\[!(\w+)\]\s*", lambda m: f'<blockquote class="{m[1].lower()}"><p>', body)
    return (f'<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><title>Does the Model Draw the Blur We Ask For?'
            f'</title><base href="{PAPER.parent.as_uri()}/"><link rel="stylesheet" href="{KATEX}/katex.min.css">'
            f'<style>{CSS}</style><script src="{KATEX}/katex.min.js"></script></head><body>{body}<script>'
            'document.querySelectorAll(".math").forEach(e => katex.render(e.textContent, e, {displayMode: true}));'
            "</script></body></html>")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--html", action="store_true", help="also keep reports/paper.html")
    args = parser.parse_args()
    browser = next((b for b in BROWSERS if Path(b).is_file() or shutil.which(b)), None)
    if browser is None:
        raise SystemExit("needs Chrome or Edge")
    html = to_html(PAPER.read_text(encoding="utf-8"))
    out = PAPER.with_suffix(".pdf")
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
        page = PAPER.with_suffix(".html") if args.html else Path(folder) / "paper.html"
        page.write_text(html, encoding="utf-8")
        subprocess.run([browser, "--headless=new", "--disable-gpu", f"--user-data-dir={folder}/profile",
                        "--no-pdf-header-footer", "--virtual-time-budget=20000", f"--print-to-pdf={out}", page.as_uri()],
                       check=True, capture_output=True, timeout=120)
    print(f"wrote {out} ({out.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
