"""Construit le rapport PDF à partir de report/rapport.md et des figures.

    python report/build_report.py

Étapes : Markdown -> HTML (feuille de style d'impression A4) -> PDF via le navigateur
Chromium/Edge en mode headless (--print-to-pdf). Dépendance Python : `markdown`.
"""
import re
import shutil
import subprocess
import tempfile
import time
import sys
from pathlib import Path

import markdown

HERE = Path(__file__).resolve().parent
SRC = HERE / "rapport.md"
HTML = HERE / "rapport.html"
PDF = HERE / "Rapport_TP_Deployment_Pipelines.pdf"

CSS = """
@page { size: A4; margin: 18mm 16mm 18mm 16mm; }
html { font-family: 'Segoe UI', 'Helvetica Neue', Arial, sans-serif; font-size: 10.2pt; color: #191919; }
body { line-height: 1.45; max-width: 100%; }
h1 { font-size: 21pt; margin: 0 0 4pt; color: #0e3d7e; }
h2 { font-size: 14.5pt; color: #0e3d7e; border-bottom: 1.5px solid #cce3fd; padding-bottom: 3pt;
     margin-top: 20pt; page-break-after: avoid; }
h3 { font-size: 11.5pt; color: #1b64be; margin-top: 13pt; page-break-after: avoid; }
p, li { text-align: justify; }
table { border-collapse: collapse; width: 100%; margin: 8pt 0 10pt; font-size: 8.6pt; page-break-inside: avoid; }
th { background: #eef5fe; color: #0e3d7e; font-weight: 600; }
th, td { border: 1px solid #d5dce6; padding: 3.5pt 5pt; text-align: left; vertical-align: top; }
td.num, th.num { text-align: right; }
code { font-family: Consolas, 'Courier New', monospace; font-size: 8.8pt; background: #f4f6f9; padding: 0 2pt; border-radius: 2px; }
pre { background: #f4f6f9; padding: 6pt 8pt; border-radius: 4px; font-size: 8.4pt; overflow-x: hidden; white-space: pre-wrap; page-break-inside: avoid; }
pre code { background: none; padding: 0; }
img { max-width: 100%; display: block; margin: 6pt auto 2pt; }
figure { margin: 8pt 0 10pt; page-break-inside: avoid; }
figcaption, .caption { font-size: 8.6pt; color: #555; text-align: center; margin-top: 2pt; }
blockquote { border-left: 3px solid #257de0; margin: 8pt 0; padding: 2pt 10pt; background: #f6faff; color: #333; }
.cover { text-align: left; margin-top: 30mm; page-break-after: always; }
.cover .sub { font-size: 13pt; color: #1b64be; margin-bottom: 18pt; }
.cover table { width: auto; font-size: 10pt; }
.pagebreak { page-break-before: always; }
.small { font-size: 8.6pt; color: #555; }
"""


def find_browser():
    for c in [r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
              r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
              r"C:\Program Files\Google\Chrome\Application\chrome.exe",
              shutil.which("chromium"), shutil.which("google-chrome"), shutil.which("msedge")]:
        if c and Path(c).exists():
            return c
    sys.exit("Aucun navigateur Chromium/Edge trouvé pour l'impression PDF.")


def main():
    # Le rapport = report/sections/*.md concaténés dans l'ordre des noms de fichiers
    parts = sorted((HERE / "sections").glob("*.md"))
    text = "\n\n".join(p.read_text(encoding="utf-8") for p in parts)
    SRC.write_text(text, encoding="utf-8")   # version Markdown complète, lisible sur GitHub
    body = markdown.markdown(text,
                             extensions=["tables", "fenced_code", "attr_list", "md_in_html", "toc"])
    # Image + légende dans un même bloc insécable (évite une légende orpheline en haut de page)
    body = re.sub(r'<p>(<img [^>]+>)</p>\s*<p class="caption">(.*?)</p>',
                  r'<figure>\1<figcaption>\2</figcaption></figure>', body, flags=re.S)
    HTML.write_text(f"<!DOCTYPE html><html lang='fr'><head><meta charset='utf-8'>"
                    f"<title>Rapport TP Deployment Pipelines</title><style>{CSS}</style></head>"
                    f"<body>{body}</body></html>", encoding="utf-8")
    browser = find_browser()
    if PDF.exists():
        PDF.unlink()
    # Profil séparé : sinon un navigateur déjà ouvert intercepte la commande. Le processus lanceur
    # peut rendre la main avant l'écriture du fichier : on attend son apparition.
    profile = Path(tempfile.gettempdir()) / "tp_report_browser_profile"
    subprocess.run([browser, "--headless", "--disable-gpu", "--no-pdf-header-footer",
                    "--no-first-run", f"--user-data-dir={profile}",
                    f"--print-to-pdf={PDF}", HTML.as_uri()], check=True, timeout=180)
    for _ in range(120):
        if PDF.exists() and PDF.stat().st_size > 0:
            time.sleep(1)
            break
        time.sleep(0.5)
    if not PDF.exists():
        sys.exit("Échec : le PDF n'a pas été produit.")
    print("PDF écrit :", PDF, f"({PDF.stat().st_size / 1e6:.1f} Mo)")


if __name__ == "__main__":
    main()
