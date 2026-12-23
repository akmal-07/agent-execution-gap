import json
from html.parser import HTMLParser
from pathlib import Path
import os
import subprocess
import sys
from xml.etree import ElementTree

import pytest

REPORT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPORT))
import build_report as report


def build(out, *args):
    subprocess.run([sys.executable, "-B", str(REPORT/"build_report.py"), *args,
                    "--out-dir", str(out)], check=True, cwd=out,
                   env={**os.environ, "SOURCE_DATE_EPOCH": "1797984000"})
    html = (out/"the_15_deal_report.html").read_text(encoding="utf-8")
    parser = HTMLParser()
    parser.feed(html)
    parser.close()
    assert html.startswith("<!doctype html>") and html.rstrip().endswith("</html>")
    assert html.count("<svg ") == 4
    assert "<!-- DISCUSSION_SLOT -->" in html and "<!-- FINDINGS_SUMMARY -->" in html
    for i in range(1, 5):
        f = out/f"figure-{i}.svg"
        assert ElementTree.parse(f).getroot().tag.endswith("}svg")
        assert f.read_text(encoding="utf-8") in html
    return html


def test_mock_html(tmp_path):
    html = build(tmp_path, "--mock", "--html-only")
    assert report.MOCK in html and "44/50" in html
    assert html == build(tmp_path, "--mock", "--html-only")
    assert all(f">D{i}<" in html for i in range(2, 19))


def test_nulls_and_empty_warnings(tmp_path):
    s = report.preview()
    s["warnings"] = []
    s["overall"]["gap"]["recall_minus_execution"] = None
    s["overall"]["recall_accuracy"] = None
    for g in s["by_condition"].values():
        g["correction_propagation"].update(rate=None, ci95=None)
        g["recall_accuracy"] = None
        g["gap"]["recall_right_wrong_action"] = None
    s["pairwise_execution"] = []
    source = tmp_path/"summary.json"
    source.write_text(json.dumps(s), encoding="utf-8")
    html = build(tmp_path, str(source), "--html-only")
    assert "No condition pairs available" in html
    assert ">None<" not in html
    assert "—" in html


def test_pdf(tmp_path):
    try:
        import weasyprint
    except (ImportError, OSError):
        pytest.skip("WeasyPrint or its native libraries are unavailable")
    build(tmp_path, "--mock")
    pdf = tmp_path/"the_15_deal_report.pdf"
    data = pdf.read_bytes()
    assert data.startswith(b"%PDF-") and data.rstrip().endswith(b"%%EOF")
    assert 0 < len(data) <= 5_000_000
    from pypdf import PdfReader
    pages = PdfReader(pdf).pages
    assert len(pages) >= 9
    text = "\n".join(page.extract_text() for page in pages)
    assert "Executive Summary" in text and "Discussion" in text
    assert all("MOCK" in page.extract_text() for page in pages)
