# The ₹15 Deal | report pipeline

Run from the repository root on Linux with Python 3.11+, Pango, HarfBuzz and DejaVu Sans/Mono (including ₹). On Debian install fonts-dejavu-core, libpango-1.0-0, libpangoft2-1.0-0 and libharfbuzz-subset0. Poppler is useful for visual inspection. Provision dependencies once, then run offline.

    python3 -m pip install -r report/requirements.txt
    python3 -B -m pytest -q -p no:cacheprovider report/tests
    python3 -B report/build_report.py --mock
    SOURCE_DATE_EPOCH=1798111740 python3 -B report/build_report.py demo/public/benchmark-summary.json

The default output is report/the_15_deal_report.pdf plus self-contained HTML and four SVGs. The committed scored summary is demo/public/benchmark-summary.json (SCORED, 250 trials); a fresh clone needs no results/ directory. Use --html-only without a PDF backend, or --out-dir report/preview to separate previews. Use a fresh directory to avoid confusing older output after a failure. A failed PDF build never replaces a prior PDF. The PDF size limit is 5,000,000 bytes.

Mock reads the pinned schedule and reuses the repository analyzer in memory with synthetic responses. It never launches the harness, a server, the network or a model. Only Figure 1 reports measured calibration. Check the running label on every page. The mock uses a fixed preview date. Real input defaults to the summary file modification time in UTC. For reproducible output set SOURCE_DATE_EPOCH to the same Unix timestamp and use identical dependencies, fonts and OS. The timestamp describes report generation metadata, not a measured trial time.

report/findings_summary.txt and report/discussion_slot.txt are the existing finalized editorial inputs containing the scored findings and discussion. The builder escapes both and retains the HTML comment markers. Check the run commit, schedule hash, warnings, missing rows, served models and editorial text before submitting. No automatic winner is selected. Figures 2–3 use analyzer metrics including nulls. Figure 4 is conceptual and does not claim a hard commit gate.

    pdfinfo report/the_15_deal_report.pdf
    pdftoppm -scale-to 1500 -png report/the_15_deal_report.pdf report/review

Inspect each page for type, clipping, any page spill, and the ₹ glyph. The generation script does not upload or publish anything.
