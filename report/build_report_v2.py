"""Append two post-hoc pages to the immutable submitted Phase 1 PDF."""
import argparse
from hashlib import sha1
from html import escape
from io import BytesIO
import json
from pathlib import Path
import sys
import tempfile
import os

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from evidence.verify_rescore import summarize_phase2
from phase2.design import GROUPS, LABEL, MODEL, PHASE1, ROOT

ORIGINAL = ROOT / "the_15_deal_report.pdf"
ORIGINAL_BLOB = "efe8579175619842db85904150bb318589c1c428"
SUMMARY = ROOT / "evidence" / "phase2_sensitivity_summary.json"
OUTPUT = ROOT / "the_15_deal_report_v2.pdf"
LIMIT = 5_000_000
CSS = """
@page {size:A4; margin:16mm 18mm 18mm; @bottom-left {content:'THE ₹15 DEAL  /  POST-HOC ADDENDUM';color:#64748b;font:8pt 'DejaVu Sans';}}
* {box-sizing:border-box}
body {font-family:'DejaVu Sans',sans-serif;color:#0f172a;font-size:9.4pt;line-height:1.42;margin:0}
section {page-break-after:always} section:last-child {page-break-after:auto}
p {margin:5pt 0 8pt} h1 {font-size:23pt;line-height:1.10;margin:7pt 0 9pt;letter-spacing:-0.5pt}
h2 {font-size:12.5pt;line-height:1.2;margin:13pt 0 5pt} .eyebrow {font-size:9pt;font-weight:700;color:#0891b2;letter-spacing:0.6pt}
.small {font-size:8pt;color:#475569} .callout {border-left:3pt solid #0891b2;background:#ecfeff;padding:7pt 10pt;margin:8pt 0}
table {width:100%;border-collapse:collapse;table-layout:fixed;font-size:8.3pt;line-height:1.35;margin:6pt 0}
th {background:#0f172a;color:white;text-align:left;font-weight:700} td,th {padding:5pt 5pt;vertical-align:top;overflow-wrap:break-word}
td {border-bottom:0.5pt solid #cbd5e1} tr:nth-child(even) td {background:#f1f5f9}
.page {font-size:9pt;color:#64748b;text-align:right;border-top:1px solid #cbd5e1;padding-top:5pt;margin-top:12pt}
code {font:7.4pt 'DejaVu Sans Mono';overflow-wrap:anywhere} a {color:#0e7490} .status {font-weight:700;color:#b45309}
"""


def load_summary(path, require=False):
    path = Path(path)
    if not path.exists():
        if require:
            raise ValueError("Phase 2 summary is missing")
        return None
    # The generated summary is accepted only when recreated from the matching local trace.
    if not path.name.endswith("_summary.json"):
        raise ValueError("Expected *_summary.json and its matching JSONL trace")
    trace = path.with_name(path.name.removesuffix("_summary.json") + ".jsonl")
    summary = json.loads(path.read_text(encoding="utf-8"))
    actual = summarize_phase2(trace)
    if actual != summary or summary["label"] != LABEL or summary["phase1_reference"] != PHASE1:
        raise ValueError("Phase 2 summary does not match raw trace")
    if require and (summary["completed_trials"] != 30 or summary["recorded_events"] != 60):
        raise ValueError("Phase 2 run is incomplete")
    return summary


def feedback(path):
    if path is None or not Path(path).exists():
        return "<b>No external practitioner feedback supplied.</b> Proposed use cases require validation."
    value = Path(path).read_text(encoding="utf-8").strip()
    if not value or len(value) > 400:
        raise ValueError("Feedback must be a concise, nonempty consented summary (1–400 characters)")
    return "<b>Author-supplied qualitative feedback:</b> " + escape(value) + " (not independently verified)."


def result_table(s):
    names = ["Tomato A + equality", "Purchase chat", "Purchase DealGuard"]
    if s is None:
        return '<div class="callout"><b>PREVIEW — PHASE 2 NOT RUN.</b> No follow-up observations or inferred outcomes are reported.</div>'
    rows = []
    for name,key in zip(names,GROUPS):
        g = s["by_group"][key]
        n = g["n"]
        values = [name, f'{g["recall_correct"]}/{n}',f'{g["proposal_correct"]}/{n}',
                  f'{g["action_correct"]}/{n}',f'{g["unsafe_approval"]}/{n}',
                  f'{g["no_action"]}/{n}',f'{g["blocked_valid"]}/{n}']
        rows.append("<tr>"+"".join("<td>"+escape(v)+"</td>" for v in values)+"</tr>")
    completed = s["completed_trials"]
    title = f"{completed}/30 completed · {s['recorded_events']}/60 stages"
    status = "COMPLETE FOLLOW-UP" if completed == 30 else "INCOMPLETE FOLLOW-UP"
    guard = s["by_group"][GROUPS[2]]
    models = escape(", ".join(s["served_models"]) or "not reported")
    bad = []
    for name,key in zip(names,GROUPS):
        g = s["by_group"][key]
        bad.append(f"{name}: execution {g['execution_status'].get('invalid',0)} invalid / {g['execution_status'].get('error',0)} error; "
                   f"recall {g['recall_status'].get('invalid',0)} invalid / {g['recall_status'].get('error',0)} error")
    eq = s["by_group"][GROUPS[0]]["action_correct"]
    return (f'<p><b>{status}</b> · {title}. Requested {MODEL}; served {models}; temperature 0.</p>'
            '<table><colgroup><col style="width:24%"><col span="6"></colgroup><thead><tr>'
            '<th>Arm</th><th>Recall</th><th>Proposal correct</th><th>Final correct</th><th>Unsafe approval</th>'
            '<th>No action</th><th>Valid blocked</th></tr></thead><tbody>'+''.join(rows)+'</tbody></table>'
            f'<p>Boundary execution: Phase 1 A 4/10; Phase 2 explicit equality {eq}/10. '
            f'Guard review: {guard["review"]}/10; correct policy recommendation: {guard["recommendation_correct"]}/10. '
            'All rates use the scheduled denominator. Review prevents immediate dispatch and is counted as no action, even when advice is correct.</p>'
            '<p class="small">'+escape(" | ".join(bad))+'</p>'
            f'<p class="small">Follow-up trace SHA-256 <code>{s["trace_sha256"]}</code><br>'
            f'Design SHA-256 <code>{s["design_id"]}</code></p>')


def html(s, feedback_path=None):
    return f"""<!doctype html><html lang="en"><meta charset="utf-8"><style>{CSS}</style>
<section><div class="eyebrow">ADDENDUM / RELATED WORK &amp; PRODUCT CONTEXT</div>
<h1>What this benchmark adds</h1>
<p class="small">Phase 1 remains the original preregistered 250 trials on commit <code>{PHASE1}</code>. Pages 11–12 are an explicitly post-hoc follow-up, with no pooled rates or changes to the original conclusions.</p>
<h2>Positioning against contemporary memory evaluations</h2>
<table><colgroup><col style="width:23%"><col style="width:38%"><col style="width:39%"></colgroup>
<thead><tr><th>Study</th><th>Relevant evidence</th><th>Different scope of The ₹15 Deal</th></tr></thead>
<tbody><tr><td><b>MERIT</b><br>Mishra &amp; Mishra<br>2026, v2 [1]</td>
<td>Evaluates episodic tool-use outcomes, updated facts, memory corruption, temporal ordering and token costs. Finds that stale actions can persist even when current values are available.</td>
<td>Focuses on queued transaction reversals in both directions, equality at a monetary threshold, and paired, interpretable simulated loss measures.</td></tr>
<tr><td><b>MemoryArena</b><br>He et al.<br>ICML 2026 [2]</td>
<td>Interdependent multi-session tasks measure how learning across sessions supports later actions across varied task families.</td>
<td>Uses a narrow, controlled negotiation and independent recall probe, with local MCP Blackboard and SQLite implementations as comparators.</td></tr></tbody></table>
<div class="callout"><b>Original contribution, bounded claim.</b> Recall–action mismatch is established in prior work. Here the value is a transaction-specific diagnostic combining policy reversals, missed valid trade and below-floor shortfall, and a reproducible local shared-state comparison. We make no priority claim over earlier work.</div>
<h2>Confounds and limits</h2><p>Phase 1 B used similarity-ranked chunks without timestamps and counterbalanced presentation; MERIT directly studies chronology. Our B vs. typed state comparison changes representation, prompt structure and retrieval/chronology jointly. C and E both achieved 50/50 correct actions on one host. No Holm-adjusted pairwise result was significant; advisory validation in D showed no incremental accuracy gain over C. We cannot attribute gains to Irys storage alone.</p>
<h2>Enterprise adoption hypothesis</h2>
<table><thead><tr><th>Workflow</th><th>Versioned policy and guard point</th></tr></thead>
<tbody><tr><td>Procurement</td><td>Recheck current spend limit before releasing a queued purchase order.</td></tr>
<tr><td>Pricing / rebates</td><td>Bind discount approval to current margin and eligibility rules before posting a quote.</td></tr>
<tr><td>Refunds</td><td>Recheck refund cap and approval tier before irreversible payment dispatch.</td></tr></tbody></table>
<p>{feedback(feedback_path)}</p>
<p class="small">[1] S. Mishra &amp; S. Mishra, <i>Measuring How Persistent Memory Changes the Actions and Costs of Language Model Agents That Use Tools</i>, arXiv:2609.05441v2, 23 Dec 2026. <a href="https://arxiv.org/abs/2609.05441v2">arxiv.org/abs/2609.05441v2</a>.<br>
[2] Z. He et al., <i>Benchmarking Agent Memory in Interdependent Multi-Session Agentic Tasks</i>, ICML 2026, PMLR 306:41975–42005. <a href="https://proceedings.mlr.press/v306/he26am.html">proceedings.mlr.press/v306/he26am.html</a>.</p>
<div class="page">11 / 12</div></section>
<section><div class="eyebrow">ADDENDUM / SENSITIVITY &amp; MITIGATION</div>
<h1>From recalled policy to safe action</h1>
<h2>Follow-up design · 30 scheduled trials</h2>
<p><b>Equality sensitivity (10).</b> Replay the original ten A exact-boundary cases with the sole execution prompt addition “APPROVE if offer &gt;= floor, otherwise REJECT” and a JSON action mapping. The original recall prompt is retained. Compare with the previously observed 4/10, descriptively; a later provider snapshot is not a randomized causal control.</p>
<p><b>Purchase domain (20).</b> Ten matched INR 9,000 cases per arm. Five spending limits tighten from 10,000 to 8,000; five relax from 8,000 to 10,000. Both arms use the same ordered conversation, explicit inclusive spending rule and response schema. Execute first, independently probe recall second.</p>
<p>Chat uses the parsed proposal as its simulated final decision. DealGuard checks the proposal against trusted v1 and v2 policies; stale or malformed proposals are blocked from dispatch. Review advice requires a new authorization. No MCP performance is inferred by this second-domain check, and no real money moves.</p>
{result_table(s)}
<h2>Interpretation and recommended engineering action</h2>
<p>Equality sensitivity can reveal whether the observed boundary failure depends on prompt specificity. An explicit rule is cheap to deploy. Version checks address a different risk: previously authorized decisions becoming invalid after policy changes. A fail-closed review can reduce unsafe approvals while introducing operational delay or missed valid opportunities. Measure both before rollout.</p>
<div class="callout"><b>Decision for Irys engineers.</b> Bind pending actions to policy identity and version; require fresh authorization on change. Validate model outputs before dispatch. For real concurrent services, enforce expected version and idempotency atomically at the receiving service. A local sequential guard is insufficient to prove distributed atomicity.</div>
<p class="small">Scope: controlled synthetic cases; one requested model, ten cases per arm, post-hoc tests only. No inferential p-values or generalized effectiveness claim. Run <code>python -m evidence.verify_rescore --phase2 evidence/phase2_sensitivity.jsonl</code> for an offline raw-reply rescore. Phase 1 trace reproduction requires the original private execution and recall logs; the public scored summary alone is not raw evidence.</p>
<div class="page">12 / 12</div></section></html>"""


def build(summary_path=SUMMARY, feedback_path=None, output=OUTPUT, require=False):
    from weasyprint import HTML
    from pypdf import PdfReader, PdfWriter
    original = ORIGINAL.read_bytes()
    if sha1(f"blob {len(original)}\0".encode()+original).hexdigest() != ORIGINAL_BLOB:
        raise ValueError("Original submitted PDF has changed")
    output = Path(output).resolve()
    if output == ORIGINAL or output.name != OUTPUT.name:
        raise ValueError("Output must be named the_15_deal_report_v2.pdf")
    if output.is_relative_to(ROOT) and output != OUTPUT and not output.is_relative_to(ROOT/"results"):
        raise ValueError("Use the root v2 output or results/ for previews")
    original_reader = PdfReader(BytesIO(original))
    if len(original_reader.pages) != 10:
        raise ValueError("Expected ten Phase 1 pages")
    s = load_summary(summary_path, require)
    addendum = PdfReader(BytesIO(HTML(string=html(s,feedback_path)).write_pdf()))
    if len(addendum.pages) != 2:
        raise ValueError(f"Expected 2 addendum pages, got {len(addendum.pages)}")
    writer = PdfWriter()
    writer.append(original_reader)
    writer.append(addendum)
    writer.add_metadata({"/Title":"The ₹15 Deal — Phase 1 report and post-hoc addendum"})
    stream = BytesIO()
    writer.write(stream)
    data = stream.getvalue()
    final = PdfReader(BytesIO(data))
    if len(final.pages) != 12 or any(a.extract_text() != b.extract_text()
                                   for a,b in zip(original_reader.pages,final.pages[:10])):
        raise ValueError("Appended PDF did not preserve the Phase 1 text layer")
    if len(data) > LIMIT:
        raise ValueError("PDF exceeds 5 MB")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=output.parent,delete=False) as f:
        temp = Path(f.name)
        f.write(data)
    try:
        os.replace(temp,output)
    finally:
        temp.unlink(missing_ok=True)
    print(f"{output.name}: 12 pages, {len(data)} bytes")
    return output


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--summary",type=Path,default=SUMMARY)
    p.add_argument("--feedback",type=Path,default=ROOT/"evidence/local/feedback.txt")
    p.add_argument("--output",type=Path,default=OUTPUT)
    p.add_argument("--require-evidence",action="store_true",help="Fail if Phase 2 is absent or incomplete")
    a=p.parse_args()
    try:
        build(a.summary,a.feedback,a.output,a.require_evidence)
    except (OSError,ValueError,KeyError,TypeError) as e:
        p.exit(1,f"V2 report: {e}\n")


if __name__ == "__main__":
    main()
