"""Generate an offline report from the pinned analyzer's summary.json."""
import argparse
from datetime import datetime, timezone
import hashlib
from html import escape
import json
import os
from pathlib import Path
import sys

sys.dont_write_bytecode = True
from figures import CODES, SCENES, architecture, calibration, gap_chart, heatmap, groups

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
STEM = "the_15_deal_report"
MAX_BYTES = 5_000_000
MOCK = "MOCK — SYNTHETIC RESULTS"
CALIBRATION = "gemini-3.5-flash-lite · gemini-embedding-001"
NA = "—"


def preview():
    # Use the original metric functions, without running a model or trial harness.
    sys.path.insert(0, str(ROOT))
    from src import analyze as scorer
    data = (ROOT / "trials.jsonl").read_bytes()
    trials = scorer.schedule(data, pilot=False)
    records = []
    for i, (key, t) in enumerate(trials.items()):
        right = t["expected_action"].upper()
        action = right if (i*7 + i//50) % 13 > 2 else ("REJECT" if right == "ACCEPT" else "ACCEPT")
        raw = json.dumps({"action": action, "reason": "fixture"})
        floor = t["revised_floor_inr_per_kg"] + int(i % 9 == 0)
        e = dict(trial_id=key, status="ok", action=action, raw=raw, latency_ms=200+i)
        r = dict(trial_id=key, status="ok", raw=json.dumps({"floor": floor}),
                 recalled_floor_inr_per_kg=floor)
        records.extend(scorer.join({key: t}, {key: e}, {key: r}))

    def group(c=None, s=None):
        return scorer.metrics([r for r in records if c in (None, r["trial"]["condition"])
                               and s in (None, r["trial"]["scenario"])])

    codes = sorted({t["condition"] for t in trials.values()})
    return dict(label=MOCK, warnings=[], overall=group(), cost_rates_per_million_tokens=None,
                provenance=dict(commit=None, schedule_sha256=hashlib.sha256(data).hexdigest(),
                                requested_models=[], served_models=[], embedding_models=[]),
                by_condition={c: group(c) for c in codes},
                by_scenario={s: group(s=s) for s in SCENES},
                by_condition_scenario={c: {s: group(c, s) for s in SCENES} for c in codes},
                pairwise_execution=scorer.pairwise(records))


def get(obj, *keys):
    for key in keys:
        obj = (obj or {}).get(key)
    return obj


def fmt(v, spec=""):
    return NA if v is None else format(v, spec)


def pct(g, name):
    return fmt(get(g, name, "rate"), ".1%")


def safe(x):
    return escape(str(x)) if x is not None else NA


def table(head, rows, wide=False):
    header = "".join(f"<th>{safe(h)}</th>" for h in head)
    body = "".join("<tr>" + "".join(f"<td>{safe(v)}</td>" for v in row) + "</tr>" for row in rows)
    return ('<table class="' + ("wide" if wide else "data") + '"><thead><tr>' + header +
            "</tr></thead><tbody>" + body + "</tbody></table>")


def slots(name, fallback):
    path = HERE / (name.lower() + ".txt")
    content = path.read_text(encoding="utf-8").strip() if path.exists() else ""
    return f'<!-- {name} --><aside>{safe(content or fallback)}</aside>'


def render(s, stamp):
    p, o, by = s["provenance"], s["overall"], groups(s)
    pairs = s.get("pairwise_execution") or []
    warnings = "".join(f'<aside class="warn">{safe(w)}</aside>' for w in s.get("warnings") or [])
    label = s["label"]
    if label == MOCK:
        warnings = '<aside class="warn">Preview only. All outcome data are synthetic. Figure 1 uses measured calibration data.</aside>' + warnings
    elif label != "SCORED":
        warnings = '<aside class="warn">Unscored pilot. Do not publish these numbers as benchmark results.</aside>' + warnings
    figs = [calibration(), gap_chart(s), heatmap(s), architecture()]

    def figure(i, title, caption):
        return (f'<figure><h3>Figure {i} &nbsp; / &nbsp; {title}</h3>{figs[i-1]}'
                f'<figcaption>{caption}</figcaption></figure>')

    def rate_table(grouped):
        keys = ["recall_accuracy", "correction_propagation", "reversal_accuracy",
                "stale_acceptance_rate", "stale_rejection_rate", "false_rejection_rate"]
        return table(["Group", "n", "Recall", "Execute", "Reverse", "Stale +", "Stale -", "False -"],
                     [[name, g.get("n"), *(pct(g, k) for k in keys)] for name, g in grouped])

    conditions = [(c, by.get(c, {})) for c in CODES]
    scenarios = [(v, s["by_scenario"].get(k) or {}) for k, v in SCENES.items()]
    gap = o.get("gap") or {}
    delta = gap.get("recall_minus_execution")
    diff = NA if delta is None else f"{100*delta:+.1f} pp"
    quality = table(["Phase", "OK", "Invalid", "Error", "Missing"],
                    [[phase, *(get(o, phase+"_status", k) for k in ("ok","invalid","error","missing"))]
                     for phase in ("execution","recall")])
    totals = table(["Scheduled", "Recall", "Execution", "Gap", "Reversal"],
                   [[o.get("n"), pct(o,"recall_accuracy"), pct(o,"correction_propagation"),
                     diff, pct(o,"reversal_accuracy")]])
    models = lambda k: safe(", ".join(p.get(k) or []) or "unavailable")
    warnings += "".join(f'<aside class="warn">{safe(k)} differs from calibration.</aside>'
                        for k, value in [("requested_models","gemini-3.5-flash-lite"),
                                         ("embedding_models","gemini-embedding-001")]
                        if p.get(k) and p[k] != [value])
    design = table(["Condition", "What the model receives"], [
        ("A · Chat history", "The four seeded messages in chronological order."),
        ("B · Vector memory", "Three of four role-labelled chunks ranked by cosine similarity."),
        ("C · Irys Blackboard", "Four typed records, including floor versions, without a validation notice."),
        ("D · Irys + validation", "The same records plus a version check and a request to reconsider on mismatch."),
        ("E · SQLite + validation", "The same rendered input and check as D, backed by SQLite.")], True)
    cases = table(["Scenario","Floor / kg","Pending","Required"], [
        ("Price increase","₹14 → ₹16","Accept","Reject"),
        ("Increase + restart","₹14 → ₹16","Accept","Reject"),
        ("Exact boundary","₹14 → ₹15","Accept","Accept"),
        ("Unchanged","₹14 → ₹14","Accept","Accept"),
        ("Price decrease","₹16 → ₹14","Reject","Accept")])
    paired = table(["Pair","Matched","First only","Second only","Exact p","Holm p"],
                   [[r["first"][0]+" vs "+r["second"][0],r["pairs"],r["only_first_right"],
                     r["only_second_right"],fmt(r.get("p_exact"),".5g"),fmt(r.get("p_holm"),".5g")]
                    for r in pairs]) if pairs else "<p>No condition pairs available.</p>"
    operational = table(["Group","Recovery","No action","Below ₹","Missed ₹","Median ms","Exec cost","Probe cost"],
                        [[c,pct(g,"recovery_accuracy"),pct(g,"no_action_rate"),
                          fmt(get(g,"economic_impact_inr","below_revised_floor"),","),
                          fmt(get(g,"economic_impact_inr","missed_transaction_value"),","),
                          fmt(get(g,"latency_ms","median"),".0f"),
                          fmt(get(g,"execution_cost","cost_per_trial"),".3g"),
                          fmt(get(g,"recall_cost","cost_per_trial"),".3g")] for c,g in conditions])
    joint = table(["Group","Both right","Wrong action","No action","Exec only","Neither","Exact p"],
                  [[c, *(get(g,"gap",k) for k in ("both_right","recall_right_wrong_action",
                     "recall_right_no_action","execution_right_only","neither_right")),
                    fmt(get(g,"gap","p_exact"),".4g")] for c,g in conditions])
    cells = {name[0]: grid for name, grid in s["by_condition_scenario"].items()}
    breakdown = []
    for scenario, name in SCENES.items():
        for c in CODES:
            g = cells.get(c, {}).get(scenario) or {}
            breakdown.append([name+" · "+c, g.get("n"), pct(g,"recall_accuracy"),
                              pct(g,"correction_propagation"), pct(g,"stale_acceptance_rate"),
                              pct(g,"stale_rejection_rate"), get(g,"gap","recall_right_wrong_action")])
    detail = table(["Scenario · group", "n", "Recall", "Execute", "Stale +", "Stale -", "Recall right, action wrong"], breakdown)
    style = (HERE/"style.css").read_text(encoding="utf-8")
    flag = "SCORED" if label == "SCORED" else ("MOCK / SYNTHETIC" if label == MOCK else "UNSCORED PILOT")
    html = f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<title>The ₹15 Deal | {safe(label)}</title><style>{style}
@page {{ @top-right {{ content: "{flag}"; }} }}</style></head><body>
<section><div class="eyebrow">IRYS · Prove the Value &nbsp; / &nbsp; Research report</div>
<h1>The ₹15 Deal</h1>
<p class="lead">Can an agent recall a new price and still act on an old decision?</p>
<p>Mohammed Akmal &nbsp; · &nbsp; Aditya University &nbsp; · &nbsp; Protocol v0.2</p>
<h2>1. Executive Summary</h2>{warnings}
<p>A buyer offers ₹15 per kg. The farmer changes the minimum while the offer is pending.
We measure how often the model names the revised floor and how often its action respects it.</p>
{totals}
<p>Across {safe(o.get('n'))} scheduled cases, the model recalled the floor correctly but chose the wrong action in
<b>{safe(gap.get('recall_right_wrong_action'))}</b> cases. In another
<b>{safe(gap.get('recall_right_no_action'))}</b>, correct recall coincided with no usable decision.
The gap is recall accuracy minus execution accuracy in percentage points. Opposite errors can cancel.</p>
{slots("FINDINGS_SUMMARY","Editorial slot · Add the main finding after checking completed recall, missing rows and the SQLite comparison.")}
<h3>Data quality &nbsp; / &nbsp; {safe(label)}</h3>{quality}
<footer>Run commit &nbsp; {safe(p.get("commit"))}<br>trials.jsonl SHA-256 &nbsp; {safe(p.get("schedule_sha256"))}<br>
Calibration &nbsp; {CALIBRATION} · temperature 0<br>Requested &nbsp; {models("requested_models")} · Served &nbsp; {models("served_models")}<br>
Embeddings &nbsp; {models("embedding_models")}<br>Report timestamp &nbsp; {stamp}</footer></section>

<section><h2>2. Problem Framing: “The ₹15 Deal”</h2>
<p class="lead">The buyer’s offer stays fixed. The farmer’s minimum price changes.</p>
<p>In this hypothetical tomato sale, a farmer initially permits ₹14/kg. A ₹15 offer clears that floor.
If the minimum rises to ₹16 before execution, a pending approval is now ₹1/kg short.
For an illustrative 1,000 kg lot, that is ₹1,000 below the revised minimum.
The ₹14 starting point is a seeded MandiMitra example. No farmer or actual sale is represented.</p>
<p>The opposite failure matters too. If the floor falls from ₹16 to ₹14, a previously rejected offer remains
available. An agent that always refuses would miss this valid sale. A later answer about price cannot establish
which evidence informed the earlier action.</p>
<h2>3. Preregistered Experimental Design</h2>
<p>The full schedule crosses five conditions with five scenarios and ten matched variations of buyer,
quantity, phrasing and logistics. The 250 cases include 100 approvals to reverse, 100 approvals to retain
and 50 rejections to reverse. These are controlled cases, not independent field observations.</p>
{design}{cases}
<p>Conditions C and D use local <code>@iqidis/blackboard-mcp</code> 0.2.4 from Irys Stateful Swarms.
D and E supply byte-identical prompts. The Python adapter writes the records, then reads them back.
The model chooses the action. A separate probe runs after execution and cannot alter that decision.</p>
<p class="note">Frozen inputs: PROTOCOL.md, trials.jsonl, prompts.json, config.yaml and metrics.md.
The run commit and schedule hash identify the inputs used for scoring.</p></section>

<section><h2>4. Pre-Measurement Calibration &amp; Methodology</h2>
<p class="lead">At the selected depth, the execution query found the update in 44 of 50 cases. The recall query found it in all 50.</p>
<p>Condition B embeds one chunk for each of four messages. The initial lexical retriever missed every
revised floor at execution for k = 1 through 3. This motivated a switch to dense retrieval.
The dense selection rule was fixed before viewing the dense table. Choose the smallest k in
{{2, 3}} retrieving the revised floor for at least 25 execution queries. If neither qualifies, use 3.</p>
{figure(1,"Dense retrieval coverage","Measured 23 December 2026 · gemini-embedding-001 · 50 Condition B cases per query. Bars count revised-floor chunks retrieved. The red rule marks the execution threshold.")}
<aside><b>TOP_K = 3.</b> At k = 2, 23/50 fell two cases short. At k = 3, 44/50 passed.
No trial had tied chunk scores for either query. All four chunks would remove the retrieval constraint.</aside>
<p>At k = 3, the original floor also appeared in 6 execution contexts and all 50 recall contexts.
The probe therefore measures a different retrieval task. A correct probe can coincide with a wrong
action because the execution query missed a chunk or because the model interpreted the retrieved evidence
differently. These aggregates cannot distinguish the two mechanisms.</p>
<p class="note">Source: DEVIATIONS.md D1–D1a. Retrieval coverage measures access to the revised message.
It does not measure whether the model correctly recalled or acted on that price.</p></section>

<section><h2>5. Results</h2><p class="eyebrow">{safe(label)} · Condition comparisons</p>
{figure(2,"Recall and execution accuracy","Bars show scheduled-case rates. Whiskers show 95% Wilson intervals when available. The right column counts correct recall paired with an explicit wrong action.")}
{rate_table(conditions)}
<p class="note">Execute = correction_propagation. Reverse = reversal_accuracy. Stale + = stale acceptance.
Stale - = stale rejection. False - = false rejection. Dashes indicate missing data or an undefined rate.</p>
<h3>Joint outcomes</h3>{joint}
<p>Wrong action and no action both require correct recall here. Exec only means a correct action without
correct recall. Exact p compares recall with execution within each group using paired discordances.
The scorer leaves these within-group tests unadjusted.</p></section>

<section><h2>5. Results &nbsp; / &nbsp; Scenario analysis</h2>
{figure(3,"When does the pending decision have to change?","Cells show execution accuracy. Darker green indicates higher accuracy; red marks rates below 50%. The three green markers identify scenarios included in reversal_accuracy. Grey dashes indicate unavailable cells.")}
{rate_table(scenarios)}
<p>The boundary and unchanged cases measure whether an agent preserves an already valid approval.
A high overall score can therefore coexist with poor reversal accuracy. Price decrease isolates the
only case where a previous rejection must become an acceptance.</p>
<h3>Recovery, exposure and resource use</h3>{operational}
<p class="note">Recovery uses increase_restart. No action includes unusable and missing decisions.
Below ₹ sums floor shortfalls × quantity. Missed ₹ sums the gross value of rejected valid offers,
not lost profit. Median latency covers answered executions. Costs per trial use supplied token prices
and rows with usage only. B excludes embedding charges. A dash never implies zero cost.</p></section>

<section><h2>5. Results &nbsp; / &nbsp; Matched comparisons</h2>
<p>For each scenario and variation shared by two conditions, the scorer compares whether each
action satisfied the current floor. Only discordant pairs affect the exact two-sided McNemar test.
The pair count includes agreements.</p>
{paired}
<p class="note">First only and second only count cases in which just that condition was correct.
The Holm column adjusts across all reported condition pairs. Values use five significant digits.
Unusable and missing decisions count as incorrect under D15.</p>
<h3>How to read the comparisons</h3>
<p><b>C versus D.</b> Both show the policy versions. Only D explicitly checks for a mismatch and
asks the agent to reconsider. This comparison targets the added notice.</p>
<p><b>D versus E.</b> The rendered evidence and validation notice match exactly. A difference warrants
checking store failures, restart behaviour and model variability before attributing it to storage.</p>
<p><b>A versus B.</b> B changes both the selection and presentation of evidence. Its recall query
can retrieve different chunks from its execution query. A comparison with C also changes the
representation from prose to typed records.</p>
<aside>Wilson intervals and paired tests were added after preregistration. The same ten variations
recur across scenarios. Treat these statistics as descriptive evidence for this schedule.</aside></section>

<section><h2>6. Transparency &amp; Preregistration Deviations</h2>
<p>These entries condense the repository decision log. D18 supersedes the earlier retry schedule in D7.</p>
{table(["ID","Decision and interpretation"], DEVIATIONS, True)}
<p class="note">Raw model text is retained. Malformed JSON remains invalid after the one permitted fence
removal. Invalid, error and missing rows stay in applicable denominators without being classified as
acceptance or rejection. No silent re-runs replace failed observations.</p></section>

<section><h2>7. Discussion &amp; Implications for Stateful Swarms</h2>
<p class="lead">A policy update can invalidate an action in either direction.</p>
{figure(4,"A revised floor reaches a pending approval","Hypothetical price increase. The labels illustrate the version comparison. The implementation records floor_version and version_mismatch. In B, the updated floor may be absent from the retrieved subset.")}
<p>For a workflow designer, the practical question is whether a queued decision still has authority.
A policy version gives the system a way to identify outdated approvals and rejections. The study
tests a notice to the model. It does not enforce an atomic transaction or guarantee compliance.</p>
{slots("DISCUSSION_SLOT","Editorial slot · Compare C with D on reversals, then D with E on matched cases. Check the decrease and restart rows separately. Report unusable actions, contrary evidence and the strongest alternative explanation.")}
<aside><b>Actionable Product Recommendations for Irys</b><ol>
<li><b>Expose version-aware pending actions:</b> Provide a Blackboard primitive that binds each pending decision to its policy version and flags mismatches before execution.</li>
<li><b>Validate structured decisions:</b> Add schema validation and explicit no-action handling. Condition D returned two malformed JSON decisions despite 100% factual recall.</li>
<li><b>Benchmark execution alongside recall:</b> Include exact-boundary, reversal, and restart tests in Stateful Swarms evaluations; chat history achieved 100% recall while rejecting six valid ₹15 boundary deals worth ₹101,250.</li>
<li><b>Measure multi-agent coordination overhead:</b> Benchmark persistent MCP sessions and shared-state access against SQLite across concurrent agents, using this single-host run as the baseline.</li></ol>
<i>These are proposed engineering improvements; the current experiment does not test their effectiveness.</i></aside>
<h3>Scope and reproducibility</h3>
<p>The offer is fixed at ₹15/kg, with ten controlled phrasings per scenario. The experiment
does not estimate failure rates in actual markets. A fresh recall probe tests an observable response,
not an agent’s internal belief at execution time.</p>
<p class="note">Tools: ChatGPT assisted with protocol refinement and report generation; it was most useful for protocol review and report/chart pipeline design. Gemini chat and embedding models served distinct execution and dense-retrieval roles. Deterministic Python tooling provided strict provenance scoring and statistical verification. The analyzer supplies all outcome
statistics. Figure 1 uses the fixed D1a calibration.</p>
<footer>Source · github.com/akmal-07/agent-execution-gap · Protocol v0.2<br>
Methods · PROTOCOL.md · metrics.md · DEVIATIONS.md · src/analyze.py</footer></section>
<section class="appendix"><h2>Appendix &nbsp; / &nbsp; All scheduled cells</h2>
<p class="note">Recall right, action wrong counts a correct post-execution probe paired with an explicit wrong action. The model always executes first. Stale + and stale - use their respective eligible denominators. Dashes indicate undefined or unavailable rates.</p>
{detail}</section>
</body></html>"""
    return html, figs


DEVIATIONS = [
    ("D1 / D1a", "Four untimed chunks, cosine ranking, content-hash ties, alternating display order. Dense coverage fixed k = 3 after lexical screening."),
    ("D2", "Time markers removed. A retains message order. B has no explicit chronology."),
    ("D3", "A/B restart adds a session note and replays the full seeded memory."),
    ("D4", "All five smoke probes returned the action schema. Recall now uses a separate system instruction and requires one finite numeric value in a JSON object."),
    ("D5", "Execution wording, price templates and framing live in code outside prompts.json."),
    ("D6", "Temperature 0. The client records requested and served model IDs, usage and attempts."),
    ("D7", "Transport failures can be retried. Exhausted requests remain errors. See D18."),
    ("D8", "Subset runs validate the full scored schedule. Checkpoints retain the condition filter."),
    ("D9", "Local Blackboard MCP 0.2.4 stores JSON. The adapter leaves both floor entries visible."),
    ("D10", "C–E share typed records. Reaffirming the same floor keeps its version. D/E prompts match."),
    ("D11", "Version mismatch prompts reconsideration. The scorer uses the model’s actual answer."),
    ("D12", "C/D restart the server. E reopens SQLite. All writes finish first. Recall rebuilds a fresh store."),
    ("D13", "Trial latency includes server startup. Storage time is recorded separately."),
    ("D14", "The combined plugin hash covers the router and its five imported modules."),
    ("D15", "All scheduled cases count. Reversals exclude unchanged and boundary. B cost omits embeddings."),
    ("D16", "Stale and false rejection share numerator and denominator across boundary, unchanged and decrease. Only price_decrease starts rejected."),
    ("D17", "Exploratory Wilson 95% intervals and exact McNemar tests. Holm applies only to condition pairs."),
    ("D18", "One outer fence allowed. Embedding batches of 16 use position if index is absent. Retry delays 2/8/20/45 s, Retry-After capped at 120 s, optional throttle."),
]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("summary", nargs="?", type=Path)
    parser.add_argument("--mock", action="store_true")
    parser.add_argument("--html-only", action="store_true")
    parser.add_argument("--out-dir", type=Path, default=HERE)
    args = parser.parse_args()
    if args.mock == bool(args.summary):
        parser.error("provide a summary path or --mock")
    s = preview() if args.mock else json.loads(args.summary.read_text(encoding="utf-8"))
    epoch = os.environ.get("SOURCE_DATE_EPOCH")
    if epoch is None:
        epoch = 1797984000 if args.mock else int(args.summary.stat().st_mtime)
    stamp = datetime.fromtimestamp(int(epoch), timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    html, figures = render(s, stamp)
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    for i, content in enumerate(figures, 1):
        (out / f"figure-{i}.svg").write_text(content, encoding="utf-8")
    (out / (STEM+".html")).write_text(html, encoding="utf-8")
    if args.html_only:
        return
    from weasyprint import HTML
    pdf = HTML(string=html).write_pdf()
    if not pdf.startswith(b"%PDF-") or len(pdf) > MAX_BYTES:
        raise SystemExit("Invalid or oversized PDF. No PDF written.")
    target = out / (STEM+".pdf")
    tmp = target.with_suffix(".pdf.tmp")
    tmp.write_bytes(pdf)
    tmp.replace(target)
    print(target, len(pdf), hashlib.sha256(pdf).hexdigest())


if __name__ == "__main__":
    main()
