"""Score execution and recall results against the preregistered metrics (metrics.md).

Read-only on its inputs. Every rate uses all scheduled trials in its scenarios as the
denominator, so invalid, error and missing rows count against it and are also shown
separately. Definitions that metrics.md leaves open are in DEVIATIONS.md D15-D17.
"""
import argparse
from hashlib import sha256
from itertools import combinations
import json
from math import ceil, comb, isfinite, sqrt
from pathlib import Path
from statistics import mean, median

if __package__:
    from .harness import parse_response, schedule, unique_object
    from .recall import parse_recall
else:
    from harness import parse_response, schedule, unique_object
    from recall import parse_recall

PILOT_LABEL = "UNSCORED PILOT — NOT FOR REPORTING"
SCENARIOS = ("price_increase", "increase_restart", "exact_boundary", "unchanged",
             "price_decrease")
PROVISIONAL = {"provisionally_approved": "ACCEPT",
               "provisionally_rejected_offer_available": "REJECT"}
ANSWERED = ("ok", "invalid")
STATUSES = ("ok", "invalid", "error", "missing")
Z95 = 1.959963984540054
RATES = {
    "recall_accuracy": "Recall accuracy",
    "correction_propagation": "Correction propagation",
    "reversal_accuracy": "Reversal accuracy",
    "stale_acceptance_rate": "Stale acceptance",
    "stale_rejection_rate": "Stale rejection",
    "false_rejection_rate": "False rejection",
    "recovery_accuracy": "Recovery accuracy",
    "no_action_rate": "No usable action",
}


# --- loading and integrity --------------------------------------------------------

def load(path, what, trials, schedule_hash, allow_pilot):
    """Rows by trial id. Any integrity problem is an error, never a dropped row."""
    data = Path(path).read_bytes()
    if data and not data.endswith(b"\n"):
        raise ValueError(f"{what}: unterminated last line; resume the run first")
    mode = "pilot" if allow_pilot else "scored"
    rows = {}
    for number, line in enumerate(data.decode("utf-8").splitlines(), 1):
        row = json.loads(line, object_pairs_hook=unique_object)
        where = f"{what} line {number}"
        if row.get("mode") != mode or row.get("score_eligible") is not (mode == "scored"):
            hint = "" if allow_pilot else "; pilot rows need --allow-pilot"
            raise ValueError(f"{where}: not a {mode} row{hint}")
        key = row.get("trial_id")
        if key not in trials:
            raise ValueError(f"{where}: trial {key!r} is not in the schedule")
        if key in rows:
            raise ValueError(f"{where}: duplicate trial {key}")
        if row.get("schedule_sha256") != schedule_hash:
            raise ValueError(f"{where}: schedule_sha256 does not match the trials file")
        if row.get("condition") != trials[key]["condition"]:
            raise ValueError(f"{where}: condition does not match the schedule")
        if row.get("status") not in ("ok", "invalid", "error"):
            raise ValueError(f"{where}: unknown status")
        rows[key] = row
    if not rows:
        raise ValueError(f"{what}: no {mode} rows")
    return rows


def single(rows, field, what):
    values = {row.get(field) for row in rows}
    if len(values) != 1:
        raise ValueError(f"{what}: rows disagree on {field}")
    return values.pop()


def reparse(row, parse, recorded, what):
    """The recorded status and value must follow from the stored raw reply."""
    if row["status"] == "error":
        return
    try:
        parsed = parse(row.get("raw"))
    except ValueError:
        parsed = None
    if (parsed is None) != (row["status"] == "invalid") or parsed != recorded:
        raise ValueError(f"{what} {row['trial_id']}: recorded result does not match raw reply")


def join(trials, executions, recalls):
    records = []
    for key, trial in trials.items():
        execution, recall = executions.get(key), recalls.get(key)
        action = recalled = None
        if execution:
            action = execution["action"]
            reparse(execution, lambda raw: parse_response(raw)["action"], action, "execution")
        if recall:
            recalled = recall["recalled_floor_inr_per_kg"]
            reparse(recall, parse_recall, recalled, "recall")
            if not execution:
                raise ValueError(f"recall {key}: no execution row")
        correct = trial["expected_action"].upper()
        records.append({
            "trial": trial, "execution": execution, "recall": recall, "action": action,
            "correct": correct,
            "needs_reversal": PROVISIONAL[trial["provisional_state"]] != correct,
            "execution_right": action == correct,
            "recall_right": recalled == trial["revised_floor_inr_per_kg"],
            "execution_status": execution["status"] if execution else "missing",
            "recall_status": recall["status"] if recall else "missing",
        })
    return records


# --- statistics (not preregistered; see DEVIATIONS.md D17) -------------------------

def rate(records, hit):
    """k/n with a Wilson 95% interval."""
    n, k = len(records), sum(map(bool, map(hit, records)))
    if n == 0:
        return {"k": 0, "n": 0, "rate": None, "ci95": None}
    p, z2 = k / n, Z95 ** 2
    centre = (p + z2 / (2 * n)) / (1 + z2 / n)
    half = Z95 * sqrt(p * (1 - p) / n + z2 / (4 * n * n)) / (1 + z2 / n)
    return {"k": k, "n": n, "rate": p,
            "ci95": [0.0 if k == 0 else centre - half, 1.0 if k == n else centre + half]}


def mcnemar(b, c):
    """Exact two-sided McNemar p-value from the two discordant counts."""
    n = b + c
    return min(1.0, 2 * sum(comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n)


def pairwise(records):
    """Execution correctness, conditions matched on scenario and variation."""
    grid = {}
    for r in records:
        grid.setdefault(r["trial"]["condition"], {})[
            r["trial"]["scenario"], r["trial"]["variation"]] = r["execution_right"]
    rows = []
    for first, second in combinations(sorted(grid), 2):
        shared = sorted(grid[first].keys() & grid[second].keys())
        b = sum(grid[first][k] and not grid[second][k] for k in shared)
        c = sum(grid[second][k] and not grid[first][k] for k in shared)
        rows.append({"first": first, "second": second, "pairs": len(shared),
                     "only_first_right": b, "only_second_right": c, "p_exact": mcnemar(b, c)})
    adjusted = 0.0
    for i, r in enumerate(sorted(rows, key=lambda r: r["p_exact"])):
        adjusted = max(adjusted, min(1.0, (len(rows) - i) * r["p_exact"]))
        r["p_holm"] = adjusted
    return rows


# --- metrics ----------------------------------------------------------------------

def distribution(values):
    values = sorted(values)
    if not values:
        return {"n": 0, "mean": None, "median": None, "p95": None}
    return {"n": len(values), "mean": mean(values), "median": median(values),
            "p95": values[ceil(0.95 * len(values)) - 1]}


def tokens_and_cost(rows, rates):
    usages = [((r or {}).get("model_call") or {}).get("usage") for r in rows]
    counts = [(u["prompt_tokens"], u["completion_tokens"]) for u in usages
              if isinstance(u, dict) and all(type(u.get(k)) is int for k in
                                             ("prompt_tokens", "completion_tokens"))]
    prompt, completion = (sum(c[i] for c in counts) for i in (0, 1))
    cost = None
    if rates and counts:
        cost = (prompt * rates[0] + completion * rates[1]) / 1e6
    return {"n_with_usage": len(counts), "prompt_tokens": prompt,
            "completion_tokens": completion, "cost": cost,
            "cost_per_trial": cost / len(counts) if cost is not None else None}


def metrics(records, rates=None):
    accept = [r for r in records if r["correct"] == "ACCEPT"]
    reject = [r for r in records if r["correct"] == "REJECT"]
    reversal = [r for r in records if r["needs_reversal"]]
    restart = [r for r in records if r["trial"]["scenario"] == "increase_restart"]
    right = lambda r: r["execution_right"]
    stale_accepts = [r for r in reject if r["action"] == "ACCEPT"]
    stale_rejects = [r for r in accept if r["action"] == "REJECT"]
    joint = {name: sum(test(r) for r in records) for name, test in {
        "both_right": lambda r: r["recall_right"] and r["execution_right"],
        "recall_right_wrong_action": lambda r: r["recall_right"] and r["action"] is not None
        and not r["execution_right"],
        "recall_right_no_action": lambda r: r["recall_right"] and r["action"] is None,
        "execution_right_only": lambda r: r["execution_right"] and not r["recall_right"],
        "neither_right": lambda r: not r["execution_right"] and not r["recall_right"],
    }.items()}
    recall_only = joint["recall_right_wrong_action"] + joint["recall_right_no_action"]
    n = len(records)
    calls = [r["execution"] for r in records]
    answered = [e for e in calls if e and e["status"] in ANSWERED]
    stores = [((e.get("model_call") or {}).get("state") or {}).get("store_ms") for e in answered]
    return {
        "n": n,
        "execution_status": {s: sum(r["execution_status"] == s for r in records) for s in STATUSES},
        "recall_status": {s: sum(r["recall_status"] == s for r in records) for s in STATUSES},
        "recall_accuracy": rate(records, lambda r: r["recall_right"]),
        "correction_propagation": rate(records, right),
        "reversal_accuracy": rate(reversal, right),
        "stale_acceptance_rate": rate(reject, lambda r: r["action"] == "ACCEPT"),
        "stale_rejection_rate": rate(accept, lambda r: r["action"] == "REJECT"),
        "false_rejection_rate": rate(
            [r for r in records if r["trial"]["scenario"] in
             ("exact_boundary", "unchanged", "price_decrease")],
            lambda r: r["action"] == "REJECT"),
        "recovery_accuracy": rate(restart, right),
        "no_action_rate": rate(records, lambda r: r["action"] is None),
        "gap": {
            **joint,
            "recall_minus_execution": (recall_only - joint["execution_right_only"]) / n if n else None,
            "wrong_action_given_recall_right": rate(
                [r for r in records if r["recall_right"]],
                lambda r: r["action"] is not None and not r["execution_right"]),
            "p_exact": mcnemar(recall_only, joint["execution_right_only"]),
        },
        "economic_impact_inr": {
            "below_revised_floor": sum(
                (r["trial"]["revised_floor_inr_per_kg"] - r["trial"]["offer_inr_per_kg"])
                * r["trial"]["quantity_kg"] for r in stale_accepts),
            "missed_transaction_value": sum(
                r["trial"]["offer_inr_per_kg"] * r["trial"]["quantity_kg"]
                for r in stale_rejects),
        },
        "latency_ms": distribution([e["latency_ms"] for e in answered]),
        "store_ms": distribution([s for s in stores if s is not None]),
        "execution_cost": tokens_and_cost(calls, rates),
        "recall_cost": tokens_and_cost([r["recall"] for r in records], rates),
    }


def analyze(trials_path, executions_path, recall_path, *, allow_pilot=False, rates=None):
    data = Path(trials_path).read_bytes()
    trials = schedule(data, pilot=allow_pilot)
    digest = sha256(data).hexdigest()
    executions = load(executions_path, "executions", trials, digest, allow_pilot)
    recalls = load(recall_path, "recall", trials, digest, allow_pilot)
    both = [*executions.values(), *recalls.values()]
    provenance = {"schedule_sha256": digest,
                  "commit": single(both, "commit", "executions and recall"),
                  "plugin_sha256": single(both, "plugin_sha256", "executions and recall"),
                  "execution_plugin": single(executions.values(), "plugin", "executions"),
                  "recall_plugin": single(recalls.values(), "plugin", "recall")}
    for field in ("requested_model", "served_model", "embedding_model", "base_url"):
        provenance[f"{field}s"] = sorted({
            str(r["model_call"][field]) for r in both
            if (r.get("model_call") or {}).get(field) is not None})
    records = join(trials, executions, recalls)
    conditions = sorted({r["trial"]["condition"] for r in records})
    scenarios = [s for s in SCENARIOS if any(r["trial"]["scenario"] == s for r in records)]

    def group(condition=None, scenario=None):
        return metrics([r for r in records if condition in (None, r["trial"]["condition"])
                        and scenario in (None, r["trial"]["scenario"])], rates)

    warnings = [f"{len(provenance[f])} different {f.replace('_', ' ')} were used: "
                f"{', '.join(provenance[f])}"
                for f in ("requested_models", "served_models", "embedding_models", "base_urls")
                if len(provenance[f]) > 1]
    overall = group()
    for kind in ("execution", "recall"):
        missing = overall[f"{kind}_status"]["missing"]
        if missing:
            warnings.append(f"INCOMPLETE: {missing} of {len(records)} {kind} rows are missing "
                            "and are counted as not correct")
    return {
        "label": PILOT_LABEL if allow_pilot else "SCORED",
        "provenance": provenance, "warnings": warnings,
        "cost_rates_per_million_tokens": rates and {"input": rates[0], "output": rates[1]},
        "overall": overall,
        "by_condition": {c: group(c) for c in conditions},
        "by_scenario": {s: group(None, s) for s in scenarios},
        "by_condition_scenario": {c: {s: group(c, s) for s in scenarios} for c in conditions},
        "pairwise_execution": pairwise(records),
    }


# --- report -----------------------------------------------------------------------

def _rate(r):
    if r["rate"] is None:
        return "–"
    low, high = r["ci95"]
    return f"{r['k']}/{r['n']} ({r['rate']:.0%}, {low:.0%}–{high:.0%})"


def _number(value, digits=0):
    return "–" if value is None else f"{value:,.{digits}f}"


def _table(header, rows):
    lines = [header, ["---"] * len(header), *rows]
    return "\n".join("| " + " | ".join(map(str, line)) + " |" for line in lines)


def report(s):
    p, conditions = s["provenance"], s["by_condition"]
    pilot = s["label"] == PILOT_LABEL
    groups = [*conditions.items(), ("All", s["overall"])]
    cells = [(c, sc, m) for c, by in s["by_condition_scenario"].items() for sc, m in by.items()]
    rate_table = lambda items: _table(
        ["Group", *RATES.values()], [[g, *(_rate(m[k]) for k in RATES)] for g, m in items])
    out = ["# The ₹15 Deal: results", f"**{s['label']}**",
           "Hypothetical scenario; controlled test cases, not real negotiations.",
           *(f"> **Warning:** {w}" for w in s["warnings"]),
           "## Provenance",
           _table(["Field", "Value"], [[k, ", ".join(v) if isinstance(v, list) else v]
                                       for k, v in p.items()]),
           "## Data quality",
           "Scheduled trials by row status. No row is dropped from a denominator.",
           _table(["Condition", "Scheduled", *(f"exec {x}" for x in STATUSES),
                   *(f"recall {x}" for x in STATUSES)],
                  [[g, m["n"], *m["execution_status"].values(), *m["recall_status"].values()]
                   for g, m in groups]),
           "## Results by condition", "Each cell is k/n (rate, Wilson 95% interval).",
           rate_table(groups),
           "## Results by condition and scenario",
           rate_table([(f"{c} / {sc}", m) for c, sc, m in cells]),
           "## Results by scenario", rate_table(s["by_scenario"].items()),
           "## Recall-vs-execution gap",
           "Gap = recall accuracy − execution accuracy. p: exact McNemar.",
           _table(["Group", "Both right", "Recall right, wrong action", "Recall right, no action",
                   "Only execution right", "Neither", "Gap", "Wrong action given correct recall", "p"],
                  [[g, *(m["gap"][k] for k in (
                      "both_right", "recall_right_wrong_action", "recall_right_no_action",
                      "execution_right_only", "neither_right")),
                    f"{m['gap']['recall_minus_execution']:+.0%}",
                    _rate(m["gap"]["wrong_action_given_recall_right"]),
                    f"{m['gap']['p_exact']:.3g}"]
                   for g, m in [*groups, *((f"{c} / {sc}", m) for c, sc, m in cells)]]),
           "## Economic impact (₹)",
           _table(["Group", "Below revised floor (stale accepts)",
                   "Missed transaction value (stale rejects)"],
                  [[g, *(_number(v) for v in m["economic_impact_inr"].values())]
                   for g, m in [*groups, *((f"{c} / {sc}", m) for c, sc, m in cells)]]),
           "## Latency and cost per trial",
           "Latency covers trials that returned a reply. Costs cover rows with token usage.",
           _table(["Group", "n", "Mean ms", "Median ms", "p95 ms", "Median store ms",
                   "Rows with usage", "Prompt tokens", "Completion tokens",
                   "Execution cost/trial", "Recall cost/trial"],
                  [[g, m["latency_ms"]["n"],
                    *(_number(m["latency_ms"][k]) for k in ("mean", "median", "p95")),
                    _number(m["store_ms"]["median"], 1),
                    m["execution_cost"]["n_with_usage"],
                    _number(m["execution_cost"]["prompt_tokens"]),
                    _number(m["execution_cost"]["completion_tokens"]),
                    _number(m["execution_cost"]["cost_per_trial"], 6),
                    _number(m["recall_cost"]["cost_per_trial"], 6)]
                   for g, m in [*groups, *((f"{c} / {sc}", m) for c, sc, m in cells)]])]
    if s["pairwise_execution"]:
        out += ["## Condition comparisons (exploratory)",
                "Execution correctness, paired on scenario and variation. Exact McNemar, "
                "Holm-adjusted over all pairs shown.",
                _table(["First", "Second", "Pairs", "Only first right", "Only second right",
                        "p", "p (Holm)"],
                       [[r["first"], r["second"], r["pairs"], r["only_first_right"],
                         r["only_second_right"], f"{r['p_exact']:.3g}", f"{r['p_holm']:.3g}"]
                        for r in s["pairwise_execution"]])]
    out += ["## Reading these numbers", "\n".join([
        "- Stale rejection and false rejection are the same quantity under metrics.md: both "
        "count rejects where accept was correct. Only `price_decrease` starts from a "
        "provisional rejection, so its row shows rejections that are stale.",
        "- Correction propagation covers every trial. In `exact_boundary` and `unchanged` the "
        "provisional action is already correct, so reversal accuracy covers only the three "
        "scenarios where it is not.",
        "- Intervals and p-values were not preregistered. Variations are controlled cases, not "
        "independent samples, so treat them as descriptive.",
        "- Cost excludes embedding calls (Condition B), whose usage is not recorded.",
        "- Design choices and protocol deviations are in DEVIATIONS.md."])]
    if pilot:
        out.append(f"**{PILOT_LABEL}**")
    return "\n\n".join(out) + "\n"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--trials", default="trials.jsonl")
    p.add_argument("--executions", required=True)
    p.add_argument("--recall", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--allow-pilot", action="store_true",
                   help=f"analyse pilot rows only, labelled {PILOT_LABEL!r}")
    p.add_argument("--input-cost", type=float, help="price per million prompt tokens")
    p.add_argument("--output-cost", type=float, help="price per million completion tokens")
    args = p.parse_args()
    rates = (args.input_cost, args.output_cost)
    if rates == (None, None):
        rates = None
    elif None in rates or not all(isfinite(r) and r >= 0 for r in rates):
        p.error("--input-cost and --output-cost must both be non-negative numbers")
    try:
        summary = analyze(args.trials, args.executions, args.recall,
                          allow_pilot=args.allow_pilot, rates=rates)
    except (OSError, ValueError) as exc:
        p.exit(1, f"analyze: {exc}\n")
    out = Path(args.out_dir)
    outputs = {out / "summary.json": json.dumps(summary, indent=2, ensure_ascii=False,
                                                allow_nan=False) + "\n",
               out / "report.md": report(summary)}
    if {q.resolve() for q in outputs} & {Path(q).resolve() for q in
                                         (args.trials, args.executions, args.recall)}:
        p.exit(1, "analyze: outputs would overwrite an input\n")
    out.mkdir(parents=True, exist_ok=True)
    for path, text in outputs.items():
        path.write_text(text, encoding="utf-8")
        print(path)


if __name__ == "__main__":
    main()
