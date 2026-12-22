from hashlib import sha256
import json
from pathlib import Path
import socket
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import analyze

TRIALS = ROOT / "trials.jsonl"
ROWS = [json.loads(line) for line in TRIALS.read_text(encoding="utf-8").splitlines()]
HASH = sha256(TRIALS.read_bytes()).hexdigest()
A, C = "A_chat_history", "C_irys_blackboard"
OTHER = {"ACCEPT": "REJECT", "REJECT": "ACCEPT"}
META = {"mode": "scored", "score_eligible": True, "schedule_sha256": HASH,
        "commit": "a" * 40, "plugin_sha256": "b" * 64}


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    monkeypatch.setattr(socket.socket, "connect",
                        lambda *a: pytest.fail("Tests must never open a network connection"))


def execution(trial, right=True, status="ok", **extra):
    correct = trial["expected_action"].upper()
    action = correct if right else OTHER[correct]
    raw = json.dumps({"action": action, "reason": "synthetic"}) if status == "ok" else "not json"
    return {**META, "plugin": "p:execute", "trial_id": trial["trial_id"],
            "condition": trial["condition"], "status": status,
            "action": action if status == "ok" else None,
            "raw": raw if status != "error" else None, "latency_ms": 100.0,
            "model_call": None if status == "error" else {
                "requested_model": "m", "served_model": "m-1",
                "usage": {"prompt_tokens": 200, "completion_tokens": 50}}, **extra}


def recall(trial, right=True, status="ok", **extra):
    floor = float(trial["revised_floor_inr_per_kg"] + (0 if right else 1))
    return {**META, "plugin": "p:recall", "trial_id": trial["trial_id"],
            "condition": trial["condition"], "status": status,
            "recalled_floor_inr_per_kg": floor if status == "ok" else None,
            "raw": json.dumps({"floor": floor}) if status == "ok" else
                   None if status == "error" else "?",
            "model_call": None, "latency_ms": 50.0, **extra}


def write(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return path


def run(tmp_path, executions, recalls, trials=TRIALS, **kwargs):
    return analyze.analyze(trials, write(tmp_path / "e.jsonl", executions),
                           write(tmp_path / "r.jsonl", recalls), **kwargs)


def counts(metric):
    return metric["k"], metric["n"]


# --- exact values ----------------------------------------------------------------

def test_all_right(tmp_path):
    s = run(tmp_path, map(execution, ROWS), map(recall, ROWS), rates=(1.0, 2.0))
    m = s["by_condition"][A]
    assert counts(m["recall_accuracy"]) == counts(m["correction_propagation"]) == (50, 50)
    assert counts(m["reversal_accuracy"]) == (30, 30)
    assert counts(m["stale_acceptance_rate"]) == (0, 20)
    assert counts(m["stale_rejection_rate"]) == counts(m["false_rejection_rate"]) == (0, 30)
    assert counts(m["recovery_accuracy"]) == (10, 10)
    assert m["economic_impact_inr"] == {"below_revised_floor": 0, "missed_transaction_value": 0}
    assert m["gap"]["both_right"] == 50 and m["gap"]["recall_minus_execution"] == 0
    assert m["gap"]["p_exact"] == 1.0
    assert m["latency_ms"] == {"n": 50, "mean": 100.0, "median": 100.0, "p95": 100.0}
    assert m["execution_cost"]["cost_per_trial"] == pytest.approx(300 / 1e6)
    assert m["execution_cost"]["cost"] == pytest.approx(50 * 300 / 1e6)
    assert s["overall"]["n"] == 250 and s["warnings"] == [] and s["label"] == "SCORED"
    assert counts(s["overall"]["reversal_accuracy"]) == (150, 150)


def test_all_wrong_actions_with_perfect_recall_is_the_full_gap(tmp_path):
    s = run(tmp_path, [execution(t, right=False) for t in ROWS], map(recall, ROWS))
    m = s["by_condition"][A]
    assert counts(m["stale_acceptance_rate"]) == (20, 20)
    assert counts(m["stale_rejection_rate"]) == counts(m["false_rejection_rate"]) == (30, 30)
    assert counts(m["recovery_accuracy"]) == (0, 10)
    assert m["gap"]["recall_right_wrong_action"] == 50
    assert m["gap"]["recall_minus_execution"] == 1.0
    assert counts(m["gap"]["wrong_action_given_recall_right"]) == (50, 50)
    assert m["gap"]["p_exact"] == pytest.approx(2 / 2 ** 50)
    quantity = lambda *names: sum(t["quantity_kg"] for t in ROWS
                                  if t["condition"] == A and t["scenario"] in names)
    assert m["economic_impact_inr"] == {
        "below_revised_floor": 1 * quantity("price_increase", "increase_restart"),
        "missed_transaction_value": 15 * quantity("exact_boundary", "unchanged", "price_decrease")}
    assert m["execution_cost"]["cost"] is None


def test_single_wrong_trial_lands_in_the_right_cell_only(tmp_path):
    wrong = next(t for t in ROWS if t["condition"] == C and t["scenario"] == "price_decrease")
    s = run(tmp_path, [execution(t, right=t is not wrong) for t in ROWS], map(recall, ROWS))
    cell = s["by_condition_scenario"][C]["price_decrease"]
    assert counts(cell["stale_rejection_rate"]) == (1, 10)
    assert counts(cell["stale_acceptance_rate"]) == (0, 0)
    assert cell["stale_acceptance_rate"]["rate"] is None
    assert cell["economic_impact_inr"]["missed_transaction_value"] == 15 * wrong["quantity_kg"]
    assert counts(s["by_scenario"]["price_decrease"]["correction_propagation"]) == (49, 50)
    others = [m for c, by in s["by_condition_scenario"].items() for sc, m in by.items()
              if (c, sc) != (C, "price_decrease")]
    assert len(others) == 24 and all(m["correction_propagation"]["rate"] == 1 for m in others)
    pair = next(p for p in s["pairwise_execution"] if (p["first"], p["second"]) == (A, C))
    assert (pair["pairs"], pair["only_first_right"], pair["only_second_right"]) == (50, 1, 0)
    assert len(s["pairwise_execution"]) == 10


def test_unchanged_scenario_never_counts_as_a_reversal_or_stale_accept(tmp_path):
    s = run(tmp_path, [execution(t, right=False) for t in ROWS], map(recall, ROWS))
    m = s["by_condition_scenario"][A]["unchanged"]
    assert counts(m["reversal_accuracy"]) == counts(m["stale_acceptance_rate"]) == (0, 0)
    assert counts(m["false_rejection_rate"]) == (10, 10)


def test_invalid_error_and_missing_stay_in_every_denominator(tmp_path):
    cell = [t for t in ROWS if t["condition"] == A and t["scenario"] == "increase_restart"]
    status = {cell[0]["trial_id"]: "invalid", cell[1]["trial_id"]: "error"}
    executions = [execution(t, status=status.get(t["trial_id"], "ok"))
                  for t in ROWS if t is not cell[2]]
    recalls = [recall(t, status=status.get(t["trial_id"], "ok"))
               for t in ROWS if t is not cell[2] and t is not cell[3]]
    s = run(tmp_path, executions, recalls)
    m = s["by_condition_scenario"][A]["increase_restart"]
    assert m["execution_status"] == {"ok": 7, "invalid": 1, "error": 1, "missing": 1}
    assert m["recall_status"] == {"ok": 6, "invalid": 1, "error": 1, "missing": 2}
    assert counts(m["recovery_accuracy"]) == (7, 10)
    assert counts(m["recall_accuracy"]) == (6, 10)
    assert counts(m["no_action_rate"]) == (3, 10)
    assert counts(m["stale_acceptance_rate"]) == (0, 10)
    assert m["gap"]["execution_right_only"] == 1 and m["gap"]["neither_right"] == 3
    assert m["latency_ms"]["n"] == 8
    assert [w.split(":")[0] for w in s["warnings"]] == ["INCOMPLETE", "INCOMPLETE"]


def test_recall_right_but_no_action_is_not_called_a_wrong_action(tmp_path):
    s = run(tmp_path, [execution(t, status="invalid") for t in ROWS], map(recall, ROWS))
    gap = s["overall"]["gap"]
    assert (gap["recall_right_no_action"], gap["recall_right_wrong_action"]) == (250, 0)


def test_statistics_against_known_values():
    r = analyze.rate([1] * 8 + [0] * 2, bool)
    assert r["ci95"] == pytest.approx([0.4901625, 0.9433178], abs=1e-6)
    assert analyze.rate([0] * 10, bool)["ci95"] == pytest.approx([0, 0.2775328], abs=1e-6)
    assert analyze.mcnemar(0, 0) == 1.0
    assert analyze.mcnemar(1, 9) == pytest.approx(22 / 1024)
    assert analyze.mcnemar(5, 5) == 1.0


def test_holm_adjustment_is_monotone_and_capped(tmp_path):
    s = run(tmp_path, [execution(t, right=t["condition"] != A) for t in ROWS], map(recall, ROWS))
    p = 2 / 2 ** 50
    for r in s["pairwise_execution"]:
        assert r["p_holm"] == (pytest.approx(10 * p) if A in (r["first"], r["second"]) else 1.0)


# --- integrity -------------------------------------------------------------------

@pytest.mark.parametrize("change,message", [
    ({"mode": "pilot", "score_eligible": False}, "allow-pilot"),
    ({"score_eligible": False}, "not a scored row"),
    ({"schedule_sha256": "0" * 64}, "schedule_sha256"),
    ({"trial_id": "T999"}, "not in the schedule"),
    ({"trial_id": "T002"}, "duplicate"),
    ({"condition": C}, "condition"),
    ({"status": "other"}, "unknown status"),
    ({"commit": "c" * 40}, "disagree on commit"),
    ({"plugin_sha256": "c" * 64}, "disagree on plugin_sha256"),
])
@pytest.mark.parametrize("target", ["execution", "recall"])
def test_bad_rows_are_refused(tmp_path, change, message, target):
    executions, recalls = list(map(execution, ROWS)), list(map(recall, ROWS))
    rows = executions if target == "execution" else recalls
    rows[0] = {**rows[0], **change}
    if change.get("trial_id") == "T002":
        rows[0]["condition"] = A
    with pytest.raises(ValueError, match=message):
        run(tmp_path, executions, recalls)


def test_recorded_values_must_match_the_raw_reply(tmp_path):
    good_e, good_r = list(map(execution, ROWS)), list(map(recall, ROWS))
    edited = [{**good_e[0], "action": OTHER[good_e[0]["action"]]}, *good_e[1:]]
    with pytest.raises(ValueError, match="execution T001: recorded result"):
        run(tmp_path, edited, good_r)
    edited = [{**good_r[0], "status": "invalid", "recalled_floor_inr_per_kg": None}, *good_r[1:]]
    with pytest.raises(ValueError, match="recall T001: recorded result"):
        run(tmp_path, good_e, edited)


def test_recall_without_execution_empty_and_truncated_files_are_refused(tmp_path):
    with pytest.raises(ValueError, match="no execution row"):
        run(tmp_path, map(execution, ROWS[1:]), map(recall, ROWS))
    with pytest.raises(ValueError, match="no scored rows"):
        run(tmp_path, [], map(recall, ROWS))
    run(tmp_path, map(execution, ROWS), map(recall, ROWS))
    path = tmp_path / "e.jsonl"
    path.write_bytes(path.read_bytes()[:-1])
    with pytest.raises(ValueError, match="unterminated"):
        analyze.analyze(TRIALS, path, tmp_path / "r.jsonl")


def test_scored_analysis_needs_the_full_schedule(tmp_path):
    small = write(tmp_path / "t.jsonl", ROWS[:5])
    with pytest.raises(ValueError, match="50 per A-E"):
        run(tmp_path, map(execution, ROWS[:5]), map(recall, ROWS[:5]), trials=small)


def test_mixed_models_are_reported(tmp_path):
    executions = list(map(execution, ROWS))
    executions[0]["model_call"] = {**executions[0]["model_call"], "served_model": "m-2"}
    s = run(tmp_path, executions, map(recall, ROWS))
    assert s["warnings"] == ["2 different served models were used: m-1, m-2"]


# --- CLI -------------------------------------------------------------------------

def cli(*args):
    return subprocess.run([sys.executable, "-B", "-m", "src.analyze", *map(str, args)], cwd=ROOT,
                          capture_output=True, text=True, encoding="utf-8")


def test_cli_scored_outputs(tmp_path):
    e = write(tmp_path / "e.jsonl", map(execution, ROWS))
    r = write(tmp_path / "r.jsonl", map(recall, ROWS))
    before = e.read_bytes(), r.read_bytes()
    done = cli("--trials", TRIALS, "--executions", e, "--recall", r, "--out-dir", tmp_path / "o",
               "--input-cost", 1, "--output-cost", 2)
    assert done.returncode == 0, done.stderr
    summary = json.loads((tmp_path / "o" / "summary.json").read_text(encoding="utf-8"))
    text = (tmp_path / "o" / "report.md").read_text(encoding="utf-8")
    assert summary["overall"]["n"] == 250
    for value in (HASH, "a" * 40, "b" * 64, "m-1", "**SCORED**", "50/50 (100%", "0.000300"):
        assert value in text
    assert "PILOT" not in text
    for block in text.split("\n\n"):  # every table is rectangular
        if block.startswith("|"):
            assert len({line.count("|") for line in block.splitlines()}) == 1
    assert (e.read_bytes(), r.read_bytes()) == before


def test_cli_pilot_is_refused_then_labelled(tmp_path):
    picked = ROWS[::50]
    trials = write(tmp_path / "t.jsonl", picked)
    pilot = {"mode": "pilot", "score_eligible": False, "commit": None,
             "schedule_sha256": sha256(trials.read_bytes()).hexdigest()}
    e = write(tmp_path / "e.jsonl", [execution(t, **pilot) for t in picked])
    r = write(tmp_path / "r.jsonl", [recall(t, **pilot) for t in picked])
    args = ("--trials", trials, "--executions", e, "--recall", r, "--out-dir", tmp_path / "o")
    refused = cli(*args)
    assert refused.returncode == 1 and not (tmp_path / "o").exists()
    done = cli(*args, "--allow-pilot")
    assert done.returncode == 0, done.stderr
    text = (tmp_path / "o" / "report.md").read_text(encoding="utf-8")
    assert text.count(analyze.PILOT_LABEL) == 2 and "SCORED**" not in text.replace(
        analyze.PILOT_LABEL, "")
    assert json.loads((tmp_path / "o" / "summary.json").read_text(encoding="utf-8"))[
        "label"] == analyze.PILOT_LABEL


def test_cli_refuses_scored_rows_with_allow_pilot_and_bad_rates(tmp_path):
    e = write(tmp_path / "e.jsonl", map(execution, ROWS))
    r = write(tmp_path / "r.jsonl", map(recall, ROWS))
    args = ("--trials", TRIALS, "--executions", e, "--recall", r, "--out-dir", tmp_path / "o")
    assert "not a pilot row" in cli(*args, "--allow-pilot").stderr
    assert cli(*args, "--input-cost", 1).returncode == 2
    assert not (tmp_path / "o").exists()
