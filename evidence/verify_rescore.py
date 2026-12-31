"""Offline verification and conservative sanitization of Phase 1 or Phase 2 logs."""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import re
import tempfile
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from phase2.design import (GROUPS, LABEL, MODEL, PHASE1, ROOT, SCHEDULE_HASH, canonical,
                           design_id, digest, plan, result_for)
from src import analyze
from src.harness import unique_object

SECRET = re.compile(r"AIza[A-Za-z0-9_-]{30,}|sk-[A-Za-z0-9_-]{16,}|"
                    r"(?i:bearer)\s+[A-Za-z0-9_.-]{16,}")


def read_jsonl(path):
    data = Path(path).read_bytes()
    if data and not data.endswith(b"\n"):
        raise ValueError("Unterminated JSONL tail. Preserve the original and recover manually.")
    rows = [json.loads(line, object_pairs_hook=unique_object) for line in data.splitlines()]
    if not all(isinstance(row, dict) for row in rows):
        raise ValueError("Expected object rows")
    return rows


def read_phase2(path, rows=None):
    rows = plan() if rows is None else rows
    expected = design_id(rows)
    ids = {r["trial_id"] for r in rows}
    out = {}
    for e in read_jsonl(path):
        key = (e.get("trial_id"), e.get("stage"))
        fields = {"label", "trial_id", "stage", "design_id", "requested_model", "temperature",
                  "raw", "model_call", "status", "latency_ms"}
        if e.get("status") == "error":
            fields.add("error_type")
        if (set(e) != fields or key in out or key[0] not in ids or key[1] not in ("execution", "recall")
                or e.get("design_id") != expected or e.get("label") != LABEL
                or e.get("requested_model") != MODEL or e.get("temperature") != 0
                or e.get("status") not in ("reply", "error")
                or (e["status"] == "reply") != isinstance(e["raw"], str)
                or (e["status"] == "error" and (e["raw"] is not None or e["model_call"] is not None))
                or (key[1] == "recall" and (key[0], "execution") not in out)):
            raise ValueError("Incompatible, duplicate, or out-of-order Phase 2 event")
        if not isinstance(e["latency_ms"], (int,float)) or not 0 <= e["latency_ms"] < float("inf"):
            raise ValueError("Invalid latency")
        out[key] = e
    return out


def summarize_phase2(path):
    rows = plan()
    events = read_phase2(path, rows)
    outcomes = {}
    counts = {}
    for trial in rows:
        tid = trial["trial_id"]
        execution = events.get((tid, "execution"))
        recall = events.get((tid, "recall"))
        if execution is not None:
            # A missing stage remains visible in the denominator and never yields a recommendation.
            result = result_for(trial, execution, recall)
        else:
            result = result_for(trial, None, recall)
        if execution is None or execution["status"] == "error":
            result["guard"] = None
        outcomes[tid] = {**result, "group":trial["group"], "pair":trial["pair"],
                         "execution_status": "missing" if execution is None else
                         ("error" if execution["status"] == "error" else
                          "invalid" if result["proposal"] is None else "ok"),
                         "recall_status": "missing" if recall is None else
                         ("error" if recall["status"] == "error" else
                          "invalid" if result["recall"] is None else "ok")}
    for group in GROUPS:
        selected = [r for r in outcomes.values() if r["group"] == group]
        counts[group] = {"n":len(selected), **{metric:sum(r[metric] for r in selected) for metric in
                         ("proposal_correct", "recall_correct", "action_correct", "no_action",
                          "unsafe_approval", "false_reject", "blocked_valid")},
                         "execution_status":dict(Counter(r["execution_status"] for r in selected)),
                         "recall_status":dict(Counter(r["recall_status"] for r in selected)),
                         "review":sum(bool(r["guard"] and r["guard"]["status"] == "REVIEW") for r in selected),
                         "recommendation_correct":sum(bool(r["guard"] and
                            r["guard"]["recommendation"] == ("APPROVE" if r["expected"] == "ACCEPT" else "REJECT"))
                            for r in selected)}
    return {"label":LABEL, "phase1_reference":PHASE1, "design_id":design_id(rows),
            "trace_sha256":digest(Path(path).read_bytes()), "requested_model":MODEL,
            "served_models":sorted({str(e["model_call"]["served_model"]) for e in events.values()
                                    if isinstance(e.get("model_call"),dict)
                                    and e["model_call"].get("served_model") is not None}),
            "temperature":0, "scheduled_trials":len(rows), "recorded_events":len(events),
            "completed_trials":sum((r["trial_id"],"recall") in events for r in rows),
            "by_group":counts}


def _protect(path):
    path = Path(path).resolve()
    # Only the reviewed new artifact names may be written in the source tree.
    if path.is_relative_to(ROOT) and not (
        path.is_relative_to(ROOT / "results") or
        path.is_relative_to(ROOT / "evidence" / "local") or
        path == ROOT / "evidence" / "phase2_sensitivity_summary.json" or
        path == ROOT / "evidence" / "phase2_sensitivity.jsonl"
    ):
        raise ValueError("Write under results/, evidence/local/ or the documented Phase 2 paths")
    return path


def write_json(path, obj):
    path = _protect(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                     delete=False, newline="\n") as f:
        tmp = Path(f.name)
        try:
            f.write(json.dumps(obj, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False)+"\n")
        except BaseException:
            f.close()
            tmp.unlink(missing_ok=True)
            raise
    try:
        os.replace(tmp,path)
    finally:
        tmp.unlink(missing_ok=True)


def redact(value):
    """Remove known credentials and common token shapes; manual privacy review still required."""
    if isinstance(value, str):
        for name in ("GEMINI_API_KEY", "OPENAI_API_KEY", "OPENAI_EMBEDDING_API_KEY"):
            secret = os.getenv(name, "").strip()
            if secret:
                value = value.replace(secret, "[REDACTED]")
        return SECRET.sub("[REDACTED]", value)
    if isinstance(value, dict):
        return {k: redact(v) for k,v in value.items()
                if k.lower() not in {"api_key", "authorization", "headers", "access_token", "token"}}
    if isinstance(value, list):
        return [redact(v) for v in value]
    return value


def _write_rows(path, records):
    path = _protect(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # Refuse to overwrite a previous evidence export or an input.
    with path.open("x", encoding="utf-8", newline="\n") as f:
        for row in records:
            f.write(canonical(row)+"\n")


def check_phase1(executions, recalls):
    """Verify raw replies and exactly compare the frozen analyzer's full summary."""
    reference = json.loads((ROOT / "demo/public/benchmark-summary.json").read_text(encoding="utf-8"))
    if reference["label"] != "SCORED" or reference["provenance"]["commit"] != PHASE1:
        raise ValueError("Wrong Phase 1 reference")
    rate_info = reference["cost_rates_per_million_tokens"]
    rates = (rate_info["input"],rate_info["output"]) if rate_info else None
    for kind, path in (("execution", executions), ("recall", recalls)):
        # Harden error-row integrity beyond the frozen analyzer without modifying it.
        for row in read_jsonl(path):
            if row["status"] == "error" and (row.get("raw") is not None or
                    row.get("action") is not None or row.get("recalled_floor_inr_per_kg") is not None):
                raise ValueError(f"{kind}: inconsistent error row")
    score = analyze.analyze(ROOT / "trials.jsonl", executions, recalls, rates=rates)
    if score["provenance"]["schedule_sha256"] != SCHEDULE_HASH:
        raise ValueError("Phase 1 schedule mismatch")
    differences = sorted(k for k in reference.keys() | score.keys() if reference.get(k) != score.get(k))
    return {"label":"PHASE 1 REPLAY", "exact_summary_match": not differences,
            "different_sections":differences, "execution_sha256":digest(Path(executions).read_bytes()),
            "recall_sha256":digest(Path(recalls).read_bytes()), "summary":score}


def sanitize_phase2(source, dest):
    before = summarize_phase2(source)
    transformed = [redact(r) for r in read_jsonl(source)]
    with tempfile.TemporaryDirectory() as temp:
        candidate = Path(temp) / "candidate.jsonl"
        _write_rows(candidate, transformed)
        after = summarize_phase2(candidate)
        for k in before:
            if k != "trace_sha256" and before[k] != after[k]:
                raise ValueError("Redaction changed Phase 2 scores/provenance; export refused")
        # Ensure individual parsed outcomes also remain identical.
        rows = plan()
        a,b = read_phase2(source,rows),read_phase2(candidate,rows)
        for t in rows:
            keys = [(t["trial_id"],s) for s in ("execution","recall")]
            if result_for(t,*(a.get(k) for k in keys)) != result_for(t,*(b.get(k) for k in keys)):
                raise ValueError("Redaction changed a trial result")
    _write_rows(dest, transformed)
    return summarize_phase2(dest)


def sanitize_phase1(executions, recalls, dest):
    before = check_phase1(executions, recalls)
    with tempfile.TemporaryDirectory() as temp:
        candidates = [Path(temp)/name for name in ("executions.jsonl","recall.jsonl")]
        for source, candidate in zip((executions,recalls),candidates):
            _write_rows(candidate, [redact(r) for r in read_jsonl(source)])
        after = check_phase1(*candidates)
        if before["summary"] != after["summary"]:
            raise ValueError("Redaction changed the Phase 1 rescore; export refused")
        # Keep action/recall parsed fields and statuses exact for every individual row.
        for source,candidate in zip((executions,recalls),candidates):
            for a,b in zip(read_jsonl(source),read_jsonl(candidate)):
                if any(a.get(k)!=b.get(k) for k in ("trial_id","action","status","recalled_floor_inr_per_kg")):
                    raise ValueError("Redaction changed an individual result")
        for candidate in candidates:
            _write_rows(Path(dest)/candidate.name,read_jsonl(candidate))
    return check_phase1(Path(dest)/"executions.jsonl",Path(dest)/"recall.jsonl")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--phase1-executions",type=Path)
    p.add_argument("--phase1-recall",type=Path)
    p.add_argument("--phase2",type=Path)
    p.add_argument("--sanitize-to",type=Path,
                   help="New export directory, preferably evidence/local/reviewed")
    p.add_argument("--out-dir",type=Path,default=ROOT/"evidence"/"local"/"verification")
    args = p.parse_args()
    if bool(args.phase1_executions) != bool(args.phase1_recall):
        p.error("Supply both Phase 1 execution and recall files")
    if not (args.phase1_executions or args.phase2):
        p.error("Supply Phase 1 logs and/or --phase2 TRACE")
    failed = False
    try:
        if args.phase1_executions:
            report = check_phase1(args.phase1_executions,args.phase1_recall)
            failed |= not report["exact_summary_match"]
            write_json(args.out_dir/"phase1_rescore.json",report)
            print("Phase 1 exact summary match:", report["exact_summary_match"])
            if args.sanitize_to:
                sanitize_phase1(args.phase1_executions,args.phase1_recall,args.sanitize_to/"phase1")
        if args.phase2:
            report = summarize_phase2(args.phase2)
            failed |= report["completed_trials"] != 30
            write_json(args.out_dir/"phase2_rescore.json",report)
            print(f"Phase 2 verified stages: {report['recorded_events']}/60")
            if args.sanitize_to:
                sanitize_phase2(args.phase2,args.sanitize_to/"phase2_sensitivity.jsonl")
    except (OSError,ValueError,KeyError,TypeError) as exc:
        p.exit(1, f"Evidence verification failed: {exc.__class__.__name__}\n")
    if failed:
        p.exit(1,"Evidence is incomplete or differs from the frozen summary. Inspect verification JSON.\n")


if __name__ == "__main__":
    main()
