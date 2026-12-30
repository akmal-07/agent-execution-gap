"""Run 30 post-hoc trials (60 model responses). Single writer, resumable by stage."""
import argparse
import json
import os
from pathlib import Path
import time
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from phase2.design import ENDPOINT, LABEL, MODEL, ROOT, canonical, design_id, plan
from src import llm

DEFAULT_TRACE = ROOT / "evidence" / "phase2_sensitivity.jsonl"


def configure():
    key = os.getenv("GEMINI_API_KEY", "").strip() or os.getenv("OPENAI_API_KEY", "").strip()
    if not key:
        raise ValueError("Set GEMINI_API_KEY (or OPENAI_API_KEY) locally before running.")
    os.environ.update(OPENAI_API_KEY=key, OPENAI_MODEL=MODEL, OPENAI_BASE_URL=ENDPOINT)
    os.environ.setdefault("OPENAI_MIN_INTERVAL_S", "4")
    return key


def event(trial, stage, design, call, secret=""):
    meta = dict(label=LABEL, trial_id=trial["trial_id"], stage=stage, design_id=design,
                requested_model=MODEL, temperature=0, raw=None, model_call=None)
    start = time.monotonic()
    try:
        raw = call(trial[stage])
    except llm.ModelError as exc:
        # Keep a row even on an exhausted transport error. No provider body.
        meta.update(status="error", error_type=type(exc).__name__)
    else:
        if not isinstance(raw, str):
            raise ValueError("Expected a textual reply")
        info = getattr(raw, "meta", None) or {}
        safe = {k: info[k] for k in ("served_model", "attempts", "usage") if k in info}
        meta.update(status="reply", raw=str(raw), model_call=safe)
    meta["latency_ms"] = round((time.monotonic() - start) * 1000, 3)
    if secret and secret in canonical(meta):
        raise ValueError("A model response contained the configured credential. No row written; inspect privately.")
    return meta


def run(trace, call, *, secret=""):
    from evidence.verify_rescore import _protect, read_phase2, summarize_phase2, write_json
    trace = _protect(trace)
    _protect(trace.with_name(trace.stem + "_summary.json"))
    rows = plan()
    design = design_id(rows)
    # Read-only validation refuses partial lines or mismatched checkpoints.
    existing = read_phase2(trace, rows) if trace.exists() else {}
    trace.parent.mkdir(parents=True, exist_ok=True)
    with trace.open("a", encoding="utf-8", newline="\n") as output:
        for trial in rows:
            for stage in ("execution", "recall"):
                key = (trial["trial_id"], stage)
                if key in existing:
                    continue
                e = event(trial, stage, design, call, secret)
                output.write(canonical(e) + "\n")
                output.flush()
                os.fsync(output.fileno())
                existing[key] = e
                print(f"{key[0]} {stage}: {e['status']}", flush=True)
    summary = summarize_phase2(trace)
    write_json(trace.with_name(trace.stem + "_summary.json"), summary)
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=DEFAULT_TRACE,
                   help="New or resumable private JSONL file")
    args = p.parse_args()
    if args.output.suffix != ".jsonl":
        p.error("output must end in .jsonl")
    try:
        key = configure()
        summary = run(args.output, llm.call_model, secret=key)
    except (OSError, ValueError) as exc:
        p.exit(1, f"Phase 2: {exc}\n")
    print(f"{summary['completed_trials']}/30 completed; see {args.output.with_name(args.output.stem + '_summary.json')}")


if __name__ == "__main__":
    main()
