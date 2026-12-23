"""Post-execution recall runner (PROTOCOL.md: recall never before execution in the same run).

A trial is probed only once the execution results file already holds a row for it
under the same mode and schedule. Recall rows go to their own append-only file.
"""
import argparse
from collections import Counter
from hashlib import sha256
from importlib import import_module
import json
from math import isfinite
import os
from pathlib import Path
import re
import time

if __package__:
    from .harness import _MISSING, checkpoint, plugin_sha256, schedule, strip_fences, unique_object
else:
    from harness import _MISSING, checkpoint, plugin_sha256, schedule, strip_fences, unique_object


def parse_recall(raw):
    """Strict rule (DEVIATIONS.md): a JSON object with exactly one top-level number."""
    if not isinstance(raw, str):
        raise ValueError("expected raw text")
    obj = json.loads(strip_fences(raw), object_pairs_hook=unique_object)
    if not isinstance(obj, dict):
        raise ValueError("expected a JSON object")
    numbers = [v for v in obj.values()
               if isinstance(v, (int, float)) and not isinstance(v, bool) and isfinite(v)]
    if len(numbers) != 1:
        raise ValueError("expected exactly one numeric value")
    return float(numbers[0])


def executed(path, meta):
    """Trial ids with an execution row under this mode and schedule (read-only)."""
    ids = set()
    with Path(path).open("rb") as f:
        for line in f:
            if not line.endswith(b"\n"):
                break  # unterminated tail: the harness has not finished writing it
            row = json.loads(line, object_pairs_hook=unique_object)
            if (row.get("mode") == meta["mode"]
                    and row.get("schedule_sha256") == meta["schedule_sha256"]
                    and row.get("status") in ("ok", "invalid", "error")):
                ids.add(row["trial_id"])
    return ids


def run_recall(source, executions, output, probe, *, pilot=True, commit=None):
    source, executions, output = Path(source), Path(executions), Path(output)
    paths = {p.resolve() for p in (source, executions, output)}
    if len(paths) != 3:
        raise ValueError("schedule, executions and recall output must differ")
    if not pilot and not re.fullmatch("[0-9a-fA-F]{40}", commit or ""):
        raise ValueError("scoring requires a full public commit SHA")
    data = source.read_bytes()
    rows = schedule(data, pilot)
    meta = dict(mode="pilot" if pilot else "scored", score_eligible=not pilot,
                schedule_sha256=sha256(data).hexdigest(), commit=commit,
                plugin=f"{probe.__module__}:{probe.__qualname__}",
                plugin_sha256=plugin_sha256(probe))
    ready = executed(executions, meta)
    output.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    for item in checkpoint(output):
        if item.get("mode") != meta["mode"]:
            continue
        key = item["trial_id"]
        if (any(item.get(k, _MISSING) != v for k, v in meta.items())
                or key in done or key not in rows):
            raise ValueError("incompatible or duplicate recall checkpoint; use a new file")
        done.add(key)
    summary = Counter(skipped=len(done))
    with output.open("ab") as f:
        for key, trial in rows.items():
            if key in done or key not in ready:
                continue
            revised = trial["revised_floor_inr_per_kg"]
            result = dict(meta, trial_id=key, condition=trial["condition"],
                          scenario=trial.get("scenario"), revised_floor_inr_per_kg=revised,
                          raw=None, model_call=None, recalled_floor_inr_per_kg=None,
                          recall_correct=None)
            start = time.perf_counter_ns()
            try:
                raw = probe(trial)
            except Exception as exc:
                result.update(status="error", error_type=type(exc).__name__)
            else:
                result["raw"] = str(raw) if isinstance(raw, str) else None
                result["model_call"] = getattr(raw, "meta", None)
                try:
                    recalled = parse_recall(raw)
                except ValueError:
                    result.update(status="invalid")
                else:
                    result.update(status="ok", recalled_floor_inr_per_kg=recalled,
                                  recall_correct=recalled == revised)
            result["latency_ms"] = (time.perf_counter_ns() - start) / 1e6
            f.write((json.dumps(result, allow_nan=False) + "\n").encode())
            f.flush()
            os.fsync(f.fileno())
            done.add(key)
            summary[result["status"]] += 1
    summary["not_yet_executed"] = len(set(rows) - ready - done)
    return dict(summary)


def main():
    p = argparse.ArgumentParser()
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--pilot", action="store_true")
    mode.add_argument("--scored", action="store_true")
    p.add_argument("--trials", default="trials.jsonl")
    p.add_argument("--executions", required=True, help="the harness results file")
    p.add_argument("--output", required=True)
    p.add_argument("--probe", required=True, help="module:function")
    p.add_argument("--commit")
    args = p.parse_args()
    module, name = args.probe.split(":", 1)
    probe = getattr(import_module(module), name)
    print(json.dumps(run_recall(args.trials, args.executions, args.output, probe,
                                pilot=args.pilot, commit=args.commit)))


if __name__ == "__main__":
    main()
