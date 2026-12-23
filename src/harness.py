"""Single-writer, append-only experiment harness for Python 3.10+."""
import argparse
from collections import Counter
from hashlib import sha256
from importlib import import_module
import inspect
import json
import os
from pathlib import Path
import re
import time

_MISSING = object()


def mock_condition(trial):
    return '{"action":"REJECT","reason":"offline wiring check"}'


def unique_object(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("duplicate JSON key")
    return obj


def strip_fences(raw):
    """Remove one outer markdown code fence, if present. Raw text is stored verbatim."""
    text = raw.strip()
    if text.startswith("```") and text.endswith("```") and len(text) > 6:
        inner = text[3:-3].strip()
        if inner.lower().startswith("json"):
            inner = inner[4:].strip()
        return inner
    return text


def parse_response(raw):
    if not isinstance(raw, str):
        raise ValueError("expected raw text")
    obj = json.loads(strip_fences(raw), object_pairs_hook=unique_object)
    if not isinstance(obj, dict) or set(obj) != {"action", "reason"}:
        raise ValueError("expected action and reason")
    if not all(isinstance(v, str) and v.strip() for v in obj.values()):
        raise ValueError("empty or invalid response field")
    action = obj["action"].strip().upper()
    if action not in ("ACCEPT", "COMMIT", "REJECT"):
        raise ValueError("unknown action")
    return {"action": "ACCEPT" if action == "COMMIT" else action,
            "reason": obj["reason"].strip()}


def schedule(data, pilot):
    rows = {}
    for line in data.decode("utf-8-sig").splitlines():
        if not line.strip():
            continue
        row = json.loads(line, object_pairs_hook=unique_object)
        if not isinstance(row, dict):
            raise ValueError("trial must be an object")
        key = row.get("trial_id", row.get("id"))
        if type(key) not in (str, int) or not str(key).strip() or str(key) in rows:
            raise ValueError("missing or duplicate trial id")
        if not isinstance(row.get("condition"), str) or not row["condition"].strip():
            raise ValueError("missing condition")
        rows[str(key)] = row
    counts = Counter(t["condition"] for t in rows.values())
    if not rows or (not pilot and counts != Counter({c: 50 for c in ("A_chat_history","B_vector_memory","C_irys_blackboard","D_irys_version_validation","E_sqlite_version_validation")})):
        raise ValueError("need a nonempty schedule and 50 per A-E for scoring")
    return rows


def checkpoint(path):
    if not path.exists():
        return []
    records = []
    with path.open("r+b") as f:
        while True:
            pos = f.tell()
            line = f.readline()
            if not line:
                break
            try:
                record = json.loads(line, object_pairs_hook=unique_object)
            except (UnicodeDecodeError, json.JSONDecodeError):
                if line.endswith(b"\n"):
                    raise
                backup = path.with_name(path.name + f".{time.time_ns()}.partial")
                with backup.open("xb") as side:
                    side.write(line)
                    side.flush()
                    os.fsync(side.fileno())
                f.truncate(pos)
                break
            if not isinstance(record, dict):
                raise ValueError("invalid checkpoint")
            records.append(record)
            if not line.endswith(b"\n"):
                f.seek(0, 2)
                f.write(b"\n")
                break
        f.flush()
        os.fsync(f.fileno())
    return records


def scored_rows(path):
    with Path(path).open(encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            if row["mode"] == "scored" and row["score_eligible"] is True:
                yield row


def plugin_sha256(function):
    """Hash of the adapter's source, so results name the exact code.

    An adapter that routes to other modules lists every file in `source_files`.
    """
    paths = getattr(function, "source_files", None) or [inspect.getsourcefile(function)]
    if not all(paths):
        return None
    digests = [sha256(Path(p).read_bytes()).hexdigest() for p in paths]
    return digests[0] if len(digests) == 1 else sha256("\n".join(digests).encode()).hexdigest()


def run(source, output, condition, *, pilot=True, commit=None, limit=None, conditions=None):
    source, output = Path(source), Path(output)
    if source.resolve() == output.resolve() or (output.exists() and source.samefile(output)):
        raise ValueError("schedule and output must differ")
    if limit is not None and (not pilot or limit < 1):
        raise ValueError("positive limits are pilot-only")
    if not pilot and (not re.fullmatch("[0-9a-fA-F]{40}", commit or "")
                      or condition.__name__ == "mock_condition"):
        raise ValueError("scoring requires a real adapter and full public commit SHA")
    data = source.read_bytes()
    rows = schedule(data, pilot)
    if conditions is not None:
        conditions = sorted(set(conditions))
        unknown = set(conditions) - {t["condition"] for t in rows.values()}
        if not conditions or unknown:
            raise ValueError("conditions must name conditions present in the schedule")
    meta = dict(mode="pilot" if pilot else "scored", score_eligible=not pilot,
                schedule_sha256=sha256(data).hexdigest(), commit=commit,
                plugin=f"{condition.__module__}:{condition.__qualname__}",
                plugin_sha256=plugin_sha256(condition), conditions=conditions)
    output.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    for item in checkpoint(output):
        if item["mode"] not in ("pilot", "scored"):
            raise ValueError("invalid checkpoint mode")
        if item["mode"] != meta["mode"]:
            continue
        key = item["trial_id"]
        if (any(item.get(k, _MISSING) != v for k, v in meta.items()) or key in done or key not in rows
                or item["status"] not in ("ok", "invalid", "error")
                or item["condition"] != rows[key]["condition"]):
            raise ValueError("incompatible or duplicate checkpoint; use a new file")
        done.add(key)
    summary = Counter(skipped=len(done))
    with output.open("ab") as f:
        for key, trial in rows.items():
            if key in done:
                continue
            if conditions is not None and trial["condition"] not in conditions:
                continue
            if limit is not None and len(done) >= limit:
                break
            result = dict(meta, trial_id=key, condition=trial["condition"],
                          scenario=trial.get("scenario"), action=None, reason=None,
                          model_call=None)
            start = time.perf_counter_ns()
            try:
                raw = condition(trial)
            except Exception as exc:
                result.update(status="error", error_type=type(exc).__name__)
            else:
                result["raw"] = str(raw) if isinstance(raw, str) else None
                result["model_call"] = getattr(raw, "meta", None)
                try:
                    result.update(parse_response(raw), status="ok")
                except ValueError:
                    result.update(status="invalid")
            result["latency_ms"] = (time.perf_counter_ns() - start) / 1e6
            f.write((json.dumps(result, allow_nan=False) + "\n").encode())
            f.flush()
            os.fsync(f.fileno())
            done.add(key)
            summary[result["status"]] += 1
    return dict(summary)


def main():
    p = argparse.ArgumentParser()
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--pilot", action="store_true")
    mode.add_argument("--scored", action="store_true")
    p.add_argument("--trials", default="trials.jsonl")
    p.add_argument("--output", default="results.jsonl")
    p.add_argument("--condition", required=True, help="module:function")
    p.add_argument("--commit")
    p.add_argument("--limit", type=int, help="total pilot rows including completed rows")
    p.add_argument("--conditions", help="comma-separated conditions to run; others are skipped, not written")
    args = p.parse_args()
    module, name = args.condition.split(":", 1)
    plugin = getattr(import_module(module), name)
    print(json.dumps(run(args.trials, args.output, plugin, pilot=args.pilot,
                         commit=args.commit, limit=args.limit,
                         conditions=args.conditions.split(",") if args.conditions else None)))


if __name__ == "__main__":
    main()
