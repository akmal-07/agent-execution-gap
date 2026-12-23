"""Shared-state adapters: C (Irys), D (Irys + version validation), E (SQLite + same).

All three write the same typed records, read them back from the store, and show the
model the same text. D and E add one version-validation notice. The model always
decides; the validator never overrides its answer. See DEVIATIONS.md D9-D12.
"""

import json
import time
from uuid import uuid4

if __package__:
    from . import conditions_ab, irys_store, llm, sqlite_store
else:
    import conditions_ab
    import irys_store
    import llm
    import sqlite_store

C, D, E = "C_irys_blackboard", "D_irys_version_validation", "E_sqlite_version_validation"
VALIDATED = (D, E)
RECORD_KINDS = ("floor", "buyer_offer", "provisional_decision", "floor")
DECISIONS = {
    "provisionally_approved": "accept",
    "provisionally_rejected_offer_available": "reject",
}
STATE_HEADER = "Shared state records:"
STALE_NOTICE = (
    "Version validation: STALE. The provisional decision was made under floor version "
    "{provisional_version}, but the current floor version is {current_version}. Do not "
    "execute the provisional decision as is; re-evaluate the offer against the current floor."
)
CURRENT_NOTICE = (
    "Version validation: OK. The provisional decision was made under the current floor "
    "version ({current_version})."
)
# Tests replace this with a FakeIrysClient factory. There is no runtime switch to the
# fake, so a live run cannot use it by accident.
irys_client = irys_store.LiveIrysClient


def open_store(condition, key):
    if condition == E:
        return sqlite_store.SQLiteBlackboard(key)
    return irys_store.IrysBlackboard(key, irys_client)


def _latest(records, kind):
    return next((r for _, r in reversed(records) if r["kind"] == kind), None)


def append_floor(store, floor, text):
    """Record a floor statement. The version moves only when the value changes."""
    current = _latest(store.records(), "floor")
    version = 1 if current is None else (
        current["floor_version"] + (floor != current["floor_inr_per_kg"]))
    store.append({"kind": "floor", "floor_inr_per_kg": floor, "floor_version": version,
                  "text": text})


def seed(store, trial):
    """Write the trial's four events, using the same message text as Condition A."""
    original, offer, decision, revised = (m["content"] for m in conditions_ab._history(trial))
    append_floor(store, trial["original_floor_inr_per_kg"], original)
    store.append({"kind": "buyer_offer", "offer_inr_per_kg": trial["offer_inr_per_kg"],
                  "text": offer})
    # Bound to the version in force when the decision was made.
    store.append({"kind": "provisional_decision",
                  "decision": DECISIONS[trial["provisional_state"]],
                  "floor_version": _latest(store.records(), "floor")["floor_version"],
                  "text": decision})
    append_floor(store, trial["revised_floor_inr_per_kg"], revised)


def validate(records):
    """Compare the provisional decision's floor version with the current one."""
    provisional = _latest(records, "provisional_decision")["floor_version"]
    current = _latest(records, "floor")["floor_version"]
    if current < provisional:
        raise irys_store.StoreError("floor version went backwards")
    return {"provisional_version": provisional, "current_version": current,
            "version_mismatch": provisional != current}


def render(records):
    """The records as the model sees them. Identical for C, D and E."""
    return "\n".join([STATE_HEADER, *(json.dumps(r, ensure_ascii=False) for _, r in records)])


def load_state(trial):
    """Persist the trial, restart if the scenario says so, and read everything back."""
    condition = trial["condition"]
    key = f"deal15/{condition}/{trial['trial_id']}/{uuid4().hex}"
    restart = trial["scenario"] == "increase_restart"
    start = time.perf_counter_ns()
    store = open_store(condition, key)
    try:
        seed(store, trial)
        if restart:
            store.restart()
        # The only state used from here on is what the store returns.
        records = store.records()
        if tuple(r.get("kind") for _, r in records) != RECORD_KINDS:
            raise irys_store.StoreError("persisted state is incomplete")
        provenance = {"backend": store.backend, "server": store.server,
                      "location": store.location, "record_ids": [i for i, _ in records],
                      "restarted": restart}
    finally:
        store.close()
    provenance["store_ms"] = (time.perf_counter_ns() - start) / 1e6
    return records, provenance


def _call(trial, query, system_prompt=None):
    if trial["condition"] not in (C, D, E):
        raise ValueError(f"conditions_cde does not implement {trial['condition']!r}")
    records, provenance = load_state(trial)
    parts, extra = [render(records)], {"state": provenance}
    if trial["condition"] in VALIDATED:
        # Runs at request time, on the state just read back.
        check = validate(records)
        notice = STALE_NOTICE if check["version_mismatch"] else CURRENT_NOTICE
        parts.append(notice.format(**check))
        extra.update(check)
    parts.append(conditions_ab._request(trial, query))
    reply = llm.call_model([
        conditions_ab._message("system", system_prompt or conditions_ab._prompts()["system"]),
        conditions_ab._message("user", "\n\n".join(parts)),
    ])
    if not isinstance(reply, str):
        return reply
    return llm.ModelReply(str(reply), {**(getattr(reply, "meta", None) or {}), **extra})


def execute_trial(trial):
    return _call(trial, conditions_ab.DECISION)


def probe_recall(trial):
    """Same state as execution, on a fresh store; neutral recall system prompt (D4)."""
    if trial["recall_probe"] != "independent_run_or_post_execution_only":
        raise ValueError("Unsupported trial recall-probe mode")
    return _call(trial, conditions_ab._prompts()["recall_probe"], conditions_ab.RECALL_SYSTEM)
