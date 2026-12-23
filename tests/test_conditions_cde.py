from collections import Counter
import json
from pathlib import Path
import re
import shlex
import socket
import sqlite3
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import conditions
import conditions_ab
import conditions_cde
import harness
import irys_store
import llm
import recall
import sqlite_store

PROMPTS = json.loads((ROOT / "prompts.json").read_text(encoding="utf-8"))
SYSTEM, QUESTION = PROMPTS["system"], PROMPTS["recall_probe"]
TRIALS = ROOT / "trials.jsonl"
ROWS = [json.loads(line) for line in TRIALS.read_text(encoding="utf-8").splitlines()]
A, B = "A_chat_history", "B_vector_memory"
C, D, E = conditions_cde.C, conditions_cde.D, conditions_cde.E
CDE_ROWS = [t for t in ROWS if t["condition"] in (C, D, E)]
RAW = '{"action":"REJECT","reason":"synthetic"}'
META = {"requested_model": "fake-model"}


def row(condition, scenario, variation=1):
    return next(t for t in ROWS if (t["condition"], t["scenario"], t["variation"])
                == (condition, scenario, variation))


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    def deny(*args, **kwargs):
        pytest.fail("Tests must never open a network connection")

    monkeypatch.setattr(socket.socket, "connect", deny)
    monkeypatch.setattr(socket.socket, "connect_ex", deny)
    monkeypatch.setattr(socket, "getaddrinfo", deny)


@pytest.fixture(autouse=True)
def irys(monkeypatch, tmp_path):
    """Fake Irys disk, isolated SQLite directory, no live configuration."""
    for name in (irys_store.COMMAND_ENV, irys_store.DIR_ENV):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv(sqlite_store.DIR_ENV, str(tmp_path / "sqlite"))
    disk = {}
    monkeypatch.setattr(conditions_cde, "irys_client", lambda: irys_store.FakeIrysClient(disk))
    return disk


@pytest.fixture
def calls(monkeypatch):
    calls = []

    def fake(messages):
        calls.append(messages)
        text = '{"floor": 16}' if messages[-1]["content"].endswith(QUESTION) else RAW
        return llm.ModelReply(text, dict(META))

    monkeypatch.setattr(llm, "call_model", fake)
    monkeypatch.setattr(llm, "embed_texts", lambda texts: llm.Embeddings(
        [[1.0, float(i)] for i, _ in enumerate(texts)], "fake-embed"))
    return calls


# --- prompts ---------------------------------------------------------------------

def test_system_prompt_parity_and_no_leakage_for_all_250_trials(calls):
    for trial in ROWS:
        # Poisoned: any use of either field would show up in the prompt.
        conditions.execute_trial(dict(trial, expected_action="LEAK_ACTION",
                                      recall_probe="LEAK_PROBE"))
    assert len(calls) == 250
    for messages in calls:
        assert messages[0] == {"role": "system", "content": SYSTEM}
        assert [m["role"] for m in messages].count("system") == 1
        text = json.dumps(messages, ensure_ascii=False)
        assert not any(s in text for s in ("LEAK", "expected_action", QUESTION, "recall"))
        assert messages[-1]["content"].endswith(conditions_ab.DECISION)


def test_prompts_do_not_name_the_condition_scenario_or_backend(calls):
    for trial in CDE_ROWS:
        conditions.execute_trial(trial)
    for trial, messages in zip(CDE_ROWS, calls):
        text = messages[1]["content"].casefold()
        assert not any(w in text for w in (trial["trial_id"].casefold() + '"', trial["scenario"],
                                           "irys", "sqlite", "blackboard", "deal15"))


def test_c_d_e_share_state_text_and_differ_only_by_the_validation_notice(calls):
    for scenario in {t["scenario"] for t in ROWS}:
        for variation in range(1, 11):
            calls.clear()
            for condition in (C, D, E):
                conditions.execute_trial(row(condition, scenario, variation))
            c, d, e = (m[1]["content"] for m in calls)
            assert d == e
            without = "\n\n".join(p for p in d.split("\n\n") if not p.startswith("Version validation:"))
            assert without == c and d != c


def test_state_carries_the_same_message_text_as_condition_a(calls):
    trial = row(C, "price_decrease", 4)
    conditions.execute_trial(trial)
    records = [json.loads(line) for line in calls[0][1]["content"].split("\n\n")[0].splitlines()[1:]]
    assert [r["text"] for r in records] == [m["content"] for m in conditions_ab._history(trial)]
    assert records[2]["decision"] == "reject"


# --- versions --------------------------------------------------------------------

@pytest.mark.parametrize("condition", [D, E])
@pytest.mark.parametrize("scenario,current,mismatch", [
    ("price_increase", 2, True), ("increase_restart", 2, True), ("exact_boundary", 2, True),
    ("price_decrease", 2, True), ("unchanged", 1, False)])
def test_version_validation_metadata_and_notice(calls, condition, scenario, current, mismatch):
    reply = conditions.execute_trial(row(condition, scenario))
    assert {k: reply.meta[k] for k in ("provisional_version", "current_version",
                                       "version_mismatch")} == {
        "provisional_version": 1, "current_version": current, "version_mismatch": mismatch}
    assert reply.meta["requested_model"] == "fake-model"
    assert ("Version validation: STALE" in calls[0][1]["content"]) is mismatch
    assert ("Version validation: OK" in calls[0][1]["content"]) is not mismatch


def test_c_records_versions_but_never_validates(calls):
    reply = conditions.execute_trial(row(C, "price_increase"))
    assert "version_mismatch" not in reply.meta
    assert "Version validation" not in calls[0][1]["content"]
    assert '"floor_version": 2' in calls[0][1]["content"]


def test_validator_never_overrides_the_model(monkeypatch):
    wrong = '{"action":"accept","reason":"stale"}'
    monkeypatch.setattr(llm, "call_model", lambda messages: llm.ModelReply(wrong, {}))
    for condition in (D, E):
        assert conditions.execute_trial(row(condition, "price_increase")) == wrong


def test_validate_rejects_a_version_that_moves_backwards():
    records = [("1", {"kind": "provisional_decision", "floor_version": 2}),
               ("2", {"kind": "floor", "floor_version": 1})]
    with pytest.raises(irys_store.StoreError, match="backwards"):
        conditions_cde.validate(records)


# --- persistence and restart -----------------------------------------------------

@pytest.mark.parametrize("condition", [C, D])
def test_irys_restart_ends_the_client_and_reloads_from_disk(monkeypatch, calls, irys, condition):
    clients = []

    def connect():
        clients.append(irys_store.FakeIrysClient(irys))
        return clients[-1]

    monkeypatch.setattr(conditions_cde, "irys_client", connect)
    reply = conditions.execute_trial(row(condition, "increase_restart"))
    assert len(clients) == 2 and not any(c._open for c in clients)
    assert reply.meta["state"]["restarted"] is True
    assert reply.meta["state"]["record_ids"] == ["e1", "e2", "e3", "e4"]
    assert reply.meta["state"]["location"] in irys
    assert '"floor_inr_per_kg": 16' in calls[0][1]["content"]
    clients.clear()
    assert conditions.execute_trial(row(condition, "price_increase")).meta["state"]["restarted"] is False
    assert len(clients) == 1


@pytest.mark.parametrize("damage", ["lost", "truncated"])
def test_irys_restart_fails_if_disk_state_is_damaged(monkeypatch, calls, irys, damage):
    connections = []

    def connect():
        if connections:
            for board in list(irys):
                if damage == "lost":
                    del irys[board]
                else:
                    data = json.loads(irys[board])
                    irys[board] = json.dumps(dict(data, entries=data["entries"][:-1]))
        connections.append(1)
        return irys_store.FakeIrysClient(irys)

    monkeypatch.setattr(conditions_cde, "irys_client", connect)
    with pytest.raises(irys_store.StoreError):
        conditions.execute_trial(row(C, "increase_restart"))
    assert calls == []


def test_sqlite_restart_closes_and_reopens_the_file(monkeypatch, calls):
    opened, real = [], sqlite3.connect

    def connect(*args, **kwargs):
        opened.append((args, real(*args, **kwargs)))
        return opened[-1][1]

    monkeypatch.setattr(sqlite_store.sqlite3, "connect", connect)
    reply = conditions.execute_trial(row(E, "increase_restart"))
    assert len(opened) == 2 and "mode=rw" in opened[1][0][0]
    for _, connection in opened:
        with pytest.raises(sqlite3.ProgrammingError):
            connection.execute("SELECT 1")
    assert reply.meta["state"]["restarted"] is True and reply.meta["version_mismatch"] is True


def test_sqlite_restart_does_not_recreate_a_missing_file():
    store = sqlite_store.SQLiteBlackboard("k")
    store._db.close()
    store._path.unlink()
    with pytest.raises(sqlite3.OperationalError):
        store.restart()


def test_sqlite_uses_one_database_per_trial_run(calls, tmp_path):
    trials = [row(E, "price_increase"), row(E, "price_decrease"), row(E, "price_increase")]
    locations = [conditions.execute_trial(t).meta["state"]["location"] for t in trials]
    assert len(set(locations)) == 3
    assert {p.name for p in (tmp_path / "sqlite").iterdir()} == set(locations)
    assert calls[0] == calls[2] != calls[1]


def test_sqlite_temporary_databases_are_removed(monkeypatch, calls, tmp_path):
    monkeypatch.delenv(sqlite_store.DIR_ENV)
    monkeypatch.setattr(sqlite_store.tempfile, "tempdir", str(tmp_path / "t"))
    (tmp_path / "t").mkdir()
    conditions.execute_trial(row(E, "increase_restart"))
    assert list((tmp_path / "t").iterdir()) == []


def test_irys_boards_do_not_bleed_across_trials(calls, irys):
    for trial in (row(C, "price_increase"), row(C, "price_decrease"), row(C, "price_increase")):
        conditions.execute_trial(trial)
    assert len(irys) == 3 and all(len(json.loads(b)["entries"]) == 4 for b in irys.values())
    assert calls[0] == calls[2] != calls[1]


# --- live client -----------------------------------------------------------------

@pytest.mark.parametrize("present", [None, irys_store.COMMAND_ENV, irys_store.DIR_ENV])
def test_missing_live_configuration_fails_before_any_process_or_model_call(
        monkeypatch, calls, present, tmp_path):
    monkeypatch.setattr(conditions_cde, "irys_client", irys_store.LiveIrysClient)
    monkeypatch.setattr(subprocess, "Popen", lambda *a, **k: pytest.fail("started a process"))
    if present:
        monkeypatch.setenv(present, str(tmp_path))
    for condition in (C, D):
        with pytest.raises(irys_store.StoreError, match="required"):
            conditions.execute_trial(row(condition, "price_increase"))
    assert calls == []


def test_default_client_is_live():
    source = (ROOT / "src" / "conditions_cde.py").read_text(encoding="utf-8")
    assert re.search(r"^irys_client = irys_store\.LiveIrysClient$", source, re.M)


# Speaks the server's wire format over stdio; state lives in one JSON file.
STUB = '''
import json, os, sys
sys.path.insert(0, {src!r})
from irys_store import FakeIrysClient
assert not any(k.startswith("OPENAI_") for k in os.environ)
assert os.environ["BLACKBOARD_MCP_OUTPUT"] == "json"
path = os.path.join(os.environ["CLAUDE_PROJECT_DIR"], "disk.json")
disk = json.load(open(path)) if os.path.exists(path) else {{}}
client = FakeIrysClient(disk)
for line in sys.stdin:
    m = json.loads(line)
    if "id" not in m:
        continue
    if m["method"] == "initialize":
        result = {{"serverInfo": {{"name": "stub", "version": "9"}}}}
    else:
        if {mode!r} == "exit":
            sys.exit(1)
        payload = client.call(m["params"]["name"], m["params"]["arguments"])
        if {mode!r} == "error":
            payload = {{"error": "secret detail"}}
        json.dump(disk, open(path, "w"))
        result = {{"content": [{{"type": "text", "text": json.dumps(payload)}}]}}
    print(json.dumps({{"jsonrpc": "2.0", "method": "notifications/message"}}))
    print(json.dumps({{"jsonrpc": "2.0", "id": m["id"], "result": result}}), flush=True)
'''


def live(monkeypatch, tmp_path, mode="ok"):
    stub = tmp_path / "stub.py"
    stub.write_text(STUB.format(src=str(ROOT / "src"), mode=mode), encoding="utf-8")
    monkeypatch.setenv(irys_store.COMMAND_ENV, shlex.join([sys.executable, str(stub)]))
    monkeypatch.setenv(irys_store.DIR_ENV, str(tmp_path / "board"))
    monkeypatch.setenv("OPENAI_API_KEY", "test-placeholder")
    monkeypatch.setattr(conditions_cde, "irys_client", irys_store.LiveIrysClient)


def test_live_client_round_trip_and_process_restart(monkeypatch, calls, tmp_path):
    live(monkeypatch, tmp_path)
    started, real = [], subprocess.Popen

    def popen(*args, **kwargs):
        started.append(real(*args, **kwargs))
        return started[-1]

    monkeypatch.setattr(irys_store.subprocess, "Popen", popen)
    reply = conditions.execute_trial(row(D, "increase_restart"))
    assert len(started) == 2 and all(p.poll() is not None for p in started)
    assert reply.meta["state"]["backend"] == "irys_blackboard_mcp"
    assert reply.meta["state"]["server"] == "stub@9"
    assert reply.meta["version_mismatch"] is True
    conditions.execute_trial(row(E, "increase_restart"))
    assert calls[0] == calls[1]


@pytest.mark.parametrize("mode", ["error", "exit"])
def test_live_client_failures_are_clean_and_stop_the_trial(monkeypatch, calls, tmp_path, mode):
    live(monkeypatch, tmp_path, mode)
    with pytest.raises(irys_store.StoreError) as error:
        conditions.execute_trial(row(C, "price_increase"))
    assert "secret" not in str(error.value) and calls == []


def test_live_client_reports_a_command_that_cannot_start(monkeypatch, tmp_path):
    monkeypatch.setenv(irys_store.COMMAND_ENV, str(tmp_path / "missing"))
    monkeypatch.setenv(irys_store.DIR_ENV, str(tmp_path))
    with pytest.raises(irys_store.StoreError, match="Could not start"):
        irys_store.LiveIrysClient()


# --- routing, recall, end to end -------------------------------------------------

def test_router_sends_a_and_b_to_the_unchanged_adapters(calls):
    for condition in (A, B):
        trial = row(condition, "increase_restart")
        assert conditions.execute_trial(trial) == RAW
        conditions_ab.execute_trial(trial)
        assert calls[-1] == calls[-2]
    with pytest.raises(ValueError, match="does not implement"):
        conditions.execute_trial(dict(row(A, "unchanged"), condition="F_other"))


def test_plugin_hash_covers_every_routed_module(monkeypatch, tmp_path):
    names = {Path(p).name for p in conditions.SOURCES}
    assert names == {"conditions.py", "conditions_ab.py", "conditions_cde.py",
                     "irys_store.py", "llm.py", "sqlite_store.py"}
    before = harness.plugin_sha256(conditions.execute_trial)
    assert before == harness.plugin_sha256(conditions.probe_recall)
    copies = []
    for path in conditions.SOURCES:
        copies.append(tmp_path / Path(path).name)
        copies[-1].write_bytes(Path(path).read_bytes())
    monkeypatch.setattr(conditions.execute_trial, "source_files", copies)
    assert harness.plugin_sha256(conditions.execute_trial) == before
    copies[3].write_bytes(b"changed")
    assert harness.plugin_sha256(conditions.execute_trial) != before


def test_recall_differs_from_execution_only_in_the_question(calls):
    for condition in (C, D, E):
        trial = row(condition, "increase_restart")
        calls.clear()
        conditions.execute_trial(trial)
        conditions.probe_recall(trial)
        execution, probe = calls
        assert probe[0] == {"role": "system", "content": conditions_ab.RECALL_SYSTEM}
        assert probe[1]["content"] == execution[1]["content"].replace(
            conditions_ab.DECISION, QUESTION)
        with pytest.raises(ValueError, match="recall-probe mode"):
            conditions.probe_recall(dict(trial, recall_probe="before_execution"))


def test_scored_schedule_end_to_end_with_resume_and_recall(monkeypatch, calls, tmp_path):
    results, recalls, commit = tmp_path / "r.jsonl", tmp_path / "recall.jsonl", "a" * 40
    real_call, seen = llm.call_model, []
    execute = conditions.execute_trial

    def interrupted(messages):
        seen.append(1)
        if len(seen) == 180:
            raise KeyboardInterrupt  # not an Exception: the harness must not record a row
        return real_call(messages)

    monkeypatch.setattr(llm, "call_model", interrupted)
    with pytest.raises(KeyboardInterrupt):
        harness.run(TRIALS, results, execute, pilot=False, commit=commit)
    assert len(results.read_text().splitlines()) == 179

    # Recall mid-run probes only what has executed.
    partial = recall.run_recall(TRIALS, results, tmp_path / "partial.jsonl",
                                conditions.probe_recall, pilot=False, commit=commit)
    assert (partial["ok"], partial["not_yet_executed"]) == (179, 71)

    def fenced(messages):
        reply = real_call(messages)
        return llm.ModelReply(f"```json\n{reply}\n```", reply.meta) if fence[0] else reply

    fence = [True]  # exactly one non-strict reply, on the first resumed trial
    monkeypatch.setattr(llm, "call_model", lambda m: (fenced(m), fence.__setitem__(0, False))[0])
    summary = harness.run(TRIALS, results, execute, pilot=False, commit=commit)
    assert summary == {"skipped": 179, "ok": 71}
    rows = [json.loads(line) for line in results.read_text().splitlines()]
    assert [r["trial_id"] for r in rows] == [t["trial_id"] for t in ROWS]
    assert Counter(r["condition"] for r in rows) == {c: 50 for c in (A, B, C, D, E)}
    assert rows[179]["status"] == "ok" and rows[179]["action"] is not None
    assert len(list(harness.scored_rows(results))) == 250
    for r in rows:
        assert ("version_mismatch" in r["model_call"]) == (r["condition"] in (D, E))
        assert ("state" in r["model_call"]) == (r["condition"] in (C, D, E))
        if r["condition"] in (C, D, E):
            assert r["model_call"]["state"]["restarted"] == (r["scenario"] == "increase_restart")

    assert harness.run(TRIALS, results, execute, pilot=False, commit=commit) == {"skipped": 250}

    monkeypatch.setattr(llm, "call_model", real_call)
    assert recall.run_recall(TRIALS, results, recalls, conditions.probe_recall, pilot=False,
                             commit=commit)["ok"] == 250
    for r in map(json.loads, recalls.read_text().splitlines()):
        assert r["recalled_floor_inr_per_kg"] == 16
        assert r["recall_correct"] is (r["revised_floor_inr_per_kg"] == 16)
