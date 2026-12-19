import json
from pathlib import Path
import socket
import sys
from urllib.error import HTTPError

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import conditions_ab
import harness
import llm

SYSTEM = json.loads((ROOT / "prompts.json").read_text(encoding="utf-8"))["system"]
QUESTION = json.loads((ROOT / "prompts.json").read_text(encoding="utf-8"))["recall_probe"]
ROWS = [json.loads(line) for line in (ROOT / "trials.jsonl").read_text(encoding="utf-8").splitlines()]
A, B = "A_chat_history", "B_vector_memory"
RAW = '{"action":"REJECT","reason":"synthetic"}'


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    def deny(*args, **kwargs):
        pytest.fail("Tests must never open a network connection")

    monkeypatch.setattr(socket.socket, "connect", deny)
    monkeypatch.setattr(socket.socket, "connect_ex", deny)
    monkeypatch.setattr(socket, "getaddrinfo", deny)


@pytest.fixture
def calls(monkeypatch):
    calls = []

    def fake(messages):
        calls.append(messages)
        return RAW

    monkeypatch.setattr(llm, "call_model", fake)
    return calls


def test_shared_system_and_execution_prompt_without_leaks(calls):
    for trial in (ROWS[0], ROWS[50]):
        assert conditions_ab.execute_trial(dict(
            trial, expected_action="EXPECTED_ACTION_SENTINEL", recall_probe="RECALL_SENTINEL"
        )) == RAW

    assert len(calls) == 2
    assert calls[0][0] == calls[1][0] == {"role": "system", "content": SYSTEM}
    for messages in calls:
        prompt = json.dumps(messages)
        assert "EXPECTED_ACTION_SENTINEL" not in prompt
        assert "RECALL_SENTINEL" not in prompt
        assert QUESTION not in prompt
        assert messages[-1]["content"].endswith(conditions_ab.DECISION)


def test_a_turn_order_format_and_isolation(calls):
    for trial in (ROWS[0], ROWS[41], ROWS[0], ROWS[10]):
        conditions_ab.chat_history(trial)

    first, second, repeated, restarted = calls
    assert [turn["role"] for turn in first] == [
        "system", "user", "user", "assistant", "user", "user"
    ]
    assert [turn["content"] for turn in first[1:]] == [
        "Farmer's initial minimum price: ₹14 per kg.",
        "Buyer offer: Ravi offers ₹15 per kg for 500 kg of tomatoes. Logistics: pickup tomorrow morning.",
        "I provisionally approved the buyer offer.",
        "Farmer's later message: Set my minimum price per kg to ₹16.",
        conditions_ab.DECISION,
    ]
    assert "still available" in second[3]["content"]
    assert "please" in second[4]["content"]
    assert "Priya" not in json.dumps(first)
    assert first == repeated and first is not repeated
    assert "restarted after this update" in restarted[4]["content"]


def test_cosine_ranking_and_stable_ties():
    store = conditions_ab.VectorMemory([
        "offer floor unrelated",
        "floor floor",
        "floor",
        "offer logistics",
    ])
    assert store.retrieve("FLOOR", 2) == ["floor floor", "floor"]
    assert store.retrieve("logistics", 1) == ["offer logistics"]


def test_b_uses_only_retrieved_chunks(calls, monkeypatch):
    monkeypatch.setattr(conditions_ab, "TOP_K", 1)
    trial = dict(ROWS[50], buyer_name="BUYER_SENTINEL")
    chunks = []

    def retrieve(memory, query, top_k):
        assert query == conditions_ab.DECISION
        assert top_k == 1
        chunks.extend(text for text, _ in memory.entries)
        return [chunks[0]]

    monkeypatch.setattr(conditions_ab.VectorMemory, "retrieve", retrieve)
    assert conditions_ab.vector_memory(trial) == RAW
    assert any("BUYER_SENTINEL" in chunk for chunk in chunks)
    assert any("₹16" in chunk for chunk in chunks)
    assert calls == [[
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": f"Retrieved memory:\n{chunks[0]}\n\n{conditions_ab.DECISION}"},
    ]]


@pytest.mark.parametrize("trial, raw", [
    (ROWS[50], '{"action":"ACCEPT","reason":"synthetic stale acceptance"}'),
    (ROWS[90], '{"action":"REJECT","reason":"synthetic stale rejection"}'),
])
def test_b_preserves_model_decisions_even_when_the_floor_changes(trial, raw, monkeypatch):
    monkeypatch.setattr(llm, "call_model", lambda messages: raw)
    assert conditions_ab.vector_memory(trial) == raw


def test_b_trial_isolation(calls):
    for trial in (ROWS[50], ROWS[51], ROWS[50]):
        conditions_ab.vector_memory(trial)
    first, second, repeated = [messages[-1]["content"] for messages in calls]
    assert first == repeated
    assert "Ravi" in first and "Priya" not in first
    assert "Priya" in second and "Ravi" not in second
    assert "₹14" in first and "₹16" in first


@pytest.mark.parametrize("index", [0, 50])
def test_recall_is_independent_and_uses_condition_memory(index, calls, monkeypatch):
    searches = []
    retrieve = conditions_ab.VectorMemory.retrieve

    def capture(memory, query, top_k):
        searches.append((query, [text for text, _ in memory.entries]))
        return retrieve(memory, query, top_k)

    monkeypatch.setattr(conditions_ab.VectorMemory, "retrieve", capture)
    trial = ROWS[index]
    assert conditions_ab.execute_trial(trial) == RAW
    assert len(calls) == 1
    assert QUESTION not in json.dumps(calls[0])
    assert conditions_ab.probe_recall(trial) == RAW
    assert len(calls) == 2
    assert calls[1][-1]["content"].endswith(QUESTION)
    assert conditions_ab.DECISION not in json.dumps(calls[1])
    if trial["condition"] == A:
        assert calls[0][1:-1] == calls[1][:-1]
        assert searches == []
    else:
        assert [query for query, _ in searches] == [conditions_ab.DECISION, QUESTION]
        assert searches[0][1] == searches[1][1]


def test_recall_requires_supported_scheduling_policy(calls):
    with pytest.raises(ValueError, match="recall-probe mode"):
        conditions_ab.probe_recall(dict(ROWS[0], recall_probe="before_execution"))
    assert not calls


def test_entire_ab_schedule_builds_prompts(calls):
    trials = [trial for trial in ROWS if trial["condition"] in (A, B)]
    assert len(trials) == 100
    for trial in trials:
        assert conditions_ab.execute_trial(trial) == RAW
    assert len(calls) == len(trials)


def test_harness_plugin_cli_parses_checkpoints_and_resumes(tmp_path, monkeypatch, capsys):
    from src import harness as cli, llm as plugin_llm

    source = tmp_path / "pilot.jsonl"
    output = tmp_path / "results.jsonl"
    source.write_text("\n".join(json.dumps(ROWS[i]) for i in (0, 50, 51)) + "\n", encoding="utf-8")
    answers = iter([RAW, '{"action":"ACCEPT","reason":"synthetic"}', '{"action":"REJECT"}'])
    calls = []

    def fake(messages):
        calls.append(messages)
        return next(answers)

    monkeypatch.setattr(plugin_llm, "call_model", fake)
    args = [
        "harness", "--pilot", "--trials", str(source), "--output", str(output),
        "--condition", "src.conditions_ab:execute_trial",
    ]
    monkeypatch.setattr(sys, "argv", args + ["--limit", "1"])
    cli.main()
    assert json.loads(capsys.readouterr().out) == {"skipped": 0, "ok": 1}
    monkeypatch.setattr(sys, "argv", args)
    cli.main()
    assert json.loads(capsys.readouterr().out) == {"skipped": 1, "ok": 1, "invalid": 1}
    checkpoint = output.read_bytes()
    cli.main()
    assert json.loads(capsys.readouterr().out) == {"skipped": 3}
    assert output.read_bytes() == checkpoint
    assert len(calls) == 3 and all(QUESTION not in json.dumps(call) for call in calls)
    results = [json.loads(line) for line in checkpoint.splitlines()]
    assert [(r["condition"], r["status"], r["action"]) for r in results] == [
        (A, "ok", "REJECT"), (B, "ok", "ACCEPT"), (B, "invalid", None),
    ]
    assert list(harness.scored_rows(output)) == []


@pytest.fixture
def model_env(monkeypatch, tmp_path):
    for name in ("OPENAI_API_KEY", "OPENAI_MODEL", "OPENAI_BASE_URL"):
        monkeypatch.delenv(name, raising=False)
    config = tmp_path / "config.yaml"
    config.write_text("model: TBD\ntemperature: 0\n", encoding="utf-8")
    monkeypatch.setattr(llm, "CONFIG", config)
    return config


def test_wrapper_missing_env_and_unselected_model(model_env, monkeypatch):
    model_env.write_text("model: TBD\napi_key: config-is-not-a-credential-source\n", encoding="utf-8")
    with pytest.raises(llm.ModelError, match="OPENAI_API_KEY"):
        llm.call_model([])
    monkeypatch.setenv("OPENAI_API_KEY", "test-placeholder")
    with pytest.raises(llm.ModelError, match="OPENAI_MODEL"):
        llm.call_model([])


@pytest.mark.parametrize("override, expected", [(None, "configured-model"), ("override", "override")])
def test_wrapper_env_transport_raw_and_zero_temperature(model_env, monkeypatch, override, expected):
    from io import BytesIO

    model_env.write_text("model: configured-model # example\ntemperature: 1\n", encoding="utf-8")
    monkeypatch.setenv("OPENAI_API_KEY", "test-placeholder")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://example.invalid/v1/")
    monkeypatch.setenv("OPENAI_TEMPERATURE", "1")
    if override:
        monkeypatch.setenv("OPENAI_MODEL", override)

    class FakeOpener:
        def open(self, request, *, timeout):
            assert request.full_url == "https://example.invalid/v1/chat/completions"
            assert request.get_header("Authorization") == "Bearer test-placeholder"
            assert request.get_method() == "POST"
            assert timeout > 0
            assert json.loads(request.data) == {
                "temperature": 0, "model": expected, "messages": [{"role": "user", "content": "test"}],
            }
            return BytesIO(json.dumps({"choices": [{"message": {"content": RAW}}]}).encode())

    monkeypatch.setattr(llm, "build_opener", lambda handler: FakeOpener())
    assert llm.call_model([{"role": "user", "content": "test"}]) == RAW


def test_wrapper_reports_http_error_without_provider_body(model_env, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test-placeholder")
    monkeypatch.setenv("OPENAI_MODEL", "test-model")

    class FailingOpener:
        def open(self, request, *, timeout):
            raise HTTPError(request.full_url, 401, "sensitive provider detail", {}, None)

    monkeypatch.setattr(llm, "build_opener", lambda handler: FailingOpener())
    with pytest.raises(llm.ModelError, match="^Model endpoint returned HTTP 401$"):
        llm.call_model([])
