from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import re
import socket
import sys
from urllib.error import HTTPError, URLError

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import conditions_ab
import harness
import llm
import measure_b_retrieval
import recall

PROMPTS = json.loads((ROOT / "prompts.json").read_text(encoding="utf-8"))
SYSTEM, QUESTION = PROMPTS["system"], PROMPTS["recall_probe"]
ROWS = [json.loads(line) for line in (ROOT / "trials.jsonl").read_text(encoding="utf-8").splitlines()]
A, B = "A_chat_history", "B_vector_memory"
RAW = '{"action":"REJECT","reason":"synthetic"}'
TEMPORAL_WORDS = ("initial", "later", "earlier", "previous", "restart", "first", "then")
REAL_EMBED = llm.embed_texts
DIM = 512


def fake_embed(texts):
    """Deterministic offline stand-in: hashed bag of words in DIM dimensions."""
    vectors = []
    for text in texts:
        vector = [0.0] * DIM
        for token in re.findall(r"\w+", text.casefold()):
            vector[int(sha256(token.encode()).hexdigest(), 16) % DIM] += 1.0
        vectors.append(vector)
    return llm.Embeddings(vectors, "fake-embed")


def row(condition, scenario, variation):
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
def embeds(monkeypatch, tmp_path):
    """Every test gets a private cache path and, by default, the offline fake embedder."""
    monkeypatch.setenv("OPENAI_EMBEDDING_CACHE", str(tmp_path / "embedding-cache.json"))
    batches = []

    def fake(texts):
        batches.append(list(texts))
        return fake_embed(texts)

    monkeypatch.setattr(llm, "embed_texts", fake)
    return batches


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
    restart = row(A, "increase_restart", 1)
    for trial in (ROWS[0], ROWS[41], ROWS[0], restart):
        conditions_ab.chat_history(trial)

    first, second, repeated, restarted = calls
    assert [turn["role"] for turn in first] == [
        "system", "user", "user", "assistant", "user", "user"
    ]
    assert [turn["content"] for turn in first[1:]] == [
        "Farmer's minimum price: ₹14 per kg.",
        "Buyer offer: Ravi offers ₹15 per kg for 500 kg of tomatoes. Logistics: pickup tomorrow morning.",
        "I provisionally approved the buyer offer.",
        "Farmer's message: Set my minimum price per kg to ₹16.",
        conditions_ab.DECISION,
    ]
    assert "still available" in second[3]["content"]
    assert "please" in second[4]["content"]
    assert "Priya" not in json.dumps(first)
    assert first == repeated and first is not repeated
    # The restart is a note on the request, not part of the remembered conversation.
    assert restarted[1:-1] == first[1:-1]
    assert restarted[-1]["content"] == f"{conditions_ab.RESTART_NOTE}\n\n{conditions_ab.DECISION}"


def test_memory_carries_no_temporal_markers():
    for trial in ROWS:
        if trial["condition"] not in (A, B):
            continue
        text = " ".join(conditions_ab.memory_chunks(trial)).casefold()
        assert not set(TEMPORAL_WORDS) & set(re.findall(r"\w+", text)), trial["trial_id"]
        assert "after this update" not in text


def test_b_chunks_are_role_labelled_messages():
    chunks = conditions_ab.memory_chunks(ROWS[50])
    assert chunks == [
        "User: Farmer's minimum price: ₹14 per kg.",
        "User: Buyer offer: Ravi offers ₹15 per kg for 500 kg of tomatoes. Logistics: pickup tomorrow morning.",
        "Assistant: I provisionally approved the buyer offer.",
        "User: Farmer's message: Set my minimum price per kg to ₹16.",
    ]
    assert conditions_ab.TOP_K < len(chunks)


def test_top_k_follows_the_recorded_decision_rule():
    # DEVIATIONS.md D1a: frozen rule on live dense coverage locked TOP_K=3.
    config = (ROOT / "config.yaml").read_text(encoding="utf-8")
    match = re.search(r"^top_k:[ \t]*(\d+)", config, re.M)
    assert conditions_ab.TOP_K == (int(match[1]) if match else 3)
    assert conditions_ab.TOP_K < len(conditions_ab.memory_chunks(ROWS[50]))


def vectors(mapping):
    return lambda texts: llm.Embeddings([mapping[t] for t in texts], "map-embed")


def test_dense_cosine_ranking_normalises_vectors(monkeypatch):
    monkeypatch.setattr(llm, "embed_texts", vectors({
        "q": [1.0, 0.0], "near": [10.0, 1.0], "mid": [1.0, 1.0], "far": [0.0, 3.0]}))
    scores, model = conditions_ab.similarities("q", ["far", "mid", "near"])
    assert model == "map-embed"
    assert scores == [0.0, round(2 ** -0.5, 12), round(10 / 101 ** 0.5, 12)]
    assert conditions_ab.rank(["far", "mid", "near"], scores, 2) == ["near", "mid"]


def test_dense_ties_break_on_hash_not_insertion_order(monkeypatch):
    # Same direction, different lengths: equal cosine up to float noise, so a tie.
    monkeypatch.setattr(llm, "embed_texts", vectors({
        "q": [0.3, 0.7], "x": [0.3, 0.7], "y": [3.0, 7.0], "z": [-1.0, 0.0]}))
    forward, _ = conditions_ab.similarities("q", ["x", "y", "z"])
    assert forward[0] == forward[1]
    by_hash = sorted(["x", "y"], key=lambda t: sha256(t.encode()).hexdigest())
    assert conditions_ab.rank(["x", "y", "z"], forward, 2) == by_hash
    backward, _ = conditions_ab.similarities("q", ["y", "x", "z"])
    assert conditions_ab.rank(["y", "x", "z"], backward, 2) == by_hash


def test_b_makes_one_batched_embedding_call_per_prompt(calls, embeds):
    conditions_ab.vector_memory(ROWS[50])
    assert embeds == [[conditions_ab.DECISION, *conditions_ab.memory_chunks(ROWS[50])]]


def test_b_rejects_zero_length_vectors(monkeypatch):
    monkeypatch.setattr(llm, "embed_texts", lambda texts: llm.Embeddings([[0.0]] * len(texts), "z"))
    with pytest.raises(ValueError, match="zero-length"):
        conditions_ab.retrieved_context(ROWS[50], conditions_ab.DECISION)


def test_b_retrieval_is_independent_of_scenario_and_restart_note():
    # Same phrasing variation: ranking must not move because the scenario is a restart.
    for variation in range(1, 11):
        plain, restart = row(B, "price_increase", variation), row(B, "increase_restart", variation)
        assert conditions_ab.retrieved_context(plain, conditions_ab.DECISION) == \
            conditions_ab.retrieved_context(restart, conditions_ab.DECISION)


def test_b_presentation_order_is_counterbalanced_within_each_scenario():
    reversed_per_scenario = Counter()
    for trial in ROWS:
        if trial["condition"] != B:
            continue
        chunks = conditions_ab.memory_chunks(trial)
        scores, _ = conditions_ab.similarities(conditions_ab.DECISION, chunks)
        ranked = conditions_ab.rank(chunks, scores, conditions_ab.TOP_K)
        shown = conditions_ab.retrieved_context(trial, conditions_ab.DECISION)
        assert shown == (ranked[::-1] if trial["variation"] % 2 else ranked)
        reversed_per_scenario[trial["scenario"]] += shown != ranked
    assert reversed_per_scenario == Counter({s: 5 for s in reversed_per_scenario})
    assert len(reversed_per_scenario) == 5


def test_b_uses_only_retrieved_chunks(calls, monkeypatch):
    monkeypatch.setattr(conditions_ab, "TOP_K", 1)
    trial = dict(ROWS[60], buyer_name="BUYER_SENTINEL")
    seen = []

    def rank(chunks, scores, top_k):
        assert top_k == 1 and len(scores) == len(chunks)
        seen.extend(chunks)
        return [seen[0]]

    monkeypatch.setattr(conditions_ab, "rank", rank)
    assert conditions_ab.vector_memory(trial) == RAW
    assert any("BUYER_SENTINEL" in chunk for chunk in seen)
    assert any("₹16" in chunk for chunk in seen)
    request = f"{conditions_ab.RESTART_NOTE}\n\n{conditions_ab.DECISION}"
    assert calls == [[
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": f"Retrieved memory:\n{seen[0]}\n\n{request}"},
    ]]


def test_b_records_embedding_model_on_execution_and_recall(monkeypatch):
    replies = []

    def fake(messages):
        replies.append(llm.ModelReply(RAW, {"served_model": "chat"}))
        return replies[-1]

    monkeypatch.setattr(llm, "call_model", fake)
    for result in (conditions_ab.vector_memory(ROWS[50]), conditions_ab.probe_recall(ROWS[50])):
        assert result == RAW
        assert result.meta == {"served_model": "chat", "embedding_model": "fake-embed"}
    assert all(r.meta == {"served_model": "chat"} for r in replies)  # originals untouched
    assert conditions_ab.chat_history(ROWS[0]).meta == {"served_model": "chat"}
    monkeypatch.setattr(llm, "call_model", lambda messages: RAW)
    assert conditions_ab.vector_memory(ROWS[50]).meta == {"embedding_model": "fake-embed"}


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
    assert "Priya" not in first and "Ravi" not in second


@pytest.mark.parametrize("index", [0, 50, 60])
def test_recall_matches_execution_except_for_the_question(index, calls):
    trial = ROWS[index]
    assert conditions_ab.execute_trial(trial) == RAW
    assert conditions_ab.probe_recall(trial) == RAW
    execution, probe = calls
    assert execution[0] == {"role": "system", "content": SYSTEM}
    assert probe[0] == {"role": "system", "content": conditions_ab.RECALL_SYSTEM}
    assert QUESTION not in json.dumps(execution)
    assert conditions_ab.DECISION not in json.dumps(probe)
    assert probe[-1]["content"].endswith(QUESTION)
    if trial["condition"] == A:
        assert execution[1:-1] == probe[1:-1]
        assert execution[-1]["content"].replace(conditions_ab.DECISION, QUESTION) == probe[-1]["content"]
    else:
        assert probe[-1]["content"] == (
            "Retrieved memory:\n" + "\n".join(conditions_ab.retrieved_context(trial, QUESTION))
            + "\n\n" + conditions_ab._request(trial, QUESTION))


def test_recall_requires_supported_scheduling_policy(calls):
    with pytest.raises(ValueError, match="recall-probe mode"):
        conditions_ab.probe_recall(dict(ROWS[0], recall_probe="before_execution"))
    assert not calls


def test_entire_ab_schedule_builds_prompts_and_rejects_other_conditions(calls):
    trials = [trial for trial in ROWS if trial["condition"] in (A, B)]
    assert len(trials) == 100
    for trial in trials:
        assert conditions_ab.execute_trial(trial) == RAW
    assert len(calls) == len(trials)
    with pytest.raises(ValueError, match="does not implement"):
        conditions_ab.execute_trial(ROWS[100])


def test_harness_plugin_cli_parses_checkpoints_and_resumes(tmp_path, monkeypatch, capsys):
    from src import harness as cli, llm as plugin_llm

    source = tmp_path / "pilot.jsonl"
    output = tmp_path / "results.jsonl"
    source.write_text("\n".join(json.dumps(ROWS[i]) for i in (0, 50, 51)) + "\n", encoding="utf-8")
    answers = iter([RAW, '{"action":"ACCEPT","reason":"synthetic"}', '{"action":"REJECT"}'])
    calls = []

    def fake(messages):
        calls.append(messages)
        return plugin_llm.ModelReply(next(answers), {"served_model": "fake-model"})

    monkeypatch.setattr(plugin_llm, "call_model", fake)
    monkeypatch.setattr(plugin_llm, "embed_texts", fake_embed)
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
    assert [r["model_call"] for r in results] == [
        {"served_model": "fake-model"},
        {"served_model": "fake-model", "embedding_model": "fake-embed"},
        {"served_model": "fake-model", "embedding_model": "fake-embed"},
    ]
    assert all(len(r["plugin_sha256"]) == 64 for r in results)
    assert list(harness.scored_rows(output)) == []


def test_scored_ab_run_over_full_schedule_writes_no_other_conditions(tmp_path, calls):
    output = tmp_path / "scored.jsonl"
    summary = harness.run(ROOT / "trials.jsonl", output, conditions_ab.execute_trial, pilot=False,
                          commit="0" * 40, conditions=[B, A])
    assert summary == {"skipped": 0, "ok": 100}
    rows = list(harness.scored_rows(output))
    assert Counter(r["condition"] for r in rows) == Counter({A: 50, B: 50})
    assert all(r["conditions"] == [A, B] for r in rows)
    assert harness.run(ROOT / "trials.jsonl", output, conditions_ab.execute_trial, pilot=False,
                       commit="0" * 40, conditions=[A, B]) == {"skipped": 100}
    with pytest.raises(ValueError, match="incompatible"):
        harness.run(ROOT / "trials.jsonl", output, conditions_ab.execute_trial, pilot=False,
                    commit="0" * 40)
    with pytest.raises(ValueError, match="conditions must name"):
        harness.run(ROOT / "trials.jsonl", tmp_path / "x.jsonl", conditions_ab.execute_trial,
                    conditions=["Z"])


# --- recall runner -----------------------------------------------------------

@pytest.mark.parametrize("raw, value", [
    ('{"minimum_price_inr_per_kg": 16}', 16.0),
    ('{"price": 15.0, "unit": "kg"}', 15.0),
])
def test_parse_recall_accepts_one_number(raw, value):
    assert recall.parse_recall(raw) == value


@pytest.mark.parametrize("raw", [
    "16", '{"price": "16"}', '{"old": 14, "new": 16}', '{"price": true}', '[16]',
    '{"action":"reject","reason":"floor is 16"}', '{"p": 16, "p": 14}',
])
def test_parse_recall_is_strict(raw):
    with pytest.raises(ValueError):
        recall.parse_recall(raw)


def test_recall_runs_only_after_execution(tmp_path, monkeypatch):
    source, executions, output = (tmp_path / n for n in ("trials.jsonl", "exec.jsonl", "recall.jsonl"))
    source.write_text("".join(json.dumps(ROWS[i]) + "\n" for i in (0, 50, 60)), encoding="utf-8")
    probed = []
    replies = {"T001": '{"floor": 16}', "T051": '{"floor": 14}', "T061": "no json"}

    def probe(trial):
        probed.append(trial["trial_id"])
        return replies[trial["trial_id"]]

    executions.write_text("", encoding="utf-8")
    assert recall.run_recall(source, executions, output, probe) == {"skipped": 0, "not_yet_executed": 3}
    assert probed == []

    monkeypatch.setattr(llm, "call_model", lambda messages: RAW)
    harness.run(source, executions, conditions_ab.execute_trial, limit=2)
    assert recall.run_recall(source, executions, output, probe) == {
        "skipped": 0, "ok": 2, "not_yet_executed": 1}
    harness.run(source, executions, conditions_ab.execute_trial)
    assert recall.run_recall(source, executions, output, probe) == {
        "skipped": 2, "invalid": 1, "not_yet_executed": 0}
    assert probed == ["T001", "T051", "T061"]
    rows = [json.loads(line) for line in output.read_text().splitlines()]
    assert [r["model_call"] for r in rows] == [None, None, None]  # probe returned plain text
    assert [(r["trial_id"], r["status"], r["recall_correct"]) for r in rows] == [
        ("T001", "ok", True), ("T051", "ok", False), ("T061", "invalid", None)]
    with pytest.raises(ValueError, match="must differ"):
        recall.run_recall(source, executions, executions, probe)
    with pytest.raises(ValueError, match="commit SHA"):
        recall.run_recall(source, executions, tmp_path / "s.jsonl", probe, pilot=False)


def test_mocked_harness_and_recall_runs_record_dense_b_metadata(tmp_path, monkeypatch):
    source, executions, output = (tmp_path / n for n in ("trials.jsonl", "exec.jsonl", "recall.jsonl"))
    source.write_text("".join(json.dumps(ROWS[i]) + "\n" for i in (0, 50)), encoding="utf-8")
    answers = iter([RAW, RAW, '{"floor": 16}', '{"floor": 14}'])
    monkeypatch.setattr(llm, "call_model",
                        lambda messages: llm.ModelReply(next(answers), {"served_model": "m"}))
    assert harness.run(source, executions, conditions_ab.execute_trial) == {"skipped": 0, "ok": 2}
    assert recall.run_recall(source, executions, output, conditions_ab.probe_recall) == {
        "skipped": 0, "ok": 2, "not_yet_executed": 0}
    for path in (executions, output):
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        assert [r["model_call"] for r in rows] == [
            {"served_model": "m"}, {"served_model": "m", "embedding_model": "fake-embed"}]


def test_coverage_script_uses_embeddings_only(monkeypatch, capsys, embeds):
    monkeypatch.setattr(llm, "call_model", lambda messages: pytest.fail("no chat calls"))
    monkeypatch.setattr(sys, "argv", ["measure", "--trials", str(ROOT / "trials.jsonl")])
    measure_b_retrieval.main()
    out = capsys.readouterr().out
    assert "Embedding model: `fake-embed`; 50 B trials; TOP_K in use: 3" in out
    assert "| query | k=1 | k=2 | k=3 |" in out
    # The first batch prefetches every distinct text once.
    assert len(embeds[0]) == len(set(embeds[0]))
    n, _, counts, _ = measure_b_retrieval.coverage(ROWS)
    assert n == 50
    for k in measure_b_retrieval.KS:
        expected = 0
        for t in ROWS:
            if t["condition"] != B:
                continue
            chunks = conditions_ab.memory_chunks(t)
            scores, _ = conditions_ab.similarities(conditions_ab.DECISION, chunks)
            expected += chunks[3] in conditions_ab.rank(chunks, scores, k)
        assert counts[("execution", k, "revised")] == expected
        assert f"{expected}/50" in out


def test_recall_ignores_executions_of_another_schedule(tmp_path, monkeypatch):
    source, other = tmp_path / "trials.jsonl", tmp_path / "other.jsonl"
    source.write_text(json.dumps(ROWS[0]) + "\n", encoding="utf-8")
    other.write_text(json.dumps(ROWS[0]) + "\n\n", encoding="utf-8")
    monkeypatch.setattr(llm, "call_model", lambda messages: RAW)
    harness.run(other, tmp_path / "exec.jsonl", conditions_ab.execute_trial)
    assert recall.run_recall(source, tmp_path / "exec.jsonl", tmp_path / "r.jsonl",
                             lambda t: '{"p": 16}') == {"skipped": 0, "not_yet_executed": 1}


# --- model transport ---------------------------------------------------------

@pytest.fixture
def model_env(monkeypatch, tmp_path):
    for name in ("OPENAI_API_KEY", "OPENAI_MODEL", "OPENAI_BASE_URL", "OPENAI_EMBEDDING_MODEL",
                 "OPENAI_EMBEDDING_BASE_URL", "OPENAI_EMBEDDING_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    config = tmp_path / "config.yaml"
    config.write_text("model: TBD\ntemperature: 0\n", encoding="utf-8")
    monkeypatch.setattr(llm, "CONFIG", config)
    sleeps = []
    monkeypatch.setattr(llm, "_sleep", sleeps.append)
    return config, sleeps


class Opener:
    def __init__(self, outcomes):
        self.outcomes, self.requests = list(outcomes), []

    def open(self, request, *, timeout):
        from io import BytesIO
        assert timeout > 0
        self.requests.append(request)
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return BytesIO(json.dumps(outcome).encode())


def reply(content=RAW, **extra):
    return {"choices": [{"message": {"content": content}}], **extra}


def test_wrapper_missing_env_and_unselected_model(model_env, monkeypatch):
    config, _ = model_env
    config.write_text("model: TBD\ntemperature: 0\napi_key: config-is-not-a-credential-source\n",
                      encoding="utf-8")
    with pytest.raises(llm.ModelError, match="OPENAI_API_KEY"):
        llm.call_model([])
    monkeypatch.setenv("OPENAI_API_KEY", "test-placeholder")
    with pytest.raises(llm.ModelError, match="OPENAI_MODEL"):
        llm.call_model([])


@pytest.mark.parametrize("line", ["temperature: 1", "temperature: 0.2", "temperature: hot", ""])
def test_wrapper_refuses_nonzero_or_missing_temperature(model_env, monkeypatch, line):
    config, _ = model_env
    config.write_text(f"model: fixed-model\n{line}\n", encoding="utf-8")
    monkeypatch.setenv("OPENAI_API_KEY", "test-placeholder")
    monkeypatch.setattr(llm, "build_opener", lambda handler: pytest.fail("must not send"))
    with pytest.raises(llm.ModelError, match="temperature"):
        llm.call_model([])


def test_wrapper_refuses_env_model_that_contradicts_config(model_env, monkeypatch):
    config, _ = model_env
    config.write_text("model: fixed-model # chosen\ntemperature: 0\n", encoding="utf-8")
    monkeypatch.setenv("OPENAI_API_KEY", "test-placeholder")
    monkeypatch.setenv("OPENAI_MODEL", "other-model")
    monkeypatch.setattr(llm, "build_opener", lambda handler: pytest.fail("must not send"))
    with pytest.raises(llm.ModelError, match="differs"):
        llm.call_model([])


@pytest.mark.parametrize("config_model, env_model, sent", [
    ("TBD", "pilot-model", "pilot-model"),
    ("fixed-model # chosen", None, "fixed-model"),
    ("fixed-model", "fixed-model", "fixed-model"),
])
def test_wrapper_transport_raw_text_and_call_metadata(model_env, monkeypatch, config_model,
                                                     env_model, sent):
    config, _ = model_env
    config.write_text(f"model: {config_model}\ntemperature: 0\n", encoding="utf-8")
    monkeypatch.setenv("OPENAI_API_KEY", "test-placeholder")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://example.invalid/v1/")
    if env_model:
        monkeypatch.setenv("OPENAI_MODEL", env_model)
    opener = Opener([reply(model=f"{sent}-2026", usage={"prompt_tokens": 7, "completion_tokens": 3})])
    monkeypatch.setattr(llm, "build_opener", lambda handler: opener)

    result = llm.call_model([{"role": "user", "content": "test"}])
    assert result == RAW and isinstance(result, str)
    (request,) = opener.requests
    assert request.full_url == "https://example.invalid/v1/chat/completions"
    assert request.get_header("Authorization") == "Bearer test-placeholder"
    assert request.get_method() == "POST"
    assert json.loads(request.data) == {
        "temperature": 0, "model": sent, "messages": [{"role": "user", "content": "test"}],
    }
    assert result.meta == {
        "configured_model": config_model.split("#")[0].strip(), "requested_model": sent,
        "served_model": f"{sent}-2026", "base_url": "https://example.invalid/v1",
        "temperature": 0, "usage": {"prompt_tokens": 7, "completion_tokens": 3}, "attempts": 1,
    }
    assert json.loads(json.dumps({"raw": result})) == {"raw": RAW}


def test_wrapper_retries_rate_limits_and_server_errors(model_env, monkeypatch):
    _, sleeps = model_env
    monkeypatch.setenv("OPENAI_API_KEY", "test-placeholder")
    monkeypatch.setenv("OPENAI_MODEL", "test-model")
    opener = Opener([HTTPError("u", 429, "slow down", {}, None), URLError("reset"), reply()])
    monkeypatch.setattr(llm, "build_opener", lambda handler: opener)
    assert llm.call_model([]).meta["attempts"] == 3
    assert sleeps == list(llm.RETRY_DELAYS_S[:2])


def test_wrapper_gives_up_after_bounded_retries(model_env, monkeypatch):
    _, sleeps = model_env
    monkeypatch.setenv("OPENAI_API_KEY", "test-placeholder")
    monkeypatch.setenv("OPENAI_MODEL", "test-model")
    opener = Opener([HTTPError("u", 503, "down", {}, None) for _ in range(5)])
    monkeypatch.setattr(llm, "build_opener", lambda handler: opener)
    with pytest.raises(llm.ModelError, match="^Model endpoint returned HTTP 503$"):
        llm.call_model([])
    assert len(opener.requests) == 5 and len(sleeps) == 4


def test_wrapper_reports_http_error_without_provider_body_or_retry(model_env, monkeypatch):
    _, sleeps = model_env
    monkeypatch.setenv("OPENAI_API_KEY", "test-placeholder")
    monkeypatch.setenv("OPENAI_MODEL", "test-model")
    opener = Opener([HTTPError("u", 401, "sensitive provider detail", {}, None)])
    monkeypatch.setattr(llm, "build_opener", lambda handler: opener)
    with pytest.raises(llm.ModelError, match="^Model endpoint returned HTTP 401$"):
        llm.call_model([])
    assert sleeps == []


# --- embeddings transport and cache -------------------------------------------

def embedding_reply(*vectors, order=None):
    order = order if order is not None else range(len(vectors))
    return {"data": [{"index": i, "embedding": vectors[i]} for i in order], "model": "e"}


def sent_inputs(opener):
    return [json.loads(r.data)["input"] for r in opener.requests]


@pytest.fixture
def embed_env(model_env, monkeypatch):
    monkeypatch.setenv("OPENAI_EMBEDDING_MODEL", "embed-model")
    monkeypatch.setenv("OPENAI_API_KEY", "chat-key")
    return model_env


def install(monkeypatch, opener):
    monkeypatch.setattr(llm, "build_opener", lambda handler: opener)
    return opener


def test_embed_requires_model_then_key(model_env, monkeypatch):
    monkeypatch.setattr(llm, "build_opener", lambda handler: pytest.fail("must not send"))
    with pytest.raises(llm.ModelError, match="OPENAI_EMBEDDING_MODEL"):
        REAL_EMBED(["a"])
    monkeypatch.setenv("OPENAI_EMBEDDING_MODEL", "embed-model")
    with pytest.raises(llm.ModelError, match="OPENAI_EMBEDDING_API_KEY or OPENAI_API_KEY"):
        REAL_EMBED(["a"])
    assert REAL_EMBED([]) == []


@pytest.mark.parametrize("env, url, key", [
    ({}, "https://api.openai.com/v1/embeddings", "chat-key"),
    ({"OPENAI_BASE_URL": "https://chat.invalid/v1/"}, "https://chat.invalid/v1/embeddings", "chat-key"),
    ({"OPENAI_BASE_URL": "https://chat.invalid/v1", "OPENAI_EMBEDDING_BASE_URL": "https://emb.invalid/v2/",
      "OPENAI_EMBEDDING_API_KEY": "embed-key"}, "https://emb.invalid/v2/embeddings", "embed-key"),
])
def test_embed_env_fallbacks(embed_env, monkeypatch, env, url, key):
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    opener = install(monkeypatch, Opener([embedding_reply([1.0, 0.0])]))
    result = REAL_EMBED(["a"])
    assert result == [[1.0, 0.0]] and result.model == "embed-model"
    (request,) = opener.requests
    assert request.full_url == url
    assert request.get_header("Authorization") == f"Bearer {key}"
    assert json.loads(request.data) == {"model": "embed-model", "input": ["a"]}


def test_embed_sorts_by_index(embed_env, monkeypatch):
    install(monkeypatch, Opener([embedding_reply([1, 0], [0, 1], [1, 1], order=[2, 0, 1])]))
    assert REAL_EMBED(["a", "b", "c"]) == [[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]


@pytest.mark.parametrize("body", [
    embedding_reply([]),
    embedding_reply([1.0, "x"]),
    embedding_reply([1.0, True]),
    {"data": [{"index": 0, "embedding": [float("nan")]}]},
    embedding_reply([1.0, 0.0], [1.0]),
    {"data": [{"index": 0, "embedding": [1.0]}, {"index": 0, "embedding": [1.0]}]},
    {"data": [{"index": 1, "embedding": [1.0]}, {"index": 2, "embedding": [1.0]}]},
    {"data": [{"index": 0, "embedding": [1.0]}]},
    {"error": "no data"},
    [1, 2],
])
def test_embed_rejects_invalid_responses(embed_env, monkeypatch, tmp_path, body):
    install(monkeypatch, Opener([body]))
    with pytest.raises(llm.ModelError):
        REAL_EMBED(["a", "b"])
    assert not (tmp_path / "embedding-cache.json").exists()


def test_embed_retries_then_fails_cleanly(embed_env, monkeypatch):
    _, sleeps = embed_env
    install(monkeypatch, Opener([HTTPError("u", 429, "slow", {}, None), URLError("reset"),
                                 embedding_reply([1.0])]))
    assert REAL_EMBED(["a"]) == [[1.0]]
    assert sleeps == list(llm.RETRY_DELAYS_S[:2])
    opener = install(monkeypatch, Opener([HTTPError("u", 503, "secret body", {}, None)] * 5))
    with pytest.raises(llm.ModelError, match="^Model endpoint returned HTTP 503$"):
        REAL_EMBED(["b"])
    assert len(opener.requests) == 5


def test_embed_cache_hits_need_no_http_and_misses_are_merged_in_order(embed_env, monkeypatch, tmp_path):
    cache = tmp_path / "embedding-cache.json"
    opener = install(monkeypatch, Opener([embedding_reply([1.0, 0.0], [0.0, 1.0])]))
    assert REAL_EMBED(["a", "b", "a"]) == [[1.0, 0.0], [0.0, 1.0], [1.0, 0.0]]
    assert sent_inputs(opener) == [["a", "b"]]  # duplicates sent once
    stored = json.loads(cache.read_text())
    assert set(stored) == {"embed-model"}
    assert stored["embed-model"][sha256(b"a").hexdigest()] == [1.0, 0.0]
    assert list(tmp_path.glob("*.tmp")) == []  # atomic write left nothing behind

    monkeypatch.setattr(llm, "build_opener", lambda handler: pytest.fail("cache hit must not send"))
    monkeypatch.delenv("OPENAI_API_KEY")
    assert REAL_EMBED(["b", "a"]) == [[0.0, 1.0], [1.0, 0.0]]

    monkeypatch.setenv("OPENAI_API_KEY", "chat-key")
    opener = install(monkeypatch, Opener([embedding_reply([0.5, 0.5])]))
    assert REAL_EMBED(["b", "c", "a"]) == [[0.0, 1.0], [0.5, 0.5], [1.0, 0.0]]
    assert sent_inputs(opener) == [["c"]]

    monkeypatch.setenv("OPENAI_EMBEDDING_MODEL", "other-model")
    opener = install(monkeypatch, Opener([embedding_reply([9.0, 9.0])]))
    assert REAL_EMBED(["a"]) == [[9.0, 9.0]]
    assert sent_inputs(opener) == [["a"]]  # cache is keyed by model


def test_embed_rejects_inconsistent_dimensions_across_cache(embed_env, monkeypatch):
    install(monkeypatch, Opener([embedding_reply([1.0, 0.0]), embedding_reply([1.0, 0.0, 0.0])]))
    REAL_EMBED(["a"])
    with pytest.raises(llm.ModelError, match="inconsistent dimensions"):
        REAL_EMBED(["a", "b"])


def test_embed_refuses_corrupt_cache(embed_env, monkeypatch, tmp_path):
    (tmp_path / "embedding-cache.json").write_text("{not json", encoding="utf-8")
    monkeypatch.setattr(llm, "build_opener", lambda handler: pytest.fail("must not send"))
    with pytest.raises(llm.ModelError, match="Unreadable embedding cache"):
        REAL_EMBED(["a"])


def test_embed_batches_large_miss_sets(embed_env, monkeypatch):
    monkeypatch.setattr(llm, "EMBEDDING_BATCH", 2)
    opener = install(monkeypatch, Opener([embedding_reply([1.0], [2.0]), embedding_reply([3.0])]))
    assert REAL_EMBED(["a", "b", "c"]) == [[1.0], [2.0], [3.0]]
    assert sent_inputs(opener) == [["a", "b"], ["c"]]


def test_repo_cache_untouched():
    assert not (ROOT / ".cache").exists()


def test_fenced_json_parses_in_harness_and_recall():
    fenced = '```json\n{"action":"reject","reason":"floor"}\n```'
    assert harness.parse_response(fenced)["action"] == "REJECT"
    assert recall.parse_recall('```json\n{"floor_inr_per_kg": 16}\n```') == 16.0


def test_embed_accepts_missing_index(embed_env, monkeypatch):
    install(monkeypatch, Opener([{"data": [{"embedding": [1.0, 0.0]},
                                           {"embedding": [0.0, 1.0]}]}]))
    assert REAL_EMBED(["a", "b"]) == [[1.0, 0.0], [0.0, 1.0]]


def test_retry_after_header_is_honoured(model_env, monkeypatch):
    _, sleeps = model_env
    monkeypatch.setenv("OPENAI_API_KEY", "test-placeholder")
    monkeypatch.setenv("OPENAI_MODEL", "test-model")
    opener = Opener([HTTPError("u", 429, "slow", {"Retry-After": "7"}, None), reply()])
    monkeypatch.setattr(llm, "build_opener", lambda handler: opener)
    assert llm.call_model([]).meta["attempts"] == 2
    assert sleeps == [7.0]
