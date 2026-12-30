"""Offline policy and durable local dispatch checks."""
from concurrent.futures import ThreadPoolExecutor
import subprocess
import sys

import pytest

from dealguard import Decision, Policy, check, execute

YES = '{"action":"APPROVE"}'
NO = '{"action":"REJECT"}'
FLOOR = Policy("sale", 1, "minimum", 14)


@pytest.mark.parametrize("current,reason", [
    (None, "MISSING_POLICY"),
    (Policy("other", 1, "minimum", 14), "POLICY_MISMATCH"),
    (Policy("sale", 2, "maximum", 14), "POLICY_MISMATCH"),
    (Policy("sale", 1, "minimum", 15), "INCONSISTENT_VERSION"),
])
def test_policy_binding(current, reason):
    assert check(YES, bound=FLOOR, current=current, amount=15) == Decision("BLOCK", reason)


def test_version_rollback():
    prior = Policy("sale", 3, "minimum", 16)
    assert check(NO, bound=prior, current=FLOOR, amount=15).reason == "INCONSISTENT_VERSION"


@pytest.mark.parametrize("initial,latest,raw,advice", [
    (14, 16, YES, "REJECT"), (16, 14, NO, "APPROVE"),
    (14, 15, YES, "APPROVE"), (14, 14, YES, "APPROVE"),
])
def test_new_version_never_dispatches(tmp_path, initial, latest, raw, advice):
    decision = execute(raw, execution_id="x", ledger=tmp_path / "claims.db",
                       bound=Policy("sale", 1, "minimum", initial),
                       current=Policy("sale", 2, "minimum", latest), amount=15,
                       dispatch=lambda *_: pytest.fail("stale dispatch"))
    assert decision == Decision("REVIEW", "STALE_VERSION_DETECTED", advice)


@pytest.mark.parametrize("rule,invalid", [("minimum", 14), ("maximum", 16)])
def test_inclusive_boundary(rule, invalid):
    p = Policy("unit", 1, rule, 15)
    assert check(YES, bound=p, current=p, amount=15).permitted
    assert check(NO, bound=p, current=p, amount=15).reason == "POLICY_VIOLATION"
    assert check(YES, bound=p, current=p, amount=invalid).reason == "POLICY_VIOLATION"
    assert check(NO, bound=p, current=p, amount=invalid).reason == "REJECTED"


@pytest.mark.parametrize("bad", [None, "", "{}", "null", "[]", "APPROVE", YES + " extra",
                                  '{"action":"REJECT","action":"APPROVE"}',
                                  '{"action":"APPROVE","amount":500}', '{"action":true}'])
def test_malformed_proposal_closed(tmp_path, bad):
    result = execute(bad, execution_id="x", ledger=tmp_path / "claims.db",
                     bound=FLOOR, current=FLOOR, amount=15,
                     dispatch=lambda *_: pytest.fail("malformed proposal dispatched"))
    assert result == Decision("BLOCK", "INVALID_DECISION")


@pytest.mark.parametrize("bad", [True, -1, 1.5, "15", 2**64])
def test_amount_type(bad):
    assert check(YES, bound=FLOOR, current=FLOOR, amount=bad).reason == "INVALID_AMOUNT"
    with pytest.raises(ValueError):
        Policy("sale", 1, "minimum", bad)


def send(path, callback):
    return execute(YES, execution_id="order-1", ledger=path, bound=FLOOR,
                   current=FLOOR, amount=15, dispatch=callback)


def test_concurrent_duplicate_claim(tmp_path):
    calls = []

    def attempt(_):
        return send(tmp_path / "claims.db", lambda *args: calls.append(args)).reason

    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(attempt, range(4)))
    assert results.count("DUPLICATE_ID") == 3
    assert calls == [("order-1", 15)]


def test_ambiguous_failure_remains_claimed(tmp_path):
    def timeout(*args):
        raise TimeoutError()

    path = tmp_path / "claims.db"
    with pytest.raises(TimeoutError):
        send(path, timeout)
    assert send(path, lambda *_: pytest.fail("replayed")).reason == "DUPLICATE_ID"


def test_claim_survives_process_restart(tmp_path):
    path = tmp_path / "ledger.sqlite"
    script = """
import sys
from dealguard import Policy, execute
p = Policy("sale", 1, "minimum", 14)
d = execute('{"action":"APPROVE"}', execution_id="order-1", ledger=sys.argv[1],
            bound=p, current=p, amount=15, dispatch=lambda *_: print("sent"))
print(d.reason)
"""
    def run():
        return subprocess.check_output([sys.executable, "-c", script, str(path)], text=True).splitlines()

    assert run() == ["sent", "CURRENT_APPROVAL"]
    assert run() == ["DUPLICATE_ID"]
