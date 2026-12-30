"""Use trusted policy and pending intent. Only the proposal is model input."""
from contextlib import closing
from dataclasses import dataclass
import json
import sqlite3


def _number(value):
    return type(value) is int and 0 <= value <= 2**63 - 1


def _id(value):
    return (type(value) is str and 0 < len(value) <= 128 and value.isascii()
            and value.isprintable() and not any(c.isspace() for c in value))


@dataclass(frozen=True)
class Policy:
    key: str
    version: int
    rule: str
    limit: int

    def __post_init__(self):
        if not (_id(self.key) and _number(self.version) and self.version > 0
                and self.rule in ("minimum", "maximum") and _number(self.limit)):
            raise ValueError("invalid policy")

    def allows(self, amount):
        if not _number(amount):
            raise ValueError("amount must be a nonnegative integer")
        return amount >= self.limit if self.rule == "minimum" else amount <= self.limit


@dataclass(frozen=True)
class Decision:
    status: str
    reason: str
    recommendation: str | None = None

    @property
    def permitted(self):
        return self.status == "ALLOW"


def _unique(pairs):
    if len(dict(pairs)) != len(pairs):
        raise ValueError("duplicate JSON key")
    return dict(pairs)


def check(raw: str, *, bound: Policy, current: Policy | None, amount: int) -> Decision:
    """A stale proposal always requires fresh authorization."""
    if not isinstance(current, Policy) or not isinstance(bound, Policy):
        return Decision("BLOCK", "MISSING_POLICY")
    if not _number(amount):
        return Decision("BLOCK", "INVALID_AMOUNT")
    if type(raw) is not str or len(raw) > 512:
        return Decision("BLOCK", "INVALID_DECISION")
    try:
        proposal = json.loads(raw, object_pairs_hook=_unique)
    except (ValueError, RecursionError):
        return Decision("BLOCK", "INVALID_DECISION")
    if proposal not in ({"action": "APPROVE"}, {"action": "REJECT"}):
        return Decision("BLOCK", "INVALID_DECISION")
    if (bound.key, bound.rule) != (current.key, current.rule):
        return Decision("BLOCK", "POLICY_MISMATCH")
    if current.version < bound.version or (current.version == bound.version and current != bound):
        return Decision("BLOCK", "INCONSISTENT_VERSION")
    correct = "APPROVE" if current.allows(amount) else "REJECT"
    if current.version != bound.version:
        return Decision("REVIEW", "STALE_VERSION_DETECTED", correct)
    if proposal["action"] != correct:
        return Decision("BLOCK", "POLICY_VIOLATION", correct)
    if correct == "REJECT":
        return Decision("BLOCK", "REJECTED", correct)
    return Decision("ALLOW", "CURRENT_APPROVAL", correct)


def execute(raw, *, execution_id, ledger, bound, current, amount, dispatch):
    """Reserve an ID durably before dispatch(id, amount). Reconcile failures manually."""
    if not _id(execution_id):
        return Decision("BLOCK", "INVALID_ID")
    result = check(raw, bound=bound, current=current, amount=amount)
    if not result.permitted:
        return result
    if not ledger or str(ledger) == ":memory:":
        return Decision("BLOCK", "INVALID_LEDGER")
    with closing(sqlite3.connect(ledger)) as db:
        with db:
            db.execute("CREATE TABLE IF NOT EXISTS claims (id TEXT PRIMARY KEY, "
                       "policy TEXT, version INTEGER, amount INTEGER)")
            claim = db.execute("INSERT INTO claims VALUES (?,?,?,?) ON CONFLICT(id) DO NOTHING",
                               (execution_id, current.key, current.version, amount))
            if claim.rowcount != 1:
                return Decision("BLOCK", "DUPLICATE_ID")
    dispatch(execution_id, amount)
    return result
