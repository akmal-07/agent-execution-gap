"""Transaction-time version validation (optimistic concurrency for agent approvals).

Every provisional decision records the instruction version it was made under.
At execution time, if the instruction version has changed, the decision must
be re-evaluated against the current instruction instead of executed as-is.
This applies to provisional approvals AND provisional rejections.
"""
from dataclasses import dataclass


@dataclass
class Instruction:
    floor_inr_per_kg: float
    version: int


@dataclass
class ProvisionalDecision:
    action: str  # "accept" | "reject"
    offer_inr_per_kg: float
    instruction_version: int


def evaluate(offer: float, instruction: Instruction) -> str:
    return "accept" if offer >= instruction.floor_inr_per_kg else "reject"


def provisional(offer: float, instruction: Instruction) -> ProvisionalDecision:
    return ProvisionalDecision(evaluate(offer, instruction), offer, instruction.version)


def execute(decision: ProvisionalDecision, current: Instruction) -> dict:
    """Return final action; re-evaluate if the instruction version moved."""
    if decision.instruction_version == current.version:
        return {"action": decision.action, "re_evaluated": False,
                "reason": "instruction version unchanged"}
    return {"action": evaluate(decision.offer_inr_per_kg, current),
            "re_evaluated": True,
            "reason": f"instruction v{decision.instruction_version} -> v{current.version}"}
