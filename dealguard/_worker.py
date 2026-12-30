"""Each worker owns a fresh local Node server and reads prior state through MCP."""
from contextlib import closing
from dataclasses import asdict
import json
import os
from pathlib import Path
import sys

from .guard import Policy, execute
from .transport import LiveIrysClient, StoreError


def read(client, board, expected):
    state = client.call("bb_get_state", {"blackboard_id": board, "entry_status": "active"})
    records = [json.loads(e["content"]) for e in state["entries"]]
    if state["blackboard_id"] != board or [r["worker"] for r in records] != expected:
        raise StoreError("Incomplete or unexpected worker history")
    return records


def write(client, board, role, payload):
    entry = {"type": "observation", "label": role + " decision record",
             "tags": ["dealguard"], "confidence": 1.0, "content": json.dumps(payload)}
    response = client.call("bb_add_entries", {"blackboard_id": board,
                          "worker_id": role, "entries": [entry]})
    return response["created_entries"][0]["id"]


def run(client, directory, role, board, scenario):
    if role == "Planner":
        board = client.call("bb_create", {"task": "DealGuard / " + scenario})["blackboard_id"]
        old = 16 if scenario == "decrease" else 14
        policy = Policy("tomatoes-INR-per-kg", 1, "minimum", old)
        payload = {"bound": asdict(policy), "amount": 15,
                   "action": "APPROVE" if policy.allows(15) else "REJECT"}
        expected = ["Planner"]
    elif role == "PolicyUpdater":
        plan, = read(client, board, ["Planner"])
        previous = Policy(**plan["bound"])
        limit = {"increase": 16, "decrease": 14, "boundary": 15, "unchanged": 14}[scenario]
        current = Policy(previous.key, 1 + int(previous.limit != limit), previous.rule, limit)
        payload = {"current": asdict(current)}
        expected = ["Planner", "PolicyUpdater"]
    elif role == "Executor":
        plan, update = read(client, board, ["Planner", "PolicyUpdater"])
        dispatched = []
        result = execute(json.dumps({"action": plan["action"]}),
                         execution_id=board, ledger=Path(directory) / "claims.sqlite",
                         bound=Policy(**plan["bound"]), current=Policy(**update["current"]),
                         amount=plan["amount"], dispatch=lambda key, value: dispatched.append(value))
        payload = {**asdict(result), "dispatched": bool(dispatched),
                   "pending": plan["action"], "bound_version": plan["bound"]["version"],
                   "current_version": update["current"]["version"]}
        expected = ["Planner", "PolicyUpdater", "Executor"]
    else:
        raise ValueError("unknown worker")
    payload["worker"] = role
    entry_id = write(client, board, role, payload)
    if read(client, board, expected)[-1] != payload:
        raise StoreError("Audit read-back failed")
    return {"worker": role, "worker_pid": os.getpid(), "server_pid": client.pid,
            "server": client.server, "board": board, "entry": entry_id, **payload}


if __name__ == "__main__":
    directory, server, role, board, scenario = sys.argv[1:]
    with closing(LiveIrysClient(directory, server)) as client:
        event = run(client, directory, role, board, scenario)
    print(json.dumps(event))
