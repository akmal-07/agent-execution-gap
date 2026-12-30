"""Explicit integration check. Install the wheel and pinned npm server first."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile


def smoke():
    package = Path(".dealguard/node_modules/@iqidis/blackboard-mcp").resolve()
    assert json.loads((package / "package.json").read_text(encoding="utf-8"))["version"] == "0.2.4"
    server = package / "dist" / "index.js"
    for name, pending, advice in [
        ("increase", "APPROVE", "REJECT"), ("decrease", "REJECT", "APPROVE"),
        ("boundary", "APPROVE", "APPROVE"), ("unchanged", "APPROVE", "APPROVE")
    ]:
        with tempfile.TemporaryDirectory() as directory:
            output = subprocess.check_output(
                [sys.executable, "-m", "dealguard", "demo", "--backend", "irys",
                 "--server", str(server), "--scenario", name, "--keep", "data"],
                cwd=directory, text=True, timeout=120)
            print(name, output, flush=True)
            events = [json.loads(line) for line in output.splitlines()]
            trace, = Path(directory).glob("data/*/trace.json")
            assert json.loads(trace.read_text(encoding="utf-8")) == events
            assert [e["worker"] for e in events] == ["Planner", "PolicyUpdater", "Executor"]
            assert len({e["board"] for e in events}) == 1 and events[0]["board"]
            for key in ("worker_pid", "server_pid", "entry"):
                assert len({e[key] for e in events}) == 3
            final = events[-1]
            assert final["pending"] == pending and final["recommendation"] == advice
            assert final["bound_version"] == 1
            if name == "unchanged":
                assert final["status"] == "ALLOW" and final["dispatched"]
                assert final["current_version"] == 1
            else:
                assert final["status"] == "REVIEW" and not final["dispatched"]
                assert final["reason"] == "STALE_VERSION_DETECTED"
                assert final["current_version"] == 2


if __name__ == "__main__":
    smoke()
