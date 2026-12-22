"""Irys Blackboard storage for Conditions C and D.

The backend is the Blackboard MCP server from Irys Stateful Swarms
(npm: @iqidis/blackboard-mcp), a local stdio process that persists typed entries
under <dir>/.blackboard/. It has no credentials and no transaction ids: provenance
is the blackboard id plus its entry ids. See DEVIATIONS.md D9.
"""

import json
import os
from pathlib import Path
import queue
import shlex
import subprocess
import threading

COMMAND_ENV = "IRYS_BLACKBOARD_COMMAND"
DIR_ENV = "IRYS_BLACKBOARD_DIR"
TIMEOUT_S = 60
PROTOCOL_VERSION = "2025-03-26"
WORKER = "deal15"
ENTRY_TYPES = {"provisional_decision": "analysis"}  # everything else is an observation


class StoreError(RuntimeError):
    """State-store configuration, transport, or response failure."""


class LiveIrysClient:
    """Minimal MCP stdio client. One server process per client."""

    backend = "irys_blackboard_mcp"

    def __init__(self):
        command = os.getenv(COMMAND_ENV, "").strip()
        directory = os.getenv(DIR_ENV, "").strip()
        missing = [n for n, v in ((COMMAND_ENV, command), (DIR_ENV, directory)) if not v]
        if missing:
            raise StoreError(f"{' and '.join(missing)} required for the Irys Blackboard")
        root = Path(directory).resolve()
        root.mkdir(parents=True, exist_ok=True)
        # The server needs no model credentials, so it is not given any.
        env = {k: v for k, v in os.environ.items() if not k.startswith("OPENAI_")}
        env.update(CLAUDE_PROJECT_DIR=str(root), BLACKBOARD_MCP_OUTPUT="json")
        try:
            self._process = subprocess.Popen(
                shlex.split(command), stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL, env=env, text=True, encoding="utf-8")
        except (OSError, ValueError):
            raise StoreError("Could not start the Irys Blackboard server") from None
        self._id = 0
        self._lines = queue.Queue()
        threading.Thread(target=self._read, daemon=True).start()
        try:
            hello = self._request("initialize", {
                "protocolVersion": PROTOCOL_VERSION, "capabilities": {},
                "clientInfo": {"name": "agent-execution-gap", "version": "1"}})
            info = hello.get("serverInfo") or {}
            self.server = f"{info.get('name')}@{info.get('version')}"
            self._send({"jsonrpc": "2.0", "method": "notifications/initialized"})
        except BaseException:
            self.close()
            raise

    def _read(self):
        for line in self._process.stdout:
            self._lines.put(line)
        self._lines.put(None)

    def _send(self, message):
        try:
            self._process.stdin.write(json.dumps(message) + "\n")
            self._process.stdin.flush()
        except (OSError, ValueError):
            raise StoreError("Irys Blackboard server is not running") from None

    def _request(self, method, params):
        self._id += 1
        self._send({"jsonrpc": "2.0", "id": self._id, "method": method, "params": params})
        while True:
            try:
                line = self._lines.get(timeout=TIMEOUT_S)
            except queue.Empty:
                raise StoreError("Irys Blackboard server timed out") from None
            if line is None:
                raise StoreError("Irys Blackboard server exited")
            try:
                message = json.loads(line)
            except ValueError:
                raise StoreError("Invalid Irys Blackboard response") from None
            if not isinstance(message, dict) or message.get("id") != self._id:
                continue  # notifications
            if not isinstance(message.get("result"), dict):
                raise StoreError(f"Irys Blackboard {method} failed")
            return message["result"]

    def call(self, tool, arguments):
        result = self._request("tools/call", {"name": tool, "arguments": arguments})
        try:
            payload = json.loads(result["content"][0]["text"])
        except (KeyError, IndexError, TypeError, ValueError):
            raise StoreError(f"Invalid Irys Blackboard {tool} response") from None
        if result.get("isError") or not isinstance(payload, dict) or "error" in payload:
            raise StoreError(f"Irys Blackboard {tool} failed")
        return payload

    def close(self):
        process = self._process
        try:
            process.stdin.close()
        except OSError:
            pass
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()


class FakeIrysClient:
    """Deterministic in-memory stand-in for the server, for offline tests only.

    `disk` plays the part of .blackboard/ and outlives a client; everything else is
    lost on close, as it is when the server process exits.
    """

    backend = "fake_irys"
    server = "fake"

    def __init__(self, disk):
        self._disk = disk
        self._open = True

    def call(self, tool, arguments):
        if not self._open:
            raise StoreError("Irys Blackboard server is not running")
        if tool == "bb_create":
            board_id = f"bb{len(self._disk) + 1}"
            self._disk[board_id] = json.dumps({"task": arguments["task"], "entries": []})
            return {"blackboard_id": board_id}
        if tool == "bb_list":
            return {"blackboards": [{"blackboard_id": i, "task": json.loads(b)["task"][:200]}
                                    for i, b in self._disk.items()]}
        if arguments["blackboard_id"] not in self._disk:
            raise StoreError(f"Irys Blackboard {tool} failed")
        board = json.loads(self._disk[arguments["blackboard_id"]])
        if tool == "bb_add_entries":
            created = [dict(e, id=f"e{len(board['entries']) + n}", status="active")
                       for n, e in enumerate(arguments["entries"], 1)]
            board["entries"] += created
            self._disk[arguments["blackboard_id"]] = json.dumps(board)
            return {"created_entries": created}
        if tool == "bb_get_state":
            return {"entries": board["entries"]}
        raise StoreError(f"Unknown Irys Blackboard tool {tool}")

    def close(self):
        self._open = False


class IrysBlackboard:
    """Append/query one trial's records on one blackboard, found by its unique key."""

    def __init__(self, key, connect=LiveIrysClient):
        self._key, self._connect = key, connect
        self._client = connect()
        self.backend, self.server = self._client.backend, self._client.server
        try:
            self.location = self._client.call("bb_create", {"task": key})["blackboard_id"]
        except BaseException:
            self.close()
            raise

    def append(self, record):
        created = self._client.call("bb_add_entries", {
            "blackboard_id": self.location, "worker_id": WORKER,
            "entries": [{"type": ENTRY_TYPES.get(record["kind"], "observation"),
                         "label": record["kind"], "tags": [record["kind"]], "confidence": 1.0,
                         "content": json.dumps(record, ensure_ascii=False)}]})
        try:
            return created["created_entries"][0]["id"]
        except (KeyError, IndexError, TypeError):
            raise StoreError("Irys Blackboard did not create the entry") from None

    def records(self):
        """(record id, record) pairs in append order, read back from the server."""
        state = self._client.call("bb_get_state", {
            "blackboard_id": self.location, "entry_status": "active"})
        try:
            return [(e["id"], json.loads(e["content"])) for e in state["entries"]]
        except (KeyError, TypeError, ValueError):
            raise StoreError("Invalid Irys Blackboard entries") from None

    def restart(self):
        """End the server process, start a new one, and find the board again by key."""
        self._client.close()
        self.location = None
        self._client = self._connect()
        found = [b["blackboard_id"] for b in self._client.call("bb_list", {})["blackboards"]
                 if b["task"] == self._key]
        if len(found) != 1:
            raise StoreError("Blackboard not recovered after restart")
        self.location = found[0]

    def close(self):
        self._client.close()
