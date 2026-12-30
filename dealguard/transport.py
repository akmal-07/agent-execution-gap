"""Standalone stdio adapter based on the benchmark Irys client."""
import json
import os
from pathlib import Path
import queue
import subprocess
import threading

TIMEOUT_S = 30
PROTOCOL_VERSION = "2025-03-26"
class StoreError(RuntimeError):
    """State-store configuration, transport, or response failure."""


class LiveIrysClient:
    """Minimal MCP stdio client. One server process per client."""

    backend = "irys_blackboard_mcp"

    def __init__(self, directory, server):
        root = Path(directory).resolve()
        root.mkdir(parents=True, exist_ok=True)
        # The server needs no model credentials, so it is not given any.
        env = {k: v for k, v in os.environ.items()
               if k.upper() in {"PATH", "HOME", "SYSTEMROOT", "TEMP", "TMP", "USERPROFILE"}}
        env.update(CLAUDE_PROJECT_DIR=str(root), BLACKBOARD_MCP_OUTPUT="json")
        try:
            self._process = subprocess.Popen(
                ["node", str(server)], cwd=root, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL, env=env, text=True, encoding="utf-8")
        except (OSError, ValueError):
            raise StoreError("Could not start the Irys Blackboard server") from None
        self._id = 0
        self._lines = queue.Queue()
        threading.Thread(target=self._read, daemon=True).start()
        try:
            hello = self._request("initialize", {
                "protocolVersion": PROTOCOL_VERSION, "capabilities": {},
                "clientInfo": {"name": "dealguard", "version": "1"}})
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

    @property
    def pid(self):
        return self._process.pid
