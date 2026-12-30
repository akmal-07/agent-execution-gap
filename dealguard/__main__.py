"""Run the local Blackboard handoff without a language model."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import uuid


def demo(server, directory, scenario):
    board = ""
    events = []
    for role in ("Planner", "PolicyUpdater", "Executor"):
        # Each worker closes its MCP process and exits before the next starts.
        worker = subprocess.run([sys.executable, "-m", "dealguard._worker",
                                 str(directory), str(server), role, board,
                                 "" if role == "Executor" else scenario],
                                check=True, stdout=subprocess.PIPE, text=True, encoding="utf-8")
        event = json.loads(worker.stdout)
        if board and board != event["board"]:
            raise RuntimeError("Board changed across restart")
        board = event["board"]
        events.append(event)
        print(json.dumps(event), flush=True)
    return events


def main():
    parser = argparse.ArgumentParser(prog="dealguard")
    sub = parser.add_subparsers(dest="command", required=True)
    cmd = sub.add_parser("demo", help="run three sequential workers against local Irys MCP")
    cmd.add_argument("--backend", choices=["irys"], default="irys")
    cmd.add_argument("--scenario", choices=["increase", "decrease", "boundary", "unchanged"],
                     default="increase")
    cmd.add_argument("--server", type=Path, default=Path(
        ".dealguard/node_modules/@iqidis/blackboard-mcp/dist/index.js"))
    cmd.add_argument("--keep", type=Path, help="save a new board directory and trace under this path")
    args = parser.parse_args()
    server = args.server.resolve()
    if not server.is_file():
        parser.error("Install with npm install --prefix .dealguard @iqidis/blackboard-mcp@0.2.4 "
                     "or pass --server PATH/TO/dist/index.js")
    if args.keep:
        directory = args.keep.resolve() / uuid.uuid4().hex
        directory.mkdir(parents=True)
        events = demo(server, directory, args.scenario)
        trace = directory / "trace.json"
        trace.write_text(json.dumps(events, indent=2) + "\n", encoding="utf-8")
        print(f"Trace: {trace}", file=sys.stderr)
    else:
        with tempfile.TemporaryDirectory(prefix="dealguard-") as temp:
            demo(server, temp, args.scenario)


if __name__ == "__main__":
    main()
