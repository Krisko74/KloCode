"""KloCode as an MCP server (stdio): lets Claude, or any MCP client, drive this install.

Add it to Claude Code:   claude mcp add klocode -- klocode --serve-mcp
Add it to Claude Desktop: put {"command": "klocode", "args": ["--serve-mcp"]} under mcpServers.

It runs on the user's own machine with the user's own linked key; Claude only sees the
results it asks for. File edits and shell commands are refused unless allow_edits is true.
"""
from __future__ import annotations

import json
import sys

from . import __version__, link
from .agent import Agent
from .memory import Memory
from .providers import make_provider

PROTOCOL = "2024-11-05"

TOOLS = [
    {"name": "klocode_status",
     "description": "Show the linked Claude account, model provider and memory usage of this KloCode install.",
     "inputSchema": {"type": "object", "properties": {}}},
    {"name": "klocode_ask",
     "description": "Give KloCode a coding task in the project folder and return its final reply. "
                    "Read-only unless allow_edits is true. Uses the user's own model key, not Claude tokens.",
     "inputSchema": {"type": "object", "properties": {
         "prompt": {"type": "string"},
         "allow_edits": {"type": "boolean", "description": "permit file edits and shell commands"}},
         "required": ["prompt"]}},
    {"name": "klocode_memory",
     "description": "List KloCode's saved notes for this project.",
     "inputSchema": {"type": "object", "properties": {}}},
]


def _text(s: str, error: bool = False) -> dict:
    return {"content": [{"type": "text", "text": s}], "isError": error}


def call_tool(name: str, args: dict, cwd: str) -> dict:
    if name == "klocode_status":
        mem = Memory(cwd).status()
        return _text(f"{link.status()}\nmemory: {mem['entries']} notes, {mem['percent']}% full")
    if name == "klocode_memory":
        return _text(Memory(cwd).listing() or "(no notes)")
    if name == "klocode_ask":
        acct = link.load_account()
        try:
            provider = make_provider(acct.get("provider"))
            agent = Agent(provider, cwd, auto_approve=bool(args.get("allow_edits")))
            try:
                return _text(agent.ask(str(args.get("prompt", ""))) or "(no reply)")
            finally:
                agent.close()
        except Exception as e:  # noqa: BLE001 - report any backend failure to the client
            return _text(f"KloCode error: {e}", error=True)
    return _text(f"unknown tool {name}", error=True)


def handle(msg: dict, cwd: str) -> dict | None:
    method, rid = msg.get("method"), msg.get("id")
    if rid is None:  # notification
        return None
    if method == "initialize":
        result = {"protocolVersion": PROTOCOL, "capabilities": {"tools": {}},
                  "serverInfo": {"name": "klocode", "version": __version__}}
    elif method == "tools/list":
        result = {"tools": TOOLS}
    elif method == "tools/call":
        p = msg.get("params", {})
        result = call_tool(p.get("name", ""), p.get("arguments") or {}, cwd)
    elif method == "ping":
        result = {}
    else:
        return {"jsonrpc": "2.0", "id": rid, "error": {"code": -32601, "message": f"unknown method {method}"}}
    return {"jsonrpc": "2.0", "id": rid, "result": result}


def serve(cwd: str, stdin=None, stdout=None) -> int:
    stdin, stdout = stdin or sys.stdin, stdout or sys.stdout
    for line in stdin:
        line = line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except json.JSONDecodeError:
            continue
        reply = handle(msg, cwd)
        if reply is not None:
            stdout.write(json.dumps(reply) + "\n")
            stdout.flush()
    return 0
