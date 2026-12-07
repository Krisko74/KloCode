"""Minimal MCP (Model Context Protocol) client: stdio and streamable-HTTP servers.

Config file (same shape Claude uses), looked up in ./.klocode/mcp.json then
~/.klocode/mcp.json:

  {"mcpServers": {
     "memory":   {"command": "npx", "args": ["-y", "some-mcp-server"], "env": {"KEY": "v"}},
     "graphify": {"url": "https://example.com/mcp", "headers": {"Authorization": "Bearer ..."}}
  }}

MCP tools are exposed to the model as `mcp__<server>__<tool>`.
"""
from __future__ import annotations

import json
import os
import subprocess
import threading
import urllib.request
from pathlib import Path

PROTOCOL = "2024-11-05"
PREFIX = "mcp__"


class McpError(RuntimeError):
    pass


class _StdioServer:
    def __init__(self, name: str, command: str, args: list[str], env: dict, cwd: str):
        self.name = name
        full_env = {**os.environ, **{k: str(v) for k, v in env.items()}}
        self.proc = subprocess.Popen([command, *args], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                     stderr=subprocess.DEVNULL, text=True, env=full_env, cwd=cwd)
        self._id = 0
        self._lock = threading.Lock()

    def request(self, method: str, params: dict | None = None, timeout: float = 60) -> dict:
        with self._lock:
            self._id += 1
            rid = self._id
            msg = {"jsonrpc": "2.0", "id": rid, "method": method, "params": params or {}}
            self.proc.stdin.write(json.dumps(msg) + "\n")
            self.proc.stdin.flush()
            result: list = []

            def reader():
                while True:
                    line = self.proc.stdout.readline()
                    if not line:
                        result.append(McpError(f"{self.name}: server closed the connection"))
                        return
                    try:
                        data = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if data.get("id") == rid:
                        result.append(data)
                        return

            t = threading.Thread(target=reader, daemon=True)
            t.start()
            t.join(timeout)
            if not result:
                raise McpError(f"{self.name}: timed out on {method}")
            if isinstance(result[0], Exception):
                raise result[0]
            if "error" in result[0]:
                raise McpError(f"{self.name}: {result[0]['error'].get('message', result[0]['error'])}")
            return result[0].get("result", {})

    def notify(self, method: str, params: dict | None = None) -> None:
        self.proc.stdin.write(json.dumps({"jsonrpc": "2.0", "method": method, "params": params or {}}) + "\n")
        self.proc.stdin.flush()

    def close(self) -> None:
        try:
            self.proc.terminate()
        except OSError:
            pass


class _HttpServer:
    def __init__(self, name: str, url: str, headers: dict):
        self.name, self.url, self.headers = name, url, dict(headers)
        self._id = 0
        self.session: str | None = None

    def _post(self, body: dict, timeout: float) -> dict | None:
        hdrs = {"Content-Type": "application/json", "Accept": "application/json, text/event-stream",
                **self.headers}
        if self.session:
            hdrs["Mcp-Session-Id"] = self.session
        req = urllib.request.Request(self.url, json.dumps(body).encode(), hdrs, method="POST")
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            self.session = resp.headers.get("Mcp-Session-Id") or self.session
            raw = resp.read().decode()
            ctype = resp.headers.get("Content-Type", "")
        if not raw.strip():
            return None
        if "text/event-stream" in ctype:
            for line in raw.splitlines():
                if line.startswith("data:"):
                    data = json.loads(line[5:].strip())
                    if data.get("id") == body.get("id"):
                        return data
            return None
        return json.loads(raw)

    def request(self, method: str, params: dict | None = None, timeout: float = 60) -> dict:
        self._id += 1
        data = self._post({"jsonrpc": "2.0", "id": self._id, "method": method, "params": params or {}}, timeout)
        if data is None:
            raise McpError(f"{self.name}: empty response to {method}")
        if "error" in data:
            raise McpError(f"{self.name}: {data['error'].get('message', data['error'])}")
        return data.get("result", {})

    def notify(self, method: str, params: dict | None = None) -> None:
        self._post({"jsonrpc": "2.0", "method": method, "params": params or {}}, 30)

    def close(self) -> None:
        pass


class McpHub:
    """Starts every configured server and routes tool calls to them."""

    def __init__(self, root: str | Path, home: str | Path | None = None):
        self.root = str(root)
        self.servers: dict[str, object] = {}
        self.errors: dict[str, str] = {}
        self._tools: dict[str, tuple[str, str]] = {}  # exposed name -> (server, tool)
        self.schemas: list[dict] = []
        home = Path(home) if home else Path.home() / ".klocode"
        for cfg in (home / "mcp.json", Path(root) / ".klocode" / "mcp.json"):
            if cfg.exists():
                self._load_config(json.loads(cfg.read_text()))

    def _load_config(self, cfg: dict) -> None:
        for name, spec in (cfg.get("mcpServers") or {}).items():
            try:
                if "command" in spec:
                    srv = _StdioServer(name, spec["command"], spec.get("args", []), spec.get("env", {}), self.root)
                elif "url" in spec:
                    srv = _HttpServer(name, spec["url"], spec.get("headers", {}))
                else:
                    raise McpError("needs 'command' or 'url'")
                srv.request("initialize", {"protocolVersion": PROTOCOL, "capabilities": {},
                                           "clientInfo": {"name": "klocode", "version": "0.1.0"}})
                srv.notify("notifications/initialized")
                self.servers[name] = srv
                for t in srv.request("tools/list").get("tools", []):
                    exposed = f"{PREFIX}{name}__{t['name']}"
                    self._tools[exposed] = (name, t["name"])
                    self.schemas.append({"type": "function", "function": {
                        "name": exposed,
                        "description": (t.get("description") or "")[:1000],
                        "parameters": t.get("inputSchema") or {"type": "object", "properties": {}}}})
            except Exception as e:  # one broken server must not stop KloCode
                self.errors[name] = str(e)

    def owns(self, tool_name: str) -> bool:
        return tool_name in self._tools

    def call(self, tool_name: str, args: dict) -> str:
        server, tool = self._tools[tool_name]
        try:
            res = self.servers[server].request("tools/call", {"name": tool, "arguments": args}, timeout=300)
        except Exception as e:
            return f"ERROR: {e}"
        parts = []
        for c in res.get("content", []):
            parts.append(c["text"] if c.get("type") == "text" else f"[{c.get('type', 'data')} content]")
        text = "\n".join(parts) or json.dumps(res)[:2000]
        return ("ERROR: " + text) if res.get("isError") else text

    def close(self) -> None:
        for s in self.servers.values():
            s.close()
