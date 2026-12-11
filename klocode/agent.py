"""The agent loop: model -> tool calls -> results -> model, until done."""
from __future__ import annotations

import json
from collections.abc import Callable

from .mcp import McpHub
from .memory import Memory
from .providers import Provider
from .skills import Skills
from .tools import NEEDS_APPROVAL, SCHEMAS, ToolBox

SYSTEM_PROMPT = """You are KloCode, an open-source coding agent running in the user's terminal.
Work in the project directory. Be direct and efficient.

How you work:
- Explore before changing: use glob, grep and read_file to understand the code.
- Make focused edits with edit_file; use write_file for new files.
- Run tests or the program with bash to check your work before saying it is done.
- If something fails, read the error, fix the cause, and try again.
- Use remember to store durable decisions or conventions the user would want next time.
- Finish with a short summary of what changed and anything left undone.
"""


COMPACT_AT = 240_000   # characters of history before older turns are folded away
KEEP_RECENT = 12       # most recent messages always kept verbatim


def compact(messages: list[dict], limit: int = COMPACT_AT, keep: int = KEEP_RECENT) -> list[dict]:
    """Fold old turns into one short note so long sessions never overflow the context window.

    Keeps the system prompt and the last `keep` messages (never splitting a tool call from its
    result); older tool outputs are reduced to their first line.
    """
    if sum(len(str(m.get("content") or "")) for m in messages) <= limit or len(messages) <= keep + 2:
        return messages
    cut = len(messages) - keep
    while cut < len(messages) and messages[cut].get("role") == "tool":
        cut -= 1  # keep a tool result with the assistant message that asked for it
    old = messages[1:cut]
    lines = []
    for m in old:
        body = str(m.get("content") or "").strip().splitlines()
        head = body[0][:160] if body else ""
        if m["role"] == "assistant" and m.get("tool_calls"):
            names = ", ".join(c["function"]["name"] for c in m["tool_calls"])
            lines.append(f"- assistant called: {names}")
        elif m["role"] == "tool":
            lines.append(f"  result: {head}")
        elif head:
            lines.append(f"- {m['role']}: {head}")
    note = {"role": "user", "content": "[Earlier conversation, condensed]\n" + "\n".join(lines)[:20000]}
    return [messages[0], note, *messages[cut:]]


class Agent:
    def __init__(self, provider: Provider, root: str, auto_approve: bool = False,
                 max_steps: int = 40, unsafe: bool = False,
                 approve: Callable[[str, dict], bool] | None = None,
                 on_event: Callable[[str, str], None] | None = None,
                 home: str | None = None):
        self.provider = provider
        self.root = root
        self.memory = Memory(root, home)
        self.skills = Skills(root, home)
        self.tools = ToolBox(root, self.memory, self.skills, unsafe=unsafe)
        self.mcp = McpHub(root, home)
        self.schemas = SCHEMAS + self.mcp.schemas
        self.auto_approve = auto_approve
        self.max_steps = max_steps
        self.approve = approve or (lambda name, args: False)
        self.on_event = on_event or (lambda kind, text: None)
        self.messages: list[dict] = [{"role": "system", "content": self._system()}]

    def _system(self) -> str:
        parts = [SYSTEM_PROMPT, f"Project root: {self.root}"]
        mem = self.memory.load()
        if mem:
            parts.append("# Memory\n" + mem)
        cat = self.skills.catalog() if len(self.skills.names()) <= 8 else self.skills.compact_catalog()
        if cat:
            parts.append(cat)
        return "\n\n".join(parts)

    def _suggest_connector_tools(self, prompt: str, k: int = 3) -> list:
        """Local keyword match over the user's connected MCP tools (no model tokens)."""
        from .skills import _tokens
        want = _tokens(prompt)
        scored = []
        for s in self.mcp.schemas:
            fn = s["function"]
            score = len(want & _tokens(fn["name"].replace("_", " ") + " " + fn.get("description", "")))
            if score >= 2:
                scored.append((score, fn["name"]))
        scored.sort(key=lambda x: (-x[0], x[1]))
        return [n for _, n in scored[:k]]

    def resume(self) -> bool:
        saved = self.memory.load_latest_session()
        if not saved:
            return False
        saved[0] = {"role": "system", "content": self._system()}  # refresh memory/skills
        self.messages = saved
        return True

    def ask(self, prompt: str) -> str:
        """Run one user turn to completion and return the final reply."""
        hint = self.skills.suggest(prompt)
        tools = self._suggest_connector_tools(prompt)
        if hint or tools:
            bits = []
            if hint:
                bits.append(f"relevant skills: {', '.join(hint)} (use load_skill)")
            if tools:
                bits.append(f"connector tools that may help: {', '.join(tools)}")
            prompt += f"\n\n[KloCode hint: {'; '.join(bits)}]"
        self.messages.append({"role": "user", "content": prompt})
        reply = ""
        for _ in range(self.max_steps):
            self.messages = compact(self.messages)
            msg = self.provider.chat(self.messages, self.schemas)
            entry = {"role": "assistant", "content": msg.get("content") or ""}
            calls = msg.get("tool_calls") or []
            if calls:
                entry["tool_calls"] = calls
            self.messages.append(entry)
            if entry["content"]:
                self.on_event("assistant", entry["content"])
                reply = entry["content"]
            if not calls:
                break
            for call in calls:
                self.messages.append(self._run_call(call))
        else:
            reply = (reply + "\n" if reply else "") + f"[stopped after {self.max_steps} steps]"
        self.memory.save_session(self.messages, {"provider": self.provider.name, "model": self.provider.model})
        return reply

    def _run_call(self, call: dict) -> dict:
        fn = call.get("function", {})
        name = fn.get("name", "")
        try:
            args = json.loads(fn.get("arguments") or "{}")
        except json.JSONDecodeError:
            args = {}
            result = "ERROR: tool arguments were not valid JSON"
        else:
            self.on_event("tool", f"{name} {json.dumps(args)[:160]}")
            external = self.mcp.owns(name)
            if (name in NEEDS_APPROVAL or external) and not self.auto_approve and not self.approve(name, args):
                result = "DENIED: the user did not approve this action"
            elif external:
                result = self.mcp.call(name, args)
            else:
                result = self.tools.run(name, args)
        return {"role": "tool", "tool_call_id": call.get("id", ""), "content": result}

    def close(self) -> None:
        self.mcp.close()
