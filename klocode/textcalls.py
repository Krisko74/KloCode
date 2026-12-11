"""Tool calling for models that only produce text (AirLLM, raw local weights).

Native function calling is not available on every backend. This module renders the
tool schemas into the system prompt and parses <tool_call>{...}</tool_call> blocks
from the reply back into OpenAI-style tool_calls, so the agent loop is unchanged.
"""
from __future__ import annotations

import json
import re
import uuid

_CALL = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.S)

INSTRUCTIONS = """You can use tools. To call one, reply with exactly this block and nothing after it:
<tool_call>{"name": "TOOL_NAME", "arguments": {"arg": "value"}}</tool_call>
You will get the result in the next message. Call one tool at a time. When the task is done, reply in plain text.

Tools:
"""


def render_tools(tools: list[dict]) -> str:
    lines = []
    for t in tools:
        fn = t.get("function", t)
        props = fn.get("parameters", {}).get("properties", {})
        req = set(fn.get("parameters", {}).get("required", []))
        args = ", ".join(f"{k}{'' if k in req else '?'}: {v.get('type', 'any')}" for k, v in props.items())
        lines.append(f"- {fn['name']}({args}): {fn.get('description', '')[:160]}")
    return INSTRUCTIONS + "\n".join(lines)


def parse_reply(text: str) -> dict:
    """Turn raw model text into an assistant message with optional tool_calls."""
    calls = []
    for m in _CALL.finditer(text):
        try:
            obj = json.loads(m.group(1))
            name = obj["name"]
            args = obj.get("arguments", {})
        except (json.JSONDecodeError, KeyError, TypeError):
            continue
        calls.append({"id": f"call_{uuid.uuid4().hex[:8]}", "type": "function",
                      "function": {"name": name, "arguments": json.dumps(args)}})
    content = _CALL.sub("", text).strip()
    msg: dict = {"role": "assistant", "content": content}
    if calls:
        msg["tool_calls"] = calls
    return msg


def flatten_messages(messages: list[dict]) -> list[dict]:
    """Fold tool results and tool_calls into plain chat turns a text-only model understands."""
    out: list[dict] = []
    for m in messages:
        role = m.get("role")
        if role == "tool":
            out.append({"role": "user", "content": f"<tool_result>\n{m.get('content', '')}\n</tool_result>"})
        elif role == "assistant" and m.get("tool_calls"):
            blocks = "".join(
                f'<tool_call>{{"name": "{c["function"]["name"]}", "arguments": {c["function"]["arguments"]}}}</tool_call>'
                for c in m["tool_calls"])
            out.append({"role": "assistant", "content": ((m.get("content") or "") + blocks).strip()})
        else:
            out.append({"role": role, "content": m.get("content") or ""})
    return out
