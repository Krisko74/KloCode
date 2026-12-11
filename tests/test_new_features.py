import io
import json
import os
import sys
import types

import pytest

from klocode import connector, link
from klocode.agent import compact
from klocode.airllm_backend import AirLLMProvider
from klocode.providers import PRESETS, Provider, make_provider
from klocode.textcalls import flatten_messages, parse_reply, render_tools
from klocode.tools import ToolBox


def test_parse_reply_extracts_tool_call_and_text():
    msg = parse_reply('Looking.\n<tool_call>{"name": "read_file", "arguments": {"path": "a.py"}}</tool_call>')
    assert msg["content"] == "Looking."
    call = msg["tool_calls"][0]["function"]
    assert call["name"] == "read_file" and json.loads(call["arguments"]) == {"path": "a.py"}


def test_parse_reply_ignores_malformed_and_plain():
    assert "tool_calls" not in parse_reply("<tool_call>{not json}</tool_call>done")
    assert parse_reply("hello")["content"] == "hello"


def test_flatten_round_trips_tool_results():
    msgs = [{"role": "system", "content": "s"},
            {"role": "assistant", "content": "", "tool_calls": [
                {"id": "1", "function": {"name": "glob", "arguments": "{}"}}]},
            {"role": "tool", "tool_call_id": "1", "content": "x.py"}]
    flat = flatten_messages(msgs)
    assert "<tool_call>" in flat[1]["content"] and flat[2]["content"].startswith("<tool_result>")


def test_render_tools_lists_names():
    out = render_tools([{"function": {"name": "grep", "description": "search",
                                      "parameters": {"properties": {"pattern": {"type": "string"}},
                                                     "required": ["pattern"]}}}])
    assert "grep(pattern: string)" in out


class _Tok:
    def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=True):
        return "|".join(m["content"] for m in msgs)

    def __call__(self, texts, return_tensors=None):
        return {"input_ids": _Ids()}

    def decode(self, ids, skip_special_tokens=True):
        return '<tool_call>{"name": "glob", "arguments": {"pattern": "*.py"}}</tool_call>'


class _Ids:
    shape = (1, 3)

    def to(self, device):
        return self


class _Engine:
    tokenizer = _Tok()
    device = "cpu"

    def generate(self, ids, **kw):
        return types.SimpleNamespace(sequences=[[0, 1, 2, 3, 4]])


def test_airllm_provider_with_fake_engine():
    p = AirLLMProvider(_engine=_Engine())
    msg = p.chat([{"role": "system", "content": "s"}, {"role": "user", "content": "go"}],
                 [{"function": {"name": "glob", "description": "", "parameters": {}}}])
    assert msg["tool_calls"][0]["function"]["name"] == "glob"


def test_airllm_missing_package_is_friendly(monkeypatch):
    monkeypatch.setitem(sys.modules, "airllm", None)
    from klocode.providers import ProviderError
    with pytest.raises(ProviderError, match="pip install airllm"):
        AirLLMProvider().chat([{"role": "user", "content": "x"}])


def test_make_provider_routes_airllm_and_presets():
    assert isinstance(make_provider("airllm"), AirLLMProvider)
    assert isinstance(make_provider("kimi", api_key="k"), Provider)
    assert {"kimi", "deepseek", "airllm"} <= set(PRESETS)


def test_link_saves_private_key_and_provider_uses_it(tmp_path, monkeypatch):
    monkeypatch.setenv("KLOCODE_HOME", str(tmp_path))
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("KLOCODE_API_KEY", raising=False)
    link.save_link("me@example.com", "gemini", "secret-key")
    if os.name == "posix":
        assert oct((tmp_path / "secrets.json").stat().st_mode & 0o777) == "0o600"
    assert make_provider("gemini").api_key == "secret-key"
    assert "me@example.com" in link.status()
    assert link.unlink() and "Not linked" in link.status()


def test_link_run_interactive(tmp_path):
    answers = iter(["me@example.com", "gemini"])
    out = []
    rc = link.run(home=tmp_path, ask=lambda _: next(answers), secret=lambda _: "k", out=out.append)
    assert rc == 0 and link.get_key("gemini", tmp_path) == "k"


def test_connector_protocol(tmp_path, monkeypatch):
    monkeypatch.setenv("KLOCODE_HOME", str(tmp_path))
    reqs = [{"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}},
            {"jsonrpc": "2.0", "method": "notifications/initialized"},
            {"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
            {"jsonrpc": "2.0", "id": 3, "method": "tools/call",
             "params": {"name": "klocode_status", "arguments": {}}},
            {"jsonrpc": "2.0", "id": 4, "method": "nope"}]
    out = io.StringIO()
    connector.serve(str(tmp_path), io.StringIO("\n".join(map(json.dumps, reqs))), out)
    replies = [json.loads(x) for x in out.getvalue().splitlines()]
    assert [r["id"] for r in replies] == [1, 2, 3, 4]  # notification got no reply
    assert {t["name"] for t in replies[1]["result"]["tools"]} >= {"klocode_ask", "klocode_status"}
    assert "Not linked" in replies[2]["result"]["content"][0]["text"]
    assert replies[3]["error"]["code"] == -32601


def test_edit_file_preserves_crlf(tmp_path):
    f = tmp_path / "a.txt"
    f.write_bytes(b"one\r\ntwo\r\nthree\r\n")
    tb = ToolBox(tmp_path)
    assert tb.run("edit_file", {"path": "a.txt", "old": "two", "new": "2"}).startswith("Edited")
    assert f.read_bytes() == b"one\r\n2\r\nthree\r\n"


def test_compact_shrinks_and_keeps_tool_pairs():
    msgs = [{"role": "system", "content": "sys"}]
    for i in range(40):
        msgs.append({"role": "assistant", "content": "", "tool_calls": [
            {"id": str(i), "function": {"name": "read_file", "arguments": "{}"}}]})
        msgs.append({"role": "tool", "tool_call_id": str(i), "content": "x" * 5000})
    out = compact(msgs, limit=50_000, keep=12)
    assert len(out) < len(msgs) and out[0]["content"] == "sys"
    assert out[1]["content"].startswith("[Earlier conversation")
    assert out[2]["role"] != "tool"  # never starts the kept window on an orphan result
    assert compact(msgs[:5]) == msgs[:5]
