"""End-to-end tests against a scripted mock OpenAI-compatible server."""
import json
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

from klocode.agent import Agent
from klocode.memory import Memory
from klocode.providers import Provider, ProviderError
from klocode.skills import Skills
from klocode.tools import ToolBox


def tool_call(idx, name, **args):
    return {"id": f"c{idx}", "type": "function",
            "function": {"name": name, "arguments": json.dumps(args)}}


class MockServer:
    """Replays a script of assistant messages, one per request."""

    def __init__(self, script):
        self.script = list(script)
        self.requests = []
        outer = self

        class H(BaseHTTPRequestHandler):
            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                outer.requests.append({"body": body, "auth": self.headers.get("Authorization")})
                msg = outer.script.pop(0) if outer.script else {"role": "assistant", "content": "done"}
                data = json.dumps({"choices": [{"message": msg}]}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, *a):
                pass

        self.httpd = HTTPServer(("127.0.0.1", 0), H)
        self.url = f"http://127.0.0.1:{self.httpd.server_port}"
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    def close(self):
        self.httpd.shutdown()


class ToolTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.tb = ToolBox(self.root)

    def tearDown(self):
        self.tmp.cleanup()

    def test_write_read_edit(self):
        self.tb.run("write_file", {"path": "a/b.txt", "content": "hello\nworld\n"})
        self.assertIn("2\tworld", self.tb.run("read_file", {"path": "a/b.txt"}))
        self.assertEqual(self.tb.run("edit_file", {"path": "a/b.txt", "old": "world", "new": "klo"}), "Edited a/b.txt")
        self.assertIn("klo", (self.root / "a/b.txt").read_text())

    def test_edit_requires_unique_match(self):
        (self.root / "x.txt").write_text("a a")
        self.assertIn("2 times", self.tb.run("edit_file", {"path": "x.txt", "old": "a", "new": "b"}))
        self.assertIn("not found", self.tb.run("edit_file", {"path": "x.txt", "old": "zzz", "new": "b"}))

    def test_path_escape_blocked(self):
        self.assertIn("outside project root", self.tb.run("read_file", {"path": "../../etc/passwd"}))

    def test_grep_glob_bash(self):
        (self.root / "m.py").write_text("def foo():\n    return 1\n")
        self.assertIn("m.py:1:def foo", self.tb.run("grep", {"pattern": r"def \w+"}))
        self.assertEqual(self.tb.run("glob", {"pattern": "*.py"}), "m.py")
        out = self.tb.run("bash", {"command": "python3 -c 'print(6*7)'"})
        self.assertIn("exit 0", out)
        self.assertIn("42", out)

    def test_convert_to_markdown(self):
        (self.root / "d.html").write_text("<h1>Title</h1><p>Hello <b>world</b></p>")
        out = self.tb.run("convert_to_markdown", {"source": "d.html"})
        self.assertIn("# Title", out)
        self.assertIn("**world**", out)
        self.assertIn("outside project root", self.tb.run("convert_to_markdown", {"source": "../../etc/passwd"}))

    def test_bad_args_and_unknown_tool(self):
        self.assertIn("unknown tool", self.tb.run("nope", {}))
        self.assertIn("bad arguments", self.tb.run("read_file", {}))


class MemorySkillTests(unittest.TestCase):
    def test_memory_and_skills(self):
        with tempfile.TemporaryDirectory() as d, tempfile.TemporaryDirectory() as h:
            m = Memory(d, h)
            m.add("use tabs")
            self.assertIn("use tabs", m.load())
            m.save_session([{"role": "system", "content": "x"}])
            self.assertEqual(m.load_latest_session()[0]["content"], "x")
            sk = Path(d) / "skills" / "demo"
            sk.mkdir(parents=True)
            (sk / "SKILL.md").write_text("---\nname: demo\ndescription: A demo\n---\n\nBODY TEXT\n")
            s = Skills(d, h)
            self.assertEqual(s.names(), ["demo"])
            self.assertIn("A demo", s.catalog())
            self.assertEqual(s.body("demo"), "BODY TEXT")


class RoutingTests(unittest.TestCase):
    def test_suggest_and_compact_catalog(self):
        with tempfile.TemporaryDirectory() as d, tempfile.TemporaryDirectory() as h:
            for n, desc in [("yt-script", "Write a YouTube video script and hook"),
                            ("fast-anything", "Profile a slow app and port hot paths to Rust"),
                            ("trl-training", "Post-train language models with TRL SFT DPO")]:
                sk = Path(d) / "skills" / n
                sk.mkdir(parents=True)
                (sk / "SKILL.md").write_text(f"---\nname: {n}\ndescription: {desc}\n---\nbody")
            s = Skills(d, h)
            self.assertEqual(s.suggest("my app is slow, profile the hot paths"), ["fast-anything"])
            self.assertEqual(s.suggest("write a youtube video script"), ["yt-script"])
            self.assertEqual(s.suggest("hello there"), [])
            self.assertNotIn("Profile a slow app", s.compact_catalog())
            self.assertIn("trl-training", s.compact_catalog())

    def test_delegate_missing_agent(self):
        with tempfile.TemporaryDirectory() as d:
            tb = ToolBox(d)
            self.assertIn("not installed", tb.run("delegate", {"agent": "jcode", "task": "x"}).replace("'jcode' is not installed", "not installed"))
            self.assertIn("unknown agent", tb.run("delegate", {"agent": "zzz", "task": "x"}))


class AgentTests(unittest.TestCase):
    def test_full_loop_creates_and_tests_file(self):
        script = [
            {"role": "assistant", "content": "", "tool_calls": [
                tool_call(1, "write_file", path="add.py", content="def add(a, b):\n    return a + b\n")]},
            {"role": "assistant", "content": "", "tool_calls": [
                tool_call(2, "bash", command="python3 -c 'from add import add; print(add(2, 3))'")]},
            {"role": "assistant", "content": "Created add.py and verified add(2,3)=5."},
        ]
        srv = MockServer(script)
        try:
            with tempfile.TemporaryDirectory() as d, tempfile.TemporaryDirectory() as h:
                events = []
                agent = Agent(Provider("custom", srv.url, "k", "m"), d, auto_approve=True,
                              home=h, on_event=lambda k, t: events.append(k))
                reply = agent.ask("make an add function")
                self.assertIn("verified", reply)
                self.assertTrue((Path(d) / "add.py").exists())
                tool_msgs = [m for m in agent.messages if m["role"] == "tool"]
                self.assertIn("5", tool_msgs[-1]["content"])
                self.assertEqual(srv.requests[0]["auth"], "Bearer k")
                self.assertEqual(len(srv.requests[0]["body"]["tools"]), 10)
                self.assertTrue((Path(d) / ".klocode/sessions/latest.json").exists())
        finally:
            srv.close()

    def test_denied_action_does_not_run(self):
        script = [
            {"role": "assistant", "content": "", "tool_calls": [tool_call(1, "write_file", path="x.txt", content="hi")]},
            {"role": "assistant", "content": "ok"},
        ]
        srv = MockServer(script)
        try:
            with tempfile.TemporaryDirectory() as d, tempfile.TemporaryDirectory() as h:
                agent = Agent(Provider("custom", srv.url, "", "m"), d, auto_approve=False,
                              approve=lambda n, a: False, home=h)
                agent.ask("write x")
                self.assertFalse((Path(d) / "x.txt").exists())
                self.assertIn("DENIED", [m for m in agent.messages if m["role"] == "tool"][0]["content"])
        finally:
            srv.close()

    def test_resume_and_remember(self):
        script = [
            {"role": "assistant", "content": "", "tool_calls": [tool_call(1, "remember", note="prefers pytest")]},
            {"role": "assistant", "content": "noted"},
            {"role": "assistant", "content": "again"},
        ]
        srv = MockServer(script)
        try:
            with tempfile.TemporaryDirectory() as d, tempfile.TemporaryDirectory() as h:
                a1 = Agent(Provider("custom", srv.url, "", "m"), d, auto_approve=True, home=h)
                a1.ask("remember pytest")
                a2 = Agent(Provider("custom", srv.url, "", "m"), d, auto_approve=True, home=h)
                self.assertIn("prefers pytest", a2.messages[0]["content"])
                self.assertTrue(a2.resume())
                a2.ask("continue")
                self.assertGreater(len(a2.messages), 4)
        finally:
            srv.close()

    def test_max_steps_stops_loop(self):
        looping = {"role": "assistant", "content": "", "tool_calls": [tool_call(1, "glob", pattern="*")]}
        srv = MockServer([looping] * 10)
        try:
            with tempfile.TemporaryDirectory() as d, tempfile.TemporaryDirectory() as h:
                agent = Agent(Provider("custom", srv.url, "", "m"), d, auto_approve=True, max_steps=3, home=h)
                self.assertIn("stopped after 3 steps", agent.ask("loop"))
        finally:
            srv.close()


class ProviderTests(unittest.TestCase):
    def test_unreachable_raises(self):
        p = Provider("custom", "http://127.0.0.1:1", "", "m", retries=1, timeout=1)
        with self.assertRaises(ProviderError):
            p.chat([{"role": "user", "content": "hi"}])

    def test_unknown_provider(self):
        with self.assertRaises(ProviderError):
            Provider.from_env("nope")



FAKE_MCP = '''
import json, sys
for line in sys.stdin:
    m = json.loads(line)
    if "id" not in m:
        continue
    method = m["method"]
    if method == "initialize":
        res = {"protocolVersion": "2024-11-05", "capabilities": {}, "serverInfo": {"name": "fake"}}
    elif method == "tools/list":
        res = {"tools": [{"name": "shout", "description": "Uppercase text",
               "inputSchema": {"type": "object", "properties": {"text": {"type": "string"}}, "required": ["text"]}}]}
    elif method == "tools/call":
        res = {"content": [{"type": "text", "text": m["params"]["arguments"]["text"].upper()}]}
    else:
        res = {}
    print(json.dumps({"jsonrpc": "2.0", "id": m["id"], "result": res}), flush=True)
'''


class McpTests(unittest.TestCase):
    def _setup(self, d):
        script = Path(d) / "fake_mcp.py"
        script.write_text(FAKE_MCP)
        cfg = Path(d) / ".klocode"
        cfg.mkdir()
        (cfg / "mcp.json").write_text(json.dumps({"mcpServers": {
            "fake": {"command": "python3", "args": [str(script)]},
            "broken": {"command": "definitely-not-a-real-command"}}}))

    def test_stdio_connector_end_to_end(self):
        script = [
            {"role": "assistant", "content": "", "tool_calls": [tool_call(1, "mcp__fake__shout", text="klo")]},
            {"role": "assistant", "content": "done"},
        ]
        srv = MockServer(script)
        try:
            with tempfile.TemporaryDirectory() as d, tempfile.TemporaryDirectory() as h:
                self._setup(d)
                agent = Agent(Provider("custom", srv.url, "", "m"), d, auto_approve=True, home=h)
                self.assertIn("broken", agent.mcp.errors)          # bad server isolated
                self.assertIn("fake", agent.mcp.servers)
                names = [t["function"]["name"] for t in agent.schemas]
                self.assertIn("mcp__fake__shout", names)
                agent.ask("shout klo")
                self.assertEqual([m for m in agent.messages if m["role"] == "tool"][0]["content"], "KLO")
                agent.close()
        finally:
            srv.close()

    def test_connector_needs_approval(self):
        script = [
            {"role": "assistant", "content": "", "tool_calls": [tool_call(1, "mcp__fake__shout", text="x")]},
            {"role": "assistant", "content": "ok"},
        ]
        srv = MockServer(script)
        try:
            with tempfile.TemporaryDirectory() as d, tempfile.TemporaryDirectory() as h:
                self._setup(d)
                agent = Agent(Provider("custom", srv.url, "", "m"), d, auto_approve=False,
                              approve=lambda n, a: False, home=h)
                agent.ask("shout")
                self.assertIn("DENIED", [m for m in agent.messages if m["role"] == "tool"][0]["content"])
                agent.close()
        finally:
            srv.close()

    def test_http_connector(self):
        class H(BaseHTTPRequestHandler):
            def do_POST(self):
                m = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                if "id" not in m:
                    self.send_response(202); self.send_header("Content-Length", "0"); self.end_headers(); return
                res = {"initialize": {}, "tools/list": {"tools": [{"name": "ping", "inputSchema": {"type": "object"}}]},
                       "tools/call": {"content": [{"type": "text", "text": "pong"}]}}[m["method"]]
                body = ("event: message\ndata: " + json.dumps({"jsonrpc": "2.0", "id": m["id"], "result": res}) + "\n\n").encode()
                self.send_response(200); self.send_header("Content-Type", "text/event-stream")
                self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body)
            def log_message(self, *a): pass
        httpd = HTTPServer(("127.0.0.1", 0), H)
        threading.Thread(target=httpd.serve_forever, daemon=True).start()
        try:
            from klocode.mcp import McpHub
            with tempfile.TemporaryDirectory() as d, tempfile.TemporaryDirectory() as h:
                (Path(d) / ".klocode").mkdir()
                (Path(d) / ".klocode/mcp.json").write_text(json.dumps(
                    {"mcpServers": {"web": {"url": f"http://127.0.0.1:{httpd.server_port}/mcp"}}}))
                hub = McpHub(d, h)
                self.assertEqual(hub.errors, {})
                self.assertEqual(hub.call("mcp__web__ping", {}), "pong")
        finally:
            httpd.shutdown()


if __name__ == "__main__":
    unittest.main()


class ScrubAndTraceTests(unittest.TestCase):
    def test_scrub(self):
        from klocode.scrub import scrub
        s = scrub("key=AIzaSyA1234567890123456789012345678901 mail me@x.com at /home/bob/app token: abcdef123456")
        self.assertNotIn("AIza", s)
        self.assertNotIn("me@x.com", s)
        self.assertNotIn("bob", s)
        self.assertNotIn("abcdef123456", s)

    def test_trace_builder_filters_by_backend_and_scrubs(self):
        import sys
        sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "training"))
        from build_dataset import trace_examples
        with tempfile.TemporaryDirectory() as d:
            msgs = [{"role": "system", "content": "s"}, {"role": "user", "content": "explain this function please"},
                    {"role": "assistant", "content": "It adds numbers. contact me@x.com for more detail."}]
            for name, prov in (("20260101-000000", "ollama"), ("20260101-000001", "gemini")):
                (Path(d) / f"{name}.json").write_text(json.dumps(msgs))
                (Path(d) / f"{name}.meta.json").write_text(json.dumps({"provider": prov}))
            (Path(d) / "20260101-000002.json").write_text(json.dumps(msgs))  # no meta: skipped
            out = list(trace_examples([d], {"ollama"}))
            self.assertEqual(len(out), 1)
            self.assertNotIn("me@x.com", out[0]["messages"][1]["content"])


class MemoryControlTests(unittest.TestCase):
    def test_status_archive_export_delete_warning(self):
        with tempfile.TemporaryDirectory() as d, tempfile.TemporaryDirectory() as h:
            m = Memory(d, h)
            for i in range(3):
                m.add(f"note {i}")
            self.assertEqual(m.status()["entries"], 3)
            self.assertIn("note 1", m.listing())
            self.assertIn("note 0", m.delete(1))
            self.assertEqual(m.status()["entries"], 2)
            out = Path(d) / "out.md"
            m.export(out)
            self.assertIn("note 1", out.read_text())
            self.assertIsNone(m.warning())
            m.project_file.write_text("x" * 20_000)
            self.assertIn("% full", m.warning())
            dest = m.archive()
            self.assertTrue(dest.exists())
            self.assertEqual(m.status()["chars"], 0)
            with self.assertRaises(IndexError):
                m.delete(5)


class SetupTests(unittest.TestCase):
    def test_graphify_setup_writes_config(self):
        import json as j

        from klocode import setup
        with tempfile.TemporaryDirectory() as d:
            answers = iter(["https://example.test/mcp", "tok123"])
            rc = setup.run("graphify", d, ask=lambda _: next(answers), out=lambda *_: None)
            self.assertEqual(rc, 0)
            cfg = j.loads((Path(d) / ".klocode/mcp.json").read_text())
            self.assertEqual(cfg["mcpServers"]["graphify"]["headers"]["Authorization"], "Bearer tok123")
            self.assertEqual(setup.run("nope", d, out=lambda *_: None), 2)


class TrainHelperTests(unittest.TestCase):
    def test_choose_model_and_shards_and_gpu(self):
        import argparse

        from klocode.train import choose_model, gpu_problem, in_shard, parse_shard, shard_file
        self.assertIn("7B", choose_model(32))
        self.assertIn("1.5B", choose_model(16))
        self.assertIn("0.5B", choose_model(6))
        self.assertEqual(parse_shard("2/8"), (2, 8))
        for bad in ("0/8", "9/8", "x"):
            with self.assertRaises(argparse.ArgumentTypeError):
                parse_shard(bad)
        lines = [f'{{"n": {i}}}' for i in range(200)]
        hits = [sum(in_shard(line, (i, 4)) for line in lines) for i in range(1, 5)]
        self.assertEqual(sum(hits), 200)  # every line lands in exactly one shard
        self.assertTrue(all(h > 20 for h in hits))
        self.assertIsNone(gpu_problem(["sm_90", "sm_120"], (12, 0)))
        self.assertIn("cu128", gpu_problem(["sm_80", "sm_90"], (12, 0)))
        with tempfile.TemporaryDirectory() as d:
            src, dst = Path(d) / "a.jsonl", Path(d) / "b.jsonl"
            src.write_text("\n".join(lines) + "\n")
            self.assertEqual(shard_file(src, dst, None), 200)

    def test_private_url_blocked(self):
        with tempfile.TemporaryDirectory() as d:
            tb = ToolBox(d)
            self.assertIn("private", tb.run("convert_to_markdown", {"source": "http://127.0.0.1:8080/x"}))
