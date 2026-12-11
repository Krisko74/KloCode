"""Tools the agent can call: read, write, edit, search, shell."""
from __future__ import annotations

import fnmatch
import os
import re
import subprocess
from pathlib import Path

MAX_OUT = 20_000


def _clip(text: str, limit: int = MAX_OUT) -> str:
    if len(text) <= limit:
        return text
    return text[:limit] + f"\n... [truncated {len(text) - limit} chars]"


SCHEMAS = [
    {"type": "function", "function": {
        "name": "read_file",
        "description": "Read a text file. Returns numbered lines. Use offset/limit for big files.",
        "parameters": {"type": "object", "properties": {
            "path": {"type": "string"},
            "offset": {"type": "integer", "description": "1-based first line"},
            "limit": {"type": "integer", "description": "max lines (default 400)"}},
            "required": ["path"]}}},
    {"type": "function", "function": {
        "name": "write_file",
        "description": "Create or overwrite a file with the given content.",
        "parameters": {"type": "object", "properties": {
            "path": {"type": "string"}, "content": {"type": "string"}},
            "required": ["path", "content"]}}},
    {"type": "function", "function": {
        "name": "edit_file",
        "description": "Replace exactly one occurrence of old with new in a file. Fails if old is missing or not unique.",
        "parameters": {"type": "object", "properties": {
            "path": {"type": "string"}, "old": {"type": "string"}, "new": {"type": "string"}},
            "required": ["path", "old", "new"]}}},
    {"type": "function", "function": {
        "name": "grep",
        "description": "Regex search in files under a path. Returns file:line:text.",
        "parameters": {"type": "object", "properties": {
            "pattern": {"type": "string"}, "path": {"type": "string"},
            "glob": {"type": "string", "description": "filename filter, e.g. *.py"}},
            "required": ["pattern"]}}},
    {"type": "function", "function": {
        "name": "glob",
        "description": "List files matching a glob pattern like src/**/*.py.",
        "parameters": {"type": "object", "properties": {"pattern": {"type": "string"}},
                       "required": ["pattern"]}}},
    {"type": "function", "function": {
        "name": "bash",
        "description": "Run a shell command in the project directory. Returns exit code and output.",
        "parameters": {"type": "object", "properties": {
            "command": {"type": "string"},
            "timeout": {"type": "integer", "description": "seconds, default 120"}},
            "required": ["command"]}}},
    {"type": "function", "function": {
        "name": "convert_to_markdown",
        "description": "Convert a document (PDF, Word, Excel, PowerPoint, HTML, CSV, images, audio, zip) or an http(s) URL to Markdown using Microsoft markitdown.",
        "parameters": {"type": "object", "properties": {
            "source": {"type": "string", "description": "file path or http(s) URL"}},
            "required": ["source"]}}},
    {"type": "function", "function": {
        "name": "delegate",
        "description": "Hand a self-contained task to another coding agent installed on this machine (jcode or codex) and return its output.",
        "parameters": {"type": "object", "properties": {
            "agent": {"type": "string", "enum": ["jcode", "codex"]},
            "task": {"type": "string"}},
            "required": ["agent", "task"]}}},
    {"type": "function", "function": {
        "name": "remember",
        "description": "Save a durable note (decision, convention, fact) to project memory.",
        "parameters": {"type": "object", "properties": {"note": {"type": "string"}},
                       "required": ["note"]}}},
    {"type": "function", "function": {
        "name": "load_skill",
        "description": "Load the full instructions of a listed skill by name.",
        "parameters": {"type": "object", "properties": {"name": {"type": "string"}},
                       "required": ["name"]}}},
]

# Tools that change state and need approval unless --yes is given.
NEEDS_APPROVAL = {"write_file", "edit_file", "bash", "delegate"}

# External agent CLIs KloCode can hand a task to (non-interactive modes, from each project's README).
DELEGATES = {
    "jcode": ["jcode", "-p"],
    "codex": ["codex", "exec"],
}

SKIP_DIRS = {".git", "node_modules", "__pycache__", ".venv", "venv", ".klocode", "dist", "build"}


def _private_url(url: str) -> str | None:
    """Refuse URLs that point at this machine or a private network (SSRF guard)."""
    import ipaddress
    import socket
    from urllib.parse import urlparse
    host = urlparse(url).hostname
    if not host:
        return "URL has no host"
    try:
        infos = socket.getaddrinfo(host, None)
    except OSError:
        return f"cannot resolve {host}"
    for info in infos:
        ip = ipaddress.ip_address(info[4][0])
        if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved or ip.is_multicast:
            return f"{host} resolves to a private or local address; refusing to fetch"
    return None


class ToolBox:
    def __init__(self, root: str | Path, memory=None, skills=None, unsafe: bool = False):
        self.root = Path(root).resolve()
        self.memory = memory
        self.skills = skills
        self.unsafe = unsafe

    # -- path safety -------------------------------------------------------
    def _resolve(self, path: str) -> Path:
        p = (self.root / path).resolve() if not os.path.isabs(path) else Path(path).resolve()
        if not self.unsafe and self.root != p and self.root not in p.parents:
            raise PermissionError(f"Path outside project root: {path}")
        return p

    # -- dispatch ----------------------------------------------------------
    def run(self, name: str, args: dict) -> str:
        fn = getattr(self, f"t_{name}", None)
        if fn is None:
            return f"ERROR: unknown tool '{name}'"
        try:
            return _clip(str(fn(**args)))
        except TypeError as e:
            return f"ERROR: bad arguments for {name}: {e}"
        except Exception as e:  # tool errors go back to the model, not the user
            return f"ERROR: {type(e).__name__}: {e}"

    # -- tools -------------------------------------------------------------
    def t_read_file(self, path: str, offset: int = 1, limit: int = 400) -> str:
        p = self._resolve(path)
        lines = p.read_text(errors="replace").splitlines()
        offset = max(1, int(offset))
        chunk = lines[offset - 1: offset - 1 + int(limit)]
        out = "\n".join(f"{i}\t{ln}" for i, ln in enumerate(chunk, start=offset))
        if offset - 1 + int(limit) < len(lines):
            out += f"\n... [{len(lines)} lines total]"
        return out or "(empty file)"

    def t_write_file(self, path: str, content: str) -> str:
        p = self._resolve(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content)
        return f"Wrote {len(content)} chars to {path}"

    def t_edit_file(self, path: str, old: str, new: str) -> str:
        p = self._resolve(path)
        raw = p.read_bytes().decode("utf-8", errors="replace")
        crlf = "\r\n" in raw
        text = raw.replace("\r\n", "\n")  # match the model's LF text, then restore the file's endings
        old, new = old.replace("\r\n", "\n"), new.replace("\r\n", "\n")
        n = text.count(old)
        if n == 0:
            return "ERROR: 'old' text not found"
        if n > 1:
            return f"ERROR: 'old' text appears {n} times; include more context to make it unique"
        out = text.replace(old, new, 1)
        if crlf:
            out = out.replace("\n", "\r\n")
        p.write_bytes(out.encode("utf-8"))
        return f"Edited {path}"

    def t_grep(self, pattern: str, path: str = ".", glob: str = "*") -> str:
        rx = re.compile(pattern)
        base = self._resolve(path)
        hits: list[str] = []
        files = [base] if base.is_file() else self._walk(base)
        for f in files:
            if not fnmatch.fnmatch(f.name, glob):
                continue
            try:
                for i, line in enumerate(f.read_text(errors="ignore").splitlines(), 1):
                    if rx.search(line):
                        hits.append(f"{f.relative_to(self.root)}:{i}:{line.strip()[:200]}")
                        if len(hits) >= 200:
                            return "\n".join(hits) + "\n... [200 hit limit]"
            except OSError:
                continue
        return "\n".join(hits) or "(no matches)"

    def t_glob(self, pattern: str) -> str:
        found = sorted(
            str(p.relative_to(self.root)) for p in self.root.glob(pattern)
            if p.is_file() and not (set(p.relative_to(self.root).parts) & SKIP_DIRS)
        )
        return "\n".join(found[:500]) or "(no files)"

    def t_bash(self, command: str, timeout: int = 120) -> str:
        try:
            r = subprocess.run(command, shell=True, cwd=self.root, capture_output=True,
                               text=True, timeout=int(timeout))
        except subprocess.TimeoutExpired:
            return f"ERROR: timed out after {timeout}s"
        out = (r.stdout or "") + (("\n[stderr]\n" + r.stderr) if r.stderr else "")
        return f"exit {r.returncode}\n{out}"

    def t_convert_to_markdown(self, source: str) -> str:
        try:
            from markitdown import MarkItDown  # Microsoft markitdown, MIT
        except ImportError:
            return "ERROR: markitdown not installed. Run: pip install 'klocode[docs]'"
        if source.startswith(("http://", "https://")):
            problem = _private_url(source)
            if problem:
                return f"ERROR: {problem}"
        else:
            source = str(self._resolve(source))
        return MarkItDown().convert(source).text_content or "(no text found)"

    def t_delegate(self, agent: str, task: str) -> str:
        import shutil
        cmd = DELEGATES.get(agent)
        if not cmd:
            return f"ERROR: unknown agent '{agent}'. Options: {', '.join(DELEGATES)}"
        if not shutil.which(cmd[0]):
            return f"ERROR: '{cmd[0]}' is not installed on this machine"
        try:
            r = subprocess.run(cmd + [task], cwd=self.root, capture_output=True, text=True, timeout=900)
        except subprocess.TimeoutExpired:
            return "ERROR: delegate timed out after 900s"
        return f"exit {r.returncode}\n{r.stdout}" + (f"\n[stderr]\n{r.stderr}" if r.stderr else "")

    def t_remember(self, note: str) -> str:
        if not self.memory:
            return "ERROR: memory disabled"
        self.memory.add(note)
        return "Saved."

    def t_load_skill(self, name: str) -> str:
        if not self.skills:
            return "ERROR: no skills available"
        body = self.skills.body(name)
        return body if body else f"ERROR: no skill named '{name}'"

    def _walk(self, base: Path):
        for dp, dn, fn in os.walk(base):
            dn[:] = [d for d in dn if d not in SKIP_DIRS]
            for f in fn:
                yield Path(dp) / f
