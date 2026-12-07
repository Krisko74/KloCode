"""Plain-file memory: global + per-project notes, plus saved transcripts.

Compatible with the Drive-based session-load / session-save skills: those run
inside Claude; this is the local equivalent. `klocode --resume` reloads the last
transcript, and `memory.md` files are injected into the system prompt.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

MAX_MEMORY_CHARS = 6_000      # what gets loaded into each prompt
MEMORY_LIMIT_CHARS = 24_000    # file size at which you should archive or trim
WARN_AT = 0.8


class Memory:
    def __init__(self, root: str | Path, home: str | Path | None = None):
        self.project_dir = Path(root) / ".klocode"
        self.home_dir = Path(home) if home else Path.home() / ".klocode"
        self.project_file = self.project_dir / "memory.md"
        self.global_file = self.home_dir / "memory.md"
        self.sessions_dir = self.project_dir / "sessions"

    def add(self, note: str) -> None:
        self.project_dir.mkdir(parents=True, exist_ok=True)
        stamp = time.strftime("%Y-%m-%d")
        with self.project_file.open("a") as f:
            f.write(f"- [{stamp}] {note.strip()}\n")

    # -- controls ----------------------------------------------------------
    def status(self) -> dict:
        text = self.project_file.read_text() if self.project_file.exists() else ""
        entries = [ln for ln in text.splitlines() if ln.strip()]
        return {"chars": len(text), "limit": MEMORY_LIMIT_CHARS, "entries": len(entries),
                "percent": round(100 * len(text) / MEMORY_LIMIT_CHARS), "file": str(self.project_file)}

    def warning(self) -> str | None:
        s = self.status()
        if s["chars"] >= MEMORY_LIMIT_CHARS * WARN_AT:
            return (f"memory is {s['percent']}% full ({s['chars']}/{s['limit']} chars). "
                    "Run: klocode --memory archive | export FILE | delete N")
        return None

    def archive(self) -> Path | None:
        """Move current memory to .klocode/archive/ and start empty. Nothing is lost."""
        if not self.project_file.exists():
            return None
        dest_dir = self.project_dir / "archive"
        dest_dir.mkdir(parents=True, exist_ok=True)
        dest = dest_dir / f"memory-{time.strftime('%Y%m%d-%H%M%S')}.md"
        self.project_file.rename(dest)
        return dest

    def export(self, dest: str | Path) -> Path:
        dest = Path(dest)
        dest.write_text(self.project_file.read_text() if self.project_file.exists() else "")
        return dest

    def delete(self, number: int) -> str:
        """Delete note number N (1-based, as shown by `--memory list`)."""
        lines = [ln for ln in self.project_file.read_text().splitlines() if ln.strip()] if self.project_file.exists() else []
        if not 1 <= number <= len(lines):
            raise IndexError(f"no note {number}; there are {len(lines)}")
        gone = lines.pop(number - 1)
        self.project_file.write_text("\n".join(lines) + ("\n" if lines else ""))
        return gone

    def listing(self) -> str:
        lines = [ln for ln in self.project_file.read_text().splitlines() if ln.strip()] if self.project_file.exists() else []
        return "\n".join(f"{i}. {ln}" for i, ln in enumerate(lines, 1)) or "(no notes)"

    def load(self) -> str:
        parts = []
        for label, f in (("Global notes", self.global_file), ("Project notes", self.project_file)):
            if f.exists():
                text = f.read_text().strip()
                if text:
                    parts.append(f"## {label}\n{text[-MAX_MEMORY_CHARS:]}")
        return "\n\n".join(parts)

    # -- transcripts -------------------------------------------------------
    def save_session(self, messages: list[dict], meta: dict | None = None) -> Path:
        self.sessions_dir.mkdir(parents=True, exist_ok=True)
        path = self.sessions_dir / f"{time.strftime('%Y%m%d-%H%M%S')}.json"
        path.write_text(json.dumps(messages, indent=1))
        if meta:  # which backend wrote this; used to keep training data clean
            path.with_suffix(".meta.json").write_text(json.dumps(meta))
        (self.sessions_dir / "latest.json").write_text(json.dumps(messages, indent=1))
        return path

    def load_latest_session(self) -> list[dict] | None:
        f = self.sessions_dir / "latest.json"
        if not f.exists():
            return None
        return json.loads(f.read_text())
