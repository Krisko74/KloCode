"""Skill loader. Reads standard SKILL.md folders (name/description frontmatter).

Search order: ./skills, ./.klocode/skills, ~/.klocode/skills. The same SKILL.md
files used by Claude skills work here unchanged.
"""
from __future__ import annotations

import re
from pathlib import Path

_WORD = re.compile(r"[a-z0-9]+")
_STOP = {"the", "a", "an", "and", "or", "to", "of", "for", "in", "on", "use", "when", "with", "is", "it",
         "this", "that", "my", "me", "i", "you", "your", "from", "any", "user", "users", "make", "do"}


def _tokens(text: str) -> set:
    return {w for w in _WORD.findall(text.lower()) if w not in _STOP and len(w) > 2}

_FM = re.compile(r"\A---\s*\n(.*?)\n---\s*\n?(.*)\Z", re.S)


def _parse(text: str) -> tuple[dict, str]:
    m = _FM.match(text)
    if not m:
        return {}, text
    meta: dict = {}
    for line in m.group(1).splitlines():
        if ":" in line:
            k, v = line.split(":", 1)
            meta[k.strip()] = v.strip().strip('"').strip("'")
    return meta, m.group(2)


class Skills:
    def __init__(self, root: str | Path, home: str | Path | None = None):
        home = Path(home) if home else Path.home() / ".klocode"
        self.dirs = [Path(root) / "skills", Path(root) / ".klocode" / "skills", home / "skills"]
        self._index: dict[str, tuple[str, Path]] = {}
        self.refresh()

    def refresh(self) -> None:
        self._index.clear()
        for d in self.dirs:
            if not d.is_dir():
                continue
            for f in sorted(d.glob("*/SKILL.md")):
                meta, _ = _parse(f.read_text(errors="replace"))
                name = meta.get("name") or f.parent.name
                self._index.setdefault(name, (meta.get("description", ""), f))

    def names(self) -> list[str]:
        return sorted(self._index)

    def catalog(self) -> str:
        if not self._index:
            return ""
        lines = [f"- {n}: {self._index[n][0]}" for n in self.names()]
        return "## Available skills (call load_skill to read one)\n" + "\n".join(lines)

    def compact_catalog(self) -> str:
        """Names only: a few tokens instead of every description."""
        if not self._index:
            return ""
        return ("## Skills (names only; relevant ones are suggested per request, "
                "call load_skill to read one)\n" + ", ".join(self.names()))

    def suggest(self, prompt: str, k: int = 3, min_score: int = 2) -> list:
        """Local keyword routing: costs zero model tokens.

        Scores each skill by word overlap between the request and its name+description.
        """
        want = _tokens(prompt)
        if not want:
            return []
        scored = []
        for name, (desc, _) in self._index.items():
            score = len(want & _tokens(name.replace("-", " ") + " " + desc))
            if score >= min_score:
                scored.append((score, name))
        scored.sort(key=lambda x: (-x[0], x[1]))
        return [n for _, n in scored[:k]]

    def body(self, name: str) -> str | None:
        if name not in self._index:
            return None
        _, body = _parse(self._index[name][1].read_text(errors="replace"))
        return body.strip()
