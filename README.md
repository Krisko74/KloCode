# KloCode

Free open source coding tool. By Klorial ([@Klorial_](https://x.com/Klorial_) on X). MIT licensed.

A terminal coding agent with pluggable model backends, file memory, drop-in skills and MCP connectors.
No required dependencies (Python 3.11+ standard library).

## Install

```bash
git clone https://github.com/Krisko74/KloCode && cd KloCode
pip install -e ".[docs]"        # docs adds Microsoft markitdown for PDFs, Office files and web pages
export GEMINI_API_KEY=your-key  # free key: https://aistudio.google.com/apikey
klocode                         # interactive;  klocode "add tests for utils.py" for one-shot
```

Limits on Google's free tier are set by Google; check your quota in AI Studio. Other backends:
`-p openrouter`, `-p ollama` (local), `-p openai`, or `-p custom --base-url ...`.

## What it does

- **Tools:** read, write and edit files, grep, glob, shell, convert documents to Markdown, remember,
  load a skill, delegate to another agent. Edits and shell commands ask first; `-y` skips prompts.
- **Brains:** `klocode --brain jcode` / `--brain codex` / `--brain auto` runs your installed
  [jcode](https://github.com/cnjack/jcode) or [Codex](https://github.com/openai/codex) instead of an API backend.
- **Skills and connectors:** every `SKILL.md` folder in `skills/` plus your MCP connectors are matched
  to each request locally, so routing costs no model tokens. Bundled: Hugging Face training skills,
  `yt-*`, `graphify`, `fast-anything`, `modern-cpp`, `modern-python`.
- **Memory:** `.klocode/memory.md`, `--resume`, and `klocode --memory status|list|archive|export FILE|delete N`
  (warns at 80% full). Optional: claude-mem.
- **Guided setup:** `klocode --setup gemini|graphify|claude-mem|vidiq`.

## Train the model (community)

One command on any NVIDIA GPU (an RTX 5090 with 32 GB picks a 7B coder model):

```bash
./train.sh        # Linux / WSL        .\train.ps1   # Windows
```

It installs the right PyTorch (CUDA 12.8 for RTX 50-series), builds a clean dataset, trains with TRL +
LoRA for 4 hours, and saves a resumable adapter. See [CONTRIBUTING.md](CONTRIBUTING.md) for sharding and
the data rules, and [training/README.md](training/README.md) for details. Training has not yet been run
end to end on a real GPU, so expect to report first-run bugs.

## Docs

[docs/INTEGRATIONS.md](docs/INTEGRATIONS.md) covers connectors and bundled third-party tools; their
licenses are in `third_party/`.

## Honest limits

Early software. No streaming output, no sandbox beyond path checks and approval prompts, and quality
depends on the model you connect. Do not run it with `-y` on machines or code you cannot afford to break.

## Tests

`make test` (or `python -m unittest discover -s tests`).
