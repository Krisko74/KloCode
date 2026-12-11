# Integrations

KloCode talks to other tools through **MCP connectors** instead of copying their code. That keeps
KloCode MIT-licensed, keeps each project under its own license, and lets you update them separately.

## How to add a connector

1. Copy `examples/mcp.example.json` to `.klocode/mcp.json` (this project) or `~/.klocode/mcp.json`
   (all projects).
2. Fill in the real command or URL from the tool's own README. The values in the example are
   placeholders, not verified commands.
3. Run `klocode` and type `/tools`. Connector tools appear as `mcp__<server>__<tool>`.

Stdio servers use `command`/`args`/`env`. Remote servers use `url` and `headers` (streamable HTTP).
A connector that fails to start prints a warning and is skipped; it never blocks KloCode.
Connector calls ask for approval like shell commands do, unless you pass `-y`.

## What is wired in

| Tool | How it plugs in | Status | License (read from its repo) |
|---|---|---|---|
| markitdown (Microsoft) | `convert_to_markdown` tool, `pip install -e .[docs]` | Working, tested | MIT |
| jcode (cnjack/jcode) | `delegate` tool runs `jcode -p "<task>"` if installed | Wired; needs jcode installed (see its README) | MIT |
| Codex (openai/codex) | `delegate` tool runs `codex exec "<task>"` if installed | Wired; needs Codex installed and an OpenAI login | Apache-2.0 |
| claude-mem | Install with `npx claude-mem install`; built-in `.klocode/memory.md` works without it | Not bridged; its installer offers a paid trial and analytics are on by default, so read its prompts | Apache-2.0 |
| Graphify | MCP connector in `.klocode/mcp.json` (URL and token from your Graphify account) | Needs your URL; GitHub app install still pending | Not checked |
| YouTube (vidIQ) | MCP connector in `.klocode/mcp.json` | Needs your vidIQ MCP URL | Not checked |
| Gemini | Built-in backend: `klocode -p gemini` with `GEMINI_API_KEY` | Working; Google sign-in (OAuth) not built | n/a |

Bundled skills live in `skills/`: Hugging Face training skills (Apache-2.0), your `yt-*` set,
`graphify`, `fast-anything`, `modern-cpp`, `modern-python`. KloCode routes requests to relevant
skills with a local keyword match (no model tokens), so only names sit in the prompt.

## Memory options

- Built in: `.klocode/memory.md`, `~/.klocode/memory.md`, `--resume`.
- Claude side: your `session-load` / `session-save` skills (Drive).
- Optional: claude-mem as a connector.

## Roadmap for heavy tasks

Planned, not built: streaming output, context compaction, sandboxed shell, parallel sub-agents,
a coding benchmark to measure progress, and deeper jcode integration.

## Dec 2026 additions: licences and caveats

| Piece | How KloCode uses it | Licence note |
|---|---|---|
| free-claude-code (alishahryar1) | Optional external proxy only; not vendored | AGPL-3.0, incompatible with bundling into MIT code |
| Kimi K3.1 Pro | `-p kimi` via Moonshot API | Custom licence, commercial ok; ~1.56 TB weights, not locally runnable |
| Qwen2.5-Coder-32B | default AirLLM / training base | Apache-2.0 per model card |
| AirLLM | `-p airllm`, lazy import, not bundled | Verify its own LICENSE file before redistributing; slow, needs large disk |
| Codex / jcode | `--brain` delegates to installed CLIs | Apache-2.0 / MIT |

Account link (`--link`) is a local label plus your own API key. Real cross-device account binding would need a hosted sign-in service and is not built.
