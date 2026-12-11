---
name: klocode-link
description: Use when the user asks about KloCode setup, which Claude account or model key it is linked to, or wants Claude to use or drive their KloCode install.
---

# KloCode link

KloCode keeps a local link between the user's Claude account label and their own model key.

- Check it: `klocode --whoami`. Set it up: `klocode --link`. Remove it: `klocode --unlink`.
- Files live in `~/.klocode/`: `account.json` (email label, provider) and `secrets.json` (API key, owner-only permissions). Never print or paste the key.
- The link is a local label. It does not prove identity to Anthropic and does not sync across machines.
- To let Claude drive KloCode: `claude mcp add klocode -- klocode --serve-mcp`. Tools: `klocode_status`, `klocode_ask` (read-only unless `allow_edits` is true), `klocode_memory`. KloCode then spends the user's own model key, not Claude tokens.
- Backends: gemini (AI Studio key), openrouter, ollama, openai, kimi (Moonshot API), deepseek, airllm (local, slow, needs `pip install airllm` and large disk), custom.
- Do not route through other people's consumer accounts. Use the user's own API keys only.
