"""Guided setup for optional connectors. Prints verified steps and writes config for you."""
from __future__ import annotations

import json
from pathlib import Path

GUIDES = {
    "gemini": """Gemini (free tier backend)
 1. Open https://aistudio.google.com/apikey and create an API key with your Google account.
 2. In your terminal:  export GEMINI_API_KEY=your-key   (Windows: setx GEMINI_API_KEY your-key)
 3. Run:               klocode -p gemini
 Free-tier limits are set by Google and can change; check AI Studio for your current quota.""",
    "claude-mem": """claude-mem (long-term memory), free setup
 1. Run:  npx claude-mem install        (it is not the same as `npm install -g claude-mem`)
 2. Skip account sign-in so nothing is billed:  set CLAUDE_MEM_ONLINE_OPTIN=false
    (the installer's 'observer' option starts a paid trial; choose your own Gemini key or skip it).
 3. Turn off its analytics:  npx claude-mem telemetry disable
 Its memory lives in ~/.claude-mem on your machine. KloCode's own memory works without it
 (klocode --memory status | list | archive | export FILE | delete N).""",
    "vidiq": """vidIQ (YouTube / social automation)
 Optional. Get your vidIQ MCP URL and token from your vidIQ account, then run
   klocode --setup vidiq
 and paste them. This only adds a connector; nothing runs until you ask.""",
    "graphify": """Graphify (code graph, fewer tokens)
 1. Install the Graphify GitHub app: https://app.graphify.com/onboarding  (GitLab/Azure DevOps also start there).
    Pick the account that owns your code and the repos you want indexed.
 2. In your Graphify account, copy the MCP URL and token.
 3. Run:  klocode --setup graphify   and paste them (or edit .klocode/mcp.json yourself).
 4. Start klocode and type /tools. You should see mcp__graphify__... tools.
 If you get stuck, tell KloCode what you see on screen and it will walk you through the next step.""",
}
CONNECTORS = {"graphify", "vidiq"}


def run(name: str, root: str | Path, ask=input, out=print) -> int:
    if name not in GUIDES:
        out(f"Unknown setup '{name}'. Options: {', '.join(GUIDES)}")
        return 2
    out(GUIDES[name])
    if name not in CONNECTORS:
        return 0
    try:
        url = ask("\nPaste the MCP URL (or press Enter to skip): ").strip()
        if not url:
            return 0
        token = ask("Paste the token (or press Enter for none): ").strip()
    except EOFError:
        return 0
    cfg_path = Path(root) / ".klocode" / "mcp.json"
    cfg = json.loads(cfg_path.read_text()) if cfg_path.exists() else {}
    servers = cfg.setdefault("mcpServers", {})
    entry = {"url": url}
    if token:
        entry["headers"] = {"Authorization": f"Bearer {token}"}
    servers["graphify" if name == "graphify" else "youtube-vidiq"] = entry
    cfg_path.parent.mkdir(parents=True, exist_ok=True)
    cfg_path.write_text(json.dumps(cfg, indent=2) + "\n")
    out(f"Saved to {cfg_path}. Keep this file out of git (it contains your token).")
    return 0
