"""Command line interface: one-shot prompts and an interactive REPL."""
from __future__ import annotations

import argparse
import os
import sys

from . import __version__
from .agent import Agent
from .providers import PRESETS, ProviderError, make_provider

DIM, RESET, CYAN, YELLOW = "\033[2m", "\033[0m", "\033[36m", "\033[33m"


def _events(kind: str, text: str) -> None:
    if kind == "tool":
        print(f"{DIM}  > {text}{RESET}")
    elif kind == "assistant":
        print(f"{CYAN}{text}{RESET}")


def _ask_approval(name: str, args: dict):
    """Returns True, False, or the string 'always'."""
    preview = args.get("command") or args.get("path") or ""
    try:
        ans = input(f"{YELLOW}Allow {name} {preview!r}? [y/N/a=always] {RESET}").strip().lower()
    except EOFError:
        return False
    if ans in ("a", "always"):
        return "always"
    return ans in ("y", "yes")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="klocode", description="KloCode: a free, open-source coding agent.")
    p.add_argument("prompt", nargs="*", help="one-shot prompt (omit for interactive mode)")
    p.add_argument("-p", "--provider", choices=list(PRESETS), help="model backend (default: gemini)")
    p.add_argument("-m", "--model", help="model name")
    p.add_argument("--base-url", help="override API base URL")
    p.add_argument("--api-key", help="API key (prefer env vars)")
    p.add_argument("-C", "--cwd", default=os.getcwd(), help="project directory")
    p.add_argument("-y", "--yes", action="store_true", help="auto-approve file edits and shell commands")
    p.add_argument("--resume", action="store_true", help="continue the last session in this project")
    p.add_argument("--max-steps", type=int, default=40)
    p.add_argument("--unsafe", action="store_true", help="allow file access outside the project directory")
    p.add_argument("--setup", metavar="NAME", help="guided setup: gemini, graphify, claude-mem, vidiq")
    p.add_argument("--memory", nargs="+", metavar="ACTION",
                   help="memory controls: status | list | archive | export FILE | delete N")
    p.add_argument("--brain", choices=["jcode", "codex", "auto"],
                   help="use an installed jcode or Codex as the brain (auto = first one found)")
    p.add_argument("--link", action="store_true", help="link this install to your Claude account label + model key")
    p.add_argument("--unlink", action="store_true", help="forget the linked account and stored key")
    p.add_argument("--whoami", action="store_true", help="show the linked account")
    p.add_argument("--serve-mcp", action="store_true",
                   help="run as an MCP server so Claude (or any MCP client) can use this KloCode")
    p.add_argument("--version", action="version", version=f"klocode {__version__}")
    return p


def _memory_cmd(mem, parts: list[str]) -> int:
    act = parts[0]
    if act == "status":
        s = mem.status()
        print(f"{s['entries']} notes, {s['chars']}/{s['limit']} chars ({s['percent']}%) in {s['file']}")
    elif act == "list":
        print(mem.listing())
    elif act == "archive":
        d = mem.archive()
        print(f"Archived to {d}" if d else "Nothing to archive.")
    elif act == "export" and len(parts) > 1:
        print(f"Exported to {mem.export(parts[1])}")
    elif act == "delete" and len(parts) > 1 and parts[1].isdigit():
        try:
            print(f"Deleted: {mem.delete(int(parts[1]))}")
        except IndexError as e:
            print(f"error: {e}", file=sys.stderr)
            return 1
    else:
        print("usage: --memory status | list | archive | export FILE | delete N", file=sys.stderr)
        return 2
    return 0


def _brain(name: str, cwd: str, prompt: list[str]) -> int:
    import shutil
    import subprocess

    from .tools import DELEGATES
    if name == "auto":
        name = next((n for n, c in DELEGATES.items() if shutil.which(c[0])), "jcode")
    cmd = DELEGATES[name]
    if not shutil.which(cmd[0]):
        print(f"error: '{cmd[0]}' is not installed. See its README, then try again.", file=sys.stderr)
        return 2
    if prompt:
        return subprocess.run(cmd + [" ".join(prompt)], cwd=cwd).returncode
    print(f"KloCode brain: {name}. /exit to quit.")
    while True:
        try:
            line = input("\nklo> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return 0
        if line in ("/exit", "/quit"):
            return 0
        if line:
            subprocess.run(cmd + [line], cwd=cwd)


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    cwd = os.path.abspath(args.cwd)
    if args.link or args.unlink or args.whoami:
        from . import link
        if args.unlink:
            print("Unlinked." if link.unlink() else "Nothing was linked.")
            return 0
        if args.whoami:
            print(link.status())
            return 0
        return link.run()
    if args.serve_mcp:
        from .connector import serve
        return serve(cwd)
    if args.setup:
        from . import setup
        return setup.run(args.setup, cwd)
    if args.memory:
        from .memory import Memory
        return _memory_cmd(Memory(cwd), args.memory)
    if args.brain:
        return _brain(args.brain, cwd, args.prompt)
    try:
        provider = make_provider(args.provider, args.model, args.base_url, args.api_key)
    except ProviderError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    if PRESETS[provider.name]["key_env"] and not provider.api_key:
        print(f"error: set {PRESETS[provider.name]['key_env']} (or KLOCODE_API_KEY) for provider "
              f"'{provider.name}'.", file=sys.stderr)
        return 2

    def approve(name: str, a: dict) -> bool:
        ans = _ask_approval(name, a)
        if ans == "always":
            agent.auto_approve = True
            return True
        return bool(ans)

    agent = Agent(provider, os.path.abspath(args.cwd), auto_approve=args.yes,
                  max_steps=args.max_steps, unsafe=args.unsafe,
                  approve=approve, on_event=_events)
    for srv, err in agent.mcp.errors.items():
        print(f"warning: connector '{srv}' failed to start: {err}", file=sys.stderr)
    warn = agent.memory.warning()
    if warn:
        print(f"warning: {warn}", file=sys.stderr)
    if args.resume and not agent.resume():
        print("No saved session found; starting fresh.")

    try:
        if args.prompt:
            agent.ask(" ".join(args.prompt))
            return 0
        print(f"KloCode {__version__} | {provider.name}:{provider.model} | {agent.root}")
        print("Type your request. /exit to quit, /memory to view notes, /skills to list skills, /tools to list connector tools.")
        while True:
            try:
                line = input("\nklo> ").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                return 0
            if not line:
                continue
            if line in ("/exit", "/quit"):
                return 0
            if line == "/memory":
                print(agent.memory.load() or "(no memory yet)")
                continue
            if line == "/tools":
                print("\n".join(x["function"]["name"] for x in agent.mcp.schemas) or "(no connector tools)")
                continue
            if line == "/skills":
                print("\n".join(agent.skills.names()) or "(no skills found)")
                continue
            agent.ask(line)
    except ProviderError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    finally:
        agent.close()


if __name__ == "__main__":
    sys.exit(main())
