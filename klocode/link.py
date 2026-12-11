"""Account linking: tie this KloCode install to your Claude account label + your own model key.

What this does today (local only, nothing is uploaded):
  * records which Claude account email this install is for (a label, shown to connectors);
  * stores your Gemini / other provider API key once, with owner-only permissions,
    so every terminal on this machine uses it without exporting env vars.

What it does NOT do: verify identity with Anthropic. Real cross-device account binding needs
a hosted sign-in service (OAuth). The label here is the hook that service would attach to.
"""
from __future__ import annotations

import getpass
import json
import os
import stat
from pathlib import Path


def home_dir(home: str | Path | None = None) -> Path:
    return Path(home or os.environ.get("KLOCODE_HOME") or Path.home() / ".klocode")


def _write_private(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, stat.S_IRUSR | stat.S_IWUSR)
    with os.fdopen(fd, "w") as f:
        json.dump(data, f, indent=2)
    os.replace(tmp, path)
    try:
        path.chmod(stat.S_IRUSR | stat.S_IWUSR)  # no-op on Windows
    except OSError:
        pass


def load_account(home=None) -> dict:
    p = home_dir(home) / "account.json"
    try:
        return json.loads(p.read_text())
    except (OSError, json.JSONDecodeError):
        return {}


def get_key(provider: str, home=None) -> str:
    try:
        keys = json.loads((home_dir(home) / "secrets.json").read_text())
    except (OSError, json.JSONDecodeError):
        return ""
    return keys.get(provider, "")


def save_link(claude_email: str, provider: str, api_key: str, home=None) -> Path:
    h = home_dir(home)
    acct = load_account(home)
    acct.update({"claude_account": claude_email, "provider": provider})
    _write_private(h / "account.json", acct)
    if api_key:
        try:
            keys = json.loads((h / "secrets.json").read_text())
        except (OSError, json.JSONDecodeError):
            keys = {}
        keys[provider] = api_key
        _write_private(h / "secrets.json", keys)
    return h


def unlink(home=None) -> bool:
    h = home_dir(home)
    gone = False
    for name in ("account.json", "secrets.json"):
        try:
            (h / name).unlink()
            gone = True
        except FileNotFoundError:
            pass
    return gone


def status(home=None) -> str:
    a = load_account(home)
    if not a:
        return "Not linked. Run: klocode --link"
    has_key = bool(get_key(a.get("provider", "gemini"), home))
    return (f"Linked to Claude account {a.get('claude_account') or '(none)'} | "
            f"provider {a.get('provider')} | key {'stored' if has_key else 'missing'}")


def run(home=None, ask=input, secret=getpass.getpass, out=print) -> int:
    out("Link KloCode to your accounts. Your key stays on this machine (file readable only by you).")
    try:
        email = ask("Claude account email (a label for connectors; blank to skip): ").strip()
        prov = ask("Model provider [gemini]: ").strip() or "gemini"
        key = secret(f"{prov} API key (get one at https://aistudio.google.com/apikey for gemini; hidden): ").strip()
    except EOFError:
        return 1
    h = save_link(email, prov, key, home)
    out(f"Saved to {h}. {status(home)}")
    return 0
