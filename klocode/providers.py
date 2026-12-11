"""Pluggable model backends.

Every backend speaks the OpenAI-compatible /chat/completions protocol, which
Gemini, OpenRouter, Ollama, LM Studio, vLLM and OpenAI all expose. One adapter,
many backends. Zero third-party dependencies.
"""
from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field

PRESETS = {
    "gemini": {
        "base_url": "https://generativelanguage.googleapis.com/v1beta/openai",
        "key_env": "GEMINI_API_KEY",
        "model": "gemini-2.5-flash",
    },
    "openrouter": {
        "base_url": "https://openrouter.ai/api/v1",
        "key_env": "OPENROUTER_API_KEY",
        "model": "openrouter/auto",
    },
    "ollama": {
        "base_url": "http://localhost:11434/v1",
        "key_env": "",
        "model": "qwen2.5-coder",
    },
    "openai": {
        "base_url": "https://api.openai.com/v1",
        "key_env": "OPENAI_API_KEY",
        "model": "gpt-4.1-mini",
    },
    # Moonshot's OpenAI-compatible API. Model id taken from public coverage of the K3.1 Pro
    # launch; confirm it in Moonshot's console before relying on it.
    "kimi": {
        "base_url": "https://api.moonshot.ai/v1",
        "key_env": "MOONSHOT_API_KEY",
        "model": "kimi-k3.1-pro",
    },
    "deepseek": {
        "base_url": "https://api.deepseek.com/v1",
        "key_env": "DEEPSEEK_API_KEY",
        "model": "deepseek-chat",
    },
    # Local weights streamed layer by layer (slow, tiny VRAM). Needs: pip install airllm
    "airllm": {"base_url": "", "key_env": "", "model": "Qwen/Qwen2.5-Coder-32B-Instruct"},
    "custom": {"base_url": "", "key_env": "KLOCODE_API_KEY", "model": ""},
}


class ProviderError(RuntimeError):
    pass


@dataclass
class Provider:
    name: str = "gemini"
    base_url: str = ""
    api_key: str = ""
    model: str = ""
    timeout: int = 120
    retries: int = 3
    extra_headers: dict = field(default_factory=dict)

    @classmethod
    def from_env(cls, name: str | None = None, model: str | None = None,
                 base_url: str | None = None, api_key: str | None = None) -> Provider:
        name = name or os.environ.get("KLOCODE_PROVIDER", "gemini")
        if name not in PRESETS:
            raise ProviderError(f"Unknown provider '{name}'. Choose from: {', '.join(PRESETS)}")
        p = PRESETS[name]
        key_env = p["key_env"]
        key = api_key or os.environ.get("KLOCODE_API_KEY") or (os.environ.get(key_env, "") if key_env else "")
        if not key and key_env:
            from .link import get_key  # key saved by `klocode --link`
            key = get_key(name)
        return cls(
            name=name,
            base_url=(base_url or os.environ.get("KLOCODE_BASE_URL") or p["base_url"]).rstrip("/"),
            api_key=key,
            model=model or os.environ.get("KLOCODE_MODEL") or p["model"],
        )

    def chat(self, messages: list[dict], tools: list[dict] | None = None) -> dict:
        """Send one chat request, return the assistant message dict."""
        if not self.base_url:
            raise ProviderError("No base_url set. Use --base-url or KLOCODE_BASE_URL.")
        if not self.model:
            raise ProviderError("No model set. Use --model or KLOCODE_MODEL.")
        body: dict = {"model": self.model, "messages": messages}
        if tools:
            body["tools"] = tools
        headers = {"Content-Type": "application/json", **self.extra_headers}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        data = json.dumps(body).encode()
        url = f"{self.base_url}/chat/completions"

        last_err: Exception | None = None
        for attempt in range(self.retries):
            req = urllib.request.Request(url, data=data, headers=headers, method="POST")
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                    payload = json.loads(resp.read().decode())
                break
            except urllib.error.HTTPError as e:
                detail = e.read().decode(errors="replace")[:500]
                if e.code in (429, 500, 502, 503, 504) and attempt < self.retries - 1:
                    time.sleep(2 ** attempt)
                    last_err = ProviderError(f"HTTP {e.code}: {detail}")
                    continue
                raise ProviderError(f"HTTP {e.code} from {self.name}: {detail}") from e
            except (urllib.error.URLError, TimeoutError) as e:
                last_err = e
                if attempt < self.retries - 1:
                    time.sleep(2 ** attempt)
                    continue
                raise ProviderError(f"Cannot reach {url}: {e}") from e
        else:
            raise ProviderError(f"Request failed: {last_err}")

        try:
            return payload["choices"][0]["message"]
        except (KeyError, IndexError, TypeError) as e:
            raise ProviderError(f"Unexpected response shape: {str(payload)[:300]}") from e


def make_provider(name=None, model=None, base_url=None, api_key=None):
    """Build the right backend object: an HTTP provider, or the local AirLLM one."""
    name = name or os.environ.get("KLOCODE_PROVIDER", "gemini")
    if name == "airllm":
        from .airllm_backend import AirLLMProvider
        return AirLLMProvider(model=model or os.environ.get("KLOCODE_MODEL") or PRESETS["airllm"]["model"],
                              compression=os.environ.get("KLOCODE_AIRLLM_COMPRESSION") or None,
                              hf_token=os.environ.get("HF_TOKEN") or None)
    return Provider.from_env(name, model, base_url, api_key)
