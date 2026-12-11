"""AirLLM backend: run large open-weight models on a small GPU (or CPU) by streaming
one layer at a time from disk.

Trade-off, stated plainly: it needs little VRAM but is slow (every generated token
re-reads all layers from disk) and the first run needs large disk space to split the
checkpoint. Good for a patient local brain on modest hardware, not for fast agent loops.

Install:  pip install airllm   (optionally bitsandbytes for compression='4bit')
Not bundled: AirLLM is its own project; check its licence file before redistributing.
"""
from __future__ import annotations

from dataclasses import dataclass

from .providers import ProviderError
from .textcalls import flatten_messages, parse_reply, render_tools

DEFAULT_MODEL = "Qwen/Qwen2.5-Coder-32B-Instruct"  # dense 32.5B, Apache-2.0 per its model card


@dataclass
class AirLLMProvider:
    name: str = "airllm"
    model: str = DEFAULT_MODEL
    compression: str | None = None      # None, "4bit" or "8bit" (needs bitsandbytes)
    hf_token: str | None = None
    max_new_tokens: int = 1024
    base_url: str = ""
    api_key: str = ""
    _engine: object = None              # injectable for tests

    def _load(self):
        if self._engine is not None:
            return self._engine
        try:
            from airllm import AutoModel
        except ImportError as e:
            raise ProviderError("AirLLM is not installed. Run: pip install airllm") from e
        kwargs: dict = {}
        if self.compression:
            kwargs["compression"] = self.compression
        if self.hf_token:
            kwargs["hf_token"] = self.hf_token
        try:
            self._engine = AutoModel.from_pretrained(self.model, **kwargs)
        except Exception as e:  # noqa: BLE001 - AirLLM raises many types (disk, gated repo, versions)
            raise ProviderError(f"AirLLM could not load {self.model}: {e}") from e
        return self._engine

    def chat(self, messages: list[dict], tools: list[dict] | None = None) -> dict:
        eng = self._load()
        msgs = flatten_messages(messages)
        if tools and msgs and msgs[0]["role"] == "system":
            msgs[0] = {"role": "system", "content": msgs[0]["content"] + "\n\n" + render_tools(tools)}
        tok = eng.tokenizer
        prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        ids = tok([prompt], return_tensors="pt")["input_ids"]
        out = eng.generate(ids.to(getattr(eng, "device", "cpu")), max_new_tokens=self.max_new_tokens,
                           use_cache=True, return_dict_in_generate=True)
        new = out.sequences[0][ids.shape[1]:]
        return parse_reply(tok.decode(new, skip_special_tokens=True))
