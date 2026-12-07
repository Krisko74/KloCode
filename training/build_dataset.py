"""Build a clean SFT dataset (chat format) for TRL.

Sources:
  1. Open datasets listed in datasets.json, only if their card license is allowed.
  2. Opt-in KloCode traces (.klocode/sessions), only from allowed open-weight backends,
     with secrets and personal paths scrubbed.

Usage: python training/build_dataset.py --out data/klocode_sft.jsonl [--traces-dir PATH ...]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from klocode.scrub import scrub  # noqa: E402

MIN_CHARS, MAX_CHARS = 20, 12_000


def trace_examples(dirs, allowed_backends):
    """Yield {'messages': [user, assistant]} pairs from saved sessions."""
    for d in dirs:
        for f in sorted(Path(d).glob("2*.json")):
            if f.name.endswith(".meta.json"):
                continue
            meta_f = f.with_suffix(".meta.json")
            if not meta_f.exists():
                continue  # unknown backend: skip, provenance matters
            if json.loads(meta_f.read_text()).get("provider") not in allowed_backends:
                continue
            msgs = json.loads(f.read_text())
            pending = None
            for m in msgs:
                if m.get("role") == "user":
                    pending = m.get("content", "")
                elif m.get("role") == "assistant" and not m.get("tool_calls") and pending:
                    text = m.get("content", "")
                    if MIN_CHARS <= len(text) <= MAX_CHARS and len(pending) <= MAX_CHARS:
                        yield {"messages": [{"role": "user", "content": scrub(pending)},
                                            {"role": "assistant", "content": scrub(text)}]}
                    pending = None


def dataset_examples(cfg):
    from datasets import load_dataset  # lazy: only needed when training data is pulled
    from huggingface_hub import HfApi

    allowed = set(cfg["allowed_licenses"])
    for ds in cfg["datasets"]:
        info = HfApi().dataset_info(ds["name"])
        lic = (info.card_data.get("license") if info.card_data else None) or "unknown"
        lic = lic[0] if isinstance(lic, list) else lic
        if str(lic).lower() not in allowed:
            print(f"SKIP {ds['name']}: license '{lic}' not in allowlist", file=sys.stderr)
            continue
        rows = load_dataset(ds["name"], split=ds.get("split", "train"))
        cols = rows.column_names
        pc, rc = ds["prompt_column"], ds["response_column"]
        if pc not in cols or rc not in cols:
            sys.exit(f"{ds['name']}: columns {cols} do not include '{pc}'/'{rc}'. Fix datasets.json.")
        for i, r in enumerate(rows):
            if i >= ds.get("max_rows", 10_000):
                break
            p, a = str(r[pc]), str(r[rc])
            if MIN_CHARS <= len(a) <= MAX_CHARS and len(p) <= MAX_CHARS:
                yield {"messages": [{"role": "user", "content": p}, {"role": "assistant", "content": a}]}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(Path(__file__).with_name("datasets.json")))
    ap.add_argument("--out", default="data/klocode_sft.jsonl")
    ap.add_argument("--traces-dir", action="append", default=[])
    ap.add_argument("--no-datasets", action="store_true", help="traces only")
    args = ap.parse_args()
    cfg = json.loads(Path(args.config).read_text())

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    seen, n = set(), 0
    with out.open("w") as fh:
        sources = []
        if not args.no_datasets:
            sources.append(dataset_examples(cfg))
        if cfg["traces"]["enabled"] and args.traces_dir:
            sources.append(trace_examples(args.traces_dir, set(cfg["traces"]["allowed_backends"])))
        for src in sources:
            for ex in src:
                key = json.dumps(ex, sort_keys=True)
                if key in seen:
                    continue
                seen.add(key)
                fh.write(json.dumps(ex) + "\n")
                n += 1
    print(f"wrote {n} examples to {out}")


if __name__ == "__main__":
    main()
