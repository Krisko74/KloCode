"""One-command training: `klocode-train`.

Detects your GPU, picks a base model that fits, builds the clean dataset, fine-tunes with TRL + LoRA
for a time budget, saves a resumable adapter and provenance info. Heavy imports happen lazily so the
helpers here (and their tests) work without a GPU.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

# (min VRAM in GB, model). All Apache-2.0 per their Hugging Face cards at time of writing; verify yours.
TIERS = [
    (28, "Qwen/Qwen2.5-Coder-7B-Instruct"),
    (14, "Qwen/Qwen2.5-Coder-1.5B-Instruct"),
    (0, "Qwen/Qwen2.5-Coder-0.5B-Instruct"),
]
REPO_ROOT = Path(__file__).resolve().parent.parent


def choose_model(vram_gb: float) -> str:
    for need, model in TIERS:
        if vram_gb >= need:
            return model
    return TIERS[-1][1]


def parse_shard(text: str) -> tuple[int, int]:
    """'2/8' -> (2, 8): this machine trains slice 2 of 8 (1-based)."""
    try:
        i, n = (int(x) for x in text.split("/"))
    except ValueError as e:
        raise argparse.ArgumentTypeError("shard must look like 2/8") from e
    if not 1 <= i <= n:
        raise argparse.ArgumentTypeError("shard index must be between 1 and N")
    return i, n


def in_shard(line: str, shard: tuple[int, int]) -> bool:
    i, n = shard
    return int(hashlib.sha256(line.encode()).hexdigest(), 16) % n == i - 1


def gpu_problem(arch_list: list[str], capability: tuple[int, int]) -> str | None:
    """RTX 50-series (compute 12.x) needs a PyTorch build that ships sm_120 kernels."""
    want = f"sm_{capability[0]}{capability[1]}"
    if want not in arch_list and not any(a.startswith(f"sm_{capability[0]}") for a in arch_list):
        return (f"Your GPU is {want} but this PyTorch only ships {', '.join(arch_list)}. "
                "Reinstall torch from https://download.pytorch.org/whl/cu128 (CUDA 12.8+).")
    return None


def shard_file(src: Path, dst: Path, shard: tuple[int, int] | None) -> int:
    n = 0
    with src.open() as f, dst.open("w") as out:
        for line in f:
            if line.strip() and (shard is None or in_shard(line, shard)):
                out.write(line)
                n += 1
    return n


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="klocode-train", description=__doc__)
    ap.add_argument("--hours", type=float, default=4.0, help="training time budget")
    ap.add_argument("--model", help="override the auto-chosen base model")
    ap.add_argument("--shard", type=parse_shard, help="train on slice I/N so volunteers cover different data")
    ap.add_argument("--traces-dir", action="append", default=[], help="opt-in KloCode sessions to include")
    ap.add_argument("--out", default="klocode-adapter")
    ap.add_argument("--max-length", type=int, default=2048)
    ap.add_argument("--push-to-hub", metavar="REPO", help="upload the adapter to this Hugging Face repo")
    ap.add_argument("--dry-run", action="store_true", help="check GPU and plan, then stop")
    args = ap.parse_args(argv)

    try:
        import torch
    except ImportError:
        print("PyTorch is missing. Run ./train.sh (Linux/WSL) or .\\train.ps1 (Windows).", file=sys.stderr)
        return 2
    if not torch.cuda.is_available():
        print("No CUDA GPU found. Training needs an NVIDIA GPU.", file=sys.stderr)
        return 2
    props = torch.cuda.get_device_properties(0)
    vram = props.total_memory / 2**30
    problem = gpu_problem(torch.cuda.get_arch_list(), (props.major, props.minor))
    if problem:
        print(f"error: {problem}", file=sys.stderr)
        return 2
    model = args.model or choose_model(vram)
    tag = f"-shard{args.shard[0]}of{args.shard[1]}" if args.shard else ""
    out = Path(args.out + tag)
    print(f"GPU: {props.name}, {vram:.0f} GB | model: {model} | budget: {args.hours}h | out: {out}")
    if args.dry_run:
        return 0

    builder = REPO_ROOT / "training" / "build_dataset.py"
    if not builder.exists():
        print("error: run from a git clone installed with `pip install -e .` (use ./train.sh).", file=sys.stderr)
        return 2
    data_dir = Path("data")
    data_dir.mkdir(exist_ok=True)
    full = data_dir / "klocode_sft.jsonl"
    cmd = [sys.executable, str(builder), "--out", str(full)]
    for d in args.traces_dir:
        cmd += ["--traces-dir", d]
    subprocess.run(cmd, check=True)
    mine = data_dir / f"klocode_sft{tag}.jsonl"
    n = shard_file(full, mine, args.shard)
    if n == 0:
        print("error: dataset is empty (check license messages above).", file=sys.stderr)
        return 1
    print(f"{n} training examples")

    from datasets import load_dataset
    from peft import LoraConfig
    from transformers import TrainerCallback
    from trl import SFTConfig, SFTTrainer

    start, budget = time.time(), args.hours * 3600

    class Budget(TrainerCallback):
        def on_step_end(self, a, state, control, **kw):  # noqa: ANN001
            if time.time() - start > budget:
                control.should_save = True
                control.should_training_stop = True

    trainer = SFTTrainer(
        model=model,
        args=SFTConfig(
            output_dir=str(out), num_train_epochs=1, learning_rate=2e-4, max_length=args.max_length,
            per_device_train_batch_size=1, gradient_accumulation_steps=16, gradient_checkpointing=True,
            bf16=True, logging_steps=10, save_strategy="steps", save_steps=200, save_total_limit=2,
            model_init_kwargs={"dtype": "bfloat16"},
        ),
        train_dataset=load_dataset("json", data_files=str(mine), split="train"),
        peft_config=LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, target_modules="all-linear",
                               task_type="CAUSAL_LM"),
        callbacks=[Budget()],
    )
    resume = any(out.glob("checkpoint-*"))
    trainer.train(resume_from_checkpoint=resume or None)
    trainer.save_model(str(out))
    (out / "klocode_run.json").write_text(json.dumps({
        "base_model": model, "shard": args.shard, "examples": n, "hours_budget": args.hours,
        "seconds_trained": round(time.time() - start), "gpu": props.name,
        "data_sha256": hashlib.sha256(mine.read_bytes()).hexdigest()}, indent=1))
    print(f"Saved adapter to {out}")
    if args.push_to_hub:
        from huggingface_hub import HfApi
        HfApi().upload_folder(folder_path=str(out), repo_id=args.push_to_hub, repo_type="model")
        print(f"Uploaded to https://huggingface.co/{args.push_to_hub}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
