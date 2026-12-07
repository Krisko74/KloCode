"""LoRA supervised fine-tune with TRL. Run on a GPU machine (free Colab/Kaggle T4 works for 1.5B).

  pip install trl peft datasets accelerate
  python training/sft_lora.py --data data/klocode_sft.jsonl --model Qwen/Qwen2.5-Coder-1.5B-Instruct

Check the base model's license on its Hugging Face card before you ship a tune (some sizes differ).
"""
import argparse

from datasets import load_dataset
from peft import LoraConfig
from trl import SFTConfig, SFTTrainer


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--model", default="Qwen/Qwen2.5-Coder-1.5B-Instruct")
    ap.add_argument("--out", default="klocode-sft")
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--max-length", type=int, default=2048)
    args = ap.parse_args()

    train = load_dataset("json", data_files=args.data, split="train")
    trainer = SFTTrainer(
        model=args.model,
        args=SFTConfig(
            output_dir=args.out,
            num_train_epochs=args.epochs,
            learning_rate=args.lr,
            max_length=args.max_length,
            per_device_train_batch_size=2,
            gradient_accumulation_steps=8,
            assistant_only_loss=False,  # needs a chat template with generation markers; enable if yours has them
            logging_steps=10,
            save_strategy="epoch",
            bf16=True,
        ),
        train_dataset=train,
        peft_config=LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, target_modules="all-linear",
                               task_type="CAUSAL_LM"),
    )
    trainer.train()
    trainer.save_model(args.out)


if __name__ == "__main__":
    main()
