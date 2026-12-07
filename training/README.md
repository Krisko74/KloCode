# Training KloCode's model

KloCode is an agent, not a model. This folder fine-tunes an open-weight coding model you then plug in
as a backend (Ollama, or any OpenAI-compatible server).

## Rules this pipeline enforces

- No training on outputs from Claude, Gemini or GPT. Anthropic's and Google's terms restrict training
  competing models on their services' outputs. Traces from those backends are skipped.
- Open datasets only, and only if their card license is allowlisted (checked at run time).
- KloCode traces are opt-in, scrubbed of keys, emails and personal paths, and kept only if an
  allowed open-weight backend produced them.
- No scraped YouTube. Use your own content or licensed data.

## Free GPU

Open `klocode_train.ipynb` in Google Colab (free T4) or Kaggle (free GPU quota; limits change). OpenRouter and OpenAI APIs are for running models, not training them.

## Google Compute Engine

`training/gce_train.sh` creates a GPU VM, trains, downloads the adapter and deletes the VM. Run it in Cloud Shell. It costs money and needs GPU quota; read the header first.

## One command

`./train.sh` (or `train.ps1`) does everything below on your own GPU. See ../CONTRIBUTING.md.

## Manual steps

```bash
python training/build_dataset.py --out data/klocode_sft.jsonl --traces-dir ~/project/.klocode/sessions
python training/sft_lora.py --data data/klocode_sft.jsonl      # on a GPU box
```

Bit width is not model size: a "32B" model has 32 billion parameters; quantization (4 or 8 bit)
only shrinks how much memory they take. 4-bit 32B needs roughly 20 GB of VRAM.
