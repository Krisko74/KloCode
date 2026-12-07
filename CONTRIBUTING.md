# Contributing and community training

KloCode is MIT licensed and built in the open. Two ways to help:

## Code
`make dev`, then `make lint` and `make test`. Open a pull request. Keep third-party code under its own
license in `third_party/`.

## Lend your GPU (community training)
You need an NVIDIA GPU (an RTX 5090 with 32 GB works well) and about 4 hours.

```bash
git clone https://github.com/Krisko74/KloCode && cd KloCode
./train.sh --shard 3/8 --push-to-hub YOUR_HF_NAME/klocode-adapter-3of8     # Linux / WSL
.\train.ps1 --shard 3/8 --push-to-hub YOUR_HF_NAME/klocode-adapter-3of8    # Windows
```

- Pick a shard number from the pinned issue so volunteers cover different slices of the data.
- `--hours N` changes the budget. Training saves checkpoints and resumes if you run it again.
- Add `--dry-run` first to check your GPU and see which model it will use.
- Skip `--push-to-hub` to keep the adapter local (`klocode-adapter-shardXofN/`).

### Honest expectations
Each volunteer produces a LoRA adapter, not a finished model. Maintainers evaluate adapters and may
merge or pick the best ones; merging adapters is experimental and not guaranteed to help.

### Data rules (enforced by the scripts)
- Open-license datasets only, license checked at run time.
- No outputs from Claude, Gemini or GPT. No scraped YouTube.
- Your own KloCode sessions are never included unless you pass `--traces-dir`, and even then only
  sessions from allowlisted open-weight backends, scrubbed of keys, emails and personal paths.
