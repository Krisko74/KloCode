#!/usr/bin/env bash
# Train KloCode's model on a Google Compute Engine GPU VM, then delete the VM.
# Run this in Google Cloud Shell (free, already logged in) or anywhere gcloud is set up.
# UNTESTED by the author. It costs real money while the VM runs (roughly a dollar an hour for one
# L4; check current pricing). A new project often has 0 GPU quota: request it under
# IAM & Admin > Quotas ("GPUs (all regions)" and "NVIDIA L4 GPUs"). The VM is deleted on exit.
set -euo pipefail

PROJECT="${PROJECT:-$(gcloud config get-value project)}"
ZONE="${ZONE:-us-central1-a}"
NAME="klocode-train-$(date +%s)"
MODEL="${MODEL:-Qwen/Qwen2.5-Coder-1.5B-Instruct}"

cleanup() { echo "Deleting $NAME..."; gcloud compute instances delete "$NAME" --zone "$ZONE" --project "$PROJECT" --quiet || true; }
trap cleanup EXIT

gcloud compute instances create "$NAME" --project "$PROJECT" --zone "$ZONE" \
  --machine-type g2-standard-8 --accelerator type=nvidia-l4,count=1 \
  --image-family pytorch-latest-gpu --image-project deeplearning-platform-release \
  --maintenance-policy TERMINATE --boot-disk-size 100GB \
  --metadata install-nvidia-driver=True

echo "Waiting for SSH and GPU driver..."
for i in $(seq 1 30); do
  gcloud compute ssh "$NAME" --zone "$ZONE" --project "$PROJECT" --command "nvidia-smi -L" 2>/dev/null && break
  sleep 20
done

gcloud compute ssh "$NAME" --zone "$ZONE" --project "$PROJECT" --command "
  set -e
  pip install -q trl peft datasets accelerate huggingface_hub
  git clone https://github.com/Krisko74/KloCode && cd KloCode
  python training/build_dataset.py --out data/klocode_sft.jsonl
  python training/sft_lora.py --data data/klocode_sft.jsonl --model $MODEL --out klocode-sft
  tar czf ~/klocode-sft.tgz klocode-sft
"
gcloud compute scp "$NAME":~/klocode-sft.tgz . --zone "$ZONE" --project "$PROJECT"
echo "Done: klocode-sft.tgz"
