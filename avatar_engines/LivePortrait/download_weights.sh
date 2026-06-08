#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

python -m pip install -U "huggingface_hub[cli]"
huggingface-cli download KlingTeam/LivePortrait \
  --local-dir pretrained_weights \
  --exclude "*.git*" "README.md" "docs"

echo "LivePortrait pretrained weights downloaded to avatar_engines/LivePortrait/pretrained_weights"
