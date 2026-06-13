#!/usr/bin/env bash
set -euo pipefail

python -m pip install uv
python -m uv pip install --system \
  torch==2.3.1 \
  torchvision==0.18.1 \
  pillow==10.4.0 \
  numpy==1.26.4
