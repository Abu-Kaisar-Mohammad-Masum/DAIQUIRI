#!/usr/bin/env bash
set -euo pipefail
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip setuptools wheel
pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
python -c 'import torch; from hqq.core.quantize import HQQLinear; assert torch.cuda.is_available(); print(torch.cuda.get_device_name())'
