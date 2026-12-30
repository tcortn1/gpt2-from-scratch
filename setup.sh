#!/usr/bin/env bash
# Runs ON the Lambda instance: cd ~/nanogpt && bash setup.sh
set -euo pipefail

nvidia-smi --query-gpu=name,memory.total --format=csv

python3 -m venv ~/venv
source ~/venv/bin/activate
pip install -q --upgrade pip
# Lambda's driver is CUDA 12.8: the default PyPI torch wheel needs a newer driver and fails at cuda init
pip install -q torch --index-url https://download.pytorch.org/whl/cu128
pip install -q numpy tiktoken transformers datasets tqdm

python - <<'EOF'
import torch
print("torch", torch.__version__, "| cuda", torch.cuda.is_available(), "| gpus", torch.cuda.device_count())
print("bf16 supported:", torch.cuda.is_bf16_supported())
EOF

grep -q 'source ~/venv/bin/activate' ~/.bashrc || echo 'source ~/venv/bin/activate' >> ~/.bashrc
echo "Done. Run training inside tmux:  tmux new -s train   then   python train_gpt2.py"
