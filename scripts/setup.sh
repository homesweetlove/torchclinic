#!/usr/bin/env bash
# Create the project virtual environment (no sudo, no system changes).
set -euo pipefail
cd "$(dirname "$0")/.."
python3 -m venv .venv
.venv/bin/pip install --upgrade pip setuptools wheel
if command -v nvidia-smi >/dev/null; then
  .venv/bin/pip install torch torchvision --index-url https://download.pytorch.org/whl/cu130
else
  .venv/bin/pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
fi
.venv/bin/pip install -e ".[dev,experiments,compare,monitor]"
.venv/bin/python -m torchclinic.cli.main env > environment/env_setup.json
.venv/bin/pip freeze --exclude-editable > environment/requirements-lock.txt
.venv/bin/python -c "from experiments.common.data import prepare_all; prepare_all()"   # MNIST / FashionMNIST / CIFAR-10 + sha256 manifests
echo "setup done"
