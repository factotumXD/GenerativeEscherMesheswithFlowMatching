#!/usr/bin/env bash
set -euo pipefail

usage() {
    echo 'Usage: ./install.sh [sd|moss|if]'
    echo 'Install in the active Python environment after installing CUDA PyTorch and torchvision.'
}

backend=${1:-sd}
case "$backend" in
    -h|--help) usage; exit 0 ;;
    sd|moss|if) ;;
    *) usage >&2; exit 2 ;;
esac
if (( $# > 1 )); then usage >&2; exit 2; fi
cd -- "$(dirname -- "$0")"

python - <<'PY'
import sys
try:
    import torch
    import torchvision
    from torch.utils.cpp_extension import CUDA_HOME
except ImportError as exc:
    sys.exit(f"Install matching CUDA builds of torch and torchvision first ({exc}). See README.md.")
from pathlib import Path
if torch.version.cuda is None or not CUDA_HOME or not (Path(CUDA_HOME) / "bin/nvcc").is_file():
    sys.exit("The renderer needs CUDA PyTorch and a matching toolkit with nvcc. See README.md.")
PY

case "$backend" in
    moss) python -m pip install -r requirements-moss.txt ;;
    if) python -m pip install -e '.[deepfloyd]' ;;
    sd) python -m pip install -e . ;;
esac
# The extension builds against the PyTorch headers in the active environment.
python -m pip install 'setuptools>=64,<82' wheel ninja
python -m pip install --no-build-isolation 'git+https://github.com/NVlabs/nvdiffrast.git@v0.4.0'
