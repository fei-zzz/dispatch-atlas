#!/usr/bin/env bash
# Run on Linux/WSL. The build lives outside the website checkout.
set -euo pipefail
repo_dir="$(cd "$(dirname "$0")/.." && pwd)"
build_root="${ATLAS_BUILD_ROOT:-$HOME/workspaces/dispatch-atlas-build}"
source_dir="$build_root/pytorch"
export PATH="$build_root/venv/bin:$PATH"
test -f "$source_dir/atlas-build.json" || python "$repo_dir/scripts/patch_torch.py" "$source_dir"
export USE_CUDA=0 USE_ROCM=0 USE_DISTRIBUTED=0 USE_MKLDNN=0
export USE_NNPACK=0 USE_QNNPACK=0 USE_PYTORCH_QNNPACK=0 USE_XNNPACK=0 USE_FBGEMM=0
export USE_KINETO=0 BUILD_TEST=0 USE_OPENMP=0 USE_ITT=0 USE_MIMALLOC=0
export MAX_JOBS="${MAX_JOBS:-6}" CMAKE_BUILD_TYPE=Release PYTORCH_BUILD_VERSION=2.13.0 PYTORCH_BUILD_NUMBER=1
export CXXFLAGS="${CXXFLAGS:-} -DHAS_TORCH_SHOW_DISPATCH_TRACE"
cd "$source_dir"
python -m pip install --no-build-isolation -v -e .
cp atlas-build.json "$build_root/atlas-build.json"
cd "$repo_dir"
python -c 'import torch; print(torch.__version__, torch.__file__)'
