#!/usr/bin/env bash
set -euo pipefail
source_dir=/home/ubuntu/tfm-apex-source
commit=4db540366dd9e3c1545825550685f630e3efbe01
if [[ ! -d "$source_dir" ]]; then
  git init "$source_dir"
  git -C "$source_dir" remote add origin https://github.com/NVIDIA/apex.git
  git -C "$source_dir" fetch --depth 1 origin "$commit"
  git -C "$source_dir" checkout --detach FETCH_HEAD
fi
test "$(git -C "$source_dir" rev-parse HEAD)" = "$commit"
export CUDA_HOME=/usr/local/cuda
export TORCH_CUDA_ARCH_LIST=8.0
export MAX_JOBS=16
export APEX_PARALLEL_BUILD=8
export APEX_CPP_EXT=1
export APEX_CUDA_EXT=1
sudo --preserve-env=CUDA_HOME,TORCH_CUDA_ARCH_LIST,MAX_JOBS,APEX_PARALLEL_BUILD,APEX_CPP_EXT,APEX_CUDA_EXT \
  /opt/pytorch/bin/python -m pip install -v --no-build-isolation --no-deps "$source_dir"
/opt/pytorch/bin/python - <<'PY'
import torch, apex, fused_weight_gradient_mlp_cuda
print('Apex fused weight-gradient extension is available', torch.__version__)
PY
