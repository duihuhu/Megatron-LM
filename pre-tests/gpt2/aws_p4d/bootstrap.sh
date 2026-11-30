#!/usr/bin/env bash
set -euo pipefail
# Run only on the four fresh AWS PyTorch 2.7 DLAMI hosts.
sudo cloud-init status --wait
test -x /opt/pytorch/bin/python
test -x /opt/amazon/efa/bin/fi_info
test -f /opt/amazon/efa/include/rdma/fabric.h
test -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)"
sudo apt-get update
sudo apt-get -o DPkg::Lock::Timeout=300 install -y --no-install-recommends build-essential python3-dev libibverbs-dev libisal-dev libboost-system-dev pkg-config
export CUDA_HOME=/usr/local/cuda
export CUDNN_HOME=/opt/pytorch/lib/python3.12/site-packages/nvidia/cudnn
export NVTE_FRAMEWORK=pytorch
export MAX_JOBS=8
# Keep DLAMI's torch/NCCL/EFA stack; match the TE version validated on L20.
sudo --preserve-env=CUDA_HOME,NVTE_FRAMEWORK,MAX_JOBS /opt/pytorch/bin/python -m pip install \
  'numpy==1.26.4' 'pybind11==2.13.6' packaging psutil tqdm pyyaml ninja einops tensorstore wheel regex
sudo --preserve-env=CUDA_HOME,NVTE_FRAMEWORK,MAX_JOBS /opt/pytorch/bin/python -m pip install \
  --no-build-isolation 'transformer-engine[pytorch]==2.6.0'
# The downloaded cu12 2.6 core wheel currently links to CUDA 13. Build the
# same upstream revision against this DLAMI's CUDA 12.8 when that occurs.
te_core=/opt/pytorch/lib/python3.12/site-packages/transformer_engine/wheel_lib/libtransformer_engine.so
if ldd "$te_core" | grep -q 'libcublas.so.13 => not found'; then
  bash /tmp/tfm-aws-rebuild-te-core.sh
fi
bash /tmp/tfm-aws-install-apex.sh
/opt/pytorch/bin/python - <<'PY'
import torch, transformer_engine.pytorch, numpy, pybind11
print('torch', torch.__version__, 'cuda', torch.version.cuda, 'gpus', torch.cuda.device_count())
assert torch.cuda.device_count() == 8
assert all('A100' in torch.cuda.get_device_name(i) for i in range(8))
PY
/opt/amazon/efa/bin/fi_info -p efa -t FI_EP_RDM
nvidia-smi topo -m
