#!/usr/bin/env bash
set -euo pipefail
# CUDA 12.8 core-only workaround; keep TE 2.6's existing PyTorch extension.
source_dir=/home/ubuntu/tfm-transformer-engine-2.6-source
commit=c90a720765bc01ebb5ba1f70a7ce2d16b2e46d77
if [[ ! -d "$source_dir" ]]; then
  git clone --depth 1 --branch v2.6 https://github.com/NVIDIA/TransformerEngine.git "$source_dir"
fi
test "$(git -C "$source_dir" rev-parse HEAD)" = "$commit"
git -C "$source_dir" submodule update --init --depth 1 3rdparty/cudnn-frontend
cmake -S "$source_dir/transformer_engine/common" -B "$source_dir/build-cuda128" -G Ninja \
  -DCMAKE_MAKE_PROGRAM=/opt/pytorch/bin/ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc -DCMAKE_CUDA_ARCHITECTURES=80 \
  -DPython_EXECUTABLE=/opt/pytorch/bin/python \
  -DCUDNN_PATH=/opt/pytorch/lib/python3.12/site-packages/nvidia/cudnn
cmake --build "$source_dir/build-cuda128" --parallel 16
core=/opt/pytorch/lib/python3.12/site-packages/transformer_engine/wheel_lib/libtransformer_engine.so
backup=/home/ubuntu/tfm-checkpoint-benchmark/te-core-original-wheel.so.backup
mkdir -p /home/ubuntu/tfm-checkpoint-benchmark
if [[ ! -e "$backup" ]]; then sudo cp -p "$core" "$backup"; fi
sudo install -m 755 "$source_dir/build-cuda128/libtransformer_engine.so" "$core.tfm-new"
sudo mv "$core.tfm-new" "$core"
sha256sum "$core"
ldd "$core"
