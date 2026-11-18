#!/usr/bin/env bash
# CPU-only real libfabric tests. Build all four extensions with libfabric first.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
PYTHON_CMD=${PYTHON_CMD:-python3}
CXX=${CXX:-g++}
build_dir=$(mktemp -d /tmp/ckpt-fabric-test.XXXXXX)
trap 'rm -rf -- "$build_dir"' EXIT
source_file=megatron/core/dist_checkpointing/strategies/fabric_transport.cpp
"$CXX" -std=c++17 -pthread -DCKPT_LIBFABRIC_ENABLED=0 \
    tests/test_fabric_transport.cpp "$source_file" -o "$build_dir/stub"
"$build_dir/stub"
CKPT_WITH_LIBFABRIC=1 "$PYTHON_CMD" \
    megatron/core/dist_checkpointing/strategies/fabric_build.py > "$build_dir/flags"
mapfile -t fabric_flags < "$build_dir/flags"
"$CXX" -std=c++17 -pthread tests/test_fabric_transport.cpp "$source_file" \
    -o "$build_dir/transport" "${fabric_flags[@]}"
export CKPT_RDMA_BACKEND=libfabric
export FI_PROVIDER="${FI_PROVIDER:-tcp;ofi_rxm}"
for mode in transfer bootstrap version length timeout; do
    "$build_dir/transport" "$mode"
done
"$PYTHON_CMD" tests/test_fabric_config.py
"$PYTHON_CMD" tests/test_checkpoint_fabric_native.py
CKPT_TEST_RDMA=1 "$PYTHON_CMD" tests/test_ec_async_save.py
