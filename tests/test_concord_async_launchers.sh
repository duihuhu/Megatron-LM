#!/bin/bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

for script in pre-tests/gpt2/para_a800/*-4nodes/test_concord.sh; do
    async_output=$(PRINT_CMD=1 CONCORD_ASYNC_SAVE=1 CONCORD_ASYNC_PARITY=1 bash "$script" 0 0 1 2 3 4 5 6 7 save --train-iters 3)
    [[ "$async_output" == *"--async-save"* ]]
    [[ "$async_output" != *"--concord-async-parity"* ]]
    [[ "$async_output" != *"--ec-checkpoint-write-only-penultimate-iter"* ]]
    sync_output=$(PRINT_CMD=1 CONCORD_ASYNC_SAVE=0 CONCORD_ASYNC_PARITY=1 bash "$script" 0 0 1 2 3 4 5 6 7 save)
    [[ "$sync_output" != *"--async-save"* ]]
    [[ "$sync_output" == *"--concord-async-parity"* ]]
    [[ "$sync_output" == *"--ec-checkpoint-write-only-penultimate-iter"* ]]
    explicit_output=$(PRINT_CMD=1 CONCORD_ASYNC_SAVE=0 CONCORD_ASYNC_PARITY=1 bash "$script" 0 0 1 2 3 4 5 6 7 save --async-save)
    [[ "$explicit_output" == *"--async-save"* ]]
    [[ "$explicit_output" != *"--concord-async-parity"* ]]
    [[ "$explicit_output" != *"--ec-checkpoint-write-only-penultimate-iter"* ]]
    if PRINT_CMD=1 CONCORD_ASYNC_SAVE=1 bash "$script" 0 0 1 2 3 4 5 6 7 save --concord-async-parity > /dev/null 2>&1; then
        echo "Error: conflicting async P2 flag was accepted: $script" >&2
        exit 1
    fi
    printf 'OK: %s (env async, explicit async, sync, conflict)\n' "$script"
done
