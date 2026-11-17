#!/bin/bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

for scheme in basic_ec eccheck; do
    if [[ "$scheme" == basic_ec ]]; then
        variable=BASIC_EC_ASYNC_SAVE
    else
        variable=ECCHECK_ASYNC_SAVE
    fi
    for script in pre-tests/gpt2/para_a800/*-4nodes/test_${scheme}.sh pre-tests/gpt2/a800/test_335M_${scheme}.sh; do
        bash -n "$script"
        async_output=$(env PRINT_CMD=1 "$variable=1" bash "$script" 0 0 save --train-iters 3)
        [[ "$async_output" == *"--async-save"* ]]
        [[ "$async_output" != *"--ec-checkpoint-write-only-penultimate-iter"* ]]
        explicit_output=$(env PRINT_CMD=1 "$variable=0" bash "$script" 0 0 save --async-save)
        [[ "$explicit_output" == *"--async-save"* ]]
        [[ "$explicit_output" != *"--ec-checkpoint-write-only-penultimate-iter"* ]]
        sync_output=$(env PRINT_CMD=1 "$variable=0" bash "$script" 0 0 save)
        [[ "$sync_output" != *"--async-save"* ]]
        [[ "$sync_output" == *"--ec-checkpoint-write-only-penultimate-iter"* ]]
        load_output=$(env PRINT_CMD=1 "$variable=0" bash "$script" 0 0 load)
        [[ "$load_output" == *"--load "* ]]
        [[ "$load_output" != *"--save "* ]]
        if env PRINT_CMD=1 "$variable=invalid" bash "$script" 0 0 save >/dev/null 2>&1; then
            echo "Invalid async switch accepted by $script" >&2
            exit 1
        fi
        printf 'OK: %s (env/explicit async, sync, ordinary load, validation)\n' "$script"
    done
    script="pre-tests/gpt2/a800/test_335M_${scheme}.sh"
    allocated=$(env PRINT_CMD=1 SLURM_EXEC_GPU_UUIDS=GPU-test0,GPU-test1 "$variable=1" bash "$script" 0 1 save)
    [[ "$allocated" == *"CUDA_VISIBLE_DEVICES=GPU-test1"* ]]
    if env PRINT_CMD=1 SLURM_EXEC_GPU_UUIDS=GPU-test0 bash "$script" 0 1 save >/dev/null 2>&1; then
        echo "Out-of-allocation GPU accepted by $script" >&2
        exit 1
    fi
done
