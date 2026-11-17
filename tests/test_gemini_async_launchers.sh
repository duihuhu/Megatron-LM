#!/bin/bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

for script in pre-tests/gpt2/para_a800/*-4nodes/test_gemini_2.sh; do
    async_output=$(PRINT_CMD=1 GEMINI_ASYNC_SAVE=1 bash "$script" 0 0 1 2 3 4 5 6 7 save --train-iters 3)
    [[ "$async_output" == *"--async-save"* ]]
    [[ "$async_output" != *"--ec-checkpoint-write-only-penultimate-iter"* ]]
    sync_output=$(PRINT_CMD=1 GEMINI_ASYNC_SAVE=0 bash "$script" 0 0 1 2 3 4 5 6 7 save)
    [[ "$sync_output" != *"--async-save"* ]]
    [[ "$sync_output" == *"--ec-checkpoint-write-only-penultimate-iter"* ]]
    explicit_output=$(PRINT_CMD=1 GEMINI_ASYNC_SAVE=0 bash "$script" 0 0 1 2 3 4 5 6 7 save --async-save)
    [[ "$explicit_output" == *"--async-save"* ]]
    [[ "$explicit_output" != *"--ec-checkpoint-write-only-penultimate-iter"* ]]
    printf 'OK: %s (env async, explicit async, sync)\n' "$script"
done
