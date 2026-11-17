# Sourced after ARGS_TO_PASS is populated, before constructing the save args.
# Async runs persist every checkpoint, rather than the benchmark's penultimate
# iteration only. An explicit --async-save has the same effect as the env flag.
GEMINI_ASYNC_SAVE=${GEMINI_ASYNC_SAVE:-0}
for gemini_argument in "${ARGS_TO_PASS[@]}"; do
    if [[ "$gemini_argument" == --async-save ]]; then
        GEMINI_ASYNC_SAVE=1
    fi
done
GEMINI_ASYNC_SAVE_ARGS=()
GEMINI_CHECKPOINT_WRITE_ARGS=(--ec-checkpoint-write-only-penultimate-iter)
case "$GEMINI_ASYNC_SAVE" in
    0) ;;
    1)
        GEMINI_ASYNC_SAVE_ARGS=(--async-save)
        GEMINI_CHECKPOINT_WRITE_ARGS=()
        ;;
    *) echo "Error: GEMINI_ASYNC_SAVE must be 0 or 1." >&2; exit 2 ;;
esac
unset gemini_argument
