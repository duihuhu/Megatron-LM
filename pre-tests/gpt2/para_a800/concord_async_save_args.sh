# Sourced after ARGS_TO_PASS is populated. Whole-save async owns P2 and writes
# every checkpoint; it never starts the separate save-side async P2 writer.
CONCORD_ASYNC_SAVE=${CONCORD_ASYNC_SAVE:-0}
concord_explicit_async_p2=0
for concord_argument in "${ARGS_TO_PASS[@]}"; do
    case "$concord_argument" in
        --async-save) CONCORD_ASYNC_SAVE=1 ;;
        --concord-async-parity) concord_explicit_async_p2=1 ;;
    esac
done
CONCORD_ASYNC_SAVE_ARGS=()
CONCORD_CHECKPOINT_WRITE_ARGS=(--ec-checkpoint-write-only-penultimate-iter)
case "$CONCORD_ASYNC_SAVE" in
    0) ;;
    1)
        if [[ "$concord_explicit_async_p2" == 1 ]]; then
            echo "Error: --async-save includes P2; remove --concord-async-parity." >&2
            exit 2
        fi
        CONCORD_ASYNC_SAVE_ARGS=(--async-save)
        CONCORD_CHECKPOINT_WRITE_ARGS=()
        CONCORD_ASYNC_PARITY_ARGS=()
        export CONCORD_ASYNC_PARITY=0
        ;;
    *) echo "Error: CONCORD_ASYNC_SAVE must be 0 or 1." >&2; exit 2 ;;
esac
unset concord_argument concord_explicit_async_p2
