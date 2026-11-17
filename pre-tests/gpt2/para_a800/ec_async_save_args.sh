# Sourced after ARGS_TO_PASS is set; EC_ASYNC_SCHEME selects the scheme.
case "$EC_ASYNC_SCHEME" in
    basic_ec) EC_ASYNC_SAVE=${BASIC_EC_ASYNC_SAVE:-0} ;;
    eccheck) EC_ASYNC_SAVE=${ECCHECK_ASYNC_SAVE:-0} ;;
    *) echo "Error: Unknown EC_ASYNC_SCHEME: $EC_ASYNC_SCHEME" >&2; exit 2 ;;
esac
for ec_argument in "${ARGS_TO_PASS[@]}"; do
    [[ "$ec_argument" == --async-save ]] && EC_ASYNC_SAVE=1
done
EC_ASYNC_SAVE_ARGS=()
EC_CHECKPOINT_WRITE_ARGS=(--ec-checkpoint-write-only-penultimate-iter)
case "$EC_ASYNC_SAVE" in
    0) ;;
    1)
        EC_ASYNC_SAVE_ARGS=(--async-save)
        EC_CHECKPOINT_WRITE_ARGS=()
        ;;
    *) echo "Error: ${EC_ASYNC_SCHEME^^}_ASYNC_SAVE must be 0 or 1." >&2; exit 2 ;;
esac
unset ec_argument
