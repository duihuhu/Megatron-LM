"""PP call-scoped send pauses, matching Concord asynchronous parity.

Blocking PP calls keep their pause through the existing request waits. Deferred
PP calls release it after submission and return the original Work objects.
There are no additional request waits, CUDA events, or completion threads.
"""


def _active_native():
    try:
        from megatron.training import get_args
        args = get_args()
    except (ImportError, AssertionError):
        return None
    whole_save = (getattr(args, 'async_save', False)
                  and getattr(args, 'async_save_communication_priority', False))
    if getattr(args, 'use_gemini_replicas', False) and whole_save:
        from megatron.core.dist_checkpointing.strategies.gemini_replicas_manager import GeminiReplicasManager
        return GeminiReplicasManager().get_native_module()
    if getattr(args, 'use_concord', False) and any((
        whole_save,
        getattr(args, 'concord_async_parity', False),
        getattr(args, 'use_concord_hardware_failure', False),
        getattr(args, 'ft_inprocess_recovery_benchmark', False),
        getattr(args, 'concord_recovery_async_parity', False),
    )):
        from megatron.core.dist_checkpointing.strategies.concord_manager import ConcordManager
        return ConcordManager().get_native()
    return None


class PauseLease:
    def __init__(self, native):
        self.native = native
        native.inc_pause_async_p2p()

    def release(self):
        if self.native is not None:
            native, self.native = self.native, None
            native.dec_pause_async_p2p()


def pause_checkpoint_sends():
    """Return a lease, or None before native initialization / for other schemes."""
    native = _active_native()
    if native is None:
        return None
    if not all(hasattr(native, name) for name in ('inc_pause_async_p2p', 'dec_pause_async_p2p')):
        raise RuntimeError('Rebuild Gemini/Concord native module for checkpoint communication gating')
    return PauseLease(native)
