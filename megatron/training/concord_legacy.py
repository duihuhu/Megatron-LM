# Copyright (c) 2025, NVIDIA CORPORATION.  All rights reserved.

"""LEGACY checkpoint path for Concord (POA-driven stripe encode with RDMA).
Layerwise: groups tensors by transformer layer index, encodes each layer
independently so per-layer data fits within SOURCE stripe capacity.
"""

import copy
import os
import pickle
import queue
import re
import struct
import threading
import time
from dataclasses import dataclass
from logging import getLogger
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import torch

from megatron.core.dist_checkpointing.strategies.concord_manager import (
    ConcordManager,
    StripePlan,
    StripeRole,
)
from megatron.core.dist_checkpointing.strategies.hugepage_alloc import allocate_hugepage_tensor
from megatron.core.dist_checkpointing.strategies.state_dict_decomposer import (
    DecomposedStateDict,
    assign_tensor_offsets,
    decompose_state_dict_for_save,
    extract_tensors_from_continuous_buffer,
    reconstruct_state_dict,
    tensor_layout_size,
)

logger = getLogger(__name__)


def _timing_max(value: float, process_group=None) -> float:
    if not torch.distributed.is_available() or not torch.distributed.is_initialized():
        return float(value)
    device = "cpu" if process_group is not None else (
        torch.cuda.current_device() if torch.cuda.is_available() else "cpu"
    )
    tensor = torch.tensor([float(value)], dtype=torch.float64, device=device)
    torch.distributed.all_reduce(tensor, op=torch.distributed.ReduceOp.MAX, group=process_group)
    return float(tensor.item())


def _timing_max_dict(timings: Dict[str, float], process_group=None) -> Dict[str, float]:
    return {key: _timing_max(value, process_group) for key, value in timings.items()}


_async_aggregate_parity_writer_thread: Optional[threading.Thread] = None
_async_writer_error: Optional[BaseException] = None
_aggregate_parity_save_generation: int = 0
_recovery_async_parity_submitted: bool = False
_recovery_async_parity_thread: Optional[threading.Thread] = None
_recovery_async_parity_error: Optional[BaseException] = None

_LAYER_KEY_RE = re.compile(r"\.layers\.(\d+)\b")

# Cached metadata exchange (identical across iterations for fixed model)
_cached_all_tensor_infos = None
_cached_all_layer_order = None
_cached_all_layer_metadata = None
_cached_all_actual_tensor_sizes = None
_cached_all_optimizer_layer_maps = None


def _concord_debug_enabled(default: bool = False) -> bool:
    try:
        from megatron.training import get_args

        return bool(getattr(get_args(), "concord_debug", default))
    except Exception:
        return bool(default)


@dataclass
class _TensorOwnership:
    layer_idx: int
    kind: str


def _extract_layer_idx(key: str) -> int:
    """Extract transformer layer index from a tensor FQN, or -1 if not a layer."""
    m = _LAYER_KEY_RE.search(key)
    return int(m.group(1)) if m else -1


def _normalize_model_state_key(key: str) -> str:
    if key.startswith("model."):
        key = key[len("model.") :]
    if key.startswith("module."):
        key = key[len("module.") :]
    return key


def _canonical_concord_model_key(key: str) -> str:
    """Normalize model tensor keys to match decomposed FQN format (model.* prefix)."""
    key = str(key)
    if key.startswith("module."):
        key = key[len("module.") :]
    if not key.startswith("model."):
        key = f"model.{key}"
    return key


def _canonical_live_model_key(key: str) -> str:
    key = str(key)
    changed = True
    while changed:
        changed = False
        for prefix in ("model.", "module."):
            if key.startswith(prefix):
                key = key[len(prefix) :]
                changed = True
    return key


def _optimizer_key_category(key: str) -> str:
    if not key.startswith("optimizer."):
        return "non_optimizer"
    if ".fp32_params_flat." in key:
        return "fp32_params_flat"
    if key.endswith(".exp_avg"):
        return "exp_avg"
    if key.endswith(".exp_avg_sq"):
        return "exp_avg_sq"
    if key.endswith(".fp32_param"):
        return "fp32_param"
    if key.endswith(".step"):
        return "step"
    if "param_groups" in key:
        return "param_groups"
    return "other_optimizer"


def _summarize_optimizer_keys(keys) -> Dict[str, int]:
    summary: Dict[str, int] = {}
    for key in keys:
        category = _optimizer_key_category(str(key))
        summary[category] = summary.get(category, 0) + 1
    return summary


_CONCORD_INFO_PROFILE_EVENT = "recovery_parity_repair_done"

_concord_first_layer_recovery_start_s: Optional[float] = None
_concord_first_layer_recovery_target_idx: Optional[int] = None
_concord_first_layer_milestones: Dict[str, Any] = {}
_concord_first_layer_milestones_lock = threading.Lock()
_concord_first_layer_cuda_start_events: Dict[int, Any] = {}
_concord_first_layer_pending_cuda_events: Dict[str, Dict[str, Any]] = {}
_concord_first_layer_generation: int = 0
_concord_first_layer_failed_rank: bool = False
_concord_parity_timing_lock = threading.Lock()
_concord_parity_timing: Dict[str, Any] = {}


_concord_async_runtime_timing_reported: bool = False


def _reset_concord_parity_completion_timing() -> None:
    global _concord_parity_timing
    with _concord_parity_timing_lock:
        _concord_parity_timing = {}
    try:
        from megatron.training.global_vars import clear_recovery_timing_summary

        clear_recovery_timing_summary("concord_parity_completion")
    except Exception:
        pass


def _stash_concord_parity_completion_timing_locked() -> None:
    if not _concord_parity_timing.get("failed_rank", False):
        return
    recovery_start_s = float(_concord_parity_timing.get("recovery_start_s", 0.0) or 0.0)
    first_microbatch_done_s = float(
        _concord_parity_timing.get("first_microbatch_done_s", 0.0) or 0.0
    )
    parity_done_s = float(_concord_parity_timing.get("parity_done_s", 0.0) or 0.0)
    if recovery_start_s <= 0.0 or first_microbatch_done_s <= 0.0 or parity_done_s <= 0.0:
        return
    try:
        from megatron.training.global_vars import stash_recovery_timing_summary

        stash_recovery_timing_summary(
            "concord_parity_completion",
            {
                "present": True,
                "failed_rank": True,
                "generation": int(_concord_parity_timing.get("generation", -1)),
                "rank": int(_concord_parity_timing.get("rank", -1)),
                "recovery_start_to_parity_done_s": max(0.0, parity_done_s - recovery_start_s),
                "first_microbatch_done_to_parity_done_s": max(
                    0.0, parity_done_s - first_microbatch_done_s
                ),
            },
        )
    except Exception:
        pass


def concord_record_first_microbatch_done(done_s: Optional[float] = None) -> None:
    """Publish the first real forward return for the active recovery generation."""
    now = float(done_s) if done_s is not None else time.time()
    with _concord_parity_timing_lock:
        if not _concord_parity_timing or not _concord_parity_timing.get("failed_rank", False):
            return
        if int(_concord_parity_timing.get("generation", -1)) != int(
            _concord_first_layer_generation
        ):
            return
        if float(_concord_parity_timing.get("first_microbatch_done_s", 0.0)) <= 0.0:
            _concord_parity_timing["first_microbatch_done_s"] = now
        _stash_concord_parity_completion_timing_locked()


def _record_concord_parity_done() -> None:
    now = time.time()
    with _concord_parity_timing_lock:
        if not _concord_parity_timing:
            return
        if int(_concord_parity_timing.get("generation", -1)) != int(
            _concord_first_layer_generation
        ):
            return
        _concord_parity_timing["parity_done_s"] = now
        _stash_concord_parity_completion_timing_locked()


def _stash_concord_first_layer_milestones_locked() -> None:
    try:
        from megatron.training.global_vars import stash_recovery_timing_summary

        stash_recovery_timing_summary(
            "concord_first_layer_milestones", dict(_concord_first_layer_milestones)
        )
    except Exception:
        pass


def _start_concord_first_layer_recovery_timer(target_layer_idx: Optional[int] = None) -> None:
    global _concord_first_layer_recovery_start_s, _concord_first_layer_recovery_target_idx
    global _concord_first_layer_milestones, _concord_first_layer_generation
    global _concord_first_layer_failed_rank
    rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else 0
    failed_rank = rank in _get_concord_failed_ranks()
    _reset_concord_parity_completion_timing()
    with _concord_first_layer_milestones_lock:
        _concord_first_layer_generation += 1
        _concord_first_layer_recovery_start_s = None
        _concord_first_layer_recovery_target_idx = target_layer_idx
        _concord_first_layer_failed_rank = failed_rank
        _concord_first_layer_cuda_start_events.clear()
        _concord_first_layer_pending_cuda_events.clear()
        _concord_first_layer_milestones = {
            "layer_idx": int(target_layer_idx) if target_layer_idx is not None else -1,
            "rank": int(rank),
            "repair_s": 0.0,
            "repair_valid": False,
            "sent_to_failed_s": 0.0,
            "sent_to_failed_valid": False,
            "delivered_s": 0.0,
            "delivered_valid": False,
            "h2d_s": 0.0,
            "h2d_valid": False,
            "forward_done_s": 0.0,
            "forward_done_valid": False,
        }
        _stash_concord_first_layer_milestones_locked()


def _arm_concord_first_layer_cuda_timer() -> None:
    global _concord_first_layer_recovery_start_s, _concord_parity_timing
    try:
        from megatron.training.global_vars import get_recovery_to_forward_timer_start

        timer_start_s = get_recovery_to_forward_timer_start()
    except Exception:
        timer_start_s = 0.0
    if timer_start_s <= 0.0:
        return
    start_event = None
    device_idx = -1
    if torch.cuda.is_available():
        try:
            device_idx = torch.cuda.current_device()
            start_event = torch.cuda.Event(enable_timing=True)
            start_event.record(torch.cuda.current_stream(device_idx))
        except Exception:
            start_event = None
            device_idx = -1
    with _concord_first_layer_milestones_lock:
        _concord_first_layer_recovery_start_s = timer_start_s
        generation = _concord_first_layer_generation
        failed_rank = _concord_first_layer_failed_rank
        if start_event is not None:
            _concord_first_layer_cuda_start_events[device_idx] = start_event
    rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else 0
    with _concord_parity_timing_lock:
        _concord_parity_timing = {
            "generation": int(generation),
            "rank": int(rank),
            "failed_rank": bool(failed_rank),
            "recovery_start_s": float(timer_start_s),
            "first_microbatch_done_s": 0.0,
            "parity_done_s": 0.0,
        }
        if failed_rank and _pending_recovery_parity_repair is not None:
            try:
                from megatron.training.global_vars import stash_recovery_timing_summary

                stash_recovery_timing_summary(
                    "concord_parity_completion",
                    {
                        "present": False,
                        "failed_rank": True,
                        "generation": int(generation),
                        "rank": int(rank),
                    },
                )
            except Exception:
                pass


def _record_concord_first_layer_milestone(name: str, layer_idx: int, elapsed_s: float) -> None:
    with _concord_first_layer_milestones_lock:
        if layer_idx != _concord_first_layer_recovery_target_idx or elapsed_s < 0.0:
            return
        valid_key = f"{name}_valid"
        if name not in _concord_first_layer_milestones:
            return
        if _concord_first_layer_milestones.get(valid_key, False):
            elapsed_s = max(float(_concord_first_layer_milestones[name]), elapsed_s)
        _concord_first_layer_milestones[name] = float(elapsed_s)
        _concord_first_layer_milestones[valid_key] = True
        _stash_concord_first_layer_milestones_locked()


def _stash_concord_first_layer_cuda_event(
    name: str, layer_idx: int, event: torch.cuda.Event, device_idx: int, generation: int
) -> None:
    """Register an event already recorded on the stream doing the measured work."""
    if layer_idx != _concord_first_layer_recovery_target_idx:
        return
    if not _concord_first_layer_failed_rank:
        return
    with _concord_first_layer_milestones_lock:
        if (
            layer_idx != _concord_first_layer_recovery_target_idx
            or _concord_first_layer_milestones.get(f"{name}_valid", False)
            or name in _concord_first_layer_pending_cuda_events
        ):
            return
        if generation != _concord_first_layer_generation:
            return
        _concord_first_layer_pending_cuda_events[name] = {
            "event": event,
            "device": int(device_idx),
            "generation": generation,
            "layer_idx": layer_idx,
        }


def _record_concord_first_layer_cuda_event(name: str, layer_idx: int) -> None:
    if layer_idx != _concord_first_layer_recovery_target_idx:
        return
    if not _concord_first_layer_failed_rank:
        return
    if not torch.cuda.is_available():
        timer_start_s = _concord_first_layer_recovery_start_s
        if timer_start_s is not None:
            _record_concord_first_layer_milestone(
                name, layer_idx, max(0.0, time.time() - timer_start_s)
            )
        return
    with _concord_first_layer_milestones_lock:
        if (
            layer_idx != _concord_first_layer_recovery_target_idx
            or _concord_first_layer_milestones.get(f"{name}_valid", False)
            or name in _concord_first_layer_pending_cuda_events
        ):
            return
        generation = _concord_first_layer_generation
        timer_start_s = _concord_first_layer_recovery_start_s
    if timer_start_s is None:
        return
    try:
        device_idx = torch.cuda.current_device()
        stream = torch.cuda.current_stream(device_idx)
        event = torch.cuda.Event(enable_timing=True)
        event.record(stream)
    except Exception:
        return
    with _concord_first_layer_milestones_lock:
        if generation != _concord_first_layer_generation:
            return
        _concord_first_layer_pending_cuda_events.setdefault(
            name,
            {
                "event": event,
                "device": device_idx,
                "generation": generation,
                "layer_idx": layer_idx,
            },
        )


def resolve_concord_first_layer_cuda_events() -> None:
    """Resolve pending CUDA events for first-layer recovery timing."""
    if _concord_first_layer_recovery_start_s is None:
        return
    with _concord_first_layer_milestones_lock:
        pending = dict(_concord_first_layer_pending_cuda_events)
        start_events = dict(_concord_first_layer_cuda_start_events)
        generation = _concord_first_layer_generation
    resolved = {}
    for name, item in pending.items():
        if item.get("generation") != generation:
            continue
        device_idx = int(item["device"])
        start_event = start_events.get(device_idx)
        if start_event is None:
            continue
        try:
            item["event"].synchronize()
            elapsed_s = float(start_event.elapsed_time(item["event"])) / 1000.0
        except Exception:
            continue
        resolved[name] = (int(item["layer_idx"]), elapsed_s)
    if not resolved:
        return
    with _concord_first_layer_milestones_lock:
        if generation != _concord_first_layer_generation:
            return
        for name, (layer_idx, elapsed_s) in resolved.items():
            if layer_idx != _concord_first_layer_recovery_target_idx:
                continue
            valid_key = f"{name}_valid"
            if name not in _concord_first_layer_milestones:
                continue
            _concord_first_layer_milestones[name] = float(elapsed_s)
            _concord_first_layer_milestones[valid_key] = True
            _concord_first_layer_pending_cuda_events.pop(name, None)
        _stash_concord_first_layer_milestones_locked()


def _record_concord_native_batch_milestones(native, batch_id: int, layer_idx: int) -> None:
    if layer_idx != _concord_first_layer_recovery_target_idx:
        native.get_recovery_batch_milestones(batch_id)
        return
    milestones = dict(native.get_recovery_batch_milestones(batch_id))
    try:
        from megatron.training.global_vars import get_recovery_to_forward_timer_start

        timer_start_s = get_recovery_to_forward_timer_start()
    except Exception:
        timer_start_s = 0.0
    native_now_us = float(milestones.get("now_us", 0.0) or 0.0)
    if timer_start_s <= 0.0 or native_now_us <= 0.0:
        return
    wall_now_s = time.time()
    for event_key, metric_name in (
        ("decoder_decode_done_us", "repair_s"),
        ("decoder_send_done_us", "sent_to_failed_s"),
        ("failed_delivered_us", "delivered_s"),
    ):
        event_us = float(milestones.get(event_key, 0.0) or 0.0)
        if event_us <= 0.0:
            continue
        event_wall_s = wall_now_s - max(0.0, native_now_us - event_us) / 1.0e6
        _record_concord_first_layer_milestone(
            metric_name, layer_idx, max(0.0, event_wall_s - timer_start_s)
        )


def _get_concord_failed_ranks() -> Set[int]:
    try:
        from megatron.training import get_args

        args = get_args()
    except Exception:
        return set()
    configured = getattr(args, "concord_failed_ranks_parsed", None)
    if configured is None:
        configured = getattr(args, "concord_failed_ranks", None)
    if configured is None:
        return set()
    if isinstance(configured, str):
        configured = [value.strip() for value in configured.split(",") if value.strip()]
    try:
        return {int(value) for value in configured}
    except (TypeError, ValueError):
        return set()


def record_concord_first_layer_forward_done(layer_idx: int) -> None:
    """Record completion of the first recovered layer forward pass."""
    _record_concord_first_layer_cuda_event("forward_done_s", layer_idx)


def _concord_recovery_profile(role: str, event: str, **fields) -> None:
    rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else 0
    parts = [f"rank={rank}", f"role={role}", f"event={event}"]
    for key, value in fields.items():
        if isinstance(value, float):
            parts.append(f"{key}={value:.6f}")
        else:
            parts.append(f"{key}={value}")
    if event.endswith("_error"):
        logger.warning("Concord profile: %s", " ".join(parts))
    elif event == _CONCORD_INFO_PROFILE_EVENT and rank == 0:
        logger.info("Concord profile: %s", " ".join(parts))
    else:
        logger.debug("Concord profile: %s", " ".join(parts))


def _concord_recovery_role(
    is_failed: bool, is_decoder: bool, is_helper: bool, involved: bool
) -> str:
    roles: List[str] = []
    if is_failed:
        roles.append("failed")
    if is_decoder:
        roles.append("decoder")
    if is_helper:
        roles.append("helper")
    if not roles:
        roles.append("survivor" if involved else "survivor_uninvolved")
    return "+".join(roles)


def _classify_concord_tensor(
    key: str, optimizer_layer_map: Optional[Dict[str, int]] = None
) -> _TensorOwnership:
    layer_idx = _extract_layer_idx(key)
    if key.startswith("model.") or key == "model":
        return _TensorOwnership(
            layer_idx=layer_idx, kind="model_layer" if layer_idx >= 0 else "model_common"
        )
    if key.startswith("optimizer."):
        mapped_layer = -1
        if optimizer_layer_map:
            mapped_layer = int(optimizer_layer_map.get(key, -1))
        if mapped_layer < 0:
            mapped_layer = layer_idx
        return _TensorOwnership(
            layer_idx=mapped_layer,
            kind="optimizer_layer" if mapped_layer >= 0 else "optimizer_common",
        )
    return _TensorOwnership(layer_idx=-1, kind="common_state")


_PARAM_GROUP_ID_KEYS = ('wd_mult', 'lr_mult', 'is_expert_parallel', 'is_decoupled_lr')


def _model_tensor_param_group_key(
    key: str, tensor: torch.Tensor, default_skip_embedding_weight_decay: bool = False
) -> Tuple[float, float, bool, bool]:
    """Approximate Megatron param-group bucket for a model tensor key."""
    no_wd = (
        key.endswith(".bias")
        or len(tensor.shape) == 1
        or (default_skip_embedding_weight_decay and "embedding" in key)
    )
    return (0.0 if no_wd else 1.0, 1.0, False, False)


def _resolve_optimizer_distribute_target(
    model_key: Optional[str],
    common_model_targets: Dict[str, "_LayerGroup"],
    others_by_layer: Dict[int, "_LayerGroup"],
) -> Optional["_LayerGroup"]:
    """Route optimizer tensors to the layer group that owns their model param."""
    if not model_key:
        return None
    canonical_key = _canonical_concord_model_key(model_key)
    target = common_model_targets.get(canonical_key)
    if target is not None:
        return target
    layer_idx = _extract_layer_idx(canonical_key)
    if layer_idx >= 0:
        return others_by_layer.get(layer_idx)
    return None


def _optimizer_keys_for_index(group_idx: int, param_idx: int, state_index: int) -> List[str]:
    """Build decomposed optimizer keys using global Adam state indices."""
    state_prefix = f"optimizer.optimizer.state.{state_index}"
    return [
        f"optimizer.fp32_params_flat._fp32_group{group_idx}_param{param_idx}",
        f"{state_prefix}.exp_avg",
        f"{state_prefix}.exp_avg_sq",
        f"{state_prefix}.fp32_param",
    ]


def _get_fp32_from_fp16_groups(optim_sd: Dict[str, Any]) -> Optional[List[List[torch.Tensor]]]:
    """Return fp32 master-weight groups aligned with optimizer param_groups."""
    fp32 = optim_sd.get("fp32_from_fp16_params")
    if fp32 is not None:
        return fp32

    flat = optim_sd.get("fp32_params_flat")
    structure = optim_sd.get("_fp32_structure")
    if not isinstance(flat, dict) or structure is None:
        return None

    groups: List[List[torch.Tensor]] = []
    for gi, group_size in enumerate(structure):
        group: List[torch.Tensor] = []
        for pi in range(int(group_size)):
            tensor = flat.get(f"_fp32_group{gi}_param{pi}")
            if tensor is None:
                return None
            group.append(tensor)
        groups.append(group)
    return groups


def _ordered_model_keys_for_fp32_params(
    model_param_entries: List[Tuple[str, torch.Tensor, int]],
    flat_fp32: List[Tuple[int, int, torch.Tensor]],
) -> Optional[List[Tuple[str, int]]]:
    """Align model keys to fp32 master weights via shape sequence in state_dict order."""
    pending_shapes = [tuple(tensor.shape) for _, _, tensor in flat_fp32]
    ordered: List[Tuple[str, int]] = []
    for key, tensor, layer_idx in model_param_entries:
        if not pending_shapes:
            break
        if tuple(tensor.shape) == pending_shapes[0]:
            ordered.append((key, layer_idx))
            pending_shapes.pop(0)
    if len(ordered) == len(flat_fp32):
        return ordered
    return None


def _iter_optimizer_model_param_entries(
    state_dict: Dict[str, Any]
) -> Tuple[Dict[str, Any], List[Tuple[str, int, List[str]]]]:
    """Map optimizer tensors to model tensor keys via fp32 master weights."""
    model_sd = state_dict.get("model")
    optim_sd = state_dict.get("optimizer")
    if not isinstance(model_sd, dict) or not isinstance(optim_sd, dict):
        return {}, []

    model_param_entries: List[Tuple[str, torch.Tensor, int]] = []
    for key, tensor in model_sd.items():
        if torch.is_tensor(tensor):
            model_param_entries.append((str(key), tensor, _extract_layer_idx(str(key))))
    if not model_param_entries:
        return optim_sd, []

    torch_optim_sd = optim_sd.get("optimizer", optim_sd)
    if not isinstance(torch_optim_sd, dict):
        return optim_sd, []
    param_groups = torch_optim_sd.get("param_groups", [])
    fp32_groups = _get_fp32_from_fp16_groups(optim_sd)
    if not param_groups:
        return optim_sd, []
    if fp32_groups is None:
        logger.warning(
            "Concord optimizer map: missing fp32_from_fp16_params; "
            "optimizer-common distribution will be incomplete"
        )
        return optim_sd, []
    if len(fp32_groups) != len(param_groups):
        logger.warning(
            "Concord optimizer map: fp32 group count (%d) != param_groups (%d)",
            len(fp32_groups),
            len(param_groups),
        )
        return optim_sd, []

    flat_fp32: List[Tuple[int, int, torch.Tensor]] = []
    for group_idx, fp32_group in enumerate(fp32_groups):
        for param_idx, fp32_tensor in enumerate(fp32_group):
            flat_fp32.append((group_idx, param_idx, fp32_tensor))

    ordered_model_keys = _ordered_model_keys_for_fp32_params(model_param_entries, flat_fp32)

    model_buckets: Dict[Tuple[float, float, bool, bool], List[Tuple[str, int, torch.Tensor]]] = {}
    for key, tensor, layer_idx in model_param_entries:
        bucket_key = _model_tensor_param_group_key(key, tensor)
        model_buckets.setdefault(bucket_key, []).append((key, layer_idx, tensor))

    bucket_cursor: Dict[Tuple[float, float, bool, bool], int] = {key: 0 for key in model_buckets}
    entries: List[Tuple[str, int, List[str]]] = []
    state_index = 0
    ordered_cursor = 0

    for group_idx, group in enumerate(param_groups):
        if not isinstance(group, dict):
            continue
        pg_key = tuple(
            group.get(key, False if key.startswith("is_") else 1.0) for key in _PARAM_GROUP_ID_KEYS
        )
        fp32_group = fp32_groups[group_idx]
        if len(fp32_group) != len(group.get("params", [])):
            logger.warning(
                "Concord optimizer map: group %d fp32 params (%d) != param_groups params (%d)",
                group_idx,
                len(fp32_group),
                len(group.get("params", [])),
            )

        for param_idx, fp32_tensor in enumerate(fp32_group):
            model_key: Optional[str] = None
            layer_idx = -1
            target_shape = tuple(fp32_tensor.shape)

            if ordered_model_keys is not None and ordered_cursor < len(ordered_model_keys):
                cand_key, cand_layer = ordered_model_keys[ordered_cursor]
                model_key = cand_key
                layer_idx = cand_layer
                ordered_cursor += 1

            if model_key is None:
                bucket = model_buckets.get(pg_key, [])
                cursor = bucket_cursor.get(pg_key, 0)
                for mi in range(cursor, len(bucket)):
                    cand_key, cand_layer, cand_tensor = bucket[mi]
                    if tuple(cand_tensor.shape) == target_shape:
                        model_key = cand_key
                        layer_idx = cand_layer
                        bucket_cursor[pg_key] = mi + 1
                        break

            if model_key is None:
                for bucket_key, candidates in model_buckets.items():
                    cur = bucket_cursor.get(bucket_key, 0)
                    for mi in range(cur, len(candidates)):
                        cand_key, cand_layer, cand_tensor = candidates[mi]
                        if tuple(cand_tensor.shape) == target_shape:
                            model_key = cand_key
                            layer_idx = cand_layer
                            bucket_cursor[bucket_key] = mi + 1
                            break
                    if model_key is not None:
                        break

            if model_key is not None:
                entries.append(
                    (
                        model_key,
                        layer_idx,
                        _optimizer_keys_for_index(group_idx, param_idx, state_index),
                    )
                )
            state_index += 1

    return optim_sd, entries


def _build_optimizer_layer_map(state_dict: Dict[str, Any]) -> Dict[str, int]:
    """Map optimizer tensor keys to transformer layer indexes when possible."""
    _optim_sd, entries = _iter_optimizer_model_param_entries(state_dict)
    result: Dict[str, int] = {}
    for _model_key, layer_idx, optimizer_keys in entries:
        if layer_idx < 0:
            continue
        for opt_key in optimizer_keys:
            result[opt_key] = layer_idx
    return result


def _build_optimizer_model_key_map(state_dict: Dict[str, Any]) -> Dict[str, str]:
    """Map optimizer tensor keys back to their source model tensor key."""
    _optim_sd, entries = _iter_optimizer_model_param_entries(state_dict)
    result: Dict[str, str] = {}
    for model_key, _layer_idx, optimizer_keys in entries:
        canonical_model_key = _canonical_concord_model_key(model_key)
        for opt_key in optimizer_keys:
            result[opt_key] = canonical_model_key
    return result


@dataclass(frozen=False)
class _LayerGroup:
    layer_idx: int
    tensor_infos: List
    tensor_data: List
    total_bytes: int = 0
    distributed_common_keys: Optional[set] = None


@dataclass
class _RecoveryBufPool:
    """Reusable RDMA buffers sized to max per-layer block_size for this rank."""

    decoder_recv_bufs: List[torch.Tensor]
    decoder_recv_buf_slots: List[List[torch.Tensor]]
    failed_recv_buf: Optional[torch.Tensor]
    failed_recv_bufs: List[torch.Tensor]
    decoder_recovered_buf: Optional[torch.Tensor]
    decoder_recovered_bufs: List[torch.Tensor]
    decoder_recovered_buf2: Optional[torch.Tensor]
    decoder_recovered_buf2s: List[torch.Tensor]
    failed_layer_buf: Optional[torch.Tensor]
    max_block_size: int
    concurrency: int
    stable_failed_layer_bufs: Optional[Dict[int, torch.Tensor]] = None


@dataclass
class _LayerEncodeResult:
    layer_name: str
    layer_idx: int
    block_size: int
    actual_sizes: List[int]
    tensor_infos: List
    total_bytes: int
    n_filled_blocks: int = 0


@dataclass
class _LayerEncodeSubmitState:
    """Per-layer source-address state retained until native batch submission."""

    layer_name: str
    layer_idx: int
    block_size: int
    layer_tensor_size: int
    actual_sizes: List[int]
    data_addrs: List[int]
    mirror_addrs: List[int]
    layer_buf_base: int
    n_filled_blocks: int = 0


@dataclass
class _ConcordLayerReadyRecord:
    """Per-layer recovery readiness exported to the forward path."""

    layer_name: str
    layer_idx: int
    encode_iter: int
    tensor_keys: List[str]
    model_tensor_keys: List[str]
    optimizer_tensor_keys: List[str]
    nbytes: int
    contains_optimizer_state: bool = False
    materialize_s: float = 0.0
    ready: bool = True
    model_ready: bool = True
    optimizer_ready: bool = True
    error: str = ""
    tensors: Optional[Dict[str, torch.Tensor]] = None
    model_tensors: Optional[Dict[str, torch.Tensor]] = None
    optimizer_tensors: Optional[Dict[str, torch.Tensor]] = None


class _ConcordCommonReadiness:
    """Thread-safe publication of state required for immediate rebuild."""

    def __init__(self, required_keys: Set[str]) -> None:
        self.required_keys = frozenset(required_keys)
        self._views: Dict[str, torch.Tensor] = {}
        self.snapshot: Optional[Dict[str, torch.Tensor]] = None
        self.error: Optional[BaseException] = None
        self.ready = threading.Event()
        self._lock = threading.Lock()
        if not self.required_keys:
            self.snapshot = {}
            self.ready.set()

    def publish(self, tensors: Optional[Dict[str, torch.Tensor]]) -> None:
        """Publish newly recovered common tensors."""
        if not tensors:
            return
        with self._lock:
            if self.snapshot is not None:
                return
            self._views.update(tensors)
            if self.required_keys.issubset(self._views):
                self.snapshot = dict(self._views)
                self.ready.set()

    def fail(self, error: BaseException) -> None:
        """Publish a terminal common-state recovery error."""
        with self._lock:
            if self.error is None:
                self.error = error
            self.ready.set()

    def finish(self) -> None:
        """Mark common-state publication as complete."""
        with self._lock:
            if self.snapshot is not None or self.error is not None:
                return
            missing = sorted(self.required_keys.difference(self._views))
            self.error = RuntimeError(
                "Concord ordered recovery finished without required common tensors: "
                f"missing_count={len(missing)} keys={missing[:8]}"
            )
            self.ready.set()

    def wait_snapshot(self) -> Dict[str, torch.Tensor]:
        """Wait for and return the complete common-state snapshot."""
        self.ready.wait()
        with self._lock:
            if self.error is not None:
                raise RuntimeError("Concord common-state recovery failed") from self.error
            if self.snapshot is None:
                missing = sorted(self.required_keys.difference(self._views))
                raise RuntimeError(
                    "Concord common-state recovery completed without required tensors: "
                    f"missing_count={len(missing)} keys={missing[:8]}"
                )
            return self.snapshot


@dataclass
class _ConcordLayerRecoveryJob:
    encode_iter: int
    layer_name: str
    layer_idx: int
    layer_block_size: int
    actual_size: int
    layer_infos: List
    target_actual_sizes: Dict[int, int]
    member_actual_sizes: Dict[int, int]


@dataclass
class _ConcordRecoveryWindow:
    job: _ConcordLayerRecoveryJob
    plans: List[Dict[str, Any]]
    active_by_stripe: Dict[int, bool]
    wave_idx: int
    layer_buf: Optional[torch.Tensor]
    src_block_start: int
    slot_start: int
    source_block_indices: Dict[Tuple[int, int], int]
    decoder_stripes: int
    helper_stripes: int
    failed_stripes: int
    skipped_padding_stripes: int


@dataclass
class _ConcordRecoveredWindow:
    window: _ConcordRecoveryWindow
    timing: Dict[str, float]


def _split_recovered_tensors(
    tensors: Optional[Dict[str, torch.Tensor]],
    model_keys: List[str],
    optimizer_keys: List[str],
    optimizer_layer_map: Optional[Dict[str, int]] = None,
) -> Tuple[Optional[Dict[str, torch.Tensor]], Optional[Dict[str, torch.Tensor]]]:
    if not tensors:
        return None, None
    model_key_set = set(model_keys)
    opt_key_set = set(optimizer_keys)
    model_tensors: Dict[str, torch.Tensor] = {}
    optimizer_tensors: Dict[str, torch.Tensor] = {}
    for key, tensor in tensors.items():
        if key in model_key_set:
            model_tensors[key] = tensor
        elif key in opt_key_set:
            optimizer_tensors[key] = tensor
        else:
            ownership = _classify_concord_tensor(key, optimizer_layer_map)
            if ownership.kind == "model_layer":
                model_tensors[key] = tensor
            elif ownership.kind == "optimizer_layer":
                optimizer_tensors[key] = tensor
    return (model_tensors or None), (optimizer_tensors or None)


def _sort_recovery_jobs_by_forward_priority(
    jobs: List[_ConcordLayerRecoveryJob],
) -> List[_ConcordLayerRecoveryJob]:
    return sorted(
        jobs, key=lambda job: (0 if job.layer_idx < 0 else 1, job.layer_idx, job.encode_iter)
    )


class _ConcordLayerwiseRuntime:
    """Concord layer-ready registry consumed by TransformerBlock."""

    def __init__(self, records: List[_ConcordLayerReadyRecord]) -> None:
        self._records_by_layer: Dict[int, _ConcordLayerReadyRecord] = {
            r.layer_idx: r for r in records if r.layer_idx >= 0
        }
        self._records_by_name: Dict[str, _ConcordLayerReadyRecord] = {
            r.layer_name: r for r in records
        }
        self._model_keys_by_layer: Dict[int, Set[str]] = {}
        self._live_tensors: Dict[str, torch.Tensor] = {}
        self._model_events_by_layer: Dict[int, threading.Event] = {}
        self._optimizer_events_by_layer: Dict[int, threading.Event] = {}
        self._injected_layers: Set[int] = set()
        self._runtime_lock = threading.RLock()
        self._prefetch_streams_by_device: Dict[int, torch.cuda.Stream] = {}
        self._prefetch_events_by_layer: Dict[int, torch.cuda.Event] = {}
        self._model_h2d_start_events_by_device: Dict[int, torch.cuda.Event] = {}
        self._model_h2d_completion_events: List[Tuple[int, torch.cuda.Event]] = []
        self.model_h2d_span_s: float = 0.0
        self.model_h2d_done_s: float = 0.0
        self.model_h2d_timed_layers: int = 0
        self.model_h2d_timing_resolved: bool = False
        # Keep pinned sources alive for the complete runtime cycle. A stream dependency
        # protects the destination, but does not extend the CPU storage lifetime.
        self._prefetch_sources_by_layer: Dict[int, List[torch.Tensor]] = {}
        for layer_idx, record in self._records_by_layer.items():
            model_event = threading.Event()
            optimizer_event = threading.Event()
            if record.model_ready:
                model_event.set()
            if record.optimizer_ready or not record.contains_optimizer_state:
                optimizer_event.set()
            self._model_events_by_layer[layer_idx] = model_event
            self._optimizer_events_by_layer[layer_idx] = optimizer_event
        self.wait_s: float = 0.0
        self.forward_wait_model_s: float = 0.0
        self.optimizer_wait_s: float = 0.0
        self.optimizer_cpu_prepare_s: float = 0.0
        self.optimizer_h2d_load_s: float = 0.0
        self.optimizer_sync_s: float = 0.0
        self.materialized_layers: Set[int] = set()
        self.optimizer_materialized: bool = False
        self.missing_layers: Set[int] = set()
        self.first_wait_s: Optional[float] = None
        self.first_layer_ready_s: Optional[float] = None
        self.last_layer_ready_s: Optional[float] = None
        self.inject_s: float = 0.0
        self.inject_bytes: int = 0
        self.inject_direct_tensors: int = 0
        self.inject_fallback_tensors: int = 0
        self.inject_pinned_bytes: int = 0
        self.inject_unpinned_bytes: int = 0
        self.inject_non_cpu_bytes: int = 0
        self.inject_contiguous_tensors: int = 0
        self.inject_noncontiguous_tensors: int = 0
        self.prefetch_submit_s: float = 0.0
        self.prefetch_submitted_layers: int = 0
        self.prefetch_submitted_bytes: int = 0
        self.prefetch_submitted_tensors: int = 0
        self.prefetch_fallback_layers: int = 0
        self.forward_event_wait_layers: int = 0
        self._prefetch_fallback_layer_indices: Set[int] = set()
        self._forward_event_wait_layer_indices: Set[int] = set()

    def attach_model_state_keys(self, model_state_keys) -> None:
        """Index model state keys by transformer layer."""
        keys_by_layer: Dict[int, Set[str]] = {}
        for key in model_state_keys:
            layer_idx = _extract_layer_idx(str(key))
            if layer_idx >= 0:
                keys_by_layer.setdefault(layer_idx, set()).add(str(key))
        with self._runtime_lock:
            self._model_keys_by_layer = keys_by_layer

    def attach_live_model(self, model) -> None:
        """Index live model tensors for layerwise injection."""
        live_tensors: Dict[str, torch.Tensor] = {}
        canonical_live_tensors: Dict[str, torch.Tensor] = {}

        def register_live_tensor(name: str, tensor: torch.Tensor) -> None:
            variants = {str(name), _canonical_live_model_key(name)}
            for variant in variants:
                if variant:
                    live_tensors.setdefault(variant, tensor)
                    canonical_live_tensors.setdefault(_canonical_live_model_key(variant), tensor)

        modules = model if isinstance(model, (list, tuple)) else [model]
        for module in modules:
            for name, param in module.named_parameters():
                register_live_tensor(name, param.data)
            for name, buf in module.named_buffers():
                register_live_tensor(name, buf)
        live_tensors.update(canonical_live_tensors)
        with self._runtime_lock:
            self._live_tensors = live_tensors
            # Recovery may have completed layers before checkpoint loading attached
            # the live model. Submit those layers now, still before forward can use them.
            for layer_idx, record in self._records_by_layer.items():
                if record.model_ready and layer_idx not in self._injected_layers:
                    self._try_prefetch_layer_locked(layer_idx)

    def _lookup_live_tensor(self, key: str) -> Optional[torch.Tensor]:
        candidates = (
            key,
            f"module.{key}",
            _normalize_model_state_key(key),
            _canonical_live_model_key(key),
        )
        for candidate in candidates:
            dst = self._live_tensors.get(candidate)
            if dst is not None:
                return dst
        canonical_key = _canonical_live_model_key(key)
        for live_key, dst in self._live_tensors.items():
            if live_key.endswith(canonical_key) or canonical_key.endswith(live_key):
                return dst
        return None

    def _layer_model_tensors(
        self, record: _ConcordLayerReadyRecord
    ) -> Optional[Dict[str, torch.Tensor]]:
        tensors = record.model_tensors
        if not tensors and record.tensors:
            tensors, _ = _split_recovered_tensors(
                record.tensors, record.model_tensor_keys, record.optimizer_tensor_keys
            )
        return tensors

    def _release_injected_record_tensors(self, record: _ConcordLayerReadyRecord) -> None:
        record.model_tensors = None
        if record.optimizer_tensors is None and record.tensors is not None:
            _, optimizer_tensors = _split_recovered_tensors(
                record.tensors, record.model_tensor_keys, record.optimizer_tensor_keys
            )
            record.optimizer_tensors = optimizer_tensors
        record.tensors = record.optimizer_tensors if record.contains_optimizer_state else None

    def _try_prefetch_layer_locked(self, layer_idx: int) -> bool:
        record = self._records_by_layer.get(layer_idx)
        tensors = None if record is None else self._layer_model_tensors(record)
        if record is None or not tensors or layer_idx in self._injected_layers:
            return False

        copies: List[Tuple[torch.Tensor, torch.Tensor, int]] = []
        device_idx: Optional[int] = None
        eligible = torch.cuda.is_available()
        for key in record.model_tensor_keys:
            src = tensors.get(key)
            if src is None:
                continue
            dst = self._lookup_live_tensor(key)
            if dst is None or dst.device.type != "cuda" or src.device.type != "cpu":
                eligible = False
                break
            if src.layout != torch.strided or tuple(src.shape) != tuple(dst.shape):
                eligible = False
                break
            try:
                if not src.is_pinned():
                    eligible = False
                    break
            except RuntimeError:
                eligible = False
                break
            current_device_idx = int(dst.device.index)
            if device_idx is None:
                device_idx = current_device_idx
            elif device_idx != current_device_idx:
                eligible = False
                break
            copies.append((dst, src, src.numel() * src.element_size()))

        if not copies:
            eligible = False
        if not eligible or device_idx is None:
            return False

        t0 = time.time()
        with _concord_first_layer_milestones_lock:
            milestone_generation = _concord_first_layer_generation
        try:
            with torch.cuda.device(device_idx):
                stream = self._prefetch_streams_by_device.get(device_idx)
                if stream is None:
                    stream = torch.cuda.Stream(device=device_idx)
                    self._prefetch_streams_by_device[device_idx] = stream
        except Exception:
            return False

        # Once submission begins, do not fall back to a different stream: that could
        # race a partially submitted copy. Unexpected enqueue failures propagate.
        with torch.cuda.device(device_idx):
            with torch.cuda.stream(stream), torch.no_grad():
                if device_idx not in self._model_h2d_start_events_by_device:
                    start_event = torch.cuda.Event(enable_timing=True)
                    start_event.record(stream)
                    self._model_h2d_start_events_by_device[device_idx] = start_event
                for dst, src, _ in copies:
                    dst.copy_(src, non_blocking=True)
                completion = torch.cuda.Event(enable_timing=True)
                completion.record(stream)

        copied_bytes = sum(item[2] for item in copies)
        self._prefetch_events_by_layer[layer_idx] = completion
        self._model_h2d_completion_events.append((device_idx, completion))
        self.model_h2d_timed_layers += 1
        self._prefetch_sources_by_layer[layer_idx] = [item[1] for item in copies]
        self._injected_layers.add(layer_idx)
        self.prefetch_submit_s += time.time() - t0
        self.prefetch_submitted_layers += 1
        self.prefetch_submitted_bytes += copied_bytes
        self.prefetch_submitted_tensors += len(copies)
        self.inject_bytes += copied_bytes
        self.inject_direct_tensors += len(copies)
        self.inject_pinned_bytes += copied_bytes
        for _, src, _ in copies:
            if src.is_contiguous():
                self.inject_contiguous_tensors += 1
            else:
                self.inject_noncontiguous_tensors += 1
        self._release_injected_record_tensors(record)
        if layer_idx == _concord_first_layer_recovery_target_idx:
            _stash_concord_first_layer_cuda_event(
                "h2d_s", layer_idx, completion, device_idx, milestone_generation
            )
        return True

    def _inject_layer_tensors(self, layer_idx: int) -> None:
        with self._runtime_lock:
            if layer_idx in self._injected_layers:
                return
            record = self._records_by_layer.get(layer_idx)
            if record is None:
                return
            tensors = self._layer_model_tensors(record)
            if not tensors:
                return
            t0 = time.time()
            copied = 0
            matched = 0
            missing = 0
            fallback_device_idx: Optional[int] = None
            with torch.no_grad():
                for key in record.model_tensor_keys:
                    tensor = tensors.get(key)
                    if tensor is None:
                        continue
                    dst = self._lookup_live_tensor(key)
                    if dst is None:
                        missing += 1
                        continue
                    nbytes = tensor.numel() * tensor.element_size()
                    source_is_cpu = tensor.device.type == "cpu"
                    source_is_contiguous = tensor.layout == torch.strided and tensor.is_contiguous()
                    if source_is_contiguous:
                        self.inject_contiguous_tensors += 1
                    else:
                        self.inject_noncontiguous_tensors += 1
                    if source_is_cpu:
                        try:
                            source_is_pinned = tensor.is_pinned()
                        except RuntimeError:
                            source_is_pinned = False
                        if source_is_pinned:
                            self.inject_pinned_bytes += nbytes
                        else:
                            self.inject_unpinned_bytes += nbytes
                    else:
                        self.inject_non_cpu_bytes += nbytes

                    direct_copy = tensor.layout == torch.strided and (
                        source_is_cpu or tensor.device == dst.device
                    )
                    if dst.device.type == "cuda" and fallback_device_idx is None:
                        fallback_device_idx = int(dst.device.index)
                        stream = torch.cuda.current_stream(fallback_device_idx)
                        if fallback_device_idx not in self._model_h2d_start_events_by_device:
                            start_event = torch.cuda.Event(enable_timing=True)
                            start_event.record(stream)
                            self._model_h2d_start_events_by_device[fallback_device_idx] = (
                                start_event
                            )
                    if direct_copy:
                        dst.copy_(tensor, non_blocking=True)
                        self.inject_direct_tensors += 1
                    else:
                        converted = tensor.to(device=dst.device, dtype=dst.dtype)
                        dst.copy_(converted, non_blocking=True)
                        self.inject_fallback_tensors += 1
                    copied += nbytes
                    matched += 1
            if matched > 0 and fallback_device_idx is not None:
                completion_event = torch.cuda.Event(enable_timing=True)
                completion_event.record(torch.cuda.current_stream(fallback_device_idx))
                self._model_h2d_completion_events.append((fallback_device_idx, completion_event))
                self.model_h2d_timed_layers += 1
            if layer_idx == _concord_first_layer_recovery_target_idx and matched > 0:
                _record_concord_first_layer_cuda_event("h2d_s", layer_idx)
            self._injected_layers.add(layer_idx)
            self.inject_s += time.time() - t0
            self.inject_bytes += copied
            self._release_injected_record_tensors(record)

    def mark_model_ready(
        self,
        layer_idx: int,
        materialize_s: float = 0.0,
        nbytes: int = 0,
        model_tensors: Optional[Dict[str, torch.Tensor]] = None,
        error: str = "",
    ) -> None:
        """Publish recovered model tensors for one layer."""
        record = self._records_by_layer.get(layer_idx)
        if record is None:
            return
        with self._runtime_lock:
            record.materialize_s = materialize_s
            record.nbytes = nbytes
            if model_tensors is not None:
                record.model_tensors = model_tensors
            record.error = error
            record.model_ready = not error
            record.ready = record.model_ready and (
                record.optimizer_ready or not record.contains_optimizer_state
            )
            if self.first_layer_ready_s is None:
                self.first_layer_ready_s = time.time()
            self.last_layer_ready_s = time.time()
            if record.model_ready:
                self._try_prefetch_layer_locked(layer_idx)
            event = self._model_events_by_layer.setdefault(layer_idx, threading.Event())
            event.set()
        _concord_recovery_profile(
            "runtime",
            "model_ready_done",
            layer=record.layer_name,
            layer_idx=layer_idx,
            model_tensors=len(model_tensors or {}),
            error=error or "none",
        )

    def mark_optimizer_ready(
        self,
        layer_idx: int,
        optimizer_tensors: Optional[Dict[str, torch.Tensor]] = None,
        error: str = "",
    ) -> None:
        """Publish recovered optimizer tensors for one layer."""
        record = self._records_by_layer.get(layer_idx)
        if record is None:
            return
        with self._runtime_lock:
            if optimizer_tensors is not None:
                record.optimizer_tensors = optimizer_tensors
            record.error = error or record.error
            record.optimizer_ready = not error
            record.ready = record.model_ready and (
                record.optimizer_ready or not record.contains_optimizer_state
            )
            event = self._optimizer_events_by_layer.setdefault(layer_idx, threading.Event())
            event.set()
        _concord_recovery_profile(
            "runtime",
            "optimizer_ready_done",
            layer=record.layer_name,
            layer_idx=layer_idx,
            optimizer_tensors=len(optimizer_tensors or {}),
            error=error or "none",
        )

    def mark_layer_ready(
        self,
        layer_idx: int,
        materialize_s: float = 0.0,
        nbytes: int = 0,
        tensors: Optional[Dict[str, torch.Tensor]] = None,
        error: str = "",
    ) -> None:
        """Publish all recovered tensors for one layer."""
        record = self._records_by_layer.get(layer_idx)
        if record is None:
            return
        model_tensors, optimizer_tensors = _split_recovered_tensors(
            tensors, record.model_tensor_keys, record.optimizer_tensor_keys
        )
        self.mark_model_ready(
            layer_idx,
            materialize_s=materialize_s,
            nbytes=nbytes,
            model_tensors=model_tensors,
            error=error,
        )
        if record.contains_optimizer_state:
            self.mark_optimizer_ready(layer_idx, optimizer_tensors=optimizer_tensors, error=error)
        else:
            self.mark_optimizer_ready(layer_idx, error=error)

    def mark_layer_error(self, layer_idx: int, error: str) -> None:
        """Publish a recovery error for one layer."""
        self.mark_model_ready(layer_idx, error=error)
        self.mark_optimizer_ready(layer_idx, error=error)

    def wait_and_materialize_layer(self, layer_idx: int) -> bool:
        """Wait for and inject one recovered model layer."""
        t0 = time.time()
        try:
            record = self._records_by_layer.get(layer_idx)
            if record is None:
                self.missing_layers.add(layer_idx)
                return False
            event = self._model_events_by_layer.setdefault(layer_idx, threading.Event())
            event.wait()
            if not record.model_ready:
                raise RuntimeError(
                    f"Concord layer {record.layer_name} model is not ready: {record.error}"
                )
            with self._runtime_lock:
                prefetch_event = self._prefetch_events_by_layer.get(layer_idx)
                if prefetch_event is not None:
                    device_idx = int(prefetch_event.device.index)
                    torch.cuda.current_stream(device_idx).wait_event(prefetch_event)
                    if layer_idx not in self._forward_event_wait_layer_indices:
                        self._forward_event_wait_layer_indices.add(layer_idx)
                        self.forward_event_wait_layers += 1
                else:
                    if layer_idx not in self._prefetch_fallback_layer_indices:
                        self._prefetch_fallback_layer_indices.add(layer_idx)
                        self.prefetch_fallback_layers += 1
                    self._inject_layer_tensors(layer_idx)
                first_touch = layer_idx not in self.materialized_layers
                self.materialized_layers.add(layer_idx)
            waited = time.time() - t0
            with self._runtime_lock:
                self.forward_wait_model_s += waited
                if self.first_wait_s is None:
                    self.first_wait_s = waited
            if first_touch and _concord_debug_enabled():
                logger.debug(
                    "Concord layerwise forward: layer=%s idx=%d ready "
                    "recovery_materialize=%.4fs wait=%.4fs",
                    record.layer_name,
                    layer_idx,
                    record.materialize_s,
                    waited,
                )
                try:
                    from megatron.training.global_vars import mark_recovery_to_forward_timer

                    mark_recovery_to_forward_timer(f"{record.layer_name}_forward_ready")
                except Exception:
                    pass
            return True
        finally:
            with self._runtime_lock:
                self.wait_s += time.time() - t0

    def wait_for_optimizer_layers(self) -> None:
        """Wait until all required optimizer layers are recovered."""
        t0 = time.time()
        try:
            for layer_idx, record in sorted(self._records_by_layer.items()):
                if not record.contains_optimizer_state:
                    continue
                event = self._optimizer_events_by_layer.setdefault(layer_idx, threading.Event())
                event.wait()
                if not record.optimizer_ready:
                    raise RuntimeError(
                        f"Concord optimizer layer {record.layer_name} is not ready: "
                        f"{record.error}"
                    )
        finally:
            self.optimizer_wait_s += time.time() - t0

    def resolve_model_h2d_timing(self) -> None:
        """Resolve actual model-copy CUDA spans at the post-forward safe point."""
        with self._runtime_lock:
            if self.model_h2d_timing_resolved:
                return
            starts = dict(self._model_h2d_start_events_by_device)
            completions = list(self._model_h2d_completion_events)
            self.model_h2d_timing_resolved = True
        recovery_starts = {}
        with _concord_first_layer_milestones_lock:
            recovery_starts = dict(_concord_first_layer_cuda_start_events)
        span_s = 0.0
        done_s = 0.0
        for device_idx, completion in completions:
            copy_start = starts.get(device_idx)
            recovery_start = recovery_starts.get(device_idx)
            if copy_start is None:
                continue
            try:
                completion.synchronize()
                span_s = max(span_s, float(copy_start.elapsed_time(completion)) / 1000.0)
                if recovery_start is not None:
                    done_s = max(done_s, float(recovery_start.elapsed_time(completion)) / 1000.0)
            except Exception:
                continue
        with self._runtime_lock:
            self.model_h2d_span_s = span_s
            self.model_h2d_done_s = done_s
        try:
            from megatron.training.global_vars import stash_recovery_timing_summary

            stash_recovery_timing_summary(
                "concord_model_h2d",
                {
                    "model_h2d_span_s": span_s,
                    "model_h2d_done_s": done_s,
                    "forward_wait_model_s": self.forward_wait_model_s,
                    "model_h2d_timed_layers": self.model_h2d_timed_layers,
                    "model_h2d_total_layers": len(self._injected_layers),
                },
            )
        except Exception:
            pass

    def summary(self) -> Dict[str, Any]:
        """Return layerwise recovery runtime statistics."""
        with self._runtime_lock:
            pending_runtime_tensors = sum(
                len(record.model_tensors or {})
                + len(record.optimizer_tensors or {})
                + len(record.tensors or {})
                for record in self._records_by_layer.values()
            )
            retained_prefetch_source_tensors = sum(
                len(tensors) for tensors in self._prefetch_sources_by_layer.values()
            )
            return {
                "ready_layers": len(self._records_by_layer),
                "materialized_layers": len(self.materialized_layers),
                "missing_layers": sorted(self.missing_layers),
                "wait_s": self.wait_s,
                "forward_wait_model_s": self.forward_wait_model_s,
                "model_h2d_span_s": self.model_h2d_span_s,
                "model_h2d_done_s": self.model_h2d_done_s,
                "model_h2d_timed_layers": self.model_h2d_timed_layers,
                "optimizer_wait_s": self.optimizer_wait_s,
                "optimizer_cpu_prepare_s": self.optimizer_cpu_prepare_s,
                "optimizer_h2d_load_s": self.optimizer_h2d_load_s,
                # Compatibility aliases for existing timing consumers.
                "optimizer_materialize_s": self.optimizer_cpu_prepare_s,
                "optimizer_load_s": self.optimizer_h2d_load_s,
                "optimizer_sync_s": self.optimizer_sync_s,
                "optimizer_h2d_s": self.optimizer_h2d_load_s + self.optimizer_sync_s,
                "first_wait_s": self.first_wait_s,
                "first_layer_ready_s": self.first_layer_ready_s,
                "last_layer_ready_s": self.last_layer_ready_s,
                "inject_s": self.inject_s,
                "inject_bytes": self.inject_bytes,
                "inject_direct_tensors": self.inject_direct_tensors,
                "inject_fallback_tensors": self.inject_fallback_tensors,
                "inject_pinned_bytes": self.inject_pinned_bytes,
                "inject_unpinned_bytes": self.inject_unpinned_bytes,
                "inject_non_cpu_bytes": self.inject_non_cpu_bytes,
                "inject_contiguous_tensors": self.inject_contiguous_tensors,
                "inject_noncontiguous_tensors": self.inject_noncontiguous_tensors,
                "prefetch_submit_s": self.prefetch_submit_s,
                "prefetch_submitted_layers": self.prefetch_submitted_layers,
                "prefetch_submitted_bytes": self.prefetch_submitted_bytes,
                "prefetch_submitted_tensors": self.prefetch_submitted_tensors,
                "prefetch_fallback_layers": self.prefetch_fallback_layers,
                "forward_event_wait_layers": self.forward_event_wait_layers,
                "retained_prefetch_source_tensors": retained_prefetch_source_tensors,
                "injected_layers": len(self._injected_layers),
                "optimizer_materialized": self.optimizer_materialized,
                "pending_runtime_tensors": pending_runtime_tensors,
            }


class _ConcordRecoveryService:
    """Single owner for Concord recovery state across load and training safe points."""

    INIT = "INIT"
    COMMON_READY = "COMMON_READY"
    LAYERS_RUNNING = "LAYERS_RUNNING"
    MODEL_READY = "MODEL_READY"
    OPTIMIZER_READY = "OPTIMIZER_READY"
    DONE = "DONE"
    TORN_DOWN = "TORN_DOWN"
    ERROR = "ERROR"

    def __init__(self) -> None:
        self.role: str = "unknown"
        self.runtime: Optional[_ConcordLayerwiseRuntime] = None
        self.worker: Optional[threading.Thread] = None
        self.state: str = self.INIT
        self.error: Optional[BaseException] = None
        self.safe_point_teardown_done: bool = False

    def reset_for_load(self, role: str) -> None:
        """Reset recovery service state for a new load."""
        global _active_layerwise_runtime, _active_recovery_worker
        global _recovery_async_parity_submitted
        global _recovery_async_parity_thread, _recovery_async_parity_error
        global _pending_recovery_parity_repair, _concord_async_runtime_timing_reported
        global _optimizer_prepare_thread, _optimizer_prepare_error
        old_prepare_thread = _optimizer_prepare_thread
        if old_prepare_thread is not None:
            if old_prepare_thread.is_alive():
                raise RuntimeError(
                    "Concord cannot reset recovery while the previous optimizer "
                    "prepare/H2D submission thread is still running"
                )
            old_prepare_thread.join()
        if _optimizer_prepare_error is not None:
            raise RuntimeError(
                "Concord previous optimizer preparation/H2D submission failed before reset"
            ) from _optimizer_prepare_error
        if (_optimizer_h2d_prepared or _optimizer_h2d_started
                or _optimizer_h2d_copy_pairs is not None):
            raise RuntimeError(
                "Concord cannot reset recovery before previous optimizer H2D is finalized"
            )
        self.role = role
        _concord_async_runtime_timing_reported = False
        self.runtime = None
        self.worker = None
        _active_layerwise_runtime = None
        _active_recovery_worker = None
        self.state = self.INIT
        self.error = None
        self.safe_point_teardown_done = False
        _recovery_async_parity_submitted = False
        _recovery_async_parity_thread = None
        _recovery_async_parity_error = None
        _pending_recovery_parity_repair = None
        _optimizer_prepare_thread = None
        _optimizer_prepare_error = None
        _optimizer_prepare_done.clear()
        _reset_concord_parity_completion_timing()
        _concord_recovery_profile(self.role, "service_reset", state=self.state)

    def attach_runtime(self, runtime: Optional[_ConcordLayerwiseRuntime]) -> None:
        """Attach the active layerwise recovery runtime."""
        self.runtime = runtime
        if runtime is not None and self.state == self.INIT:
            self.state = self.COMMON_READY
        _concord_recovery_profile(
            self.role, "service_attach_runtime", state=self.state, has_runtime=runtime is not None
        )

    def attach_worker(self, worker: Optional[threading.Thread]) -> None:
        """Attach the active asynchronous recovery worker."""
        self.worker = worker
        if worker is not None:
            self.state = self.LAYERS_RUNNING
            self.role = getattr(worker, "_concord_recovery_role", self.role)
        _concord_recovery_profile(
            self.role, "service_attach_worker", state=self.state, has_worker=worker is not None
        )

    def _check_worker_error(self) -> None:
        worker = self.worker
        if worker is None:
            return
        error_holder = getattr(worker, "_concord_error_holder", None)
        if isinstance(error_holder, dict) and error_holder.get("error") is not None:
            self.error = error_holder["error"]
            self.state = self.ERROR
            self.worker = None
            raise RuntimeError("Concord async recovery worker failed") from self.error

    def wait_all(self, reason: str = "explicit") -> None:
        """Wait for all asynchronous recovery work to finish."""
        worker = self.worker
        if worker is not None and worker.is_alive():
            role = getattr(worker, "_concord_recovery_role", self.role)
            jobs = getattr(worker, "_concord_job_count", -1)
            _concord_recovery_profile(role, "join_wait_start", jobs=jobs, reason=reason)
            t_join = time.time()
            if _concord_debug_enabled():
                logger.debug("Concord: waiting for async recovery worker to finish (%s)", reason)
            worker.join()
            _concord_recovery_profile(
                role, "join_wait_done", jobs=jobs, elapsed_s=time.time() - t_join, reason=reason
            )
        self._check_worker_error()
        self.worker = None
        if self.state != self.ERROR:
            self.state = self.DONE

    def wait_layer(self, layer_idx: int) -> bool:
        """Wait for and materialize one recovered layer."""
        if self.runtime is None:
            return False
        return self.runtime.wait_and_materialize_layer(layer_idx)

    def wait_optimizer(self) -> bool:
        """Wait for optimizer recovery to finish."""
        if self.runtime is None:
            return False
        self.runtime.wait_for_optimizer_layers()
        self.wait_all(reason="optimizer")
        if not self.safe_point_teardown_done:
            self.state = self.OPTIMIZER_READY
        return True

    def summary(self) -> Dict[str, Any]:
        """Return the current recovery service status."""
        runtime_summary = None if self.runtime is None else self.runtime.summary()
        worker_alive = self.worker is not None and self.worker.is_alive()
        return {
            "role": self.role,
            "state": self.state,
            "worker_alive": worker_alive,
            "has_runtime": self.runtime is not None,
            "safe_point_teardown_done": self.safe_point_teardown_done,
            "runtime": runtime_summary,
        }


_active_layerwise_runtime: Optional[_ConcordLayerwiseRuntime] = None
_active_recovery_worker: Optional[threading.Thread] = None
_active_recovery_service: Optional[_ConcordRecoveryService] = None
_pending_recovery_parity_repair: Optional[Dict[str, Any]] = None
_pending_optimizer_state: Optional[Dict[str, Any]] = None
_pending_optimizer_container: Optional[Dict[str, Any]] = None
_optimizer_h2d_stream: Optional[torch.cuda.Stream] = None
_optimizer_h2d_start_event: Optional[torch.cuda.Event] = None
_optimizer_h2d_done_event: Optional[torch.cuda.Event] = None
_optimizer_h2d_start_wall_s: Optional[float] = None
_optimizer_h2d_load_submit_s: float = 0.0
_optimizer_h2d_started: bool = False
_optimizer_h2d_prepared: bool = False
_optimizer_h2d_copy_pairs: Optional[List[Tuple[torch.Tensor, torch.Tensor]]] = None
_optimizer_h2d_prepare_s: float = 0.0
_optimizer_h2d_prepare_join_s: float = 0.0
_optimizer_prepare_thread: Optional[threading.Thread] = None
_optimizer_prepare_done = threading.Event()
_optimizer_prepare_error: Optional[BaseException] = None
_optimizer_prepare_lock = threading.Lock()


def _get_active_concord_recovery_service() -> _ConcordRecoveryService:
    global _active_recovery_service
    if _active_recovery_service is None:
        _active_recovery_service = _ConcordRecoveryService()
    return _active_recovery_service


def _set_active_concord_layerwise_runtime(runtime: Optional[_ConcordLayerwiseRuntime]) -> None:
    global _active_layerwise_runtime
    _active_layerwise_runtime = runtime
    _get_active_concord_recovery_service().attach_runtime(runtime)


def _set_active_concord_recovery_worker(worker: Optional[threading.Thread]) -> None:
    global _active_recovery_worker
    _active_recovery_worker = worker
    _get_active_concord_recovery_service().attach_worker(worker)


def concord_wait_for_async_recovery() -> None:
    """Wait for the active asynchronous Concord recovery."""
    global _active_recovery_worker
    service = _get_active_concord_recovery_service()
    service.wait_all(reason="explicit")
    _active_recovery_worker = service.worker


def _layerwise_record_from_layer_buf(
    layer_name: str,
    encode_iter: int,
    layer_infos: List,
    nbytes: int,
    materialize_s: float,
    tensors: Optional[Dict[str, torch.Tensor]] = None,
    optimizer_layer_map: Optional[Dict[str, int]] = None,
    model_tensor_keys: Optional[List[str]] = None,
    optimizer_tensor_keys: Optional[List[str]] = None,
) -> _ConcordLayerReadyRecord:
    layer_idx = -1
    if layer_name.startswith("layer_"):
        try:
            layer_idx = int(layer_name.split("_", 1)[1])
        except (TypeError, ValueError):
            layer_idx = -1
    tensor_keys = [getattr(info, "key", "") for info in layer_infos if getattr(info, "key", "")]
    model_tensor_keys = list(model_tensor_keys or [])
    optimizer_tensor_keys = list(optimizer_tensor_keys or [])
    if not model_tensor_keys or not optimizer_tensor_keys:
        for key in tensor_keys:
            ownership = _classify_concord_tensor(key, optimizer_layer_map)
            if (
                layer_idx >= 0
                and ownership.kind in ("model_layer", "model_common")
                and key not in model_tensor_keys
            ):
                model_tensor_keys.append(key)
            elif (
                layer_idx >= 0
                and ownership.kind in ("optimizer_layer", "optimizer_common")
                and key not in optimizer_tensor_keys
            ):
                optimizer_tensor_keys.append(key)
    model_tensors, optimizer_tensors = _split_recovered_tensors(
        tensors, model_tensor_keys, optimizer_tensor_keys, optimizer_layer_map
    )
    return _ConcordLayerReadyRecord(
        layer_name=layer_name,
        layer_idx=layer_idx,
        encode_iter=encode_iter,
        tensor_keys=tensor_keys,
        model_tensor_keys=model_tensor_keys,
        optimizer_tensor_keys=optimizer_tensor_keys,
        nbytes=nbytes,
        contains_optimizer_state=bool(optimizer_tensor_keys),
        materialize_s=materialize_s,
        tensors=tensors,
        model_tensors=model_tensors,
        optimizer_tensors=optimizer_tensors,
        model_ready=bool(model_tensors) or not model_tensor_keys,
        optimizer_ready=bool(optimizer_tensors) or not optimizer_tensor_keys,
    )


def _make_pending_layerwise_records(
    rank: int,
    is_failed: bool,
    main_payload: Dict[str, Any],
    all_layer_order: Dict[int, List[str]],
    all_layer_metadata: Dict[int, Dict[str, Dict[str, Any]]],
    all_concord_dirs: List[Optional[Path]],
    checkpoint_dir: Path,
    saved_block_size: int,
    n_encode_iters: int,
    recovery_rank: Optional[int] = None,
) -> List[_ConcordLayerReadyRecord]:
    records: List[_ConcordLayerReadyRecord] = []
    for encode_iter in range(n_encode_iters):
        job = _make_layer_recovery_job(
            encode_iter,
            rank,
            is_failed,
            main_payload,
            all_layer_order,
            all_layer_metadata,
            all_concord_dirs,
            checkpoint_dir,
            saved_block_size,
            recovery_rank=recovery_rank,
            failed_group_ranks=[rank] if is_failed else [],
            group_members=[rank],
        )
        if job is None or job.layer_idx < 0:
            continue
        layer_meta = all_layer_metadata.get(rank, {}).get(job.layer_name, {})
        tensor_keys = [
            getattr(info, "key", "") for info in job.layer_infos if getattr(info, "key", "")
        ]
        model_tensor_keys = list(layer_meta.get("model_tensor_keys", []))
        optimizer_tensor_keys = list(layer_meta.get("optimizer_tensor_keys", []))
        if not model_tensor_keys:
            model_tensor_keys = [
                key
                for key in tensor_keys
                if _classify_concord_tensor(key).kind in ("model_layer", "model_common")
            ]
        if not optimizer_tensor_keys:
            optimizer_tensor_keys = [
                key
                for key in tensor_keys
                if _classify_concord_tensor(key).kind in ("optimizer_layer", "optimizer_common")
            ]
        records.append(
            _ConcordLayerReadyRecord(
                layer_name=job.layer_name,
                layer_idx=job.layer_idx,
                encode_iter=job.encode_iter,
                tensor_keys=tensor_keys,
                model_tensor_keys=model_tensor_keys,
                optimizer_tensor_keys=optimizer_tensor_keys,
                nbytes=job.actual_size,
                contains_optimizer_state=bool(
                    layer_meta.get("contains_optimizer_state", bool(optimizer_tensor_keys))
                ),
                ready=False,
                model_ready=False,
                optimizer_ready=not bool(
                    layer_meta.get("contains_optimizer_state", bool(optimizer_tensor_keys))
                ),
            )
        )
    return records


def _extract_layer_tensors_from_buf(
    layer_buf: torch.Tensor, layer_infos: List, clone_storage: bool = True
) -> Dict[str, torch.Tensor]:
    tensors: Dict[str, torch.Tensor] = {}
    buf = layer_buf.detach().contiguous().reshape(-1).view(torch.uint8)
    for info in layer_infos:
        key = getattr(info, "key", "")
        size = int(getattr(info, "size_bytes", 0))
        offset = int(getattr(info, "offset", 0))
        dtype = getattr(info, "dtype", None)
        shape = tuple(getattr(info, "shape", ()))
        if not key or size <= 0 or dtype is None or not shape:
            continue
        if offset + size > buf.numel():
            continue
        n_elem = 1
        for dim in shape:
            n_elem *= int(dim)
        raw = buf[offset : offset + size]
        if clone_storage:
            raw = raw.clone()
        view = raw.view(dtype).reshape(shape)
        if view.numel() != n_elem:
            continue
        tensors[key] = view
    return tensors


def install_concord_layerwise_runtime_from_state_dict(
    state_dict: Dict[str, Any], model=None
) -> None:
    """Install Concord layer-ready metadata for forward-time hooks."""
    global _active_layerwise_runtime
    metadata = state_dict.pop("__concord_layerwise_runtime__", None)
    if not metadata:
        _set_active_concord_layerwise_runtime(None)
        return

    if _active_layerwise_runtime is not None and metadata.get("active_runtime", False):
        runtime = _active_layerwise_runtime
        model_sd = state_dict.get("model")
        if isinstance(model_sd, dict):
            runtime.attach_model_state_keys(model_sd.keys())
        if model is not None:
            runtime.attach_live_model(model)
        optimizer_keys = [
            key
            for record in runtime._records_by_layer.values()
            for key in record.optimizer_tensor_keys
        ]
        if _concord_debug_enabled():
            logger.debug(
                "Concord layerwise runtime attached to active recovery worker: "
                "ready_layers=%d live_tensors=%d optimizer_key_summary=%s",
                len(runtime._records_by_layer),
                len(runtime._live_tensors),
                _summarize_optimizer_keys(optimizer_keys),
            )
        return

    records = [
        _ConcordLayerReadyRecord(
            layer_name=item.get("layer_name", ""),
            layer_idx=int(item.get("layer_idx", -1)),
            encode_iter=int(item.get("encode_iter", -1)),
            tensor_keys=list(item.get("tensor_keys", [])),
            model_tensor_keys=list(item.get("model_tensor_keys", [])),
            optimizer_tensor_keys=list(item.get("optimizer_tensor_keys", [])),
            nbytes=int(item.get("nbytes", 0)),
            contains_optimizer_state=bool(item.get("contains_optimizer_state", False)),
            materialize_s=float(item.get("materialize_s", 0.0)),
            ready=bool(item.get("ready", True)),
            model_ready=bool(item.get("model_ready", item.get("ready", True))),
            optimizer_ready=bool(
                item.get(
                    "optimizer_ready",
                    item.get("ready", True) or not item.get("contains_optimizer_state", False),
                )
            ),
            error=str(item.get("error", "")),
            tensors=item.get("tensors"),
            model_tensors=item.get("model_tensors"),
            optimizer_tensors=item.get("optimizer_tensors"),
        )
        for item in metadata.get("records", [])
    ]
    runtime = _ConcordLayerwiseRuntime(records)
    model_sd = state_dict.get("model")
    if isinstance(model_sd, dict):
        runtime.attach_model_state_keys(model_sd.keys())
    if model is not None:
        runtime.attach_live_model(model)
    _set_active_concord_layerwise_runtime(runtime)
    optimizer_keys = [
        key for record in runtime._records_by_layer.values() for key in record.optimizer_tensor_keys
    ]
    if _concord_debug_enabled():
        logger.debug(
            "Concord layerwise runtime installed: ready_layers=%d live_tensors=%d "
            "runtime_tensors=%d optimizer_key_summary=%s",
            len(runtime._records_by_layer),
            len(runtime._live_tensors),
            sum(len(r.tensors or {}) for r in runtime._records_by_layer.values()),
            _summarize_optimizer_keys(optimizer_keys),
        )


def concord_filter_layerwise_model_placeholders(
    state_dict: Dict[str, Any]
) -> Tuple[int, int, Set[str]]:
    """Drop layer-owned model placeholders that will be injected by runtime."""
    runtime = _active_layerwise_runtime
    if runtime is None:
        return 0, 0, set()

    skip_keys: Set[str] = set()
    for record in runtime._records_by_layer.values():
        for key in record.model_tensor_keys:
            canonical_key = _canonical_live_model_key(key)
            if canonical_key:
                skip_keys.add(canonical_key)
    if not skip_keys:
        return 0, 0, set()

    def should_skip(key: str) -> bool:
        canonical_key = _canonical_live_model_key(key)
        if canonical_key in skip_keys:
            return True
        for skip_key in skip_keys:
            if canonical_key.endswith(skip_key) or skip_key.endswith(canonical_key):
                return True
        return False

    removed = 0
    removed_bytes = 0
    for model_key, model_state in list(state_dict.items()):
        if model_key != "model" and not re.fullmatch(r"model\d+", str(model_key)):
            continue
        if not isinstance(model_state, dict):
            continue
        for key in list(model_state.keys()):
            if not should_skip(str(key)):
                continue
            tensor = model_state.pop(key)
            removed += 1
            if torch.is_tensor(tensor):
                removed_bytes += tensor.numel() * tensor.element_size()

    if removed and _concord_debug_enabled():
        logger.debug(
            "Concord layerwise model load: skipped %d placeholder tensors "
            "(%.2f MiB); runtime will inject them before layer forward",
            removed,
            removed_bytes / (1024**2),
        )
    return removed, removed_bytes, skip_keys


def concord_wait_and_materialize_layer(layer_idx: int) -> bool:
    """Wait for a recovered Concord layer to be ready before forward."""
    return _get_active_concord_recovery_service().wait_layer(layer_idx)


def concord_async_layerwise_active() -> bool:
    """Return True when a recovery worker can overlap with training progress."""
    service = _get_active_concord_recovery_service()
    worker = service.worker
    return worker is not None and worker.is_alive()


def concord_materialize_all_layers() -> None:
    """Wait for and materialize every recovered model layer."""
    runtime = _active_layerwise_runtime
    if runtime is None:
        return
    for layer_idx in sorted(runtime._records_by_layer):
        runtime.wait_and_materialize_layer(layer_idx)
    concord_wait_for_async_recovery()


def concord_materialize_first_layer_for_timer() -> bool:
    """Inject the first recovered layer so timing ends before forward compute."""
    runtime = _active_layerwise_runtime
    if runtime is None:
        return False
    layer_indices = [
        idx for idx, record in runtime._records_by_layer.items() if record.model_tensor_keys
    ]
    if not layer_indices:
        return False
    layer_idx = min(layer_indices)
    t0 = time.time()
    record = runtime._records_by_layer.get(layer_idx)
    if record is None:
        return False
    event = runtime._model_events_by_layer.setdefault(layer_idx, threading.Event())
    event.wait()
    if not record.model_ready:
        raise RuntimeError(f"Concord layer {record.layer_name} model is not ready: {record.error}")
    runtime._inject_layer_tensors(layer_idx)
    runtime.materialized_layers.add(layer_idx)
    waited = time.time() - t0
    runtime.wait_s += waited
    if runtime.first_wait_s is None:
        runtime.first_wait_s = waited
    if _concord_debug_enabled():
        logger.debug(
            "Concord layerwise timing: first layer=%s idx=%d injected wait=%.4fs",
            record.layer_name,
            layer_idx,
            waited,
        )
    try:
        from megatron.training.global_vars import mark_recovery_to_forward_timer

        mark_recovery_to_forward_timer(f"{record.layer_name}_injected")
    except Exception:
        pass
    return True


def concord_restore_optimizer_control_state(optimizer=None) -> bool:
    """Restore small optimizer control state on the rank's main CUDA thread."""
    if optimizer is None or _pending_optimizer_state is None:
        return False

    chained = getattr(optimizer, "chained_optimizers", None)
    optimizers = list(chained) if chained is not None else [optimizer]
    pending = _pending_optimizer_state
    if len(optimizers) == 1:
        states = [pending]
    elif isinstance(pending, (list, tuple)):
        states = list(pending)
    elif isinstance(pending, dict) and all(isinstance(key, int) for key in pending):
        states = [pending[key] for key in sorted(pending)]
    else:
        raise RuntimeError(
            "Concord optimizer control restore cannot map checkpoint state to "
            f"{len(optimizers)} chained optimizers"
        )
    if len(states) != len(optimizers):
        raise RuntimeError(
            "Concord optimizer control restore count mismatch: "
            f"live={len(optimizers)} saved={len(states)}"
        )

    restored = 0
    current_device = torch.cuda.current_device() if torch.cuda.is_available() else None
    for index, (optim_instance, optim_state) in enumerate(zip(optimizers, states)):
        if not isinstance(optim_state, dict) or "grad_scaler" not in optim_state:
            continue
        grad_scaler = getattr(optim_instance, "grad_scaler", None)
        if grad_scaler is None:
            continue
        if current_device is None:
            raise RuntimeError(
                "Concord optimizer control restore requires CUDA for grad scaler state"
            )
        with torch.cuda.device(current_device):
            grad_scaler.load_state_dict(optim_state["grad_scaler"])
        scale = getattr(grad_scaler, "_scale", None)
        if not torch.is_tensor(scale) or scale.device.type != "cuda":
            raise RuntimeError(
                "Concord grad scaler restore did not produce a CUDA scale tensor: "
                f"optimizer_index={index} scale={scale!r}"
            )
        if int(scale.device.index) != int(current_device):
            raise RuntimeError(
                "Concord grad scaler restored on the wrong CUDA device: "
                f"optimizer_index={index} expected=cuda:{current_device} "
                f"actual={scale.device}"
            )
        restored += 1

    if restored and _concord_debug_enabled():
        rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else 0
        logger.debug(
            "Concord optimizer control state restored on main thread: "
            "rank=%d device=cuda:%d grad_scalers=%d",
            rank,
            current_device,
            restored,
        )
    return restored > 0


def concord_register_pending_optimizer_state(
    state_dict: Dict[str, Any], allow_without_runtime: bool = False
) -> bool:
    """Keep optimizer state_dict alive until its first consumption point."""
    global _pending_optimizer_container, _pending_optimizer_state
    runtime = _active_layerwise_runtime
    if runtime is None and not allow_without_runtime:
        return False
    if runtime is not None and not any(
        r.contains_optimizer_state for r in runtime._records_by_layer.values()
    ):
        return False
    optim_state = state_dict.pop("optimizer", None)
    if optim_state is None:
        return False
    _pending_optimizer_container = {"optimizer": optim_state}
    _pending_optimizer_state = optim_state
    if _concord_debug_enabled():
        deferred_layers = (
            0
            if runtime is None
            else sum(1 for r in runtime._records_by_layer.values() if r.contains_optimizer_state)
        )
        logger.debug(
            "Concord optimizer recovery: deferred optimizer load for %d layers " "(runtime=%s)",
            deferred_layers,
            runtime is not None,
        )
    return True


def _concord_optimizer_state_dict(optim_state: Dict[str, Any]) -> Optional[Dict[Any, Any]]:
    if not isinstance(optim_state, dict):
        return None
    torch_optim_state = optim_state.get("optimizer", optim_state)
    if not isinstance(torch_optim_state, dict):
        return None
    state = torch_optim_state.get("state")
    return state if isinstance(state, dict) else None


def concord_normalize_optimizer_state_param_keys(optim_state: Dict[str, Any]) -> None:
    """Normalize optimizer state parameter keys in place."""
    from megatron.core.optimizer.optimizer import normalize_optimizer_state_param_keys

    torch_optim = optim_state.get("optimizer")
    if isinstance(torch_optim, dict):
        normalize_optimizer_state_param_keys(torch_optim)
        return
    normalize_optimizer_state_param_keys(optim_state)


def _assign_deferred_optimizer_tensor(
    root: Dict[str, Any], flat_key: str, tensor: torch.Tensor, clone_recovery_tensor: bool
) -> bool:
    """Install a recovery tensor, cloning only when optimizer state may remain on CPU."""
    value = tensor.detach().clone() if clone_recovery_tensor else tensor.detach()
    fp32_prefix = "optimizer.fp32_params_flat."
    if flat_key.startswith(fp32_prefix):
        suffix = flat_key[len(fp32_prefix) :]
        if not suffix:
            return False
        flat = root.setdefault("fp32_params_flat", {})
        if not isinstance(flat, dict):
            return False
        flat[suffix] = value
        return True

    if not flat_key.startswith("optimizer.optimizer.state."):
        return False

    parts = flat_key.split(".")
    if len(parts) != 5:
        return False
    state_id, leaf = parts[3], parts[4]
    if leaf not in ("exp_avg", "exp_avg_sq", "fp32_param", "step"):
        return False

    torch_optim = root.setdefault("optimizer", {})
    if not isinstance(torch_optim, dict):
        return False
    state = torch_optim.setdefault("state", {})
    if not isinstance(state, dict):
        return False

    try:
        state_key = int(state_id)
    except (TypeError, ValueError):
        state_key = state_id
    entry = state.setdefault(state_key, {})
    if not isinstance(entry, dict):
        return False
    entry[leaf] = value
    return True


def _concord_optimizer_uses_cpu_offload(optimizer) -> bool:
    """Conservatively detect optimizer instances that may retain CPU state views."""
    chained_optimizers = getattr(optimizer, "chained_optimizers", None)
    optimizers = [optimizer]
    if chained_optimizers is not None:
        optimizers.extend(chained_optimizers)
    try:
        from megatron.training import get_args

        args = get_args()
    except Exception:
        args = None
    for optim_instance in optimizers:
        config = getattr(optim_instance, "config", None)
        enabled = getattr(config, "optimizer_cpu_offload", None)
        fraction = getattr(config, "optimizer_offload_fraction", None)
        if enabled is None and args is not None:
            enabled = getattr(args, "optimizer_cpu_offload", False)
        if fraction is None and args is not None:
            fraction = getattr(args, "optimizer_offload_fraction", None)
        if not enabled:
            continue
        if fraction is None:
            return True
        try:
            if float(fraction) > 0.0:
                return True
        except (TypeError, ValueError):
            return True
    return False


def _fp32_master_groups_match_param_groups(value: Any, optim_state: Dict[str, Any]) -> bool:
    if not isinstance(value, (list, tuple)) or not value:
        return False
    torch_optim = optim_state.get("optimizer", optim_state)
    param_groups = torch_optim.get("param_groups") if isinstance(torch_optim, dict) else None
    if not isinstance(param_groups, list) or len(value) != len(param_groups):
        return False
    for fp32_group, param_group in zip(value, param_groups):
        params = param_group.get("params") if isinstance(param_group, dict) else None
        if not isinstance(fp32_group, (list, tuple)) or not isinstance(params, list):
            return False
        if len(fp32_group) != len(params) or not all(torch.is_tensor(item) for item in fp32_group):
            return False
    return True


def _pending_optimizer_missing_flat_fp32_keys(
    optim_state: Dict[str, Any]
) -> Tuple[List[str], int, int]:
    """Return missing flat FP32 keys and expected/available counts before unflatten."""
    structure = optim_state.get("_fp32_structure")
    flat = optim_state.get("fp32_params_flat")
    if not isinstance(structure, (list, tuple)) or not isinstance(flat, dict):
        return [], 0, 0
    required = [
        f"_fp32_group{group_idx}_param{param_idx}"
        for group_idx, group_size in enumerate(structure)
        for param_idx in range(int(group_size))
    ]
    missing = [key for key in required if key not in flat]
    return missing, len(required), len(flat)


def _pending_optimizer_has_complete_fp32_master(optim_state: Dict[str, Any]) -> bool:
    """Validate materialized FP32 master groups against optimizer parameters."""
    return any(
        _fp32_master_groups_match_param_groups(optim_state.get(key), optim_state)
        for key in ("fp32_from_fp16_params", "fp32_from_fp16")
    )


def _sync_concord_model_params_to_optimizer_main_params(optimizer) -> bool:
    """Copy layerwise-injected model params into optimizer fp32 master params once."""
    if optimizer is None:
        return False
    optimizers = getattr(optimizer, "chained_optimizers", None)
    if optimizers is None:
        optimizers = [optimizer]
    synced = False
    for optim_instance in optimizers:
        copy_fn = getattr(optim_instance, "_copy_model_params_to_main_params", None)
        if copy_fn is None:
            continue
        copy_fn()
        synced = True
    if synced and torch.cuda.is_available():
        torch.cuda.synchronize()
    return synced


def _install_current_fp32_params_for_optimizer_load(optimizer, optim_state: Dict[str, Any]) -> None:
    """Fallback to live fp32 master params when the checkpoint lacks them."""
    if "fp32_from_fp16_params" in optim_state or "fp32_from_fp16" in optim_state:
        return

    source_optimizer = optimizer
    optimizers = getattr(optimizer, "chained_optimizers", None)
    if optimizers is not None:
        if len(optimizers) != 1:
            return
        source_optimizer = optimizers[0]

    fp32_groups = getattr(source_optimizer, "fp32_from_float16_groups", None)
    if fp32_groups is not None:
        optim_state["fp32_from_fp16_params"] = fp32_groups
        optim_state["fp32_from_fp16"] = fp32_groups


def _materialize_pending_optimizer_tensors(
    runtime: _ConcordLayerwiseRuntime, optim_state: Dict[str, Any], clone_recovery_tensors: bool
) -> Tuple[int, int, List[str]]:
    expected = 0
    updated = 0
    missing_keys: List[str] = []
    for record in runtime._records_by_layer.values():
        if not record.contains_optimizer_state:
            continue
        tensor_source = record.optimizer_tensors
        if not tensor_source and record.tensors:
            _, tensor_source = _split_recovered_tensors(
                record.tensors, record.model_tensor_keys, record.optimizer_tensor_keys, None
            )
        if not tensor_source:
            continue
        for key in record.optimizer_tensor_keys:
            expected += 1
            tensor = tensor_source.get(key)
            if tensor is None:
                missing_keys.append(key)
                continue
            if _assign_deferred_optimizer_tensor(optim_state, key, tensor, clone_recovery_tensors):
                updated += 1
            else:
                missing_keys.append(key)
    return updated, expected, missing_keys


def _concord_hw_optimizer_overlap_enabled() -> bool:
    try:
        from megatron.training.global_vars import get_args

        args = get_args()
    except Exception:
        return False
    return bool(
        getattr(args, "use_concord", False)
        and getattr(args, "ft_inprocess_recovery_benchmark", False)
        and not getattr(args, "ft_inprocess_recovery_software_failure", False)
        and getattr(args, "concord_hw_optimizer_overlap", False)
    )


def _finish_deferred_optimizer_state(runtime, service) -> None:
    global _pending_optimizer_container, _pending_optimizer_state
    if runtime is not None:
        for record in runtime._records_by_layer.values():
            if record.contains_optimizer_state:
                record.optimizer_tensors = None
                record.tensors = None
        runtime.optimizer_materialized = True
    _pending_optimizer_container = None
    _pending_optimizer_state = None
    if (
        not _concord_recovery_async_parity_enabled()
        and _pending_recovery_parity_repair is None
        and not service.safe_point_teardown_done
    ):
        _flush_recovery_async_parity("after_optimizer_state", service.role)
        _teardown_concord_native_after_load()
        service.safe_point_teardown_done = True
        service.state = service.TORN_DOWN


def _prepare_deferred_optimizer_state(optimizer, runtime, service):
    if runtime is None:
        optimizer_state = _pending_optimizer_state
        cpu_offload = _concord_optimizer_uses_cpu_offload(optimizer)
        prepare_s = 0.0
        if cpu_offload:
            from megatron.training.checkpointing import _clone_inprocess_optimizer_tensors

            t_prepare = time.time()
            optimizer_state = _clone_inprocess_optimizer_tensors(optimizer_state)
            prepare_s = time.time() - t_prepare
        return optimizer_state, prepare_s, cpu_offload, 0

    # Wait only for optimizer records. Joining the ordered recovery worker here
    # would serialize transformer recovery with optimizer CPU preparation.
    runtime.wait_for_optimizer_layers()
    clone_recovery_tensors = _concord_optimizer_uses_cpu_offload(optimizer)
    t_prepare = time.time()
    updated, expected, missing_keys = _materialize_pending_optimizer_tensors(
        runtime, _pending_optimizer_state, clone_recovery_tensors
    )
    concord_normalize_optimizer_state_param_keys(_pending_optimizer_state)
    if updated != expected:
        raise RuntimeError(
            "Concord optimizer recovery: incomplete deferred optimizer "
            f"materialization ({updated}/{expected}); missing examples={missing_keys[:8]}"
        )
    from megatron.core.dist_checkpointing.strategies.state_dict_decomposer import (
        unflatten_optimizer_fp32_params,
    )

    missing_fp32_keys, expected_fp32, available_fp32 = _pending_optimizer_missing_flat_fp32_keys(
        _pending_optimizer_state
    )
    layer_fp32_keys = {
        key[len("optimizer.fp32_params_flat.") :]
        for record in runtime._records_by_layer.values()
        for key in record.optimizer_tensor_keys
        if key.startswith("optimizer.fp32_params_flat.")
    }
    flat_fp32 = _pending_optimizer_state.get("fp32_params_flat")
    available_fp32_keys = set(flat_fp32) if isinstance(flat_fp32, dict) else set()
    layer_fp32_available = len(available_fp32_keys.intersection(layer_fp32_keys))
    common_fp32_available = len(available_fp32_keys.difference(layer_fp32_keys))
    if missing_fp32_keys and _concord_debug_enabled():
        logger.debug(
            "Concord optimizer FP32 materialization incomplete: expected=%d "
            "available=%d missing=%d common_available=%d layer_available=%d/%d "
            "optimizer_layer_updated=%d missing_examples=%s",
            expected_fp32,
            available_fp32,
            len(missing_fp32_keys),
            common_fp32_available,
            layer_fp32_available,
            len(layer_fp32_keys),
            updated,
            missing_fp32_keys[:8],
        )
    fp32_unflatten_error = None
    if not missing_fp32_keys:
        try:
            unflatten_optimizer_fp32_params({"optimizer": _pending_optimizer_state})
        except KeyError as exc:
            fp32_unflatten_error = exc
    has_checkpoint_fp32_master = (
        not missing_fp32_keys
        and fp32_unflatten_error is None
        and _pending_optimizer_has_complete_fp32_master(_pending_optimizer_state)
    )
    if not has_checkpoint_fp32_master:
        if _concord_hw_optimizer_overlap_enabled():
            raise RuntimeError(
                "Concord optimizer overlap requires complete recovered FP32 master "
                "parameters after deferred tensor materialization: "
                f"expected_flat={expected_fp32} available_flat={available_fp32} "
                f"missing_flat={len(missing_fp32_keys)} "
                f"common_available={common_fp32_available} "
                f"layer_available={layer_fp32_available}/{len(layer_fp32_keys)} "
                f"optimizer_layer_updated={updated} "
                f"missing_examples={missing_fp32_keys[:8]}"
            ) from fp32_unflatten_error
        _sync_concord_model_params_to_optimizer_main_params(optimizer)
        _pending_optimizer_state.pop("fp32_params_flat", None)
        _pending_optimizer_state.pop("_fp32_structure", None)
        _pending_optimizer_state.pop("fp32_from_fp16_params", None)
        _pending_optimizer_state.pop("fp32_from_fp16", None)
        _install_current_fp32_params_for_optimizer_load(optimizer, _pending_optimizer_state)
    prepare_s = time.time() - t_prepare
    runtime.optimizer_cpu_prepare_s += prepare_s
    return _pending_optimizer_state, prepare_s, clone_recovery_tensors, updated


def concord_discard_pending_optimizer_state() -> bool:
    """Discard redundant pending optimizer payload on a healthy in-process rank."""
    global _pending_optimizer_container, _pending_optimizer_state
    if _pending_optimizer_state is None and _pending_optimizer_container is None:
        return False
    if _get_active_concord_recovery_service().runtime is not None:
        raise RuntimeError(
            "Concord cannot discard pending optimizer state on a failed recovery rank"
        )
    _pending_optimizer_container = None
    _pending_optimizer_state = None
    return True


def concord_log_optimizer_overlap_not_started() -> None:
    """Log one diagnostic when a recovery train step never starts optimizer overlap."""
    # The worker can submit after the last forward-side status probe.
    if _optimizer_h2d_started:
        return
    service = _get_active_concord_recovery_service()
    runtime = service.runtime
    pending = _pending_optimizer_state is not None
    if runtime is None and not pending and not _optimizer_h2d_prepared:
        return
    rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else 0
    logger.info(
        "Concord optimizer overlap was not started after forward/backward: "
        "rank=%d pending_optimizer=%s runtime=%s optimizer_h2d_started=%s "
        "service_state=%s",
        rank,
        pending,
        runtime is not None,
        _optimizer_h2d_started,
        service.state,
    )


def concord_prepare_optimizer_h2d(optimizer=None) -> bool:
    """Prepare and immediately submit failed-rank optimizer H2D in one worker."""
    global _optimizer_prepare_thread, _optimizer_prepare_error
    global _optimizer_h2d_prepare_join_s
    if _pending_optimizer_state is None or optimizer is None:
        return False
    if not _concord_hw_optimizer_overlap_enabled():
        return False
    service = _get_active_concord_recovery_service()
    runtime = service.runtime
    if runtime is None:
        return False
    with _optimizer_prepare_lock:
        if _optimizer_prepare_thread is not None:
            return True
        # CUDA's current device/stream are thread-local. Capture the rank's
        # device and prior writes here; the worker never consults its default
        # device or the training stream after it starts.
        device = torch.cuda.current_device() if torch.cuda.is_available() else None
        prior_writes = None
        if device is not None:
            prior_writes = torch.cuda.Event()
            prior_writes.record(torch.cuda.current_stream(device))
        _optimizer_prepare_done.clear()
        _optimizer_prepare_error = None
        _optimizer_h2d_prepare_join_s = 0.0

        def _prepare() -> None:
            global _optimizer_h2d_copy_pairs, _optimizer_h2d_prepare_s
            global _optimizer_h2d_prepared, _optimizer_prepare_error
            try:
                optimizer_state, cpu_prepare_s, cpu_offload, updated = (
                    _prepare_deferred_optimizer_state(optimizer, runtime, service)
                )
                from megatron.core.optimizer.optimizer import (
                    prepare_optimizer_state_h2d_into_existing,
                )

                t_prepare = time.time()
                copy_pairs = prepare_optimizer_state_h2d_into_existing(optimizer, optimizer_state)
                with _optimizer_prepare_lock:
                    _optimizer_h2d_prepare_s = time.time() - t_prepare
                    _optimizer_h2d_copy_pairs = copy_pairs
                    _optimizer_h2d_prepared = True
                logger.debug(
                    "Concord optimizer overlap CPU prepare complete: "
                    "optimizer_cpu_prepare_s=%.6fs optimizer_existing_map_s=%.6fs "
                    "optimizer_h2d_tensors=%d cpu_offload=%s updated_tensors=%d",
                    cpu_prepare_s,
                    _optimizer_h2d_prepare_s,
                    len(copy_pairs),
                    cpu_offload,
                    updated,
                )
                # Do not wait for another forward callback: preparation may
                # finish during the backward-only pipeline drain.
                _submit_concord_optimizer_h2d(device, prior_writes)
            except BaseException as exc:
                _optimizer_prepare_error = exc
            finally:
                _optimizer_prepare_done.set()

        _optimizer_prepare_thread = threading.Thread(
            target=_prepare, name="concord-optimizer-prepare-h2d", daemon=False
        )
        try:
            _optimizer_prepare_thread.start()
        except BaseException as exc:
            _optimizer_prepare_error = exc
            _optimizer_prepare_thread = None
            _optimizer_prepare_done.set()
            raise
    return True


def _submit_concord_optimizer_h2d(device, prior_writes) -> None:
    """Worker-owned submission; publish started only after recording completion."""
    global _optimizer_h2d_done_event, _optimizer_h2d_load_submit_s
    global _optimizer_h2d_start_event, _optimizer_h2d_started
    global _optimizer_h2d_start_wall_s, _optimizer_h2d_stream
    global _optimizer_h2d_copy_pairs, _optimizer_h2d_prepare_s, _optimizer_h2d_prepared
    copy_pairs = _optimizer_h2d_copy_pairs or []
    _optimizer_h2d_start_wall_s = time.time()
    t_submit = time.time()
    if device is not None:
        with torch.cuda.device(device):
            for dst, _src in copy_pairs:
                if dst.device.index != device:
                    raise RuntimeError("Concord optimizer H2D destination is on another CUDA device")
            _optimizer_h2d_stream = torch.cuda.Stream(device=device)
            _optimizer_h2d_start_event = torch.cuda.Event(enable_timing=True)
            _optimizer_h2d_done_event = torch.cuda.Event(enable_timing=True)
            try:
                with torch.cuda.stream(_optimizer_h2d_stream):
                    _optimizer_h2d_stream.wait_event(prior_writes)
                    _optimizer_h2d_start_event.record()
                    for dst, src in copy_pairs:
                        dst.copy_(src, non_blocking=True)
                    _optimizer_h2d_done_event.record()
            except BaseException:
                # A later copy can fail after earlier copies were enqueued.
                # Keep all source references, and drain this stream before the
                # error becomes visible to the training thread.
                _optimizer_h2d_stream.synchronize()
                raise
    else:
        for dst, src in copy_pairs:
            dst.copy_(src)
    _optimizer_h2d_load_submit_s = time.time() - t_submit
    _optimizer_h2d_started = True
    logger.debug(
        "Concord optimizer overlap started: optimizer_overlap_start_s=%.6f "
        "optimizer_h2d_submit_s=%.6fs optimizer_h2d_tensors=%d submit_thread=%s",
        _optimizer_h2d_start_wall_s,
        _optimizer_h2d_load_submit_s,
        len(copy_pairs),
        threading.current_thread().name,
    )


def concord_start_optimizer_h2d(optimizer=None) -> bool:
    """Nonblocking compatibility probe; the preparation worker owns submission."""
    if _optimizer_prepare_error is not None:
        raise RuntimeError(
            "Concord optimizer preparation/H2D submission failed"
        ) from _optimizer_prepare_error
    return _optimizer_prepare_done.is_set() and _optimizer_h2d_started


def concord_wait_optimizer_h2d(optimizer=None) -> bool:
    """Fence a started optimizer H2D load before optimizer state is consumed."""
    global _optimizer_h2d_done_event, _optimizer_h2d_load_submit_s
    global _optimizer_h2d_start_event, _optimizer_h2d_started
    global _optimizer_h2d_start_wall_s, _optimizer_h2d_stream
    global _optimizer_h2d_copy_pairs, _optimizer_h2d_prepare_s, _optimizer_h2d_prepared
    global _optimizer_h2d_prepare_join_s
    if not _optimizer_h2d_started:
        return False
    tail_t0 = time.time()
    if _optimizer_h2d_done_event is not None:
        torch.cuda.current_stream().wait_event(_optimizer_h2d_done_event)
        _optimizer_h2d_done_event.synchronize()
    tail_wait_s = time.time() - tail_t0
    h2d_load_s = 0.0
    if _optimizer_h2d_start_event is not None and _optimizer_h2d_done_event is not None:
        h2d_load_s = _optimizer_h2d_start_event.elapsed_time(_optimizer_h2d_done_event) / 1000.0
    wall_span_s = (
        0.0 if _optimizer_h2d_start_wall_s is None else time.time() - _optimizer_h2d_start_wall_s
    )
    overlap_hidden_s = max(0.0, h2d_load_s - tail_wait_s)
    service = _get_active_concord_recovery_service()
    runtime = service.runtime
    if runtime is not None:
        runtime.optimizer_h2d_load_s += h2d_load_s
        runtime.optimizer_sync_s += tail_wait_s
    _finish_deferred_optimizer_state(runtime, service)
    logger.debug(
        "Concord optimizer overlap completed: optimizer_overlap_wall_span_s=%.6fs "
        "optimizer_h2d_load_s=%.6fs optimizer_h2d_submit_s=%.6fs "
        "optimizer_tail_wait_s=%.6fs optimizer_overlap_hidden_s=%.6fs "
        "optimizer_prepare_join_wait_s=%.6fs",
        wall_span_s,
        h2d_load_s,
        _optimizer_h2d_load_submit_s,
        tail_wait_s,
        overlap_hidden_s,
        _optimizer_h2d_prepare_join_s,
    )
    _optimizer_h2d_copy_pairs = None
    _optimizer_h2d_prepare_s = 0.0
    _optimizer_h2d_prepared = False
    _optimizer_h2d_stream = None
    _optimizer_h2d_start_event = None
    _optimizer_h2d_done_event = None
    _optimizer_h2d_start_wall_s = None
    _optimizer_h2d_load_submit_s = 0.0
    _optimizer_h2d_started = False
    _optimizer_h2d_prepare_join_s = 0.0
    return True


def concord_wait_for_optimizer_state(optimizer=None) -> bool:
    """Fence optimizer preparation and H2D before optimizer state is consumed."""
    global _optimizer_prepare_thread
    global _optimizer_h2d_prepare_join_s
    if _optimizer_prepare_thread is not None:
        join_t0 = time.perf_counter()
        _optimizer_prepare_done.wait()
        _optimizer_prepare_thread.join()
        _optimizer_h2d_prepare_join_s = time.perf_counter() - join_t0
        _optimizer_prepare_thread = None
        if _optimizer_prepare_error is not None:
            raise RuntimeError(
                "Concord optimizer preparation/H2D submission failed"
            ) from _optimizer_prepare_error
    elif _optimizer_prepare_error is not None:
        raise RuntimeError(
            "Concord optimizer preparation/H2D submission failed"
        ) from _optimizer_prepare_error
    if concord_wait_optimizer_h2d(optimizer):
        return True
    if _pending_optimizer_state is None or optimizer is None:
        return False
    service = _get_active_concord_recovery_service()
    runtime = service.runtime
    optimizer_state, prepare_s, cpu_offload, updated = _prepare_deferred_optimizer_state(
        optimizer, runtime, service
    )
    t_load = time.time()
    optimizer.load_state_dict(optimizer_state)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    load_s = time.time() - t_load
    if runtime is not None:
        runtime.optimizer_h2d_load_s += load_s
    _finish_deferred_optimizer_state(runtime, service)
    logger.debug(
        "Concord deferred optimizer restore: cpu_offload=%s cpu_prepare_s=%.4fs "
        "h2d_load_s=%.4fs total_s=%.4fs updated_tensors=%d",
        cpu_offload,
        prepare_s,
        load_s,
        prepare_s + load_s,
        updated,
    )
    _log_concord_async_runtime_timing_once("after_optimizer_state")
    return True


def get_concord_layerwise_runtime_summary() -> Optional[Dict[str, Any]]:
    """Return layerwise runtime statistics when recovery is active."""
    service = _get_active_concord_recovery_service()
    summary = service.summary()
    return None if not summary.get("has_runtime") else summary


def _log_concord_async_runtime_timing_once(context: str) -> None:
    global _concord_async_runtime_timing_reported
    if _concord_async_runtime_timing_reported:
        return
    summary = get_concord_layerwise_runtime_summary()
    runtime = (summary or {}).get("runtime", {}) or {}
    layer_inject_s = float(runtime.get("inject_s", 0.0) or 0.0)
    prefetch_submit_s = float(runtime.get("prefetch_submit_s", 0.0) or 0.0)
    forward_wait_model_s = float(runtime.get("forward_wait_model_s", 0.0) or 0.0)
    optimizer_wait_s = float(runtime.get("optimizer_wait_s", 0.0) or 0.0)
    optimizer_cpu_prepare_s = float(
        runtime.get("optimizer_cpu_prepare_s", runtime.get("optimizer_materialize_s", 0.0)) or 0.0
    )
    optimizer_h2d_load_s = float(
        runtime.get("optimizer_h2d_load_s", runtime.get("optimizer_load_s", 0.0)) or 0.0
    )
    optimizer_sync_s = float(runtime.get("optimizer_sync_s", 0.0) or 0.0)
    optimizer_h2d_s = float(runtime.get("optimizer_h2d_s", 0.0) or 0.0)
    # h2d_s includes measured copy/load work but excludes non-blocking stream waits.
    h2d_s = layer_inject_s + prefetch_submit_s + optimizer_h2d_s
    wait_s = float(runtime.get("wait_s", 0.0) or 0.0)
    materialized_layers = float(runtime.get("materialized_layers", 0.0) or 0.0)
    injected_layers = float(runtime.get("injected_layers", 0.0) or 0.0)
    first_wait_s = float(runtime.get("first_wait_s", 0.0) or 0.0)
    inject_bytes = float(runtime.get("inject_bytes", 0.0) or 0.0)
    inject_direct_tensors = float(runtime.get("inject_direct_tensors", 0.0) or 0.0)
    inject_fallback_tensors = float(runtime.get("inject_fallback_tensors", 0.0) or 0.0)
    inject_pinned_bytes = float(runtime.get("inject_pinned_bytes", 0.0) or 0.0)
    inject_unpinned_bytes = float(runtime.get("inject_unpinned_bytes", 0.0) or 0.0)
    inject_non_cpu_bytes = float(runtime.get("inject_non_cpu_bytes", 0.0) or 0.0)
    inject_contiguous_tensors = float(runtime.get("inject_contiguous_tensors", 0.0) or 0.0)
    inject_noncontiguous_tensors = float(runtime.get("inject_noncontiguous_tensors", 0.0) or 0.0)
    prefetch_submitted_layers = float(runtime.get("prefetch_submitted_layers", 0.0) or 0.0)
    prefetch_submitted_bytes = float(runtime.get("prefetch_submitted_bytes", 0.0) or 0.0)
    prefetch_submitted_tensors = float(runtime.get("prefetch_submitted_tensors", 0.0) or 0.0)
    prefetch_fallback_layers = float(runtime.get("prefetch_fallback_layers", 0.0) or 0.0)
    forward_event_wait_layers = float(runtime.get("forward_event_wait_layers", 0.0) or 0.0)
    local_values = {
        "layer_inject_s": layer_inject_s,
        "prefetch_submit_s": prefetch_submit_s,
        "forward_wait_model_s": forward_wait_model_s,
        "optimizer_wait_s": optimizer_wait_s,
        "optimizer_cpu_prepare_s": optimizer_cpu_prepare_s,
        "optimizer_h2d_load_s": optimizer_h2d_load_s,
        "optimizer_sync_s": optimizer_sync_s,
        "optimizer_h2d_s": optimizer_h2d_s,
        "h2d_s": h2d_s,
        "wait_s": wait_s,
        "materialized_layers": materialized_layers,
        "injected_layers": injected_layers,
        "first_wait_s": first_wait_s,
        "inject_bytes": inject_bytes,
        "inject_direct_tensors": inject_direct_tensors,
        "inject_fallback_tensors": inject_fallback_tensors,
        "inject_pinned_bytes": inject_pinned_bytes,
        "inject_unpinned_bytes": inject_unpinned_bytes,
        "inject_non_cpu_bytes": inject_non_cpu_bytes,
        "inject_contiguous_tensors": inject_contiguous_tensors,
        "inject_noncontiguous_tensors": inject_noncontiguous_tensors,
        "prefetch_submitted_layers": prefetch_submitted_layers,
        "prefetch_submitted_bytes": prefetch_submitted_bytes,
        "prefetch_submitted_tensors": prefetch_submitted_tensors,
        "prefetch_fallback_layers": prefetch_fallback_layers,
        "forward_event_wait_layers": forward_event_wait_layers,
    }
    try:
        from megatron.training import get_args

        inprocess_recovery = bool(getattr(get_args(), "ft_inprocess_recovery_benchmark", False))
    except Exception:
        inprocess_recovery = False
    # In-process recovery reaches the common forward-backward boundary on every rank.
    # Defer its report until then so failed-rank runtime values can be aggregated.
    if inprocess_recovery and context != "after_forward_backward":
        return
    values = _timing_max_dict(local_values)
    rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else 0
    _concord_async_runtime_timing_reported = True
    if rank == 0:
        logger.debug(
            "Concord async runtime timing (%s): layer_inject_s=%.6fs "
            "prefetch_submit_s=%.6fs optimizer_cpu_prepare_s=%.6fs optimizer_h2d_load_s=%.6fs "
            "optimizer_sync_s=%.6fs h2d_s=%.6fs forward_wait_model_s=%.6fs "
            "optimizer_wait_s=%.6fs wait_s=%.6fs first_wait_s=%.6fs "
            "materialized_layers=%d injected_layers=%d inject_bytes=%d "
            "direct_tensors=%d fallback_tensors=%d pinned_bytes=%d "
            "unpinned_bytes=%d non_cpu_bytes=%d contiguous_tensors=%d "
            "noncontiguous_tensors=%d prefetch_submitted_layers=%d "
            "prefetch_submitted_bytes=%d prefetch_submitted_tensors=%d "
            "prefetch_fallback_layers=%d forward_event_wait_layers=%d",
            context,
            values["layer_inject_s"],
            values["prefetch_submit_s"],
            values["optimizer_cpu_prepare_s"],
            values["optimizer_h2d_load_s"],
            values["optimizer_sync_s"],
            values["h2d_s"],
            values["forward_wait_model_s"],
            values["optimizer_wait_s"],
            values["wait_s"],
            values["first_wait_s"],
            int(values["materialized_layers"]),
            int(values["injected_layers"]),
            int(values["inject_bytes"]),
            int(values["inject_direct_tensors"]),
            int(values["inject_fallback_tensors"]),
            int(values["inject_pinned_bytes"]),
            int(values["inject_unpinned_bytes"]),
            int(values["inject_non_cpu_bytes"]),
            int(values["inject_contiguous_tensors"]),
            int(values["inject_noncontiguous_tensors"]),
            int(values["prefetch_submitted_layers"]),
            int(values["prefetch_submitted_bytes"]),
            int(values["prefetch_submitted_tensors"]),
            int(values["prefetch_fallback_layers"]),
            int(values["forward_event_wait_layers"]),
        )


def finalize_concord_recovery_timing() -> None:
    """Resolve deferred CUDA milestones and log one completed recovery cycle."""
    if _concord_first_layer_recovery_start_s is None:
        return
    resolve_concord_first_layer_cuda_events()
    runtime = _get_active_concord_recovery_service().runtime
    if runtime is not None:
        runtime.resolve_model_h2d_timing()
    _log_concord_async_runtime_timing_once("after_forward_backward")


def concord_recovery_safe_point(point: str) -> None:
    """Apply configured recovery wait and teardown ownership at a training safe point."""
    try:
        from megatron.training import get_args

        args = get_args()
    except Exception:
        return
    if not getattr(args, "use_concord", False):
        return
    service = _get_active_concord_recovery_service()
    _concord_recovery_profile(service.role, "safe_point", point=point, state=service.state)
    if service.safe_point_teardown_done:
        return
    mode = getattr(args, "concord_recovery_safe_point", "load")
    async_layerwise = (
        bool(getattr(args, "concord_async_recovery_forward", False)) and service.worker is not None
    )
    if (
        async_layerwise
        and mode != "after_load_checkpoint"
        and point in ("after_load_checkpoint", "train_step_start", "forward_step_start")
    ):
        _concord_recovery_profile(
            service.role,
            "safe_point_deferred_for_layerwise",
            point=point,
            mode=mode,
            state=service.state,
        )
        return
    should_wait = (
        (mode == "after_load_checkpoint" and point == "after_load_checkpoint")
        or (mode == "train_step_start" and point == "train_step_start")
        or (mode == "forward_step_start" and point == "forward_step_start")
        or (mode == "optimizer_step" and point == "before_optimizer_step")
        or (async_layerwise and point == "before_optimizer_step")
    )
    if should_wait:
        service.wait_all(reason=point)
        # The optimizer-step caller owns the pending optimizer load after this check.
        # Timing is logged there so materialize, load, and synchronization are included.
        if not (point == "before_optimizer_step" and _pending_optimizer_state is not None):
            _log_concord_async_runtime_timing_once(point)
        if (
            not _concord_recovery_async_parity_enabled()
            and _pending_recovery_parity_repair is None
            and _pending_optimizer_state is None
        ):
            _flush_recovery_async_parity(point, service.role)
            _teardown_concord_native_after_load()
            service.safe_point_teardown_done = True
            service.state = service.TORN_DOWN
        else:
            service.state = service.DONE


def concord_log_layerwise_runtime_summary(context: str) -> None:
    """Log layerwise recovery statistics when debugging is enabled."""
    summary = get_concord_layerwise_runtime_summary()
    if summary is not None and _concord_debug_enabled():
        logger.debug("Concord layerwise runtime summary (%s): %s", context, summary)


def _group_by_layer(
    decomposed,
    distribute_common: bool = False,
    debug: bool = False,
    optimizer_layer_map: Optional[Dict[str, int]] = None,
    optimizer_model_key_map: Optional[Dict[str, str]] = None,
) -> List[_LayerGroup]:
    """Split decomposed state_dict into per-layer groups based on FQN key."""
    groups: Dict[int, _LayerGroup] = {}
    moved_model_common_tensors = 0
    moved_model_common_bytes = 0
    for info, tensor in zip(decomposed.tensor_infos, decomposed.tensor_data):
        ownership = _classify_concord_tensor(info.key, optimizer_layer_map)
        lidx = ownership.layer_idx
        if lidx not in groups:
            groups[lidx] = _LayerGroup(layer_idx=lidx, tensor_infos=[], tensor_data=[])
        g = groups[lidx]
        g.tensor_infos.append(info)
        g.tensor_data.append(tensor)
        g.total_bytes += info.size_bytes

    if distribute_common and -1 in groups and len(groups) > 1:
        common = groups.pop(-1)
        others = [g for g in groups.values() if g.layer_idx >= 0]
        moved_infos = []
        moved_data = []
        kept_infos = []
        kept_data = []
        common_model_targets: Dict[str, _LayerGroup] = {}
        moved_optimizer_common_tensors = 0
        moved_optimizer_common_bytes = 0

        if others:
            common_model_idx = 0
            for info, tensor in zip(common.tensor_infos, common.tensor_data):
                ownership = _classify_concord_tensor(info.key, optimizer_layer_map)
                if ownership.kind == "model_common":
                    target = others[common_model_idx % len(others)]
                    common_model_idx += 1
                    target.tensor_infos.append(info)
                    target.tensor_data.append(tensor)
                    target.total_bytes += info.size_bytes
                    common_model_targets[info.key] = target
                    if target.distributed_common_keys is None:
                        target.distributed_common_keys = set()
                    target.distributed_common_keys.add(info.key)
                    moved_infos.append(info)
                    moved_data.append(tensor)
                else:
                    kept_infos.append(info)
                    kept_data.append(tensor)
        else:
            kept_infos = list(common.tensor_infos)
            kept_data = list(common.tensor_data)

        if common_model_targets:
            if not optimizer_model_key_map:
                logger.warning(
                    "Concord distribute_common: optimizer_model_key_map is empty; "
                    "optimizer-common tensors will remain in layer_common"
                )
            others_by_layer = {group.layer_idx: group for group in others}
            next_kept_infos = []
            next_kept_data = []
            for info, tensor in zip(kept_infos, kept_data):
                model_key = (
                    optimizer_model_key_map.get(info.key) if optimizer_model_key_map else None
                )
                target = _resolve_optimizer_distribute_target(
                    model_key, common_model_targets, others_by_layer
                )
                if target is not None:
                    target.tensor_infos.append(info)
                    target.tensor_data.append(tensor)
                    target.total_bytes += info.size_bytes
                    if target.distributed_common_keys is None:
                        target.distributed_common_keys = set()
                    target.distributed_common_keys.add(info.key)
                    moved_optimizer_common_tensors += 1
                    moved_optimizer_common_bytes += int(getattr(info, "size_bytes", 0))
                else:
                    next_kept_infos.append(info)
                    next_kept_data.append(tensor)
            kept_infos = next_kept_infos
            kept_data = next_kept_data

        moved_model_common_tensors = len(moved_infos)
        moved_model_common_bytes = sum(getattr(info, "size_bytes", 0) for info in moved_infos)
        kept_bytes = sum(getattr(info, "size_bytes", 0) for info in kept_infos)
        if kept_infos:
            common.tensor_infos = kept_infos
            common.tensor_data = kept_data
            common.total_bytes = kept_bytes
            groups[-1] = common
        if debug:
            mapped_optimizer = sum(
                1
                for group in groups.values()
                if group.layer_idx >= 0
                for info in group.tensor_infos
                if _classify_concord_tensor(info.key, optimizer_layer_map).kind == "optimizer_layer"
            )
            moved_bytes = sum(getattr(info, "size_bytes", 0) for info in moved_infos)
            logger.info(
                "Concord: semantic common distribution moved model_common=%d "
                "tensors (%d bytes), moved optimizer_common=%d tensors (%d bytes), "
                "grouped optimizer_layer=%d, kept common=%d tensors (%d bytes)",
                len(moved_infos),
                moved_bytes,
                moved_optimizer_common_tensors,
                moved_optimizer_common_bytes,
                mapped_optimizer,
                len(kept_infos),
                kept_bytes,
            )
        elif distribute_common and kept_bytes > 1_000_000:
            logger.warning(
                "Concord distribute_common: kept layer_common=%.1fMB (%d tensors) "
                "after moving model_common=%d optimizer_common=%d; "
                "optimizer_model_key_map entries=%d",
                kept_bytes / 1e6,
                len(kept_infos),
                moved_model_common_tensors,
                moved_optimizer_common_tensors,
                len(optimizer_model_key_map or {}),
            )

    # Assign an independent aligned layout after all common tensors have moved.
    for group in groups.values():
        group.total_bytes = assign_tensor_offsets(group.tensor_infos)

    # Sort: non-layer (-1) first, then by layer index
    result = sorted(groups.values(), key=lambda g: (0 if g.layer_idx < 0 else 1, g.layer_idx))
    ownership_counts: Dict[str, int] = {}
    ownership_bytes: Dict[str, int] = {}
    optimizer_layer_keys: List[str] = []
    optimizer_common_keys: List[str] = []
    for group in result:
        for info in group.tensor_infos:
            ownership = _classify_concord_tensor(info.key, optimizer_layer_map)
            ownership_counts[ownership.kind] = ownership_counts.get(ownership.kind, 0) + 1
            ownership_bytes[ownership.kind] = ownership_bytes.get(ownership.kind, 0) + int(
                getattr(info, "size_bytes", 0)
            )
            if ownership.kind == "optimizer_layer":
                optimizer_layer_keys.append(info.key)
            elif ownership.kind == "optimizer_common":
                optimizer_common_keys.append(info.key)
    layer_sizes = [
        (
            "layer_common" if group.layer_idx < 0 else f"layer_{group.layer_idx}",
            len(group.tensor_infos),
            group.total_bytes,
        )
        for group in result
    ]
    if debug:
        logger.info(
            "Concord save grouping: distribute_common=%s moved_model_common=%d tensors "
            "(%.1fMB) groups=%s ownership_counts=%s ownership_mb=%s",
            distribute_common,
            moved_model_common_tensors,
            moved_model_common_bytes / 1e6,
            [(name, count, round(nbytes / 1e6, 1)) for name, count, nbytes in layer_sizes],
            ownership_counts,
            {kind: round(nbytes / 1e6, 1) for kind, nbytes in ownership_bytes.items()},
        )
        if optimizer_layer_keys or optimizer_common_keys:
            logger.info(
                "Concord save optimizer key summary: layer=%s common=%s",
                _summarize_optimizer_keys(optimizer_layer_keys),
                _summarize_optimizer_keys(optimizer_common_keys),
            )
    return result


def _synchronize_layer_groups(layer_groups: List[_LayerGroup], process_group=None) -> List[_LayerGroup]:
    """Ensure all ranks in an Concord group iterate the same layer indexes."""
    if not torch.distributed.is_initialized():
        return layer_groups

    manager = ConcordManager()
    group_members = manager.group_member_ranks
    if not group_members:
        return layer_groups

    rank = torch.distributed.get_rank()
    local_layer_idxs = [group.layer_idx for group in layer_groups]
    all_layer_idxs: List[Optional[List[int]]] = [None] * torch.distributed.get_world_size()
    torch.distributed.all_gather_object(all_layer_idxs, local_layer_idxs, group=process_group)

    union_layer_idxs: Set[int] = set(local_layer_idxs)
    for member_rank in group_members:
        member_layer_idxs = all_layer_idxs[member_rank]
        if member_layer_idxs:
            union_layer_idxs.update(int(layer_idx) for layer_idx in member_layer_idxs)

    groups_by_layer = {group.layer_idx: group for group in layer_groups}
    added_empty = 0
    for layer_idx in union_layer_idxs:
        if layer_idx not in groups_by_layer:
            groups_by_layer[layer_idx] = _LayerGroup(
                layer_idx=layer_idx, tensor_infos=[], tensor_data=[], total_bytes=0
            )
            added_empty += 1

    result = sorted(
        groups_by_layer.values(),
        key=lambda group: (0 if group.layer_idx < 0 else 1, group.layer_idx),
    )
    if added_empty and _concord_debug_enabled():
        logger.info(
            "Concord save grouping: rank=%d added %d empty layer groups for "
            "group-synchronized layer order: %s",
            rank,
            added_empty,
            [group.layer_idx for group in result],
        )
    return result


def _exchange_concord_group_metadata(
    tensor_infos: List[Any],
    layer_order: List[str],
    layer_metadata: Dict[str, Dict[str, Any]],
    optimizer_layer_map: Optional[Dict[str, int]] = None,
    process_group=None,
) -> Tuple[
    Dict[int, List[Any]],
    Dict[int, List[str]],
    Dict[int, Dict[str, Dict[str, Any]]],
    Dict[int, Dict[str, int]],
]:
    """All-gather per-rank tensor + per-layer metadata (keys are global ranks)."""
    local_pkg = {
        "tensor_infos": tensor_infos,
        "layer_order": layer_order,
        "layer_metadata": layer_metadata,
        "optimizer_layer_map": optimizer_layer_map or {},
    }
    if torch.distributed.is_initialized() and torch.distributed.get_world_size() > 1:
        gathered: List[Any] = [None] * torch.distributed.get_world_size()
        torch.distributed.all_gather_object(gathered, local_pkg, group=process_group)
    else:
        gathered = [local_pkg]

    all_tensor_infos: Dict[int, List[Any]] = {}
    all_layer_order: Dict[int, List[str]] = {}
    all_layer_metadata: Dict[int, Dict[str, Dict[str, Any]]] = {}
    all_optimizer_layer_maps: Dict[int, Dict[str, int]] = {}
    for r, pkg in enumerate(gathered):
        if pkg is None:
            continue
        all_tensor_infos[r] = pkg.get("tensor_infos", [])
        all_layer_order[r] = pkg.get("layer_order", [])
        all_layer_metadata[r] = pkg.get("layer_metadata", {})
        all_optimizer_layer_maps[r] = pkg.get("optimizer_layer_map", {})
    return all_tensor_infos, all_layer_order, all_layer_metadata, all_optimizer_layer_maps


def _checkpoint_dir_from_path(checkpoint_name: str) -> Path:
    checkpoint_path = Path(checkpoint_name)
    return checkpoint_path if checkpoint_path.suffix == "" else checkpoint_path.parent


def _path_from_gathered_entry(entry: Any, context: str) -> Optional[Path]:
    """Convert an all_gather_object entry into a Path."""
    if entry is None:
        return None
    if isinstance(entry, Path):
        return entry
    if isinstance(entry, str):
        return Path(entry)
    raise TypeError(f"Concord: expected path string in {context}, got {type(entry).__name__}")


def _gather_all_concord_dirs(checkpoint_dir: Path, world_size: int) -> List[Optional[Path]]:
    """All-gather each rank's checkpoint directory path."""
    my_dir = str(checkpoint_dir)
    if world_size > 1 and torch.distributed.is_initialized():
        gathered: List[Any] = [None] * world_size
        torch.distributed.all_gather_object(gathered, my_dir)
        return [_path_from_gathered_entry(p, "concord dir gather") for p in gathered]
    return [Path(my_dir)]


def _prepare_layer_source_addresses(
    manager,
    layer_buf: torch.Tensor,
    layer_mirror: torch.Tensor,
    layer_tensor_size: int,
    n: int,
    num_stripes: int,
    block_size: int,
    my_node: int,
    layer_name: str,
    layer_idx: int,
    _dbg: bool = False,
) -> _LayerEncodeSubmitState:
    """Compute GDR source/mirror pointers into the layer buffer (no scatter copy)."""
    stripe_plans = manager.stripe_plans
    layer_base = int(layer_buf.data_ptr())
    mirror_base = int(layer_mirror.data_ptr())

    data_addrs = [0] * num_stripes
    mirror_addrs = [0] * num_stripes
    actual_sizes = [0] * num_stripes
    src_block_per_node: Dict[int, int] = {node: 0 for node in range(1, n + 1)}
    n_filled_blocks = (layer_tensor_size + block_size - 1) // block_size if block_size > 0 else 0
    n_filled_blocks = min(n_filled_blocks, (n - 1) * int(manager.concord_k))

    for stripe_id in range(num_stripes):
        plan = stripe_plans[stripe_id]
        if plan.role == StripeRole.SOURCE:
            blk_idx = src_block_per_node[my_node]
            src_block_per_node[my_node] += 1
            if blk_idx < n_filled_blocks:
                src_offset = blk_idx * block_size
                data_addrs[stripe_id] = layer_base + src_offset
                mirror_addrs[stripe_id] = mirror_base + src_offset
                actual_sizes[stripe_id] = block_size
            # else: stays 0 → submit and disk write will skip

    if _dbg:
        logger.info(
            "[CONCORD-DEBUG] %s source address setup: layer_bytes=%d block_size=%d "
            "source_stripes=%d",
            layer_name,
            layer_tensor_size,
            block_size,
            sum(1 for s in actual_sizes if s > 0),
        )

    return _LayerEncodeSubmitState(
        layer_name=layer_name,
        layer_idx=layer_idx,
        block_size=block_size,
        layer_tensor_size=layer_tensor_size,
        actual_sizes=actual_sizes,
        data_addrs=data_addrs,
        mirror_addrs=mirror_addrs,
        layer_buf_base=layer_base,
        n_filled_blocks=n_filled_blocks,
    )


def _source_blk_idx_for_stripe(stripe_plans, stripe_id: int) -> int:
    """Block index within this rank's SOURCE stripes (matches prep/save order)."""
    if stripe_plans[stripe_id].role != StripeRole.SOURCE:
        return -1
    blk_idx = 0
    for sid in range(stripe_id):
        if stripe_plans[sid].role == StripeRole.SOURCE:
            blk_idx += 1
    return blk_idx


def _source_blk_idx_for_node_stripe(stripe_plans, stripe_id: int, node_id: int) -> int:
    """Block index for node_id within its SOURCE stripes up to stripe_id."""
    if stripe_id >= len(stripe_plans):
        return -1
    plan = stripe_plans[stripe_id]
    if node_id not in plan.source_node_ids:
        return -1
    blk_idx = 0
    for sid in range(stripe_id):
        if node_id in stripe_plans[sid].source_node_ids:
            blk_idx += 1
    return blk_idx


def _n_filled_blocks_for_layer(total_bytes: int, block_size: int, n_source: int) -> int:
    if total_bytes <= 0 or block_size <= 0:
        return 0
    return min((int(total_bytes) + int(block_size) - 1) // int(block_size), n_source)


def _build_layer_exchange_plan(
    manager, layer_idx: int
) -> Tuple[Dict[int, List[Tuple[int, int]]], Dict[int, List[Tuple[int, int]]], List[int]]:
    """Return packed send/recv block plans and local encoder stripes."""
    my_node = int(manager.rank_in_group) + 1
    send_blocks: Dict[int, List[Tuple[int, int]]] = {}
    recv_blocks: Dict[int, List[Tuple[int, int]]] = {}
    encoder_sids: List[int] = []
    src_block_per_node: Dict[int, int] = {node: 0 for node in range(1, manager.concord_n + 1)}
    for sid, plan in enumerate(manager.stripe_plans):
        block_indices = {
            src_node: src_block_per_node.get(src_node, 0) for src_node in plan.source_node_ids
        }
        if my_node in plan.source_node_ids and plan.encoder_node_id != my_node:
            blk_idx = block_indices[my_node]
            if blk_idx < manager.get_n_filled_for_node(layer_idx, my_node):
                send_blocks.setdefault(plan.encoder_node_id, []).append((sid, blk_idx))
        if plan.role == StripeRole.ENCODER:
            encoder_sids.append(sid)
            for src_node in plan.source_node_ids:
                if src_node == my_node:
                    continue
                blk_idx = block_indices[src_node]
                if blk_idx < manager.get_n_filled_for_node(layer_idx, src_node):
                    recv_blocks.setdefault(src_node, []).append((sid, blk_idx))
        for src_node in plan.source_node_ids:
            src_block_per_node[src_node] = src_block_per_node.get(src_node, 0) + 1
    return send_blocks, recv_blocks, encoder_sids


def _prepare_layer_exchange_network(
    manager,
    native,
    prepared: Dict[str, Any],
    n: int,
    pack_stream,
    effective_max_send_sge: int,
    use_gdr: bool,
    exchange_chunk_bytes: int,
    layer_exchange_lanes: int,
) -> Dict[str, Any]:
    """Stage one canonical layer mirror and build deterministic RDMA tasks."""
    result = prepared["result"]
    manager.ensure_layer_exchange_buffers(native, int(result.layer_idx))
    layer_bufs = prepared["layer_bufs"]
    layer_idx = int(result.layer_idx)
    block_size = int(result.block_size)
    my_node = int(manager.rank_in_group) + 1
    send_blocks, recv_blocks, encoder_sids = _build_layer_exchange_plan(manager, layer_idx)
    frontier_remote_deps: Dict[int, int] = {}
    frontier_block_per_node: Dict[int, int] = {node: 0 for node in range(1, manager.concord_n + 1)}
    for sid, plan in enumerate(manager.stripe_plans):
        remote_deps = 0
        for src_node in plan.source_node_ids:
            blk_idx = frontier_block_per_node[src_node]
            if src_node != plan.encoder_node_id and blk_idx < manager.get_n_filled_for_node(
                layer_idx, src_node
            ):
                remote_deps += 1
            frontier_block_per_node[src_node] = blk_idx + 1
        frontier_remote_deps[sid] = remote_deps
    lane_base = (int(prepared["batch_id"]) - 1) % layer_exchange_lanes
    chunk_size = block_size if exchange_chunk_bytes == 0 else min(exchange_chunk_bytes, block_size)
    chunks = [
        (chunk_idx, offset, min(chunk_size, block_size - offset))
        for chunk_idx, offset in enumerate(range(0, block_size, chunk_size))
    ]
    if not chunks and block_size > 0:
        raise RuntimeError("Concord layer exchange produced no chunks")
    chunks_per_block = len(chunks)

    def _task_id(sid: int, chunk_idx: int) -> int:
        batch_id = int(prepared["batch_id"])
        if batch_id >= (1 << 12) or sid >= (1 << 10) or chunk_idx >= (1 << 10):
            raise RuntimeError(
                "Concord layer exchange task id fields exceed deterministic tag layout"
            )
        return (batch_id << 20) | (int(sid) << 10) | int(chunk_idx)

    payload_bytes = int(result.n_filled_blocks) * block_size
    layer_gpu = layer_bufs.layer_buf_gpu
    layer_mirror_cpu = layer_bufs.layer_mirror_cpu
    if payload_bytes > int(layer_gpu.numel()) or payload_bytes > int(layer_mirror_cpu.numel()):
        raise RuntimeError(
            f"Concord layer exchange: canonical mirror too small for layer {layer_idx}"
        )

    stage_pack_t0 = time.time()
    d2h_chunk_events: Dict[Tuple[int, int], torch.cuda.Event] = {}
    with torch.cuda.stream(pack_stream):
        d2h_start_event = torch.cuda.Event(enable_timing=True)
        d2h_end_event = torch.cuda.Event(enable_timing=True)
        d2h_start_event.record(pack_stream)
        for block_idx in range(int(result.n_filled_blocks)):
            for chunk_idx, chunk_offset, chunk_length in chunks:
                start = block_idx * block_size + chunk_offset
                end = start + chunk_length
                layer_mirror_cpu[start:end].copy_(layer_gpu[start:end], non_blocking=True)
                chunk_event = torch.cuda.Event()
                chunk_event.record(pack_stream)
                d2h_chunk_events[(block_idx, chunk_idx)] = chunk_event
        d2h_end_event.record(pack_stream)
    stage_pack_s = time.time() - stage_pack_t0

    recv_offsets: Dict[int, Dict[int, int]] = {}
    for src_node, blocks in recv_blocks.items():
        recv_buf = layer_bufs.remote_layer_bufs.get(src_node)
        if recv_buf is None:
            raise RuntimeError(f"Concord layer exchange: missing recv buffer for node {src_node}")
        required_bytes = len(blocks) * block_size
        if int(recv_buf.numel()) < required_bytes:
            raise RuntimeError(f"Concord layer exchange: recv buffer too small for node {src_node}")
        recv_offsets[src_node] = {
            sid: slot * block_size for slot, (sid, _blk_idx) in enumerate(blocks)
        }

    send_tasks: List[Dict[str, Any]] = []
    recv_tasks: List[Dict[str, Any]] = []
    if exchange_chunk_bytes == 0:
        send_seg = max(1, int(os.environ.get("CONCORD_LAYER_EXCHANGE_SEG", "1")))

        def _iter_direct_segments(block_count: int):
            required_segments = (block_count + effective_max_send_sge - 1) // effective_max_send_sge
            nseg = min(block_count, max(send_seg, required_segments))
            base, rem = divmod(block_count, nseg)
            start = 0
            for seg_idx in range(nseg):
                take = base + (1 if seg_idx < rem else 0)
                yield seg_idx, start, take
                start += take

        for src_node, blocks in sorted(recv_blocks.items()):
            recv_buf = layer_bufs.remote_layer_bufs[src_node]
            for seg_idx, start, take in _iter_direct_segments(len(blocks)):
                segment_blocks = list(blocks[start : start + take])
                recv_tasks.append(
                    {
                        "peer_node": src_node,
                        "peer_rig": src_node - 1,
                        "addr": int(recv_buf.data_ptr()) + start * block_size,
                        "size": take * block_size,
                        "batch_id": int(prepared["batch_id"]) * 1000003
                        + src_node * 1009
                        + my_node
                        + seg_idx * 104729,
                        "lane_id": (lane_base + seg_idx) % layer_exchange_lanes,
                        "ready_keys": [(int(sid), 0) for sid, _ in segment_blocks],
                    }
                )
        for dst_node, blocks in sorted(send_blocks.items()):
            for seg_idx, start, take in _iter_direct_segments(len(blocks)):
                task_blocks = blocks[start : start + take]
                send_tasks.append(
                    {
                        "peer_node": dst_node,
                        "peer_rig": dst_node - 1,
                        "source_base": int(
                            layer_gpu.data_ptr() if use_gdr else layer_mirror_cpu.data_ptr()
                        ),
                        "send_from_gpu": bool(use_gdr),
                        "block_indices": [int(blk_idx) for _sid, blk_idx in task_blocks],
                        "block_size": block_size,
                        "size": take * block_size,
                        "batch_id": int(prepared["batch_id"]) * 1000003
                        + my_node * 1009
                        + dst_node
                        + seg_idx * 104729,
                        "lane_id": (lane_base + seg_idx) % layer_exchange_lanes,
                    }
                )
    else:
        for src_node, blocks in sorted(recv_blocks.items()):
            recv_buf = layer_bufs.remote_layer_bufs[src_node]
            for sid, _blk_idx in blocks:
                block_offset = recv_offsets[src_node][sid]
                for chunk_idx, chunk_offset, chunk_length in chunks:
                    recv_tasks.append(
                        {
                            "peer_node": src_node,
                            "peer_rig": src_node - 1,
                            "addr": int(recv_buf.data_ptr()) + block_offset + chunk_offset,
                            "size": chunk_length,
                            "batch_id": _task_id(sid, chunk_idx),
                            "lane_id": (lane_base + sid + chunk_idx) % layer_exchange_lanes,
                            "sid": int(sid),
                            "chunk_idx": int(chunk_idx),
                            "layer_batch_id": int(prepared["batch_id"]),
                            "critical_remote_deps": int(frontier_remote_deps[sid]),
                            "ready_keys": [(int(sid), int(chunk_idx))],
                        }
                    )
        source_base = int(layer_gpu.data_ptr() if use_gdr else layer_mirror_cpu.data_ptr())
        for dst_node, blocks in sorted(send_blocks.items()):
            for sid, blk_idx in blocks:
                for chunk_idx, chunk_offset, chunk_length in chunks:
                    send_tasks.append(
                        {
                            "peer_node": dst_node,
                            "peer_rig": dst_node - 1,
                            "addr": source_base + blk_idx * block_size + chunk_offset,
                            "send_from_gpu": bool(use_gdr),
                            "ready_chunk": (int(blk_idx), int(chunk_idx)),
                            "size": chunk_length,
                            "batch_id": _task_id(sid, chunk_idx),
                            "lane_id": (lane_base + sid + chunk_idx) % layer_exchange_lanes,
                            "sid": int(sid),
                            "chunk_idx": int(chunk_idx),
                            "layer_batch_id": int(prepared["batch_id"]),
                            "critical_remote_deps": int(frontier_remote_deps[sid]),
                        }
                    )

    task_ids = [
        (task["peer_node"], task["lane_id"], task["batch_id"]) for task in send_tasks + recv_tasks
    ]
    if len(task_ids) != len(set(task_ids)):
        raise RuntimeError("Concord layer exchange generated duplicate task ids")
    recv_ranges = sorted((task["addr"], task["addr"] + task["size"]) for task in recv_tasks)
    if any(left[1] > right[0] for left, right in zip(recv_ranges, recv_ranges[1:])):
        raise RuntimeError("Concord layer exchange generated overlapping receive ranges")
    for sid in set(
        ctx_sid
        for blocks in list(send_blocks.values()) + list(recv_blocks.values())
        for ctx_sid, _ in blocks
    ):
        covered = [(offset, offset + length) for _idx, offset, length in chunks]
        if (
            covered[0][0] != 0
            or covered[-1][1] != block_size
            or any(left[1] != right[0] for left, right in zip(covered, covered[1:]))
        ):
            raise RuntimeError(
                f"Concord layer exchange chunk coverage is incomplete for stripe {sid}"
            )

    remaining = len(send_tasks) + len(recv_tasks)
    done_event = threading.Event()
    if remaining == 0:
        done_event.set()
    ctx = {
        "prepared": prepared,
        "send_blocks": send_blocks,
        "recv_blocks": recv_blocks,
        "encoder_sids": encoder_sids,
        "recv_offsets": recv_offsets,
        "send_tasks": send_tasks,
        "recv_tasks": recv_tasks,
        "remaining": remaining,
        "remaining_lock": threading.Lock(),
        "done_event": done_event,
        "errors": [],
        "start_time": time.time(),
        "d2h_start_event": d2h_start_event,
        "d2h_end_event": d2h_end_event,
        "d2h_chunk_events": d2h_chunk_events,
        "send_source_tensor": layer_gpu if use_gdr else layer_mirror_cpu,
        "remote_source_tensors": list(layer_bufs.remote_layer_bufs.values()),
        "gdr_enabled": bool(use_gdr),
        "exchange_chunk_bytes": exchange_chunk_bytes,
        "chunks": chunks,
        "chunks_per_block": chunks_per_block,
        "stage_pack_s": stage_pack_s,
        "stage_pack_bytes": payload_bytes,
        "stage_pack_blocks": int(result.n_filled_blocks),
        "mirror_ready_lock": threading.Lock(),
        "mirror_ready_wait_sum_s": 0.0,
        "mirror_ready_wait_max_s": 0.0,
    }
    encode_specs = _build_layer_exchange_encode_specs(manager, ctx, n)
    ready_queue: queue.Queue = queue.Queue()
    ready_pending_remote = {key: set(spec["remote_deps"]) for key, spec in encode_specs.items()}
    ready_queued_keys: Set[Tuple[int, int]] = set()
    for key, pending in ready_pending_remote.items():
        if not pending:
            ready_queue.put(key)
            ready_queued_keys.add(key)
    ctx.update(
        {
            "encode_specs": encode_specs,
            "ready_queue": ready_queue,
            "ready_lock": threading.Lock(),
            "ready_pending_remote": ready_pending_remote,
            "ready_queued_keys": ready_queued_keys,
            "encoded_keys": set(),
            "encode_done_event": threading.Event(),
            "ready_encode_batches": 0,
            "ready_first_s": 0.0,
            "ready_last_s": 0.0,
            "stream_encode_active_s": 0.0,
        }
    )
    return ctx


def _build_layer_exchange_encode_specs(
    manager, ctx: Dict[str, Any], n: int
) -> Dict[Tuple[int, int], Dict[str, Any]]:
    """Build per-stripe, per-chunk encode inputs and remote dependencies."""
    prepared = ctx["prepared"]
    result = prepared["result"]
    state = prepared["state"]
    layer_bufs = prepared["layer_bufs"]
    layer_idx = int(result.layer_idx)
    block_size = int(result.block_size)
    my_node = int(manager.rank_in_group) + 1
    encoder_sids = set(ctx["encoder_sids"])
    recv_offsets = ctx["recv_offsets"]
    specs: Dict[Tuple[int, int], Dict[str, Any]] = {}
    src_block_per_node: Dict[int, int] = {node: 0 for node in range(1, n + 1)}
    for sid, plan in enumerate(manager.stripe_plans):
        source_block_indices = [src_block_per_node.get(node, 0) for node in plan.source_node_ids]
        for src_node in plan.source_node_ids:
            src_block_per_node[src_node] = src_block_per_node.get(src_node, 0) + 1
        if sid not in encoder_sids:
            continue
        parity_bufs = [buffers[sid] for buffers in layer_bufs.parity_bufs]
        if any(buffer is None for buffer in parity_bufs):
            continue
        for chunk_idx, chunk_offset, chunk_length in ctx["chunks"]:
            data_addrs: List[int] = []
            remote_deps: Set[int] = set()
            for src_node, blk_idx in zip(plan.source_node_ids, source_block_indices):
                nf = manager.get_n_filled_for_node(layer_idx, src_node)
                if blk_idx >= nf:
                    data_addrs.append(int(layer_bufs.zero_block.data_ptr()) + chunk_offset)
                elif src_node == my_node:
                    data_addrs.append(state.layer_buf_base + blk_idx * block_size + chunk_offset)
                else:
                    remote_buf = layer_bufs.remote_layer_bufs.get(src_node)
                    off = recv_offsets.get(src_node, {}).get(sid)
                    if remote_buf is None or off is None:
                        raise RuntimeError(
                            "Concord layer exchange: missing packed data for "
                            f"node {src_node} stripe {sid}"
                        )
                    data_addrs.append(int(remote_buf.data_ptr()) + off + chunk_offset)
                    remote_deps.add(int(src_node))
            specs[(sid, chunk_idx)] = {
                "data_addrs": data_addrs,
                "parity_addrs": [int(buffer.data_ptr()) + chunk_offset for buffer in parity_bufs],
                "remote_deps": remote_deps,
                "chunk_length": chunk_length,
            }
    return specs


def _encode_layer_exchange_batch(native, jobs: List[Tuple[Dict[str, Any], int, int]]) -> None:
    """Encode ready stripe chunks from multiple layers in one native dispatch."""
    if not jobs:
        return
    stripe_ids: List[int] = []
    data_addrs: List[int] = []
    parity_addrs: List[int] = []
    chunk_lengths: List[int] = []
    for ctx, sid, chunk_idx in jobs:
        spec = ctx["encode_specs"][(int(sid), int(chunk_idx))]
        stripe_ids.append(int(sid))
        data_addrs.extend(int(addr) for addr in spec["data_addrs"])
        parity_addrs.extend(int(addr) for addr in spec["parity_addrs"])
        chunk_lengths.append(int(spec["chunk_length"]))
    native.encode_layer_stripes_generic_batch(stripe_ids, data_addrs, parity_addrs, chunk_lengths)


def _parity_shard_suffix(parity_index: int) -> str:
    return f"_p{int(parity_index)}"


def _write_concord_shard(
    output_dir: str,
    layer_name: str,
    rank: int,
    stripe_id: int,
    role: int,
    parity_index: int,
    block_size: int,
    buffer: torch.Tensor,
    size: Optional[int] = None,
) -> None:
    """Write one self-describing CNBK shard."""
    ncopy = int(block_size if size is None else size)
    data = buffer[:ncopy]
    if data.device.type != "cpu":
        data = data.cpu()
    stripe_dir = Path(output_dir) / layer_name / f"stripe_{stripe_id}"
    stripe_dir.mkdir(parents=True, exist_ok=True)
    suffix = "" if parity_index < 0 else _parity_shard_suffix(parity_index)
    path = stripe_dir / f"concord_shard_rank{rank}{suffix}.pt"
    header_parity_index = 0xFFFFFFFF if parity_index < 0 else int(parity_index)
    header = struct.pack(
        "<4sIIIQQ", b"CNBK", int(stripe_id), int(role), header_parity_index, ncopy, int(block_size)
    )
    with open(path, "wb") as file:
        file.write(header)
        if ncopy > 0:
            file.write(memoryview(data.contiguous().numpy()))


def _save_concord_stripe_files(
    manager,
    output_dir: str,
    rank: int,
    num_stripes: int,
    encode_results: List[_LayerEncodeResult],
    include_encoder_parity0: bool = True,
    include_source: bool = True,
) -> None:
    """Write local SOURCE shards and encoder-owned parity index zero."""
    import concurrent.futures

    jobs: List[Tuple[Any, ...]] = []
    stripe_plans = manager.stripe_plans
    for result in encode_results:
        layer_bufs = manager.get_layer_stripe_bufs(result.layer_idx)
        block_size = result.block_size
        for sid in range(num_stripes):
            plan = stripe_plans[sid]
            if plan.role == StripeRole.SOURCE and include_source:
                block_index = _source_blk_idx_for_stripe(stripe_plans, sid)
                if block_index < 0 or block_index >= result.n_filled_blocks:
                    continue
                source = layer_bufs.layer_mirror_cpu[
                    block_index * block_size : (block_index + 1) * block_size
                ]
                jobs.append(
                    (
                        output_dir,
                        result.layer_name,
                        rank,
                        sid,
                        int(StripeRole.SOURCE),
                        -1,
                        block_size,
                        source,
                    )
                )
            elif plan.role == StripeRole.ENCODER and include_encoder_parity0:
                parity0 = layer_bufs.parity_bufs[0][sid]
                if parity0 is not None:
                    jobs.append(
                        (
                            output_dir,
                            result.layer_name,
                            rank,
                            sid,
                            int(StripeRole.ENCODER),
                            0,
                            block_size,
                            parity0,
                        )
                    )
    if not jobs:
        return
    with concurrent.futures.ThreadPoolExecutor(max_workers=min(len(jobs), 8)) as executor:
        futures = [executor.submit(_write_concord_shard, *job) for job in jobs]
        for future in futures:
            future.result()


def wait_for_concord_parity_flush() -> None:
    """Drain Concord save-side parity work before in-process recovery."""
    from .legacy_async_save import get_legacy_async_save_manager
    get_legacy_async_save_manager("Concord").maybe_finalize(blocking=True)
    _wait_previous_async_writers(debug=_concord_debug_enabled())
    native = ConcordManager().get_native()
    if native is not None and hasattr(native, "wait_parity_flush"):
        native.wait_parity_flush()


def _write_concord_aggregate_parity_files(
    output_dir: str, rank: int, segments: List[Dict[str, Any]]
) -> None:
    """Write received aggregate parity slices using the existing CNBK layout."""
    import concurrent.futures

    def _write(segment: Dict[str, Any]) -> None:
        stripe_dir = Path(output_dir) / segment["layer_name"] / f"stripe_{segment['sid']}"
        stripe_dir.mkdir(parents=True, exist_ok=True)
        parity_index = int(segment["parity_index"])
        path = stripe_dir / (f"concord_shard_rank{rank}{_parity_shard_suffix(parity_index)}.pt")
        size = int(segment["size"])
        block_size = int(segment["block_size"])
        header = struct.pack(
            "<4sIIIQQ",
            b"CNBK",
            int(segment["sid"]),
            int(StripeRole.PARITY_TARGET),
            parity_index,
            size,
            block_size,
        )
        data = segment["buffer"][:size]
        with open(path, "wb") as file:
            file.write(header)
            if size > 0:
                file.write(memoryview(data.numpy()))

    if not segments:
        return
    with concurrent.futures.ThreadPoolExecutor(max_workers=min(8, len(segments))) as executor:
        futures = [executor.submit(_write, segment) for segment in segments]
        for future in futures:
            future.result()


def _wait_aggregate_parity_context(context: Dict[str, Any]) -> float:
    """Wait once for aggregate parity while retaining all registered buffers."""
    if context.get("native_completed", False):
        return float(context["timings"].get("wait_s", 0.0))

    native = context["native"]
    if native is None:
        raise RuntimeError("Concord aggregate parity native module is unavailable")
    wait_start = time.time()
    try:
        native.wait_aggregate_p2(300)
    finally:
        wait_s = time.time() - wait_start
        context["timings"]["wait_s"] = wait_s
        context["native_completed"] = True
    return wait_s


def _release_aggregate_parity_context(context: Dict[str, Any]) -> None:
    """Drop aggregate-parity tensor ownership after native and disk users complete."""
    if context.get("buffers_released", False):
        return
    if not context.get("native_completed", False):
        raise RuntimeError("Concord aggregate parity buffers released before native completion")
    if context["write_to_disk"] and not context.get("disk_users_done", False):
        raise RuntimeError("Concord aggregate parity buffers released before disk users completed")
    for segment in context["recv_segments"]:
        segment["buffer"] = None
    context["recv_segments"].clear()
    context["tensor_refs"].clear()
    context["buffers_released"] = True


def _finish_aggregate_parity_context(context: Dict[str, Any], debug: bool = False) -> None:
    """Wait for aggregate parity and release temporary context ownership once."""
    if context.get("finished", False):
        return
    _wait_aggregate_parity_context(context)
    _release_aggregate_parity_context(context)
    context["finished"] = True
    if debug:
        timings = context["timings"]
        logger.info(
            "CONCORD aggregate parity background rank %d: generation=%d "
            "mode=direct-multi-sge recv_segments=%d recv_bytes=%d "
            "prepare_s=%.3f submit_s=%.3f wait_s=%.3f",
            context["rank"],
            context["generation"],
            context["direct_recv_segments"],
            context["direct_recv_bytes"],
            timings["prepare_s"],
            timings["submit_s"],
            timings["wait_s"],
        )


def _async_run_aggregate_parity(descriptor: Dict[str, Any], debug: bool = False) -> None:
    global _async_writer_error
    context = None
    try:
        context, _summary = _prepare_and_submit_aggregate_parity(descriptor)
        if descriptor["write_to_disk"]:
            _wait_aggregate_parity_context(context)
            descriptor["completed_context"] = context
        else:
            _finish_aggregate_parity_context(context, debug=debug)
    except BaseException as exc:
        descriptor["completed_context"] = context
        if context is not None:
            context["disk_users_done"] = True
            _release_aggregate_parity_context(context)
        _async_writer_error = exc
        logger.exception("Concord async aggregate parity writer failed")


def _wait_previous_async_writers(debug: bool = False, rank: int = -1) -> None:
    global _async_aggregate_parity_writer_thread, _async_writer_error
    thread = _async_aggregate_parity_writer_thread
    if thread is not None:
        start = time.time()
        if debug:
            logger.info("CONCORD async writer rank %d: joining previous %s", rank, thread.name)
        thread.join()
        _async_aggregate_parity_writer_thread = None
        if debug:
            logger.info(
                "CONCORD async writer rank %d: joined previous %s in %.3fs",
                rank,
                thread.name,
                time.time() - start,
            )
    if _async_writer_error is not None:
        error = _async_writer_error
        _async_writer_error = None
        raise RuntimeError("Concord asynchronous writer failed") from error


def _wait_async_aggregate_parity_writer(
    descriptor: Dict[str, Any], debug: bool = False, rank: int = -1
) -> Dict[str, Any]:
    """Drain the aggregate-parity writer and return its completed context."""
    global _async_aggregate_parity_writer_thread, _async_writer_error
    thread = _async_aggregate_parity_writer_thread
    if thread is not None:
        start = time.time()
        if debug:
            logger.info("CONCORD async writer rank %d: joining current %s", rank, thread.name)
        thread.join()
        _async_aggregate_parity_writer_thread = None
        if debug:
            logger.info(
                "CONCORD async writer rank %d: joined current %s in %.3fs",
                rank,
                thread.name,
                time.time() - start,
            )
    if _async_writer_error is not None:
        error = _async_writer_error
        _async_writer_error = None
        raise RuntimeError("Concord asynchronous P2 writer failed") from error
    context = descriptor.get("completed_context")
    if context is None:
        raise RuntimeError("Concord asynchronous P2 writer produced no completed context")
    return context


def _start_async_aggregate_parity_writer(descriptor: Dict[str, Any], debug: bool = False) -> None:
    global _async_aggregate_parity_writer_thread
    thread = threading.Thread(
        target=_async_run_aggregate_parity,
        args=(descriptor, debug),
        name="concord-async-aggregate-parity-writer",
        daemon=False,
    )
    _async_aggregate_parity_writer_thread = thread
    try:
        thread.start()
    except BaseException:
        _async_aggregate_parity_writer_thread = None
        raise


def _build_aggregate_parity_descriptor(
    manager,
    native,
    encode_results: List[_LayerEncodeResult],
    output_dir: str,
    rank: int,
    write_to_disk: bool,
) -> Tuple[Dict[str, Any], Dict[str, int]]:
    """Build direct descriptors for deferred parity indexes one through m-1."""
    global _aggregate_parity_save_generation
    prepare_start = time.time()
    _aggregate_parity_save_generation += 1
    generation = _aggregate_parity_save_generation
    send_groups: Dict[Tuple[int, int], List[Tuple[int, int]]] = {}
    recv_groups: Dict[Tuple[int, int], List[Tuple[int, int]]] = {}
    recv_segments: List[Dict[str, Any]] = []
    tensor_refs: List[torch.Tensor] = []
    ordered_results = sorted(
        encode_results, key=lambda result: (result.layer_idx, result.layer_name)
    )
    for result in ordered_results:
        layer_bufs = manager.get_layer_stripe_bufs(result.layer_idx)
        for parity_index in range(1, int(manager.concord_m)):
            for sid in range(native.num_stripes()):
                route = native.get_parity_route(sid, parity_index)
                role, peer, lane = int(route[0]), int(route[1]), int(route[2])
                if role not in (int(StripeRole.ENCODER), int(StripeRole.PARITY_TARGET)):
                    continue
                buffer = layer_bufs.parity_bufs[parity_index][sid]
                if buffer is None:
                    raise RuntimeError(
                        "Concord aggregate parity missing buffer for "
                        f"stripe={sid} parity_index={parity_index}"
                    )
                block_size = int(result.block_size)
                if int(buffer.numel()) < block_size:
                    raise RuntimeError(
                        "Concord aggregate parity buffer is too small for "
                        f"stripe={sid} parity_index={parity_index}: "
                        f"size={buffer.numel()} required={block_size}"
                    )
                tensor_refs.append(buffer)
                segment = (int(buffer.data_ptr()), block_size)
                route_key = (peer, lane)
                if role == int(StripeRole.ENCODER):
                    send_groups.setdefault(route_key, []).append(segment)
                else:
                    recv_groups.setdefault(route_key, []).append(segment)
                    recv_segments.append(
                        {
                            "buffer": buffer,
                            "size": block_size,
                            "block_size": block_size,
                            "layer_name": result.layer_name,
                            "layer_idx": result.layer_idx,
                            "sid": sid,
                            "parity_index": parity_index,
                            "peer": peer,
                            "lane": lane,
                        }
                    )

    send_tasks = [(peer, lane, segments) for (peer, lane), segments in sorted(send_groups.items())]
    recv_tasks = [(peer, lane, segments) for (peer, lane), segments in sorted(recv_groups.items())]
    summary = {
        "send_tasks": len(send_tasks),
        "recv_tasks": len(recv_tasks),
        "send_segments": sum(len(task[2]) for task in send_tasks),
        "recv_segments": sum(len(task[2]) for task in recv_tasks),
        "send_bytes": sum(
            size for _peer, _lane, segments in send_tasks for _addr, size in segments
        ),
        "recv_bytes": sum(
            size for _peer, _lane, segments in recv_tasks for _addr, size in segments
        ),
    }
    descriptor = {
        "manager": manager,
        "native": native,
        "output_dir": output_dir,
        "rank": rank,
        "generation": generation,
        "send_tasks": send_tasks,
        "recv_tasks": recv_tasks,
        "recv_segments": recv_segments,
        "tensor_refs": tensor_refs,
        "summary": summary,
        "prepare_s": time.time() - prepare_start,
        "write_to_disk": write_to_disk,
        "completed_context": None,
    }
    return descriptor, dict(summary)


def _prepare_and_submit_aggregate_parity(
    descriptor: Dict[str, Any]
) -> Tuple[Dict[str, Any], Dict[str, int]]:
    """Submit direct aggregate-parity descriptors without new buffer ownership."""
    native = descriptor["native"]
    send_tasks = descriptor["send_tasks"]
    recv_tasks = descriptor["recv_tasks"]
    tensor_refs = descriptor["tensor_refs"]
    recv_segments = descriptor["recv_segments"]
    prepare_s = float(descriptor["prepare_s"])
    submit_start = time.time()
    try:
        counts = native.submit_aggregate_p2(send_tasks, recv_tasks, descriptor["generation"])
    except BaseException:
        descriptor["tensor_refs"] = []
        descriptor["recv_segments"] = []
        raise
    submit_s = time.time() - submit_start

    context = {
        "manager": descriptor["manager"],
        "native": descriptor["native"],
        "output_dir": descriptor["output_dir"],
        "rank": descriptor["rank"],
        "generation": descriptor["generation"],
        "tensor_refs": tensor_refs,
        "recv_segments": recv_segments,
        "write_to_disk": descriptor["write_to_disk"],
        "native_completed": False,
        "disk_users_done": not descriptor["write_to_disk"],
        "buffers_released": False,
        "direct_recv_segments": int(descriptor["summary"]["recv_segments"]),
        "direct_recv_bytes": int(descriptor["summary"]["recv_bytes"]),
        "timings": {"prepare_s": prepare_s, "submit_s": submit_s},
    }
    descriptor["tensor_refs"] = []
    descriptor["recv_segments"] = []
    summary = dict(descriptor["summary"])
    summary["send_tasks"] = int(counts[0])
    summary["recv_tasks"] = int(counts[1])
    return context, summary


def prepare_concord_async_save(state_dict, checkpoint_name, write_to_disk=True, model=()):
    from megatron.training import get_args
    from .legacy_async_save import (
        LegacyAsyncSaveRequest, capture_legacy_save_state,
        get_legacy_async_save_manager, validate_legacy_async_save,
    )

    args = get_args()
    validate_legacy_async_save(args)
    async_manager = get_legacy_async_save_manager("Concord")
    if not async_manager.is_empty():
        raise RuntimeError("Drain the previous Concord save before capturing another generation")
    # Initialization can communicate on the training group and is foreground-only.
    manager = ConcordManager()
    manager.init_concord_if_enabled()
    native = manager.get_native()
    if native is None:
        raise RuntimeError("Concord native module is unavailable for async save")
    if not getattr(native, "async_save_gil_safe", lambda: False)() or not hasattr(native, "set_async_save_sends"):
        raise RuntimeError(
            "Concord --async-save requires the updated native GIL bindings. "
            "Run python3 setup_simple_concord.py build_ext --inplace in "
            "megatron/core/dist_checkpointing/strategies"
        )
    _wait_previous_async_writers(debug=_concord_debug_enabled())
    process_group = async_manager.initialize_communication(
        timeout_seconds=getattr(args, "distributed_timeout_minutes", 10) * 60,
    )
    captured = capture_legacy_save_state(state_dict, model)
    device = torch.cuda.current_device()
    source_ready = torch.cuda.Event()
    source_ready.record(torch.cuda.current_stream())
    save_stream = torch.cuda.Stream(device=device)

    def run_save():
        native.set_async_save_sends(bool(getattr(args, 'async_save_communication_priority', False)))
        try:
            with torch.cuda.device(device), torch.cuda.stream(save_stream):
                save_stream.wait_event(source_ready)
                save_concord_legacy_checkpoint(
                    captured, checkpoint_name, write_to_disk=write_to_disk,
                    process_group=process_group, complete_save=True,
                )
                save_stream.synchronize()
        finally:
            native.set_async_save_sends(False)

    return LegacyAsyncSaveRequest(run_save, iteration=state_dict.get("iteration"), scheme="Concord")


def save_concord_legacy_checkpoint(
    state_dict: Dict[str, Any], checkpoint_name: str, write_to_disk: bool = True,
    process_group=None, complete_save=False,
) -> None:
    """Write concord_main_rank*.pt + layer-wise source/parity shards."""
    t0 = time.time()
    rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else 0
    world_size = torch.distributed.get_world_size() if torch.distributed.is_initialized() else 1
    _dbg = _concord_debug_enabled()

    from megatron.training import get_args

    args = get_args()
    _dbg = getattr(args, "concord_debug", False)
    # Whole-checkpoint async jobs always include P2 transfer and file writes.
    _use_async_parity = bool(getattr(args, 'concord_async_parity', False) and not complete_save)
    concord_gdr = bool(getattr(args, "concord_gdr", False))

    # Drain the previous generation before touching native timing/mirror state or
    # decomposing tensors that may lead into layer-buffer reuse.
    _wait_previous_async_writers(debug=_dbg, rank=rank)

    optimizer_layer_map = _build_optimizer_layer_map(state_dict)

    # 1. Flatten on a shallow save copy only — mutating live optimizer layout would
    #    duplicate fp32 tensors on iter>=2 and break layer routing below.
    t_decompose = time.time()
    decomposed, save_copy_s, save_flatten_s, save_decompose_s = decompose_state_dict_for_save(
        state_dict
    )
    save_pre_group_s = time.time() - t_decompose
    total_tensor_size = decomposed.total_tensor_size_bytes
    if _dbg:
        logger.info(
            "Concord save: rank=%d total_tensor_size=%d n_tensors=%d",
            rank,
            total_tensor_size,
            len(decomposed.tensor_data),
        )

    if _dbg:
        logger.info(f"CONCORD save timing: decompose+group {time.time()-t0:.3f}s")

    # 1.5 Init manager early (cached after first call) and snapshot global offsets.
    #     Per-layer grouping overwrites info.offset, so snapshot first.
    start_time = t0 = time.time()
    _global_offsets = {id(info): info.offset for info in decomposed.tensor_infos}

    # 2. Init Concord manager + RDMA + stripe plans (once, shared across layers)
    manager = ConcordManager()
    manager.init_concord_if_enabled()
    native = manager.get_native()
    if native is None:
        raise RuntimeError("Concord legacy save: native module not available")
    native.set_debug(_dbg)
    if hasattr(native, "reset_ft_timing_stats"):
        native.reset_ft_timing_stats()
    if hasattr(native, "start_mirror_worker"):
        native.start_mirror_worker()

    if native.group_size() != native.n():
        raise RuntimeError(
            f"Concord legacy save: group_size={native.group_size()} != n={native.n()}"
        )

    n = native.n()
    num_stripes = native.num_stripes()
    block_size = manager.block_size
    rg = manager.rank_in_group
    my_node = rg + 1
    stripe_plans = manager.stripe_plans

    # 3. Setup output directory (same layout as basic_ec: files live in mp_rank_* dir)
    checkpoint_path = Path(checkpoint_name)
    checkpoint_dir = checkpoint_path if checkpoint_path.suffix == "" else checkpoint_path.parent
    if write_to_disk:
        checkpoint_dir.mkdir(parents=True, exist_ok=True)

    # 4. Group tensors by layer index
    t0 = time.time()
    layer_groups = _group_by_layer(
        decomposed,
        distribute_common=getattr(args, "concord_distribute_common", False),
        debug=_dbg,
        optimizer_layer_map=optimizer_layer_map,
        optimizer_model_key_map=_build_optimizer_model_key_map(state_dict),
    )
    layer_groups = _synchronize_layer_groups(layer_groups, process_group=process_group)
    save_group_s = time.time() - t0
    n_tensors = len(decomposed.tensor_data)
    del decomposed.tensor_data  # GPU refs now held by per-layer groups
    num_layers = len(layer_groups)
    if _dbg:
        logger.info(
            "Concord save: grouped %d layers from %d tensors (layers: %s)",
            num_layers,
            n_tensors,
            [(g.layer_idx, g.total_bytes) for g in layer_groups],
        )

    flat_key_roots = decomposed.flat_key_roots

    if _dbg:
        logger.info(f"CONCORD save timing: layer group+manager init {time.time()-t0:.3f}s")

    # 4.5 Compute per-layer adaptive block sizes (first save, cached thereafter)
    manager.compute_layer_block_sizes(layer_groups, process_group=process_group)

    if _dbg:
        n_src_total = (n - 1) * int(manager.concord_k)
        n_source_my = sum(1 for p in stripe_plans if p.role == StripeRole.SOURCE)
        n_encoder_my = sum(1 for p in stripe_plans if p.role == StripeRole.ENCODER)
        n_parity_my = sum(1 for p in stripe_plans if p.role == StripeRole.PARITY_TARGET)
        logger.info(
            "[CONCORD-DEBUG] rank=%d n=%d stripes=%d roles(src=%d enc=%d par=%d) gdr=%s",
            rank,
            n,
            num_stripes,
            n_source_my,
            n_encoder_my,
            n_parity_my,
            concord_gdr,
        )
        total_cap = 0
        total_data = 0
        for g in layer_groups:
            lidx = g.layer_idx
            blk = manager._layer_block_sizes[lidx]
            cap = blk * n_source_my
            pad = max(0, cap - g.total_bytes)
            pct = 100.0 * pad / cap if cap > 0 else 0
            lname = f"layer_{lidx}" if lidx >= 0 else "layer_common"
            ns = sum(1 for p in stripe_plans if p.role == StripeRole.SOURCE)
            ne = sum(1 for p in stripe_plans if p.role == StripeRole.ENCODER)
            nt = sum(1 for p in stripe_plans if p.role == StripeRole.PARITY_TARGET)
            disk_est = (ns + ne + nt) * blk  # EC expansion: src data + P1 + P2
            logger.info(
                "[CONCORD-DEBUG] %s: data=%.1fMB cap=%.1fMB blk=%.1fMB pad=%.1fMB(%d%%) "
                "disk_est=%.1fMB (src=%d+P1=%d+P2=%d stripes)",
                lname,
                g.total_bytes / 1e6,
                cap / 1e6,
                blk / 1e6,
                pad / 1e6,
                int(pct),
                disk_est / 1e6,
                ns,
                ne,
                nt,
            )
            total_cap += cap
            total_data += g.total_bytes
        total_pad = total_cap - total_data
        total_pct = 100.0 * total_pad / total_cap if total_cap > 0 else 0
        logger.info(
            "[CONCORD-DEBUG] rank=%d TOTAL: data=%.1fMB cap=%.1fMB pad=%.1fMB(%.0f%%)",
            rank,
            total_data / 1e6,
            total_cap / 1e6,
            total_pad / 1e6,
            total_pct,
        )

    # 5. Per-layer buffers were allocated and registered by the manager when
    # adaptive block sizes were computed. Avoid a second ibv_reg_mr pass here.
    trace_save = _dbg or os.environ.get("CONCORD_TRACE_INIT", "0") == "1"
    if trace_save:
        logger.info("CONCORD save trace rank=%d: layer buffers already registered", rank)

    if world_size > 1:
        if trace_save:
            logger.info("CONCORD save trace rank=%d: before pre-encode barrier", rank)
        torch.distributed.barrier(group=process_group)
        if trace_save:
            logger.info("CONCORD save trace rank=%d: after pre-encode barrier", rank)
    e2e_t0 = time.time()

    # Pipeline: pack + encode per layer
    local_layer_order: List[str] = []
    local_layer_metadata: Dict[str, Dict[str, Any]] = {}
    distributed_common_keys = set()
    encode_results: List[_LayerEncodeResult] = []
    prep_stream = torch.cuda.Stream()
    prep_stream.wait_stream(torch.cuda.current_stream())
    pack_total_s = 0.0
    source_address_setup_total_s = 0.0
    submit_total_s = 0.0
    wait_total_s = 0.0
    noncontig_total = 0
    model_layer_bytes_total = 0
    optimizer_layer_bytes_total = 0
    common_bytes_total = 0
    has_encode_batch = (
        hasattr(native, "submit_source_with_batch")
        and hasattr(native, "submit_enc_recv_with_batch")
        and hasattr(native, "skip_source_batch")
    )
    nondefault_layout = (int(manager.concord_k), int(manager.concord_m)) != (n - 2, 2)
    layer_exchange_requested = bool(
        getattr(args, "concord_layer_exchange_encode", False) or nondefault_layout
    )
    use_layer_exchange_encode = bool(
        layer_exchange_requested
        and hasattr(native, "send_layer_to_peer")
        and hasattr(native, "recv_layer_from_peer")
        and hasattr(native, "encode_layer_stripes_generic_batch")
    )
    if nondefault_layout and not use_layer_exchange_encode:
        raise RuntimeError(
            "Concord non-default RS layouts require native generic layer-exchange APIs"
        )
    if concord_gdr and not use_layer_exchange_encode:
        raise RuntimeError(
            "Concord --concord-gdr requires enabled layer-exchange encode support "
            "(--concord-layer-exchange-encode and required native APIs)"
        )
    use_cross_layer_encode = (
        has_encode_batch and hasattr(native, "reset_encode_layer") and not use_layer_exchange_encode
    )
    effective_max_send_sge = 1
    exchange_chunk_mb = int(os.environ.get("CONCORD_LAYER_EXCHANGE_CHUNK_MB", "32"))
    if exchange_chunk_mb < 0:
        raise RuntimeError("CONCORD_LAYER_EXCHANGE_CHUNK_MB must be non-negative")
    exchange_chunk_bytes = exchange_chunk_mb * 1024 * 1024
    layer_frontier_order = "chunk_layer_sid"
    layer_frontier_order_id = 0
    if exchange_chunk_bytes > 0:
        layer_frontier_order = os.environ.get("CONCORD_LAYER_FRONTIER_ORDER", "chunk_layer_sid")
        frontier_order_ids = {"chunk_layer_sid": 0, "chunk_sid_layer": 1, "critical_frontier": 2}
        if layer_frontier_order not in frontier_order_ids:
            raise RuntimeError(
                "CONCORD_LAYER_FRONTIER_ORDER must be one of "
                "chunk_layer_sid, chunk_sid_layer, or critical_frontier"
            )
        layer_frontier_order_id = frontier_order_ids[layer_frontier_order]
    if use_layer_exchange_encode:
        layer_exchange_lanes = int(
            os.environ.get("CONCORD_LAYER_EXCHANGE_LANES", str(manager.num_stripes))
        )
        if layer_exchange_lanes <= 0:
            raise RuntimeError("CONCORD_LAYER_EXCHANGE_LANES must be positive")
        reduce_device = (
            "cuda"
            if torch.distributed.is_initialized() and torch.distributed.get_backend(process_group) == "nccl"
            else "cpu"
        )
        chunk_min = torch.tensor(exchange_chunk_mb, dtype=torch.int64, device=reduce_device)
        chunk_max = chunk_min.clone()
        lanes_min = torch.tensor(layer_exchange_lanes, dtype=torch.int64, device=reduce_device)
        lanes_max = lanes_min.clone()
        order_min = torch.tensor(layer_frontier_order_id, dtype=torch.int64, device=reduce_device)
        order_max = order_min.clone()
        if torch.distributed.is_initialized():
            torch.distributed.all_reduce(chunk_min, op=torch.distributed.ReduceOp.MIN, group=process_group)
            torch.distributed.all_reduce(chunk_max, op=torch.distributed.ReduceOp.MAX, group=process_group)
            torch.distributed.all_reduce(lanes_min, op=torch.distributed.ReduceOp.MIN, group=process_group)
            torch.distributed.all_reduce(lanes_max, op=torch.distributed.ReduceOp.MAX, group=process_group)
            torch.distributed.all_reduce(order_min, op=torch.distributed.ReduceOp.MIN, group=process_group)
            torch.distributed.all_reduce(order_max, op=torch.distributed.ReduceOp.MAX, group=process_group)
        if int(chunk_min.item()) != int(chunk_max.item()):
            raise RuntimeError(
                "CONCORD_LAYER_EXCHANGE_CHUNK_MB must match across all distributed ranks"
            )
        if int(lanes_min.item()) != int(lanes_max.item()):
            raise RuntimeError(
                "CONCORD_LAYER_EXCHANGE_LANES must match across all distributed ranks"
            )
        if int(order_min.item()) != int(order_max.item()):
            raise RuntimeError(
                "CONCORD_LAYER_FRONTIER_ORDER must match across all distributed ranks"
            )
        layer_exchange_lanes = int(lanes_min.item())
        if exchange_chunk_bytes == 0:
            if not hasattr(native, "send_layer_blocks_to_peer") or not hasattr(
                native, "get_max_send_sge"
            ):
                raise RuntimeError(
                    "Concord unchunked layer exchange requires native Multi-SGE support"
                )
            local_max_send_sge = max(1, int(native.get_max_send_sge()))
            max_sge_tensor = torch.tensor(
                local_max_send_sge, dtype=torch.int32, device=reduce_device
            )
            if torch.distributed.is_initialized():
                torch.distributed.all_reduce(max_sge_tensor, op=torch.distributed.ReduceOp.MIN, group=process_group)
            effective_max_send_sge = int(max_sge_tensor.item())

    prepared_layers: List[Dict[str, Any]] = []

    # Stage A: pack and prepare all layers before launching network/encode.
    for encode_batch_id, group in enumerate(layer_groups, start=1):
        layer_name = f"layer_{group.layer_idx}" if group.layer_idx >= 0 else "layer_common"
        layer_idx = group.layer_idx
        layer_block_size = manager._layer_block_sizes[layer_idx]
        layer_bufs = manager.get_layer_stripe_bufs(layer_idx)

        layer_buf_gpu = layer_bufs.layer_buf_gpu
        pack_t0 = time.time()
        if trace_save:
            logger.info(
                "CONCORD save trace rank=%d: pack begin batch=%d %s bytes=%.2fMB block=%.2fMB",
                rank,
                encode_batch_id,
                layer_name,
                group.total_bytes / 1e6,
                layer_block_size / 1e6,
            )

        layer_noncontig = 0
        layer_model_bytes = 0
        layer_optimizer_bytes = 0
        layer_common_bytes = 0
        with torch.cuda.stream(prep_stream):
            for info, tensor in zip(group.tensor_infos, group.tensor_data):
                if not tensor.is_contiguous():
                    layer_noncontig += 1
                ownership = _classify_concord_tensor(info.key, optimizer_layer_map)
                info_size = int(getattr(info, "size_bytes", 0))
                if ownership.kind == "model_layer":
                    layer_model_bytes += info_size
                elif ownership.kind == "optimizer_layer":
                    layer_optimizer_bytes += info_size
                else:
                    layer_common_bytes += info_size
                tensor_view = tensor.detach().contiguous().view(torch.uint8).reshape(-1)
                nbytes = tensor_view.numel()
                layer_buf_gpu[info.offset : info.offset + nbytes].copy_(
                    tensor_view, non_blocking=True
                )

            # Clear alignment gaps and transmissible tail padding before packing.
            if group.total_bytes > 0 and layer_block_size > 0:
                tail_end = (
                    (group.total_bytes + layer_block_size - 1) // layer_block_size
                ) * layer_block_size
                tail_end = min(tail_end, int(layer_buf_gpu.numel()))
                # Gaps are cleared separately because tensor copies overwrite data ranges.
                cursor = 0
                for info in group.tensor_infos:
                    if info.offset > cursor:
                        layer_buf_gpu[cursor : info.offset].zero_()
                    cursor = info.offset + info.size_bytes
                if tail_end > cursor:
                    layer_buf_gpu[cursor:tail_end].zero_()
        prep_stream.synchronize()
        layer_pack_s = time.time() - pack_t0
        pack_total_s += layer_pack_s
        noncontig_total += layer_noncontig
        model_layer_bytes_total += layer_model_bytes
        optimizer_layer_bytes_total += layer_optimizer_bytes
        common_bytes_total += layer_common_bytes

        group.tensor_data = []

        source_address_setup_t0 = time.time()
        state = _prepare_layer_source_addresses(
            manager,
            layer_buf_gpu,
            layer_bufs.layer_mirror_cpu,
            group.total_bytes,
            n,
            num_stripes,
            layer_block_size,
            my_node,
            layer_name,
            layer_idx,
            _dbg,
        )
        layer_source_address_setup_s = time.time() - source_address_setup_t0
        source_address_setup_total_s += layer_source_address_setup_s

        # Pre-compute encoder active masks for this layer.
        src_blk_per_node: Dict[int, int] = {node: 0 for node in range(1, n + 1)}
        enc_active_masks: Dict[int, List[int]] = {}
        for sid in range(num_stripes):
            plan = stripe_plans[sid]
            if plan.role == StripeRole.ENCODER:
                mask = []
                for src_node in plan.source_node_ids:
                    b = src_blk_per_node.get(src_node, 0)
                    nf = manager.get_n_filled_for_node(layer_idx, src_node)
                    mask.append(1 if b < nf else 0)
                enc_active_masks[sid] = mask
            for src_node in plan.source_node_ids:
                src_blk_per_node[src_node] = src_blk_per_node.get(src_node, 0) + 1

        result = _LayerEncodeResult(
            layer_name=layer_name,
            layer_idx=layer_idx,
            block_size=layer_block_size,
            actual_sizes=state.actual_sizes,
            tensor_infos=group.tensor_infos,
            total_bytes=group.total_bytes,
            n_filled_blocks=state.n_filled_blocks,
        )
        encode_results.append(result)
        prepared_layers.append(
            {
                "batch_id": int(encode_batch_id),
                "group": group,
                "result": result,
                "state": state,
                "layer_bufs": layer_bufs,
                "enc_active_masks": enc_active_masks,
                "pack_s": layer_pack_s,
                "source_address_setup_s": layer_source_address_setup_s,
                # Compatibility timing key consumed by existing profiling tooling.
                "phase1_s": layer_source_address_setup_s,
                "noncontig": layer_noncontig,
                "model_bytes": layer_model_bytes,
                "optimizer_bytes": layer_optimizer_bytes,
                "common_bytes": layer_common_bytes,
            }
        )
        if trace_save:
            logger.info(
                "CONCORD save trace rank=%d: pack done batch=%d %s pack=%.4fs phase1=%.4fs",
                rank,
                encode_batch_id,
                layer_name,
                layer_pack_s,
                layer_source_address_setup_s,
            )

    # Stage B: submit prepared layers to native workers.
    if use_cross_layer_encode:
        native.reset_encode_layer()

    layer_submit_times: Dict[int, float] = {
        int(prepared["batch_id"]): 0.0 for prepared in prepared_layers
    }

    def _submit_prepared_sid(prepared: Dict[str, Any], sid: int) -> None:
        encode_batch_id = int(prepared["batch_id"])
        state = prepared["state"]
        layer_bufs = prepared["layer_bufs"]
        enc_active_masks = prepared["enc_active_masks"]
        layer_block_size = int(prepared["result"].block_size)
        plan = stripe_plans[sid]

        if plan.role == StripeRole.SOURCE:
            addr = state.data_addrs[sid]
            if addr == 0:
                if use_cross_layer_encode:
                    native.skip_source_batch(sid, encode_batch_id)
                return
            if use_cross_layer_encode:
                native.submit_source_with_batch(
                    sid, addr, state.mirror_addrs[sid], layer_block_size, encode_batch_id
                )
            else:
                native.submit_source(sid, addr, state.mirror_addrs[sid], layer_block_size)
        elif plan.role == StripeRole.ENCODER:
            rb = layer_bufs.recv_bufs[sid]
            primary_parity = layer_bufs.parity1_bufs[sid]
            deferred_parity = layer_bufs.parity2_bufs[sid]
            if rb is None or primary_parity is None or deferred_parity is None:
                return
            if use_cross_layer_encode:
                native.submit_enc_recv_with_batch(
                    sid,
                    rb.data_ptr(),
                    primary_parity.data_ptr(),
                    deferred_parity.data_ptr(),
                    layer_block_size,
                    enc_active_masks.get(sid, []),
                    encode_batch_id,
                )
            else:
                native.submit_enc_recv(
                    sid,
                    rb.data_ptr(),
                    primary_parity.data_ptr(),
                    deferred_parity.data_ptr(),
                    layer_block_size,
                    enc_active_masks.get(sid, []),
                )
        elif plan.role == StripeRole.PARITY_TARGET:
            # Deferred to async phase (after all layers' encoding).
            return

    if use_layer_exchange_encode:
        pack_stream = torch.cuda.Stream()
        layer_exchange_contexts: List[Dict[str, Any]] = []
        for prepared in prepared_layers:
            layer_exchange_contexts.append(
                _prepare_layer_exchange_network(
                    manager,
                    native,
                    prepared,
                    n,
                    pack_stream,
                    effective_max_send_sge,
                    concord_gdr,
                    exchange_chunk_bytes,
                    layer_exchange_lanes,
                )
            )
        # No global stage sync: each layer's first send worker waits on only its
        # canonical D2H event, allowing later copies to remain queued independently.
        lx_stage_sync_s = 0.0

        worker_errors: List[BaseException] = []
        worker_errors_lock = threading.Lock()
        coordinator_wakeup: queue.Queue = queue.Queue()
        send_queues: Dict[Tuple[int, int], queue.Queue] = {}
        recv_queues: Dict[Tuple[int, int], queue.Queue] = {}

        def _mark_task_done(ctx: Dict[str, Any]) -> None:
            with ctx["remaining_lock"]:
                ctx["remaining"] -= 1
                if ctx["remaining"] == 0:
                    ctx["network_done_s"] = time.time()
                    ctx["done_event"].set()
                    coordinator_wakeup.put(ctx)

        def _record_worker_error(ctx: Dict[str, Any], exc: BaseException) -> None:
            ctx["errors"].append(exc)
            ctx["done_event"].set()
            coordinator_wakeup.put(ctx)
            with worker_errors_lock:
                worker_errors.append(exc)

        def _mark_ready_chunks(
            ctx: Dict[str, Any], src_node: int, keys: List[Tuple[int, int]]
        ) -> None:
            if not keys:
                return
            now_s = time.time() - float(ctx["start_time"])
            with ctx["ready_lock"]:
                for sid, chunk_idx in keys:
                    key = (int(sid), int(chunk_idx))
                    pending = ctx["ready_pending_remote"].get(key)
                    if pending is None:
                        continue
                    pending.discard(int(src_node))
                    if pending or key in ctx["ready_queued_keys"] or key in ctx["encoded_keys"]:
                        continue
                    ctx["ready_queue"].put(key)
                    coordinator_wakeup.put(ctx)
                    ctx["ready_queued_keys"].add(key)
                    if float(ctx.get("ready_first_s", 0.0)) == 0.0:
                        ctx["ready_first_s"] = now_s
                    ctx["ready_last_s"] = now_s

        def _wait_layer_chunks_ready(ctx: Dict[str, Any], chunks: List[Tuple[int, int]]) -> None:
            if not chunks:
                return
            chunk_events = ctx["d2h_chunk_events"]
            missing = [key for key in chunks if key not in chunk_events]
            if missing:
                raise RuntimeError(f"Concord layer mirror chunk events missing: {missing[:4]}")
            wait_t0 = time.time()
            for key in chunks:
                chunk_events[key].synchronize()
            wait_s = time.time() - wait_t0
            with ctx["mirror_ready_lock"]:
                ctx["mirror_ready_wait_sum_s"] += wait_s
                ctx["mirror_ready_wait_max_s"] = max(ctx["mirror_ready_wait_max_s"], wait_s)

        def _send_worker(peer_key: Tuple[int, int], q: queue.Queue) -> None:
            while True:
                item = q.get()
                if item is None:
                    return
                ctx, task = item
                try:
                    if "addr" in task:
                        if not task["send_from_gpu"]:
                            _wait_layer_chunks_ready(ctx, [task["ready_chunk"]])
                        native.send_layer_to_peer(
                            int(task["peer_rig"]),
                            int(task["addr"]),
                            int(task["size"]),
                            int(task["batch_id"]),
                            int(task["lane_id"]),
                        )
                    else:
                        if not task["send_from_gpu"]:
                            ready_chunks = [
                                (int(block_idx), chunk_idx)
                                for block_idx in task["block_indices"]
                                for chunk_idx in range(int(ctx["chunks_per_block"]))
                            ]
                            _wait_layer_chunks_ready(ctx, ready_chunks)
                        native.send_layer_blocks_to_peer(
                            int(task["peer_rig"]),
                            int(task["source_base"]),
                            task["block_indices"],
                            int(task["block_size"]),
                            int(task["batch_id"]),
                            int(task["lane_id"]),
                        )
                    _mark_task_done(ctx)
                except BaseException as exc:
                    _record_worker_error(ctx, exc)

        use_prepared_layer_recv = bool(
            hasattr(native, "prepare_layer_recv_from_peer")
            and hasattr(native, "wait_prepared_layer_recv_from_peer")
        )
        if use_prepared_layer_recv:
            for ctx in layer_exchange_contexts:
                for task in ctx["recv_tasks"]:
                    native.prepare_layer_recv_from_peer(
                        int(task["peer_rig"]),
                        int(task["addr"]),
                        int(task["size"]),
                        int(task["batch_id"]),
                        int(task["lane_id"]),
                    )
            if world_size > 1:
                # Ensure every rank has prepared receives before sends can start.
                torch.distributed.barrier(group=process_group)

        def _recv_worker(peer_key: Tuple[int, int], q: queue.Queue) -> None:
            while True:
                item = q.get()
                if item is None:
                    return
                ctx, task = item
                try:
                    if use_prepared_layer_recv:
                        received = native.wait_prepared_layer_recv_from_peer(
                            int(task["peer_rig"]), int(task["batch_id"]), int(task["lane_id"])
                        )
                    else:
                        received = native.recv_layer_from_peer(
                            int(task["peer_rig"]),
                            int(task["addr"]),
                            int(task["size"]),
                            int(task["batch_id"]),
                            int(task["lane_id"]),
                        )
                    if int(received) != int(task["size"]):
                        raise RuntimeError(
                            "Concord layer recv size mismatch: "
                            f"got {received}, expected {task['size']}"
                        )
                    _mark_ready_chunks(ctx, int(task["peer_node"]), task.get("ready_keys", []))
                    _mark_task_done(ctx)
                except BaseException as exc:
                    _record_worker_error(ctx, exc)

        lx_queue_setup_t0 = time.time()
        for ctx in layer_exchange_contexts:
            for task in ctx["send_tasks"]:
                key = (int(task["peer_node"]), int(task["lane_id"]))
                send_queues.setdefault(key, queue.Queue())
            for task in ctx["recv_tasks"]:
                key = (int(task["peer_node"]), int(task["lane_id"]))
                recv_queues.setdefault(key, queue.Queue())
        lx_queue_setup_s = time.time() - lx_queue_setup_t0

        exchange_workers: List[threading.Thread] = []
        lx_exchange_thread_start_t0 = time.time()
        for peer_key, q in sorted(send_queues.items()):
            th = threading.Thread(
                target=_send_worker,
                args=(peer_key, q),
                name=f"concord-layer-send-peer{peer_key[0]}-lane{peer_key[1]}",
            )
            th.start()
            exchange_workers.append(th)
        for peer_key, q in sorted(recv_queues.items()):
            th = threading.Thread(
                target=_recv_worker,
                args=(peer_key, q),
                name=f"concord-layer-recv-peer{peer_key[0]}-lane{peer_key[1]}",
            )
            th.start()
            exchange_workers.append(th)
        lx_exchange_thread_start_s = time.time() - lx_exchange_thread_start_t0

        encode_errors: List[BaseException] = []
        stream_encode = os.environ.get("CONCORD_LAYER_STREAM_ENCODE", "1") != "0"
        global_batch_size = max(1, int(os.environ.get("CONCORD_LAYER_ENCODE_BATCH", "24")))
        adaptive_encode = os.environ.get("CONCORD_LAYER_ENCODE_ADAPTIVE", "0") == "1"
        adaptive_batch_multiplier = max(
            1, int(os.environ.get("CONCORD_LAYER_ENCODE_ADAPTIVE_MULTIPLIER", "3"))
        )
        default_coalesce_us = "200" if adaptive_encode else "0"
        coalesce_us = max(
            0, int(os.environ.get("CONCORD_LAYER_ENCODE_COALESCE_US", default_coalesce_us))
        )
        coalesce_window_s = coalesce_us / 1_000_000.0
        coordinator_stats = {
            "coalesce_wait_s": 0.0,
            "dispatches": 0,
            "jobs": 0,
            "bytes": 0,
            "dispatch_capacity_sum": 0,
            "max_jobs": 0,
            "max_bytes": 0,
            "network_active_dispatches": 0,
            "network_active_jobs": 0,
            "network_active_bytes": 0,
            "tail_drain_dispatches": 0,
            "tail_drain_jobs": 0,
            "tail_drain_bytes": 0,
            "network_done_encoded_jobs": 0,
            "network_done_ready_jobs": 0,
            "network_done_ready_bytes": 0,
            "network_done_not_ready_jobs": 0,
            "network_done_inflight_jobs": 0,
            "collect_overlap_s": 0.0,
            "submit_worker_busy_s": 0.0,
            "inflight_ready_jobs_max": 0,
            "inflight_collected_jobs": 0,
        }

        def _encoding_complete(ctx: Dict[str, Any]) -> bool:
            return len(ctx["encoded_keys"]) >= len(ctx.get("encode_specs", {}))

        def _finalize_context_if_ready(ctx: Dict[str, Any]) -> None:
            if not _encoding_complete(ctx):
                return
            if not ctx["encode_done_event"].is_set():
                ctx["encode_done_event"].set()
                ctx["encode_end_s"] = time.time() - float(ctx["start_time"])
            if ctx["done_event"].is_set() and "layer_elapsed" not in ctx:
                now = time.time()
                network_done_s = float(ctx.get("network_done_s", now))
                ctx["exchange_wait_s"] = network_done_s - float(ctx["coordinator_start_s"])
                ctx["layer_elapsed"] = now - float(ctx["start_time"])
                ctx["encode_wall_s"] = float(ctx.get("stream_encode_active_s", 0.0))

        def _collect_fair_batch(
            start_idx: int, max_jobs: Optional[int] = None
        ) -> Tuple[List[Tuple[Dict[str, Any], int, int]], int]:
            batch: List[Tuple[Dict[str, Any], int, int]] = []
            count = len(layer_exchange_contexts)
            limit = global_batch_size if max_jobs is None else max(0, int(max_jobs))
            if count == 0 or limit == 0:
                return batch, start_idx
            cursor = start_idx % count
            while len(batch) < limit:
                added = False
                for step in range(count):
                    idx = (cursor + step) % count
                    ctx = layer_exchange_contexts[idx]
                    if not stream_encode and not ctx["done_event"].is_set():
                        continue
                    try:
                        sid, chunk_idx = ctx["ready_queue"].get_nowait()
                        sid, chunk_idx = int(sid), int(chunk_idx)
                    except queue.Empty:
                        continue
                    with ctx["ready_lock"]:
                        if (sid, chunk_idx) in ctx["encoded_keys"]:
                            continue
                    batch.append((ctx, sid, chunk_idx))
                    cursor = (idx + 1) % count
                    added = True
                    if len(batch) >= limit:
                        break
                if not added:
                    break
            return batch, cursor

        def _encode_coordinator() -> None:
            coordinator_start_s = time.time()
            use_submit_worker = os.environ.get("CONCORD_LAYER_ENCODE_SUBMIT_WORKER", "0") == "1"
            reserved_keys: Dict[int, Set[Tuple[int, int]]] = {
                id(ctx): set() for ctx in layer_exchange_contexts
            }
            submit_queue = queue.Queue(maxsize=1)
            completion_queue = queue.Queue()
            submit_thread: Optional[threading.Thread] = None
            inflight = False
            inflight_started_s = 0.0
            staged_batch: Optional[List[Tuple[Dict[str, Any], int, int]]] = None

            def _submit_worker() -> None:
                while True:
                    item = submit_queue.get()
                    if item is None:
                        return
                    batch, network_complete_at_submit, batch_bytes, submit_s = item
                    error: Optional[BaseException] = None
                    try:
                        _encode_layer_exchange_batch(native, batch)
                    except BaseException as exc:
                        error = exc
                    completion_queue.put(
                        (batch, network_complete_at_submit, batch_bytes, submit_s, error)
                    )
                    coordinator_wakeup.put(None)

            def _finish_batch(
                batch: List[Tuple[Dict[str, Any], int, int]],
                network_complete_at_submit: bool,
                batch_bytes: int,
                submit_s: float,
                error: Optional[BaseException],
            ) -> None:
                if error is not None:
                    raise RuntimeError("Concord native layer encode failed") from error
                batch_elapsed = time.time() - submit_s
                jobs_per_ctx: Dict[int, int] = {}
                for ctx, sid, chunk_idx in batch:
                    key = id(ctx)
                    jobs_per_ctx[key] = jobs_per_ctx.get(key, 0) + 1
                    with ctx["ready_lock"]:
                        reserved_keys[key].discard((int(sid), int(chunk_idx)))
                        ctx["encoded_keys"].add((int(sid), int(chunk_idx)))
                coordinator_stats["dispatches"] += 1
                coordinator_stats["jobs"] += len(batch)
                coordinator_stats["bytes"] += batch_bytes
                coordinator_stats["max_jobs"] = max(coordinator_stats["max_jobs"], len(batch))
                coordinator_stats["max_bytes"] = max(coordinator_stats["max_bytes"], batch_bytes)
                if network_complete_at_submit:
                    coordinator_stats["tail_drain_dispatches"] += 1
                    coordinator_stats["tail_drain_jobs"] += len(batch)
                    coordinator_stats["tail_drain_bytes"] += batch_bytes
                else:
                    coordinator_stats["network_active_dispatches"] += 1
                    coordinator_stats["network_active_jobs"] += len(batch)
                    coordinator_stats["network_active_bytes"] += batch_bytes
                for ctx, _sid, _chunk_idx in batch:
                    key = id(ctx)
                    count = jobs_per_ctx.pop(key, 0)
                    if count == 0:
                        continue
                    ctx["stream_encode_active_s"] += batch_elapsed * count / len(batch)
                    ctx["ready_encode_batches"] += 1
                    _finalize_context_if_ready(ctx)

            if use_submit_worker:
                submit_thread = threading.Thread(
                    target=_submit_worker, name="concord-layer-encode-submit"
                )
                submit_thread.start()
            for ctx in layer_exchange_contexts:
                ctx["coordinator_start_s"] = coordinator_start_s
            cursor = 0
            network_frontier_recorded = False
            try:
                while True:
                    if use_submit_worker and inflight:
                        try:
                            completed = completion_queue.get_nowait()
                        except queue.Empty:
                            completed = None
                        if completed is not None:
                            _finish_batch(*completed)
                            coordinator_stats["submit_worker_busy_s"] += (
                                time.time() - inflight_started_s
                            )
                            inflight = False
                    for ctx in layer_exchange_contexts:
                        if ctx["errors"]:
                            raise RuntimeError("Concord layer exchange failed") from ctx["errors"][
                                0
                            ]
                        _finalize_context_if_ready(ctx)
                    network_complete = all(
                        ctx["done_event"].is_set() for ctx in layer_exchange_contexts
                    )
                    if network_complete and not network_frontier_recorded:
                        for ctx in layer_exchange_contexts:
                            with ctx["ready_lock"]:
                                encoded_keys = ctx["encoded_keys"]
                                reserved = reserved_keys[id(ctx)]
                                encoded_jobs = len(encoded_keys)
                                ready_keys = ctx["ready_queued_keys"] - encoded_keys - reserved
                                ready_jobs = len(ready_keys)
                                ready_bytes = sum(
                                    int(ctx["encode_specs"][key]["chunk_length"])
                                    for key in ready_keys
                                )
                                total_jobs = len(ctx["encode_specs"])
                            coordinator_stats["network_done_encoded_jobs"] += encoded_jobs
                            coordinator_stats["network_done_ready_jobs"] += ready_jobs
                            coordinator_stats["network_done_ready_bytes"] += ready_bytes
                            coordinator_stats["network_done_inflight_jobs"] += len(reserved)
                            coordinator_stats["network_done_not_ready_jobs"] += max(
                                0, total_jobs - encoded_jobs - ready_jobs - len(reserved)
                            )
                        network_frontier_recorded = True
                    if (
                        all(
                            _encoding_complete(ctx) and ctx["done_event"].is_set()
                            for ctx in layer_exchange_contexts
                        )
                        and not inflight
                    ):
                        break

                    pending_job_limit = sum(
                        max(
                            0,
                            len(ctx["encode_specs"])
                            - len(ctx["encoded_keys"])
                            - len(reserved_keys[id(ctx)]),
                        )
                        for ctx in layer_exchange_contexts
                    )
                    if inflight:
                        collect_t0 = time.time()
                        if staged_batch is None and pending_job_limit > 0:
                            stage_capacity = (
                                pending_job_limit if network_complete else global_batch_size
                            )
                            staged_batch, cursor = _collect_fair_batch(cursor, stage_capacity)
                            if staged_batch:
                                for ctx, sid, chunk_idx in staged_batch:
                                    reserved_keys[id(ctx)].add((int(sid), int(chunk_idx)))
                                coordinator_stats["inflight_collected_jobs"] += len(staged_batch)
                            else:
                                staged_batch = None
                        ready_during_inflight = sum(
                            ctx["ready_queue"].qsize() for ctx in layer_exchange_contexts
                        )
                        coordinator_stats["inflight_ready_jobs_max"] = max(
                            coordinator_stats["inflight_ready_jobs_max"], ready_during_inflight
                        )
                        coordinator_stats["collect_overlap_s"] += time.time() - collect_t0
                        try:
                            coordinator_wakeup.get(timeout=0.001)
                        except queue.Empty:
                            pass
                        continue

                    if staged_batch is not None:
                        batch = staged_batch
                        staged_batch = None
                        dispatch_capacity = len(batch)
                    elif network_complete:
                        dispatch_capacity = pending_job_limit
                        batch, cursor = _collect_fair_batch(cursor, dispatch_capacity)
                    elif adaptive_encode:
                        ready_backlog = sum(
                            ctx["ready_queue"].qsize() for ctx in layer_exchange_contexts
                        )
                        adaptive_limit = min(
                            pending_job_limit, global_batch_size * adaptive_batch_multiplier
                        )
                        dispatch_capacity = min(
                            adaptive_limit, max(global_batch_size, ready_backlog)
                        )
                        batch, cursor = _collect_fair_batch(cursor, dispatch_capacity)
                    else:
                        dispatch_capacity = global_batch_size
                        batch, cursor = _collect_fair_batch(cursor, dispatch_capacity)
                    if not batch:
                        incomplete_done = []
                        for ctx in layer_exchange_contexts:
                            if ctx["done_event"].is_set() and not _encoding_complete(ctx):
                                pending = sorted(
                                    key
                                    for key in ctx["encode_specs"]
                                    if key not in ctx["encoded_keys"]
                                    and key not in reserved_keys[id(ctx)]
                                )
                                if ctx["ready_queue"].empty() and pending and not inflight:
                                    incomplete_done.append((ctx, pending))
                        if incomplete_done:
                            ctx, pending = incomplete_done[0]
                            layer_name = ctx["prepared"]["result"].layer_name
                            raise RuntimeError(
                                f"Concord layer exchange encode incomplete for {layer_name}: "
                                f"pending stripe chunks {pending[:8]}"
                            )
                        coordinator_wakeup.get()
                        continue

                    if (
                        len(batch) < global_batch_size
                        and coalesce_window_s > 0.0
                        and not network_complete
                    ):
                        deadline = time.monotonic() + coalesce_window_s
                        while len(batch) < global_batch_size:
                            remaining_s = deadline - time.monotonic()
                            if remaining_s <= 0.0:
                                break
                            wait_t0 = time.monotonic()
                            try:
                                coordinator_wakeup.get(timeout=remaining_s)
                            except queue.Empty:
                                pass
                            coordinator_stats["coalesce_wait_s"] += time.monotonic() - wait_t0
                            more_jobs, cursor = _collect_fair_batch(
                                cursor, global_batch_size - len(batch)
                            )
                            batch.extend(more_jobs)
                    for ctx, sid, chunk_idx in batch:
                        reserved_keys[id(ctx)].add((int(sid), int(chunk_idx)))
                    batch_bytes = sum(
                        int(ctx["encode_specs"][(sid, chunk_idx)]["chunk_length"])
                        for ctx, sid, chunk_idx in batch
                    )
                    coordinator_stats["dispatch_capacity_sum"] += dispatch_capacity
                    submit_s = time.time()
                    if use_submit_worker:
                        submit_queue.put((batch, network_complete, batch_bytes, submit_s))
                        inflight = True
                        inflight_started_s = submit_s
                    else:
                        error = None
                        try:
                            _encode_layer_exchange_batch(native, batch)
                        except BaseException as exc:
                            error = exc
                        _finish_batch(batch, network_complete, batch_bytes, submit_s, error)
                for ctx in layer_exchange_contexts:
                    missing = set(ctx["encode_specs"]) - ctx["encoded_keys"]
                    if missing or reserved_keys[id(ctx)]:
                        raise RuntimeError(
                            f"Concord layer encode final validation failed: "
                            f"missing={len(missing)} reserved={len(reserved_keys[id(ctx)])}"
                        )
            except BaseException as exc:
                encode_errors.append(exc)
                for ctx in layer_exchange_contexts:
                    ctx["encode_done_event"].set()
            finally:
                if submit_thread is not None:
                    if inflight:
                        try:
                            completed = completion_queue.get(timeout=30.0)
                            _finish_batch(*completed)
                        except BaseException as exc:
                            if not encode_errors:
                                encode_errors.append(exc)
                    submit_queue.put(None)
                    submit_thread.join(timeout=30.0)
                    if submit_thread.is_alive() and not encode_errors:
                        encode_errors.append(
                            RuntimeError("Concord encode submit worker failed to stop")
                        )

        lx_encode_thread_start_t0 = time.time()
        encode_thread = threading.Thread(
            target=_encode_coordinator, name="concord-layer-encode-coordinator"
        )
        encode_thread.start()
        lx_encode_thread_start_s = time.time() - lx_encode_thread_start_t0

        lx_queue_put_t0 = time.time()
        if exchange_chunk_bytes == 0:
            for ctx in layer_exchange_contexts:
                for task in ctx["recv_tasks"]:
                    recv_queues[(int(task["peer_node"]), int(task["lane_id"]))].put((ctx, task))
                for task in ctx["send_tasks"]:
                    send_queues[(int(task["peer_node"]), int(task["lane_id"]))].put((ctx, task))
        else:
            send_queue_items: Dict[Tuple[int, int], List[Tuple[Dict[str, Any], Dict[str, Any]]]] = (
                {}
            )
            recv_queue_items: Dict[Tuple[int, int], List[Tuple[Dict[str, Any], Dict[str, Any]]]] = (
                {}
            )
            for ctx in layer_exchange_contexts:
                for task in ctx["recv_tasks"]:
                    key = (int(task["peer_node"]), int(task["lane_id"]))
                    recv_queue_items.setdefault(key, []).append((ctx, task))
                for task in ctx["send_tasks"]:
                    key = (int(task["peer_node"]), int(task["lane_id"]))
                    send_queue_items.setdefault(key, []).append((ctx, task))

            def _chunk_task_order(item: Tuple[Dict[str, Any], Dict[str, Any]]) -> Tuple[int, ...]:
                ctx, task = item
                if layer_frontier_order == "chunk_sid_layer":
                    return (
                        int(task["chunk_idx"]),
                        int(task["sid"]),
                        int(task["layer_batch_id"]),
                        int(task["batch_id"]),
                    )
                if layer_frontier_order == "critical_frontier":
                    spec = ctx["encode_specs"].get((int(task["sid"]), int(task["chunk_idx"])))
                    remote_deps = (
                        len(spec["remote_deps"])
                        if spec is not None
                        else int(task["critical_remote_deps"])
                    )
                    return (
                        remote_deps,
                        int(task["chunk_idx"]),
                        int(task["layer_batch_id"]),
                        int(task["sid"]),
                        int(task["batch_id"]),
                    )
                return (
                    int(task["chunk_idx"]),
                    int(task["layer_batch_id"]),
                    int(task["sid"]),
                    int(task["batch_id"]),
                )

            for key, items in send_queue_items.items():
                for item in sorted(items, key=_chunk_task_order):
                    send_queues[key].put(item)
            for key, items in recv_queue_items.items():
                for item in sorted(items, key=_chunk_task_order):
                    recv_queues[key].put(item)
        for q in send_queues.values():
            q.put(None)
        for q in recv_queues.values():
            q.put(None)
        lx_queue_put_s = time.time() - lx_queue_put_t0

        lx_join_t0 = time.time()
        for th in exchange_workers:
            th.join()
        lx_exchange_join_s = time.time() - lx_join_t0
        lx_encode_join_t0 = time.time()
        encode_thread.join()
        lx_encode_join_s = time.time() - lx_encode_join_t0
        if worker_errors:
            raise RuntimeError("Concord layer exchange worker failed") from worker_errors[0]
        if encode_errors:
            raise RuntimeError("Concord layer exchange encode failed") from encode_errors[0]

        layer_exchange_send_tasks = sum(len(ctx["send_tasks"]) for ctx in layer_exchange_contexts)
        layer_exchange_recv_tasks = sum(len(ctx["recv_tasks"]) for ctx in layer_exchange_contexts)
        layer_exchange_send_bytes = sum(
            int(task["size"]) for ctx in layer_exchange_contexts for task in ctx["send_tasks"]
        )
        layer_exchange_recv_bytes = sum(
            int(task["size"]) for ctx in layer_exchange_contexts for task in ctx["recv_tasks"]
        )
        gdr_send_tasks = sum(
            1
            for ctx in layer_exchange_contexts
            for task in ctx["send_tasks"]
            if task["send_from_gpu"]
        )
        gdr_send_bytes = sum(
            int(task["size"])
            for ctx in layer_exchange_contexts
            for task in ctx["send_tasks"]
            if task["send_from_gpu"]
        )
        lx_stage_pack_s = sum(
            float(ctx.get("stage_pack_s", 0.0)) for ctx in layer_exchange_contexts
        )
        lx_stage_pack_bytes = sum(
            int(ctx.get("stage_pack_bytes", 0)) for ctx in layer_exchange_contexts
        )
        lx_stage_pack_blocks = sum(
            int(ctx.get("stage_pack_blocks", 0)) for ctx in layer_exchange_contexts
        )
        lx_cpu_gather_s = 0.0
        lx_cpu_gather_bytes = 0
        lx_direct_sge_tasks = sum(
            1
            for ctx in layer_exchange_contexts
            for task in ctx["send_tasks"]
            if "block_indices" in task
        )
        lx_direct_sge_count = sum(
            len(task["block_indices"])
            for ctx in layer_exchange_contexts
            for task in ctx["send_tasks"]
            if "block_indices" in task
        )
        lx_direct_sge_bytes = sum(
            int(task["size"])
            for ctx in layer_exchange_contexts
            for task in ctx["send_tasks"]
            if "block_indices" in task
        )
        lx_mirror_ready_wait_sum_s = sum(
            float(ctx.get("mirror_ready_wait_sum_s", 0.0)) for ctx in layer_exchange_contexts
        )
        lx_mirror_ready_wait_max_s = max(
            (float(ctx.get("mirror_ready_wait_max_s", 0.0)) for ctx in layer_exchange_contexts),
            default=0.0,
        )
        for ctx in layer_exchange_contexts:
            ctx["d2h_end_event"].synchronize()
        lx_d2h_s = sum(
            float(ctx["d2h_start_event"].elapsed_time(ctx["d2h_end_event"])) / 1000.0
            for ctx in layer_exchange_contexts
        )
        lx_exchange_wait_sum_s = sum(
            float(ctx.get("exchange_wait_s", 0.0)) for ctx in layer_exchange_contexts
        )
        lx_exchange_wait_max_s = max(
            (float(ctx.get("exchange_wait_s", 0.0)) for ctx in layer_exchange_contexts), default=0.0
        )
        lx_encode_wall_sum_s = sum(
            float(ctx.get("encode_wall_s", 0.0)) for ctx in layer_exchange_contexts
        )
        lx_encode_wall_max_s = max(
            (float(ctx.get("encode_wall_s", 0.0)) for ctx in layer_exchange_contexts), default=0.0
        )
        lx_ready_encode_batches = sum(
            int(ctx.get("ready_encode_batches", 0)) for ctx in layer_exchange_contexts
        )
        lx_encode_coalesce_wait_s = float(coordinator_stats["coalesce_wait_s"])
        lx_encode_batch_dispatches = int(coordinator_stats["dispatches"])
        lx_encode_batch_jobs = int(coordinator_stats["jobs"])
        lx_encode_batch_bytes = int(coordinator_stats["bytes"])
        lx_encode_batch_max_jobs = int(coordinator_stats["max_jobs"])
        lx_encode_batch_max_bytes = int(coordinator_stats["max_bytes"])
        lx_network_active_dispatches = int(coordinator_stats["network_active_dispatches"])
        lx_network_active_jobs = int(coordinator_stats["network_active_jobs"])
        lx_network_active_bytes = int(coordinator_stats["network_active_bytes"])
        lx_network_done_encoded_jobs = int(coordinator_stats["network_done_encoded_jobs"])
        lx_network_done_ready_jobs = int(coordinator_stats["network_done_ready_jobs"])
        lx_network_done_ready_bytes = int(coordinator_stats["network_done_ready_bytes"])
        lx_network_done_not_ready_jobs = int(coordinator_stats["network_done_not_ready_jobs"])
        lx_network_done_inflight_jobs = int(coordinator_stats["network_done_inflight_jobs"])
        lx_collect_overlap_s = float(coordinator_stats["collect_overlap_s"])
        lx_submit_worker_busy_s = float(coordinator_stats["submit_worker_busy_s"])
        lx_inflight_ready_jobs_max = int(coordinator_stats["inflight_ready_jobs_max"])
        lx_inflight_collected_jobs = int(coordinator_stats["inflight_collected_jobs"])
        lx_tail_drain_dispatches = int(coordinator_stats["tail_drain_dispatches"])
        lx_tail_drain_jobs = int(coordinator_stats["tail_drain_jobs"])
        lx_tail_drain_bytes = int(coordinator_stats["tail_drain_bytes"])
        lx_encode_batch_avg_bytes = (
            float(lx_encode_batch_bytes) / float(lx_encode_batch_dispatches)
            if lx_encode_batch_dispatches
            else 0.0
        )
        lx_encode_batch_avg_occupancy = (
            float(lx_encode_batch_jobs) / float(coordinator_stats["dispatch_capacity_sum"])
            if coordinator_stats["dispatch_capacity_sum"]
            else 0.0
        )
        lx_ready_first_s = min(
            (
                float(ctx.get("ready_first_s", 0.0))
                for ctx in layer_exchange_contexts
                if float(ctx.get("ready_first_s", 0.0)) > 0.0
            ),
            default=0.0,
        )
        lx_ready_last_s = max(
            (float(ctx.get("ready_last_s", 0.0)) for ctx in layer_exchange_contexts), default=0.0
        )
        lx_layer_elapsed_max = max(
            (float(ctx.get("layer_elapsed", 0.0)) for ctx in layer_exchange_contexts), default=0.0
        )
        slow_layers = sorted(
            (
                (
                    float(ctx.get("layer_elapsed", 0.0)),
                    ctx["prepared"]["result"].layer_name,
                    float(ctx.get("exchange_wait_s", 0.0)),
                    float(ctx.get("encode_wall_s", 0.0)),
                    float(ctx.get("stage_pack_s", 0.0)),
                    len(ctx["send_tasks"]),
                    len(ctx["recv_tasks"]),
                )
                for ctx in layer_exchange_contexts
            ),
            reverse=True,
        )[:3]
        lx_slow_layers = ";".join(
            f"{name}:total={total:.3f},wait={wait:.3f},encode={enc:.3f},"
            f"stage={stage:.3f},send={send_n},recv={recv_n}"
            for total, name, wait, enc, stage, send_n, recv_n in slow_layers
        )

        for ctx in layer_exchange_contexts:
            prepared = ctx["prepared"]
            batch_id = int(prepared["batch_id"])
            result = prepared["result"]
            layer_elapsed = float(ctx.get("layer_elapsed", 0.0))
            layer_submit_times[batch_id] += layer_elapsed
            submit_total_s = max(submit_total_s, layer_elapsed)
            if _dbg or trace_save:
                group = prepared["group"]
                send_bytes = sum(len(v) for v in ctx["send_blocks"].values()) * int(
                    result.block_size
                )
                recv_bytes = sum(len(v) for v in ctx["recv_blocks"].values()) * int(
                    result.block_size
                )
                logger.info(
                    "CONCORD save layer-exchange profile rank=%d %s: bytes=%.2fMB pack=%.4fs "
                    "phase1=%.4fs exchange_encode=%.4fs send=%.2fMB recv=%.2fMB noncontig=%d "
                    "model_layer=%.2fMB optimizer_layer=%.2fMB common=%.2fMB",
                    rank,
                    result.layer_name,
                    group.total_bytes / 1e6,
                    prepared["pack_s"],
                    prepared["phase1_s"],
                    layer_elapsed,
                    send_bytes / 1e6,
                    recv_bytes / 1e6,
                    prepared["noncontig"],
                    prepared["model_bytes"] / 1e6,
                    prepared["optimizer_bytes"] / 1e6,
                    prepared["common_bytes"] / 1e6,
                )
    elif use_cross_layer_encode:
        stripe_wave_size = max(1, int(n))
        for stripe_wave_id, stripe_start in enumerate(range(0, num_stripes, stripe_wave_size)):
            stripe_end = min(stripe_start + stripe_wave_size, num_stripes)
            if trace_save:
                logger.info(
                    "CONCORD save trace rank=%d: submit stripe_wave=%d stripes=[%d,%d) layers=%d",
                    rank,
                    stripe_wave_id,
                    stripe_start,
                    stripe_end,
                    len(prepared_layers),
                )
            for prepared in prepared_layers:
                batch_id = int(prepared["batch_id"])
                submit_t0 = time.time()
                for sid in range(stripe_start, stripe_end):
                    _submit_prepared_sid(prepared, sid)
                layer_submit_times[batch_id] += time.time() - submit_t0
    else:
        for prepared in prepared_layers:
            batch_id = int(prepared["batch_id"])
            result = prepared["result"]
            submit_t0 = time.time()
            native.reset_layer()
            for sid in range(num_stripes):
                _submit_prepared_sid(prepared, sid)
            layer_submit_s = time.time() - submit_t0
            layer_submit_times[batch_id] += layer_submit_s
            submit_total_s += layer_submit_s

            layer_wait_s = 0.0
            wait_t0 = time.time()
            if _dbg:
                logger.info(
                    "CONCORD layer %s: wait_encode_only (deferred parity)", result.layer_name
                )
            native.wait_encode_only()
            layer_wait_s = time.time() - wait_t0
            wait_total_s += layer_wait_s

            if _dbg or trace_save:
                group = prepared["group"]
                logger.info(
                    "CONCORD save layer profile rank=%d %s: bytes=%.2fMB pack=%.4fs "
                    "phase1=%.4fs submit=%.4fs wait=%.4fs noncontig=%d "
                    "model_layer=%.2fMB optimizer_layer=%.2fMB common=%.2fMB",
                    rank,
                    result.layer_name,
                    group.total_bytes / 1e6,
                    prepared["pack_s"],
                    prepared["phase1_s"],
                    layer_submit_s,
                    layer_wait_s,
                    prepared["noncontig"],
                    prepared["model_bytes"] / 1e6,
                    prepared["optimizer_bytes"] / 1e6,
                    prepared["common_bytes"] / 1e6,
                )

    if use_cross_layer_encode:
        submit_total_s = sum(layer_submit_times.values())
        if _dbg or trace_save:
            for prepared in prepared_layers:
                batch_id = int(prepared["batch_id"])
                result = prepared["result"]
                group = prepared["group"]
                logger.info(
                    "CONCORD save layer profile rank=%d %s: bytes=%.2fMB pack=%.4fs "
                    "phase1=%.4fs submit=%.4fs wait=%.4fs noncontig=%d "
                    "model_layer=%.2fMB optimizer_layer=%.2fMB common=%.2fMB",
                    rank,
                    result.layer_name,
                    group.total_bytes / 1e6,
                    prepared["pack_s"],
                    prepared["phase1_s"],
                    layer_submit_times.get(batch_id, 0.0),
                    0.0,
                    prepared["noncontig"],
                    prepared["model_bytes"] / 1e6,
                    prepared["optimizer_bytes"] / 1e6,
                    prepared["common_bytes"] / 1e6,
                )

    if use_cross_layer_encode:
        wait_t0 = time.time()
        if _dbg or trace_save:
            logger.info(
                "CONCORD save: wait_encode_only for cross-layer batch layers=%d",
                len(encode_results),
            )
        native.wait_encode_only()
        wait_total_s += time.time() - wait_t0

    network_encode_s = submit_total_s + wait_total_s

    layer_exchange_send_tasks = locals().get("layer_exchange_send_tasks", 0)
    layer_exchange_recv_tasks = locals().get("layer_exchange_recv_tasks", 0)
    layer_exchange_send_bytes = locals().get("layer_exchange_send_bytes", 0)
    layer_exchange_recv_bytes = locals().get("layer_exchange_recv_bytes", 0)
    gdr_send_tasks = locals().get("gdr_send_tasks", 0)
    gdr_send_bytes = locals().get("gdr_send_bytes", 0)
    lx_stage_sync_s = locals().get("lx_stage_sync_s", 0.0)
    lx_stage_pack_s = locals().get("lx_stage_pack_s", 0.0)
    lx_stage_pack_bytes = locals().get("lx_stage_pack_bytes", 0)
    lx_stage_pack_blocks = locals().get("lx_stage_pack_blocks", 0)
    lx_cpu_gather_s = locals().get("lx_cpu_gather_s", 0.0)
    lx_cpu_gather_bytes = locals().get("lx_cpu_gather_bytes", 0)
    lx_d2h_s = locals().get("lx_d2h_s", 0.0)
    lx_direct_sge_tasks = locals().get("lx_direct_sge_tasks", 0)
    lx_direct_sge_count = locals().get("lx_direct_sge_count", 0)
    lx_direct_sge_bytes = locals().get("lx_direct_sge_bytes", 0)
    lx_mirror_ready_wait_sum_s = locals().get("lx_mirror_ready_wait_sum_s", 0.0)
    lx_mirror_ready_wait_max_s = locals().get("lx_mirror_ready_wait_max_s", 0.0)
    lx_exchange_wait_sum_s = locals().get("lx_exchange_wait_sum_s", 0.0)
    lx_exchange_wait_max_s = locals().get("lx_exchange_wait_max_s", 0.0)
    lx_encode_wall_sum_s = locals().get("lx_encode_wall_sum_s", 0.0)
    lx_encode_wall_max_s = locals().get("lx_encode_wall_max_s", 0.0)
    lx_slow_layers = locals().get("lx_slow_layers", "")
    lx_queue_setup_s = locals().get("lx_queue_setup_s", 0.0)
    lx_exchange_thread_start_s = locals().get("lx_exchange_thread_start_s", 0.0)
    lx_encode_thread_start_s = locals().get("lx_encode_thread_start_s", 0.0)
    lx_queue_put_s = locals().get("lx_queue_put_s", 0.0)
    lx_exchange_join_s = locals().get("lx_exchange_join_s", 0.0)
    lx_encode_join_s = locals().get("lx_encode_join_s", 0.0)
    lx_ready_encode_batches = locals().get("lx_ready_encode_batches", 0)
    lx_encode_coalesce_wait_s = locals().get("lx_encode_coalesce_wait_s", 0.0)
    lx_encode_batch_dispatches = locals().get("lx_encode_batch_dispatches", 0)
    lx_encode_batch_jobs = locals().get("lx_encode_batch_jobs", 0)
    lx_encode_batch_bytes = locals().get("lx_encode_batch_bytes", 0)
    lx_encode_batch_max_jobs = locals().get("lx_encode_batch_max_jobs", 0)
    lx_encode_batch_avg_bytes = locals().get("lx_encode_batch_avg_bytes", 0.0)
    lx_encode_batch_max_bytes = locals().get("lx_encode_batch_max_bytes", 0)
    lx_encode_batch_avg_occupancy = locals().get("lx_encode_batch_avg_occupancy", 0.0)
    lx_network_active_dispatches = locals().get("lx_network_active_dispatches", 0)
    lx_network_active_jobs = locals().get("lx_network_active_jobs", 0)
    lx_network_active_bytes = locals().get("lx_network_active_bytes", 0)
    lx_network_done_encoded_jobs = locals().get("lx_network_done_encoded_jobs", 0)
    lx_network_done_ready_jobs = locals().get("lx_network_done_ready_jobs", 0)
    lx_network_done_ready_bytes = locals().get("lx_network_done_ready_bytes", 0)
    lx_network_done_not_ready_jobs = locals().get("lx_network_done_not_ready_jobs", 0)
    lx_network_done_inflight_jobs = locals().get("lx_network_done_inflight_jobs", 0)
    lx_collect_overlap_s = locals().get("lx_collect_overlap_s", 0.0)
    lx_submit_worker_busy_s = locals().get("lx_submit_worker_busy_s", 0.0)
    lx_inflight_ready_jobs_max = locals().get("lx_inflight_ready_jobs_max", 0)
    lx_inflight_collected_jobs = locals().get("lx_inflight_collected_jobs", 0)
    lx_tail_drain_dispatches = locals().get("lx_tail_drain_dispatches", 0)
    lx_tail_drain_jobs = locals().get("lx_tail_drain_jobs", 0)
    lx_tail_drain_bytes = locals().get("lx_tail_drain_bytes", 0)
    lx_ready_first_s = locals().get("lx_ready_first_s", 0.0)
    lx_ready_last_s = locals().get("lx_ready_last_s", 0.0)
    lx_layer_elapsed_max = locals().get("lx_layer_elapsed_max", 0.0)

    # ---- aggregate parity phase: one transfer per physical peer/lane ----
    # Descriptors and parity buffers remain owned until aggregate transfer completion.
    # Disk checkpoints retain the completed context through the unified shard write.
    aggregate_parity_dispatch_t0 = time.time()
    aggregate_parity_descriptor, aggregate_parity_summary = _build_aggregate_parity_descriptor(
        manager, native, encode_results, str(checkpoint_dir), rank, write_to_disk
    )
    aggregate_parity_context = None
    aggregate_parity_dispatch_s = 0.0
    aggregate_parity_sync_foreground_s = 0.0
    aggregate_parity_prepare_s = 0.0
    aggregate_parity_submit_s = 0.0
    aggregate_parity_wait_s = 0.0
    if not _use_async_parity:
        aggregate_parity_context, aggregate_parity_summary = _prepare_and_submit_aggregate_parity(
            aggregate_parity_descriptor
        )
        aggregate_parity_sync_foreground_s = time.time() - aggregate_parity_dispatch_t0
        aggregate_parity_prepare_s = float(aggregate_parity_context["timings"]["prepare_s"])
        aggregate_parity_submit_s = float(aggregate_parity_context["timings"]["submit_s"])

    _mirror_t0 = time.time()
    native.wait_mirror_completion()
    _mirror_elapsed = time.time() - _mirror_t0
    if not _use_async_parity and hasattr(native, "start_mirror_worker"):
        native.start_mirror_worker()

    if not _use_async_parity:
        try:
            aggregate_parity_wait_s = _wait_aggregate_parity_context(aggregate_parity_context)
        except BaseException:
            aggregate_parity_context["disk_users_done"] = True
            _release_aggregate_parity_context(aggregate_parity_context)
            raise
        if not write_to_disk:
            _release_aggregate_parity_context(aggregate_parity_context)
            aggregate_parity_context["finished"] = True
        network_encode_s += aggregate_parity_sync_foreground_s
    if torch.cuda.is_available() and process_group is None:
        torch.cuda.synchronize()
    if world_size > 1:
        torch.distributed.barrier(group=process_group)
    has_native_timing = hasattr(native, "get_ft_timing_stats")
    native_timing = native.get_ft_timing_stats() if has_native_timing else {}
    if has_native_timing:
        mirror_submitted = int(native_timing.get("mirror_tasks_submitted", 0))
        mirror_completed = int(native_timing.get("mirror_tasks_completed", 0))
        mirror_failed = int(native_timing.get("mirror_tasks_failed", 0))
        if mirror_failed or mirror_completed != mirror_submitted:
            raise RuntimeError(
                f"Concord mirror incomplete: completed={mirror_completed} "
                f"submitted={mirror_submitted} failed={mirror_failed}"
            )

    # Dispatch only after mirror shutdown and timing collection. This keeps native
    # mirror/timing state single-owner while aggregate parity runs in the background.
    if _use_async_parity:
        aggregate_parity_dispatch_t0 = time.time()
        _start_async_aggregate_parity_writer(aggregate_parity_descriptor, debug=_dbg)
        aggregate_parity_dispatch_s = time.time() - aggregate_parity_dispatch_t0
    e2e_s = time.time() - e2e_t0
    if rank == 0:
        logger.info(
            "CONCORD aggregate parity: mode=direct-multi-sge generation=%d "
            "send_tasks=%d recv_tasks=%d send_segments=%d recv_segments=%d "
            "send_bytes=%d recv_bytes=%d async=%s p2_dispatch_s=%.6f",
            aggregate_parity_descriptor["generation"],
            aggregate_parity_summary["send_tasks"],
            aggregate_parity_summary["recv_tasks"],
            aggregate_parity_summary["send_segments"],
            aggregate_parity_summary["recv_segments"],
            aggregate_parity_summary["send_bytes"],
            aggregate_parity_summary["recv_bytes"],
            _use_async_parity,
            aggregate_parity_dispatch_s,
        )

    summary_fields = {
        "e2e_s": e2e_s,
        "network_encode_s": network_encode_s,
        "pack_total_s": pack_total_s,
        "source_address_setup_total_s": source_address_setup_total_s,
        # Compatibility timing key consumed by existing profiling tooling.
        "phase1_total_s": source_address_setup_total_s,
        "submit_total_s": submit_total_s,
        "wait_total_s": wait_total_s,
        "mirror_elapsed_s": _mirror_elapsed,
        "aggregate_parity_dispatch_s": aggregate_parity_dispatch_s,
        "aggregate_parity_prepare_s": aggregate_parity_prepare_s,
        "aggregate_parity_submit_s": aggregate_parity_submit_s,
        "aggregate_parity_wait_s": aggregate_parity_wait_s,
        "aggregate_parity_direct": 1.0,
        "aggregate_parity_send_segments": aggregate_parity_summary["send_segments"],
        "aggregate_parity_recv_segments": aggregate_parity_summary["recv_segments"],
        "aggregate_parity_send_bytes": aggregate_parity_summary["send_bytes"],
        "aggregate_parity_recv_bytes": aggregate_parity_summary["recv_bytes"],
        "layer_exchange_send_tasks": layer_exchange_send_tasks,
        "layer_exchange_recv_tasks": layer_exchange_recv_tasks,
        "layer_exchange_send_bytes": layer_exchange_send_bytes,
        "layer_exchange_recv_bytes": layer_exchange_recv_bytes,
        "gdr_enabled": float(concord_gdr),
        "gdr_send_tasks": gdr_send_tasks,
        "gdr_send_bytes": gdr_send_bytes,
        "lx_stage_sync_s": lx_stage_sync_s,
        "lx_stage_pack_s": lx_stage_pack_s,
        "lx_stage_pack_bytes": lx_stage_pack_bytes,
        "lx_stage_pack_blocks": lx_stage_pack_blocks,
        "lx_cpu_gather_s": lx_cpu_gather_s,
        "lx_cpu_gather_bytes": lx_cpu_gather_bytes,
        "lx_d2h_s": lx_d2h_s,
        "d2h_s": lx_d2h_s,
        "lx_direct_sge_tasks": lx_direct_sge_tasks,
        "lx_direct_sge_count": lx_direct_sge_count,
        "lx_direct_sge_bytes": lx_direct_sge_bytes,
        "lx_mirror_ready_wait_sum_s": lx_mirror_ready_wait_sum_s,
        "lx_mirror_ready_wait_max_s": lx_mirror_ready_wait_max_s,
        "lx_exchange_wait_sum_s": lx_exchange_wait_sum_s,
        "lx_exchange_wait_max_s": lx_exchange_wait_max_s,
        "lx_encode_wall_sum_s": lx_encode_wall_sum_s,
        "lx_encode_wall_max_s": lx_encode_wall_max_s,
        "lx_queue_setup_s": lx_queue_setup_s,
        "lx_exchange_thread_start_s": lx_exchange_thread_start_s,
        "lx_encode_thread_start_s": lx_encode_thread_start_s,
        "lx_queue_put_s": lx_queue_put_s,
        "lx_exchange_join_s": lx_exchange_join_s,
        "lx_encode_join_s": lx_encode_join_s,
        "lx_ready_encode_batches": lx_ready_encode_batches,
        "lx_encode_coalesce_wait_s": lx_encode_coalesce_wait_s,
        "lx_encode_batch_dispatches": lx_encode_batch_dispatches,
        "lx_encode_batch_jobs": lx_encode_batch_jobs,
        "lx_encode_batch_bytes": lx_encode_batch_bytes,
        "lx_encode_batch_max_jobs": lx_encode_batch_max_jobs,
        "lx_encode_batch_avg_bytes": lx_encode_batch_avg_bytes,
        "lx_encode_batch_max_bytes": lx_encode_batch_max_bytes,
        "lx_encode_batch_avg_occupancy": lx_encode_batch_avg_occupancy,
        "lx_network_active_dispatches": lx_network_active_dispatches,
        "lx_network_active_jobs": lx_network_active_jobs,
        "lx_network_active_bytes": lx_network_active_bytes,
        "lx_network_done_encoded_jobs": lx_network_done_encoded_jobs,
        "lx_network_done_ready_jobs": lx_network_done_ready_jobs,
        "lx_network_done_ready_bytes": lx_network_done_ready_bytes,
        "lx_network_done_not_ready_jobs": lx_network_done_not_ready_jobs,
        "lx_network_done_inflight_jobs": lx_network_done_inflight_jobs,
        "lx_collect_overlap_s": lx_collect_overlap_s,
        "lx_submit_worker_busy_s": lx_submit_worker_busy_s,
        "lx_inflight_ready_jobs_max": lx_inflight_ready_jobs_max,
        "lx_inflight_collected_jobs": lx_inflight_collected_jobs,
        "lx_tail_drain_dispatches": lx_tail_drain_dispatches,
        "lx_tail_drain_jobs": lx_tail_drain_jobs,
        "lx_tail_drain_bytes": lx_tail_drain_bytes,
        "lx_ready_first_s": lx_ready_first_s,
        "lx_ready_last_s": lx_ready_last_s,
        "lx_layer_elapsed_max": lx_layer_elapsed_max,
    }
    if has_native_timing:
        summary_fields.update(
            {
                "d2h_s": float(native_timing.get("d2h_s", 0.0)) + lx_d2h_s,
                "net_s": native_timing.get("net_s", 0.0),
                "encode_s": native_timing.get("encode_s", 0.0),
                "encode_wait_s": native_timing.get("encode_wait_s", 0.0),
                "encode_batch_dispatches": native_timing.get("encode_batch_dispatches", 0.0),
                "encode_batch_jobs": native_timing.get("encode_batch_jobs", 0.0),
                "encode_ec_calls": native_timing.get("encode_ec_calls", 0.0),
                "encode_pool_plan_s": native_timing.get("encode_pool_plan_s", 0.0),
                "encode_pool_barrier_s": native_timing.get("encode_pool_barrier_s", 0.0),
                "encode_worker_compute_max_sum_s": native_timing.get(
                    "encode_worker_compute_max_sum_s", 0.0
                ),
                "source_send_sum_s": native_timing.get("source_send_sum_s", 0.0),
                "source_send_max_s": native_timing.get("source_send_max_s", 0.0),
                "tagged_ack_wait_sum_s": native_timing.get("tagged_ack_wait_sum_s", 0.0),
                "tagged_ack_wait_max_s": native_timing.get("tagged_ack_wait_max_s", 0.0),
                "tagged_ack_wait_count": native_timing.get("tagged_ack_wait_count", 0.0),
                "enc_recv_sum_s": native_timing.get("enc_recv_sum_s", 0.0),
                "enc_recv_max_s": native_timing.get("enc_recv_max_s", 0.0),
                "source_send_tasks": native_timing.get("source_send_tasks", 0.0),
                "enc_recv_tasks": native_timing.get("enc_recv_tasks", 0.0),
                "source_send_bytes": native_timing.get("source_send_bytes", 0.0),
                "source_send_wr_count": native_timing.get("source_send_wr_count", 0.0),
                "source_send_sge_count": native_timing.get("source_send_sge_count", 0.0),
                "source_send_max_sge": native_timing.get("source_send_max_sge", 0.0),
                "enc_recv_bytes": native_timing.get("enc_recv_bytes", 0.0),
                "mirror_tasks_submitted": native_timing.get("mirror_tasks_submitted", 0.0),
                "mirror_bytes_submitted": native_timing.get("mirror_bytes_submitted", 0.0),
                "mirror_tasks_completed": native_timing.get("mirror_tasks_completed", 0.0),
                "mirror_bytes_completed": native_timing.get("mirror_bytes_completed", 0.0),
                "mirror_tasks_failed": native_timing.get("mirror_tasks_failed", 0.0),
                "mirror_bytes_failed": native_timing.get("mirror_bytes_failed", 0.0),
            }
        )
    summary = _timing_max_dict(summary_fields, process_group=process_group)
    if rank == 0:
        mirror_kinds = {
            manager.get_layer_stripe_bufs(result.layer_idx).mirror_buffer_kind
            for result in encode_results
        }
        canonical_mirror_kind = next(iter(mirror_kinds)) if len(mirror_kinds) == 1 else "mixed"
        prefer_torch_pinned = int(
            any(
                manager.get_layer_stripe_bufs(result.layer_idx).mirror_prefer_torch_pinned
                for result in encode_results
            )
        )
        summary["mode"] = "async" if _use_async_parity else "sync"
        summary["canonical_mirror_kind"] = canonical_mirror_kind
        summary["prefer_torch_pinned"] = prefer_torch_pinned
        logger.info(
            "CONCORD save layer-exchange transport (%(mode)s): "
            "gdr_enabled=%(gdr_enabled).0f gdr_send_tasks=%(gdr_send_tasks).0f "
            "gdr_send_bytes=%(gdr_send_bytes).0f "
            "canonical_mirror_kind=%(canonical_mirror_kind)s "
            "prefer_torch_pinned=%(prefer_torch_pinned)d",
            summary,
        )
        if has_native_timing:
            logger.info(
                "CONCORD save timing (%(mode)s): e2e_s=%(e2e_s).2fs "
                "d2h_s=%(d2h_s).2fs network_encode_s=%(network_encode_s).2fs "
                "net_s=%(net_s).2fs encode_s=%(encode_s).2fs encode_wait_s=%(encode_wait_s).2fs "
                "pool_plan_s=%(encode_pool_plan_s).4fs "
                "pool_barrier_s=%(encode_pool_barrier_s).4fs "
                "worker_compute_max_sum_s=%(encode_worker_compute_max_sum_s).4fs "
                "source_send_sum_s=%(source_send_sum_s).2fs "
                "source_send_max_s=%(source_send_max_s).2fs "
                "enc_recv_sum_s=%(enc_recv_sum_s).2fs enc_recv_max_s=%(enc_recv_max_s).2fs",
                summary,
            )
            logger.info(
                "CONCORD save detail (%(mode)s): pack_s=%(pack_total_s).2fs "
                "phase1_s=%(phase1_total_s).2fs submit_s=%(submit_total_s).2fs "
                "wait_s=%(wait_total_s).2fs mirror_wait_s=%(mirror_elapsed_s).2fs "
                "aggregate_parity_dispatch_s=%(aggregate_parity_dispatch_s).6fs "
                "aggregate_parity_prepare_s=%(aggregate_parity_prepare_s).3fs "
                "aggregate_parity_submit_s=%(aggregate_parity_submit_s).3fs "
                "aggregate_parity_wait_s=%(aggregate_parity_wait_s).3fs "
                "parity_direct=%(aggregate_parity_direct).0f "
                "p2_send_segments=%(aggregate_parity_send_segments).0f "
                "p2_recv_segments=%(aggregate_parity_recv_segments).0f "
                "p2_send_bytes=%(aggregate_parity_send_bytes).0f "
                "p2_recv_bytes=%(aggregate_parity_recv_bytes).0f "
                "layer_exchange_send_tasks=%(layer_exchange_send_tasks).0f "
                "layer_exchange_recv_tasks=%(layer_exchange_recv_tasks).0f "
                "layer_exchange_send_bytes=%(layer_exchange_send_bytes).0f "
                "layer_exchange_recv_bytes=%(layer_exchange_recv_bytes).0f "
                "gdr_enabled=%(gdr_enabled).0f gdr_send_tasks=%(gdr_send_tasks).0f "
                "gdr_send_bytes=%(gdr_send_bytes).0f "
                "lx_stage_pack_bytes=%(lx_stage_pack_bytes).0f "
                "lx_cpu_gather_s=%(lx_cpu_gather_s).4fs "
                "lx_cpu_gather_bytes=%(lx_cpu_gather_bytes).0f "
                "direct_sge_tasks=%(lx_direct_sge_tasks).0f "
                "direct_sge_count=%(lx_direct_sge_count).0f "
                "direct_sge_bytes=%(lx_direct_sge_bytes).0f "
                "mirror_ready_wait_sum_s=%(lx_mirror_ready_wait_sum_s).4fs "
                "mirror_ready_wait_max_s=%(lx_mirror_ready_wait_max_s).4fs "
                "coalesce_wait_s=%(lx_encode_coalesce_wait_s).6fs "
                "encode_batch_dispatches=%(lx_encode_batch_dispatches).0f "
                "encode_batch_jobs=%(lx_encode_batch_jobs).0f "
                "encode_batch_bytes=%(lx_encode_batch_bytes).0f "
                "encode_batch_max_jobs=%(lx_encode_batch_max_jobs).0f "
                "encode_batch_avg_bytes=%(lx_encode_batch_avg_bytes).0f "
                "encode_batch_max_bytes=%(lx_encode_batch_max_bytes).0f "
                "encode_batch_avg_occupancy=%(lx_encode_batch_avg_occupancy).3f "
                "network_active_dispatches=%(lx_network_active_dispatches).0f "
                "network_active_jobs=%(lx_network_active_jobs).0f "
                "network_active_bytes=%(lx_network_active_bytes).0f "
                f"frontier_order={layer_frontier_order} "
                "network_done_encoded_jobs=%(lx_network_done_encoded_jobs).0f "
                "network_done_ready_jobs=%(lx_network_done_ready_jobs).0f "
                "network_done_ready_bytes=%(lx_network_done_ready_bytes).0f "
                "network_done_not_ready_jobs=%(lx_network_done_not_ready_jobs).0f "
                "network_done_inflight_jobs=%(lx_network_done_inflight_jobs).0f "
                "collect_overlap_s=%(lx_collect_overlap_s).6f "
                "submit_worker_busy_s=%(lx_submit_worker_busy_s).6f "
                "inflight_ready_jobs_max=%(lx_inflight_ready_jobs_max).0f "
                "inflight_collected_jobs=%(lx_inflight_collected_jobs).0f "
                "tail_drain_dispatches=%(lx_tail_drain_dispatches).0f "
                "tail_drain_jobs=%(lx_tail_drain_jobs).0f "
                "tail_drain_bytes=%(lx_tail_drain_bytes).0f "
                "mirror_tasks=%(mirror_tasks_completed).0f/%(mirror_tasks_submitted).0f "
                "mirror_bytes=%(mirror_bytes_completed).0f/%(mirror_bytes_submitted).0f "
                "mirror_failed_tasks=%(mirror_tasks_failed).0f "
                "mirror_failed_bytes=%(mirror_bytes_failed).0f",
                summary,
            )
            if _dbg or trace_save:
                logger.info(
                    "CONCORD save native tasks (%(mode)s): "
                    "source_send_tasks=%(source_send_tasks).0f "
                    "enc_recv_tasks=%(enc_recv_tasks).0f source_send_bytes=%(source_send_bytes).0f "
                    "enc_recv_bytes=%(enc_recv_bytes).0f "
                    "source_send_wr_count=%(source_send_wr_count).0f "
                    "source_send_sge_count=%(source_send_sge_count).0f "
                    "source_send_max_sge=%(source_send_max_sge).0f "
                    "tagged_ack_wait_sum_s=%(tagged_ack_wait_sum_s).4fs "
                    "tagged_ack_wait_max_s=%(tagged_ack_wait_max_s).4fs "
                    "tagged_ack_wait_count=%(tagged_ack_wait_count).0f",
                    summary,
                )
                logger.info(
                    "CONCORD save submit detail (%(mode)s): queue_setup_s=%(lx_queue_setup_s).4fs "
                    "exchange_thread_start_s=%(lx_exchange_thread_start_s).4fs "
                    "encode_thread_start_s=%(lx_encode_thread_start_s).4fs "
                    "queue_put_s=%(lx_queue_put_s).4fs exchange_join_s=%(lx_exchange_join_s).4fs "
                    "encode_join_s=%(lx_encode_join_s).4fs "
                    "ready_batches=%(lx_ready_encode_batches).0f "
                    "ready_first_s=%(lx_ready_first_s).4fs ready_last_s=%(lx_ready_last_s).4fs "
                    "layer_elapsed_max_s=%(lx_layer_elapsed_max).4fs",
                    summary,
                )
                logger.info(
                    "CONCORD save stage detail (%(mode)s): stage_pack_s=%(lx_stage_pack_s).4fs "
                    "stage_sync_s=%(lx_stage_sync_s).4fs "
                    "stage_pack_bytes=%(lx_stage_pack_bytes).0f "
                    "stage_pack_blocks=%(lx_stage_pack_blocks).0f "
                    "canonical_d2h_s=%(lx_d2h_s).4fs cpu_gather_s=%(lx_cpu_gather_s).4fs "
                    "cpu_gather_bytes=%(lx_cpu_gather_bytes).0f "
                    "exchange_wait_sum_s=%(lx_exchange_wait_sum_s).4fs "
                    "exchange_wait_max_s=%(lx_exchange_wait_max_s).4fs "
                    "encode_wall_sum_s=%(lx_encode_wall_sum_s).4fs "
                    "encode_wall_max_s=%(lx_encode_wall_max_s).4fs",
                    summary,
                )
                logger.info("CONCORD save slow layers (%s): %s", summary["mode"], lx_slow_layers)
        else:
            logger.info(
                "CONCORD save timing (%(mode)s): e2e_s=%(e2e_s).2fs "
                "network_encode_s=%(network_encode_s).2fs "
                "native_breakdown=unavailable",
                summary,
            )

    if _use_async_parity and write_to_disk:
        aggregate_parity_context = _wait_async_aggregate_parity_writer(
            aggregate_parity_descriptor, debug=_dbg, rank=rank
        )
    if write_to_disk:
        import concurrent.futures

        try:
            with concurrent.futures.ThreadPoolExecutor(max_workers=2) as executor:
                shard_futures = [
                    executor.submit(
                        _save_concord_stripe_files,
                        manager,
                        str(checkpoint_dir),
                        rank,
                        num_stripes,
                        encode_results,
                        True,
                        True,
                    ),
                    executor.submit(
                        _write_concord_aggregate_parity_files,
                        str(checkpoint_dir),
                        rank,
                        aggregate_parity_context["recv_segments"],
                    ),
                ]
                for future in shard_futures:
                    future.result()
        finally:
            aggregate_parity_context["disk_users_done"] = True
            _release_aggregate_parity_context(aggregate_parity_context)
    elif not _use_async_parity:
        _finish_aggregate_parity_context(aggregate_parity_context, debug=_dbg)

    groups_by_name = {
        (f"layer_{group.layer_idx}" if group.layer_idx >= 0 else "layer_common"): group
        for group in layer_groups
    }
    for result in encode_results:
        group = groups_by_name.get(result.layer_name)
        model_tensor_keys = []
        optimizer_tensor_keys = []
        for info in result.tensor_infos:
            key = getattr(info, "key", "")
            ownership = _classify_concord_tensor(key, optimizer_layer_map)
            if result.layer_idx >= 0 and ownership.kind in ("model_layer", "model_common"):
                model_tensor_keys.append(key)
            elif result.layer_idx >= 0 and ownership.kind in (
                "optimizer_layer",
                "optimizer_common",
            ):
                optimizer_tensor_keys.append(key)
        local_layer_order.append(result.layer_name)
        layer_distributed_common_keys = sorted(
            (group.distributed_common_keys or []) if group is not None else []
        )
        distributed_common_keys.update(layer_distributed_common_keys)
        local_layer_metadata[result.layer_name] = {
            "block_size": result.block_size,
            "actual_tensor_size": result.total_bytes,
            "tensor_infos": copy.deepcopy(result.tensor_infos),
            "model_tensor_keys": model_tensor_keys,
            "optimizer_tensor_keys": optimizer_tensor_keys,
            "contains_optimizer_state": bool(optimizer_tensor_keys),
            "distributed_common_keys": layer_distributed_common_keys,
        }
        if write_to_disk:
            layer_main = checkpoint_dir / result.layer_name / f"concord_layer_main_rank{rank}.pt"
            torch.save(
                {
                    "version": 3,
                    "format": "concord_torch_legacy",
                    "rank": rank,
                    "layer_name": result.layer_name,
                    "n": n,
                    "k": int(manager.concord_k),
                    "m": int(manager.concord_m),
                    "active_width": int(manager.concord_active_width),
                    "num_stripes": num_stripes,
                    "block_size": result.block_size,
                    "rank_in_group": rg,
                    "gdr": concord_gdr,
                    "tensor_infos": result.tensor_infos,
                    "actual_tensor_size": result.total_bytes,
                },
                layer_main,
            )

    torch.distributed.barrier(group=process_group)

    # 6. Write metadata-only main file (data_len=0; tensor payload lives in layer CNBK shards).
    main_file = checkpoint_dir / f"concord_main_rank{rank}.pt"
    from megatron.training.legacy_io_utils import MAGIC_CONCORD, write_main_prepared

    # restore global offsets (per-layer encode clobbered them with local offsets)
    for info in decomposed.tensor_infos:
        info.offset = _global_offsets[id(info)]

    t_meta = time.time()
    global _cached_all_tensor_infos, _cached_all_layer_order
    global _cached_all_layer_metadata, _cached_all_actual_tensor_sizes
    global _cached_all_optimizer_layer_maps
    if _cached_all_tensor_infos is None:
        (all_tensor_infos, all_layer_order, all_layer_metadata, all_optimizer_layer_maps) = (
            _exchange_concord_group_metadata(
                decomposed.tensor_infos,
                local_layer_order,
                local_layer_metadata,
                optimizer_layer_map,
                process_group=process_group,
            )
        )
        all_actual_tensor_sizes = {
            r: tensor_layout_size(infos) for r, infos in all_tensor_infos.items()
        }
        _cached_all_tensor_infos = all_tensor_infos
        _cached_all_layer_order = all_layer_order
        _cached_all_layer_metadata = all_layer_metadata
        _cached_all_actual_tensor_sizes = all_actual_tensor_sizes
        _cached_all_optimizer_layer_maps = all_optimizer_layer_maps
        if _dbg:
            logger.info(
                "Concord save: group metadata exchange %.3fs (ranks=%d)",
                time.time() - t_meta,
                len(all_tensor_infos),
            )
    else:
        all_tensor_infos = _cached_all_tensor_infos
        all_layer_order = _cached_all_layer_order
        all_layer_metadata = _cached_all_layer_metadata
        all_actual_tensor_sizes = _cached_all_actual_tensor_sizes
        all_optimizer_layer_maps = _cached_all_optimizer_layer_maps
        if _dbg:
            logger.info(
                "Concord save: group metadata exchange (cached) %.3fs", time.time() - t_meta
            )

    meta1 = pickle.dumps(decomposed.non_tensor_data)
    meta2 = pickle.dumps(decomposed.tensor_infos)
    extra = pickle.dumps(
        {
            "version": 3,
            "format": "concord_torch_legacy",
            "rank": rank,
            "group_id": manager.group_id,
            "rank_in_group": rg,
            "poa_path": manager.get_resolved_table_path() or native.path(),
            "n": n,
            "k": int(manager.concord_k),
            "m": int(manager.concord_m),
            "active_width": int(manager.concord_active_width),
            "num_stripes": num_stripes,
            "num_layers": num_layers,
            "block_size": block_size,
            "gdr": concord_gdr,
            "actual_tensor_size": total_tensor_size,
            "flat_key_roots": list(flat_key_roots) if flat_key_roots else [],
            "state_dict_keys": list(state_dict.keys()),
            "group_member_ranks": manager.group_member_ranks,
            "node_slot_to_global_rank": manager.node_slot_to_global_rank,
            "layer_names": local_layer_order,
            "all_tensor_infos": all_tensor_infos,
            "all_layer_order": all_layer_order,
            "all_layer_metadata": all_layer_metadata,
            "all_actual_tensor_sizes": all_actual_tensor_sizes,
            "all_optimizer_layer_maps": all_optimizer_layer_maps,
            "optimizer_layer_map": optimizer_layer_map,
            "distributed_common_keys": sorted(distributed_common_keys),
        }
    )
    if write_to_disk:
        write_main_prepared(str(main_file), MAGIC_CONCORD, meta1, meta2, extra, memoryview(b""), 0)

    if _dbg:
        logger.info(
            "Concord save: done rank=%d node=%d gdr=%s layers=%d file=%s "
            "(metadata-only, write_to_disk=%s)",
            rank,
            my_node,
            concord_gdr,
            num_layers,
            main_file,
            write_to_disk,
        )

    del _global_offsets

    if world_size > 1:
        torch.distributed.barrier(group=process_group)

    if _dbg:
        logger.info(
            "Concord save: native module and save buffers kept alive for reuse (rank=%d)", rank
        )


# ---------------------------------------------------------------------------
# Hardware recovery helpers
# ---------------------------------------------------------------------------


def _read_cnbk_header(file, filepath: str) -> Tuple[int, int, int, int, int]:
    """Read and validate the fixed 32-byte CNBK header."""
    header = file.read(32)
    if len(header) != 32:
        raise RuntimeError(
            f"Concord load: short CNBK header in {filepath}: got {len(header)} bytes"
        )
    magic, stripe_id, role, parity_index, data_size, block_size = struct.unpack("<4sIIIQQ", header)
    if magic != b"CNBK":
        raise RuntimeError(f"Concord load: invalid CNBK magic in {filepath}")
    if int(data_size) > int(block_size):
        raise RuntimeError(
            "Concord load: CNBK data_size exceeds block_size in "
            f"{filepath}: data_size={data_size} block_size={block_size}"
        )
    return (int(stripe_id), int(role), int(parity_index), int(data_size), int(block_size))


def _read_cnbk_payload_into(file, dst: torch.Tensor, size: int, filepath: str) -> None:
    """Read exactly size CNBK payload bytes into dst."""
    if size <= 0:
        return
    bytes_read = file.readinto(dst[:size].numpy())
    if bytes_read != size:
        raise RuntimeError(
            f"Concord load: short CNBK payload in {filepath}: "
            f"expected {size} bytes, got {bytes_read}"
        )


def _read_frbk_block(filepath: str) -> Optional[torch.Tensor]:
    """Read a CNBK-format per-stripe block file as a CPU uint8 tensor."""
    path = Path(filepath)
    if not path.is_file():
        return None
    with open(path, "rb") as file:
        _stripe_id, _role, _parity_index, data_size, _block_size = _read_cnbk_header(file, filepath)
        data = torch.empty(data_size, dtype=torch.uint8)
        _read_cnbk_payload_into(file, data, data_size, filepath)
    return data


def _read_frbk_block_into(dst: torch.Tensor, filepath: str) -> int:
    """Read a CNBK payload directly into dst. Returns bytes written."""
    path = Path(filepath)
    if not path.is_file():
        return 0
    with open(path, "rb") as file:
        _stripe_id, _role, _parity_index, data_size, _block_size = _read_cnbk_header(file, filepath)
        ncopy = min(data_size, int(dst.numel()))
        _read_cnbk_payload_into(file, dst, ncopy, filepath)
        return ncopy


def _read_frbk_range_into(dst: torch.Tensor, filepath: str, payload_offset: int, size: int) -> int:
    """Read a byte range from a CNBK payload directly into dst."""
    if size <= 0:
        return 0
    if payload_offset < 0:
        raise RuntimeError(
            f"Concord load: negative CNBK payload offset {payload_offset} for {filepath}"
        )
    path = Path(filepath)
    if not path.is_file():
        return 0
    with open(path, "rb") as file:
        _stripe_id, _role, _parity_index, data_size, _block_size = _read_cnbk_header(file, filepath)
        if payload_offset >= data_size:
            return 0
        ncopy = min(int(size), data_size - int(payload_offset), int(dst.numel()))
        if ncopy > 0:
            file.seek(int(payload_offset), os.SEEK_CUR)
            _read_cnbk_payload_into(file, dst, ncopy, filepath)
        return ncopy


def _stripe_block_path(
    checkpoint_dir: Path,
    layer_name: str,
    stripe_id: int,
    shard_owner_rank: int,
    stripe_role: int,
    parity_index: Optional[int] = None,
) -> Path:
    """Return the path for a source or explicitly indexed parity shard."""
    stripe_dir = checkpoint_dir / layer_name / f"stripe_{stripe_id}"
    if stripe_role == int(StripeRole.SOURCE):
        return stripe_dir / f"concord_shard_rank{shard_owner_rank}.pt"
    if parity_index is None:
        plan = ConcordManager().stripe_plans[int(stripe_id)]
        parity_index = 0 if stripe_role == int(StripeRole.ENCODER) else int(plan.parity_index)
    return stripe_dir / (
        f"concord_shard_rank{shard_owner_rank}{_parity_shard_suffix(parity_index)}.pt"
    )


def _read_stripe_block(
    checkpoint_dir: Path, layer_name: str, stripe_id: int, shard_owner_rank: int, stripe_role: int
) -> Optional[torch.Tensor]:
    """Read a stripe shard from a specific checkpoint directory."""
    filepath = _stripe_block_path(
        checkpoint_dir, layer_name, stripe_id, shard_owner_rank, stripe_role
    )
    return _read_frbk_block(str(filepath))


def _assert_concord_main_metadata_only(main_path: Path) -> None:
    """Reject legacy main files that embed tensor payload (pre-metadata-only save)."""
    from megatron.training.legacy_io_utils import (
        _HEADER_MAGIC_LEN,
        MAGIC_CONCORD,
        _read_header,
        is_raw_format,
    )

    if is_raw_format(str(main_path), MAGIC_CONCORD):
        with open(main_path, "rb") as f:
            magic = f.read(_HEADER_MAGIC_LEN)
            if magic != MAGIC_CONCORD:
                return
            _, _, data_len = _read_header(f)
            if data_len > 0:
                raise RuntimeError(
                    f"Concord load: main file {main_path} has data_len={data_len} "
                    "(legacy payload format). Re-save with metadata-only main + CNBK blocks."
                )
        return
    payload = torch.load(main_path, map_location="cpu", weights_only=False)
    tb = payload.get("tensor_buffer")
    if torch.is_tensor(tb) and tb.numel() > 0:
        raise RuntimeError(
            f"Concord load: main file {main_path} contains tensor_buffer "
            "(legacy format). Re-save with metadata-only main + CNBK blocks."
        )


def _concord_coding_layout(metadata: Dict[str, Any], context: str) -> Dict[str, int]:
    """Validate and return the v3 Concord coding layout."""
    try:
        version = int(metadata.get("version", -1))
    except (TypeError, ValueError) as exc:
        raise RuntimeError(
            f"Concord load: invalid metadata version in {context}: " f"{metadata.get('version')!r}"
        ) from exc
    if version != 3:
        raise RuntimeError(
            f"Concord load: {context} requires metadata version 3, "
            f"got {metadata.get('version')!r}"
        )
    if metadata.get("format") != "concord_torch_legacy":
        raise RuntimeError(f"Concord load: invalid format in {context}: {metadata.get('format')!r}")
    try:
        layout = {
            "n": int(metadata["n"]),
            "k": int(metadata["k"]),
            "m": int(metadata["m"]),
            "active_width": int(metadata["active_width"]),
        }
    except (KeyError, TypeError, ValueError) as exc:
        raise RuntimeError(f"Concord load: invalid coding layout in {context}") from exc
    if any(layout[key] <= 0 for key in ("n", "k", "m", "active_width")):
        raise RuntimeError(
            f"Concord load: coding layout values must be positive in {context}: {layout}"
        )
    if layout["active_width"] != layout["k"] + layout["m"]:
        raise RuntimeError(f"Concord load: active_width must equal k + m in {context}: {layout}")
    if layout["active_width"] > layout["n"]:
        raise RuntimeError(f"Concord load: active_width exceeds n in {context}: {layout}")
    return layout


def _validate_concord_layer_metadata(
    layer_metadata: Dict[str, Any], main_layout: Dict[str, int], layer_main_path: Path
) -> None:
    """Require layer metadata to use the same v3 coding layout as main."""
    layer_layout = _concord_coding_layout(layer_metadata, str(layer_main_path))
    if layer_layout != main_layout:
        raise RuntimeError(
            "Concord load: layer metadata coding layout does not match main: "
            f"path={layer_main_path} layer={layer_layout} main={main_layout}"
        )


def _read_local_concord_main_payload(
    checkpoint_dir: Path, rank: int, load_tensor_buffer: bool = False
) -> Dict[str, Any]:
    """Read this rank's main.pt from local disk only (no collective)."""
    main_path = checkpoint_dir / f"concord_main_rank{rank}.pt"
    if not main_path.is_file():
        raise FileNotFoundError(f"Concord legacy: missing main file {main_path}")
    if load_tensor_buffer:
        raise RuntimeError(
            "Concord load: load_tensor_buffer=True is no longer supported; "
            "assemble from local CNBK SOURCE blocks instead."
        )
    _assert_concord_main_metadata_only(main_path)
    from megatron.training.legacy_io_utils import (
        MAGIC_CONCORD,
        is_raw_format,
        read_raw_checkpoint_metadata,
    )

    if is_raw_format(str(main_path), MAGIC_CONCORD):
        payload = read_raw_checkpoint_metadata(str(main_path), MAGIC_CONCORD)
    else:
        payload = torch.load(main_path, map_location="cpu", weights_only=False)
        payload["tensor_buffer"] = None
    _concord_coding_layout(payload, str(main_path))
    return payload


def _load_concord_main_payload(
    checkpoint_dir: Path, rank: int, world_size: int, load_tensor_buffer: bool = False
) -> Dict[str, Any]:
    """Load main payload; recover failed-rank metadata from group fields in main."""
    main_path = checkpoint_dir / f"concord_main_rank{rank}.pt"
    local_payload: Optional[Dict[str, Any]] = None
    local_error: Optional[str] = None
    if main_path.is_file():
        try:
            local_payload = _read_local_concord_main_payload(
                checkpoint_dir, rank, load_tensor_buffer=load_tensor_buffer
            )
        except Exception as exc:
            local_error = f"{type(exc).__name__}: {exc}"

    if local_error is not None:
        raise RuntimeError(f"Concord legacy: failed reading main file {main_path}: {local_error}")

    if world_size <= 1 or not torch.distributed.is_initialized():
        if local_payload is None:
            raise FileNotFoundError(f"Concord legacy: missing main file {main_path}")
        return local_payload

    if local_payload is not None:
        stripped = {k: v for k, v in local_payload.items() if k != "tensor_buffer"}
    else:
        stripped = None

    gathered: List[Optional[Dict[str, Any]]] = [None] * world_size
    torch.distributed.all_gather_object(gathered, stripped)

    if local_payload is not None:
        return local_payload

    for src_rank, payload in enumerate(gathered):
        if payload is None:
            continue
        resolved = dict(payload)
        all_ti = resolved.get("all_tensor_infos")
        if all_ti and rank in all_ti:
            if _concord_debug_enabled():
                logger.debug(
                    "Concord legacy: concord_main_rank%d.pt missing locally; "
                    "recovered tensor_infos from rank %d",
                    rank,
                    src_rank,
                )
            resolved["tensor_infos"] = all_ti[rank]
            all_sizes = resolved.get("all_actual_tensor_sizes", {})
            if rank in all_sizes:
                resolved["actual_tensor_size"] = all_sizes[rank]
            else:
                resolved["actual_tensor_size"] = tensor_layout_size(all_ti[rank])
            resolved["tensor_buffer"] = None
            return resolved
        if "tensor_infos" in resolved:
            logger.warning(
                "Concord legacy: using rank %d tensor_infos as fallback for rank %d "
                "(old checkpoint without all_tensor_infos)",
                src_rank,
                rank,
            )
            resolved["tensor_buffer"] = None
            return resolved

    raise FileNotFoundError(
        f"Concord legacy: concord_main_rank{rank}.pt missing on all ranks under {checkpoint_dir}"
    )


def _optimizer_layer_map_for_rank(main_payload: Dict[str, Any], rank: int) -> Dict[str, int]:
    all_maps = main_payload.get("all_optimizer_layer_maps") or {}
    rank_map = all_maps.get(rank)
    if rank_map is None:
        rank_map = all_maps.get(str(rank))
    if isinstance(rank_map, dict):
        return rank_map
    fallback = main_payload.get("optimizer_layer_map", {})
    return fallback if isinstance(fallback, dict) else {}


def _concord_metadata_from_payload(
    main_payload: Dict[str, Any], failed_rank: Optional[int]
) -> Tuple[Dict[int, List[Any]], Dict[int, List[str]], Dict[int, Dict[str, Dict[str, Any]]]]:
    """Return group metadata dicts keyed by global rank (from main extra fields)."""
    all_tensor_infos = main_payload.get("all_tensor_infos") or {}
    all_layer_order = main_payload.get("all_layer_order") or {}
    all_layer_metadata = main_payload.get("all_layer_metadata") or {}

    if all_tensor_infos and all_layer_order and all_layer_metadata:
        return all_tensor_infos, all_layer_order, all_layer_metadata

    # Backward compat: single-rank fields only.
    rank = int(main_payload.get("rank", 0))
    layer_names = main_payload.get("layer_names", [])
    if not all_tensor_infos and main_payload.get("tensor_infos") is not None:
        all_tensor_infos = {rank: main_payload["tensor_infos"]}
    if not all_layer_order and layer_names:
        all_layer_order = {rank: list(layer_names)}
    if not all_layer_metadata and failed_rank is not None:
        logger.warning(
            "Concord recovery: checkpoint missing all_layer_metadata; "
            "per-layer metadata may be incomplete"
        )
    return all_tensor_infos, all_layer_order, all_layer_metadata


def _read_local_layer_metadata(
    checkpoint_dir: Path, layer_name: str, rank: int
) -> Optional[Dict[str, Any]]:
    """Read per-layer metadata file for this rank, if present."""
    layer_main_path = checkpoint_dir / layer_name / f"concord_layer_main_rank{rank}.pt"
    if not layer_main_path.is_file():
        return None
    return torch.load(layer_main_path, map_location="cpu", weights_only=False)


def _resolve_layer_block_size(
    rank: int,
    layer_name: str,
    all_layer_metadata: Dict[int, Dict[str, Dict[str, Any]]],
    saved_block_size: int,
) -> int:
    """Per-layer adaptive block size from group metadata (matches save/preload)."""
    meta = all_layer_metadata.get(rank, {}).get(layer_name, {})
    return int(meta.get("block_size", saved_block_size) or saved_block_size)


def _max_layer_block_size(
    rank: int,
    all_layer_order: Dict[int, List[str]],
    all_layer_metadata: Dict[int, Dict[str, Dict[str, Any]]],
    saved_block_size: int,
) -> int:
    """Largest adaptive block_size across this rank's encode layers."""
    max_bs = saved_block_size
    for layer_name in all_layer_order.get(rank, []):
        max_bs = max(
            max_bs,
            _resolve_layer_block_size(rank, layer_name, all_layer_metadata, saved_block_size),
        )
    return max_bs


def _recovery_common_wave_size(n: int) -> int:
    """Return the role-independent recovery wave size for every POA rank."""
    max_concurrency = max((n - 1) * int(ConcordManager().concord_k), 1)
    configured = os.environ.get("CONCORD_RECOVERY_CONCURRENCY")
    if configured is None:
        return max_concurrency
    try:
        return max(1, min(int(configured), max_concurrency))
    except ValueError as exc:
        raise RuntimeError(
            "Concord recovery: CONCORD_RECOVERY_CONCURRENCY must be an integer"
        ) from exc


def _allocate_recovery_buf_pool(
    native,
    n: int,
    max_block_size: int,
    is_failed: bool,
    is_decoder: bool,
    is_helper: bool,
    dual_failure: bool = False,
    concurrency_override: Optional[int] = None,
) -> Optional[_RecoveryBufPool]:
    """Pre-allocate stripe recovery buffers once before the per-layer network loop."""
    num_helper = max(int(ConcordManager().concord_k) - 1, 0)
    num_source_stripes = (n - 1) * int(ConcordManager().concord_k)
    need_pool = is_failed or is_decoder or is_helper
    if not need_pool:
        return None

    # Global recovery submit can keep windows from multiple layers in flight.
    # Allocate and register all temporary slots once up front; do not allocate
    # per-window in the network path.
    max_concurrency = max(num_source_stripes, 1)
    if concurrency_override is not None:
        concurrency = max(1, min(int(concurrency_override), max_concurrency))
    else:
        concurrency = _recovery_common_wave_size(n)
    decoder_recv_buf_slots: List[List[torch.Tensor]] = []
    if is_decoder and num_helper > 0:
        decoder_recv_buf_slots = [
            [
                allocate_hugepage_tensor(max_block_size, fallback_pin_memory=True)
                for _ in range(num_helper)
            ]
            for _ in range(concurrency)
        ]

    failed_recv_bufs = (
        [
            allocate_hugepage_tensor(max_block_size, fallback_pin_memory=True)
            for _ in range(concurrency)
        ]
        if is_failed
        else []
    )
    decoder_recovered_bufs = (
        [
            allocate_hugepage_tensor(max_block_size, fallback_pin_memory=True)
            for _ in range(concurrency)
        ]
        if is_decoder
        else []
    )
    decoder_recovered_buf2s = (
        [
            allocate_hugepage_tensor(max_block_size, fallback_pin_memory=True)
            for _ in range(concurrency)
        ]
        if is_decoder and dual_failure
        else []
    )

    decoder_recv_bufs = decoder_recv_buf_slots[0] if decoder_recv_buf_slots else []
    failed_recv_buf = failed_recv_bufs[0] if failed_recv_bufs else None
    decoder_recovered_buf = decoder_recovered_bufs[0] if decoder_recovered_bufs else None
    decoder_recovered_buf2 = decoder_recovered_buf2s[0] if decoder_recovered_buf2s else None
    failed_layer_buf = (
        allocate_hugepage_tensor(num_source_stripes * max_block_size, fallback_pin_memory=True)
        if is_failed
        else None
    )

    bufs_to_register: List[torch.Tensor] = []
    for recv_slot in decoder_recv_buf_slots:
        bufs_to_register.extend(recv_slot)
    bufs_to_register.extend(failed_recv_bufs)
    bufs_to_register.extend(decoder_recovered_bufs)
    bufs_to_register.extend(decoder_recovered_buf2s)
    if failed_layer_buf is not None:
        bufs_to_register.append(failed_layer_buf)

    for buf in bufs_to_register:
        native.register_recovery_buffer(buf.data_ptr(), buf.numel())

    return _RecoveryBufPool(
        decoder_recv_bufs=decoder_recv_bufs,
        decoder_recv_buf_slots=decoder_recv_buf_slots,
        failed_recv_buf=failed_recv_buf,
        failed_recv_bufs=failed_recv_bufs,
        decoder_recovered_buf=decoder_recovered_buf,
        decoder_recovered_bufs=decoder_recovered_bufs,
        decoder_recovered_buf2=decoder_recovered_buf2,
        decoder_recovered_buf2s=decoder_recovered_buf2s,
        failed_layer_buf=failed_layer_buf,
        max_block_size=max_block_size,
        concurrency=concurrency,
    )


def _preallocate_stable_failed_layer_bufs(
    native, buf_pool: Optional[_RecoveryBufPool], jobs: List[_ConcordLayerRecoveryJob], n: int
) -> None:
    """Allocate per-layer failed buffers whose views survive until forward."""
    if buf_pool is None or not jobs:
        return
    num_source_stripes = (n - 1) * int(ConcordManager().concord_k)
    stable: Dict[int, torch.Tensor] = {}
    for job in jobs:
        if job.layer_idx in stable:
            continue
        size = num_source_stripes * job.layer_block_size
        buf = allocate_hugepage_tensor(size, fallback_pin_memory=True)
        native.register_recovery_buffer(buf.data_ptr(), buf.numel())
        stable[job.layer_idx] = buf
    buf_pool.stable_failed_layer_bufs = stable


def _is_failed_in_recovery_plan(plan: Dict, my_node: int) -> bool:
    if plan.get('dual_failure'):
        return my_node in plan['failed_nodes']
    return my_node == plan.get('failed_node')


def _map_layer_buf_to_full_buf(
    layer_buf: torch.Tensor,
    layer_infos: List,
    global_tensor_infos: List,
    full_buf: torch.Tensor,
    optimizer_layer_map: Optional[Dict[str, int]] = None,
    common_only: bool = False,
) -> int:
    """Copy recovered tensors into full_buf using key-based global offset mapping."""
    key_to_global_offset: Dict[str, int] = {}
    for info in global_tensor_infos:
        key = getattr(info, "key", "")
        if key and key not in key_to_global_offset:
            key_to_global_offset[key] = getattr(info, "offset", 0)

    copied = 0
    for info in layer_infos:
        key = getattr(info, "key", "")
        if not key or key not in key_to_global_offset:
            continue
        if common_only:
            ownership = _classify_concord_tensor(key, optimizer_layer_map)
            if ownership.layer_idx >= 0 and ownership.kind in ("model_layer", "optimizer_layer"):
                continue
        local_offset = getattr(info, "offset", 0)
        global_offset = key_to_global_offset[key]
        size = getattr(info, "size_bytes", 0)
        if (
            size > 0
            and global_offset + size <= full_buf.numel()
            and local_offset + size <= layer_buf.numel()
        ):
            full_buf[global_offset : global_offset + size].copy_(
                layer_buf[local_offset : local_offset + size]
            )
            copied += size
    return copied


def _make_layer_recovery_job(
    encode_iter: int,
    rank: int,
    is_failed: bool,
    main_payload: Dict[str, Any],
    all_layer_order: Dict[int, List[str]],
    all_layer_metadata: Dict[int, Dict[str, Dict[str, Any]]],
    all_concord_dirs: List[Optional[Path]],
    checkpoint_dir: Path,
    saved_block_size: int,
    recovery_rank: Optional[int] = None,
    failed_group_ranks: Optional[List[int]] = None,
    group_members: Optional[List[int]] = None,
) -> Optional[_ConcordLayerRecoveryJob]:
    """Build one group-synchronized recovery iteration with rank-local schema."""
    metadata_rank = rank
    participating_ranks = list(group_members or [metadata_rank])
    metadata_by_rank: Dict[int, Tuple[str, Dict[str, Any]]] = {}
    for member in participating_ranks:
        member_order = all_layer_order.get(member)
        if member_order is None:
            if member == metadata_rank:
                member_order = list(main_payload.get("layer_names", []))
            else:
                raise RuntimeError(
                    "Concord recovery: missing saved layer order for group member "
                    f"rank={member} encode_iter={encode_iter}"
                )
        if encode_iter >= len(member_order):
            raise RuntimeError(
                "Concord recovery: group member is missing synchronized encode iteration "
                f"rank={member} encode_iter={encode_iter} order_len={len(member_order)}"
            )
        member_layer_name = member_order[encode_iter]
        member_meta = all_layer_metadata.get(member, {}).get(member_layer_name)
        if member_meta is None:
            member_dir = (
                all_concord_dirs[member] if member < len(all_concord_dirs) else checkpoint_dir
            )
            member_meta = _read_local_layer_metadata(member_dir, member_layer_name, member)
        if member_meta is None:
            raise RuntimeError(
                "Concord recovery: missing metadata for synchronized encode iteration "
                f"rank={member} encode_iter={encode_iter} layer={member_layer_name}"
            )
        metadata_by_rank[member] = (member_layer_name, member_meta)

    block_sizes = {
        int(meta.get("block_size", saved_block_size) or saved_block_size)
        for _layer_name, meta in metadata_by_rank.values()
    }
    if len(block_sizes) != 1:
        details = {
            member: (layer_name, int(meta.get("block_size", saved_block_size) or saved_block_size))
            for member, (layer_name, meta) in metadata_by_rank.items()
        }
        raise RuntimeError(
            "Concord recovery: inconsistent saved block_size at synchronized "
            f"encode_iter={encode_iter}: {details}"
        )
    layer_block_size = next(iter(block_sizes))
    layer_name, meta = metadata_by_rank[metadata_rank]
    actual_size = int(meta.get("actual_tensor_size", 0) or 0)

    member_to_node = {
        int(member): node_id for node_id, member in enumerate(participating_ranks, start=1)
    }
    member_actual_sizes = {
        member_to_node[int(member)]: int(meta.get("actual_tensor_size", 0) or 0)
        for member, (_member_layer_name, meta) in metadata_by_rank.items()
    }
    target_actual_sizes: Dict[int, int] = {}
    for failed_rank in failed_group_ranks or []:
        failed_node = member_to_node.get(int(failed_rank))
        if failed_node is None:
            raise RuntimeError(
                f"Concord recovery: failed rank {failed_rank} is not in group {participating_ranks}"
            )
        _failed_layer_name, failed_meta = metadata_by_rank[int(failed_rank)]
        target_actual_sizes[failed_node] = int(failed_meta.get("actual_tensor_size", 0) or 0)

    layer_idx = -1
    if layer_name.startswith("layer_"):
        try:
            layer_idx = int(layer_name.split("_", 1)[1])
        except (TypeError, ValueError):
            layer_idx = -1
    return _ConcordLayerRecoveryJob(
        encode_iter=encode_iter,
        layer_name=layer_name,
        layer_idx=layer_idx,
        layer_block_size=layer_block_size,
        actual_size=actual_size,
        layer_infos=meta.get("tensor_infos", []),
        target_actual_sizes=target_actual_sizes,
        member_actual_sizes=member_actual_sizes,
    )


def _materialize_recovered_layer(
    job: _ConcordLayerRecoveryJob,
    manager,
    is_failed: bool,
    layer_buf: Optional[torch.Tensor],
    full_buf: Optional[torch.Tensor],
    global_tensor_infos: List,
    runtime: Optional[_ConcordLayerwiseRuntime] = None,
    map_to_full_buf: str = "all",
    clone_runtime_tensors: bool = True,
    recovery_role: str = "unknown",
    tensor_views_by_key: Optional[Dict[str, torch.Tensor]] = None,
) -> Tuple[Optional[_ConcordLayerReadyRecord], Dict[str, float]]:
    layer_timing: Dict[str, float] = {}
    record = None
    # Materialization only performs optional CPU mapping, optional cloning, view
    # construction, and runtime publication. Device transfer is deferred to runtime.
    if is_failed and layer_buf is not None:
        t_materialize = time.time()
        copied = 0
        t_map = time.time()
        map_s = 0.0
        if map_to_full_buf != "none":
            if full_buf is None:
                raise RuntimeError(
                    "Concord recovery: full_buf is required when map_to_full_buf is enabled"
                )
            copied = _map_layer_buf_to_full_buf(
                layer_buf,
                job.layer_infos,
                global_tensor_infos,
                full_buf,
                optimizer_layer_map=getattr(manager, "_concord_optimizer_layer_map", None),
                common_only=(map_to_full_buf == "common_only"),
            )
            map_s = time.time() - t_map
        t_extract = time.time()
        need_layer_tensors = tensor_views_by_key is not None or (
            runtime is not None and job.layer_idx >= 0
        )
        layer_tensors = (
            _extract_layer_tensors_from_buf(
                layer_buf, job.layer_infos, clone_storage=clone_runtime_tensors
            )
            if need_layer_tensors
            else None
        )
        if tensor_views_by_key is not None and layer_tensors:
            tensor_views_by_key.update(layer_tensors)
        extract_s = time.time() - t_extract
        materialize_s = time.time() - t_materialize
        layer_timing["materialize_s"] = materialize_s
        layer_timing["map_to_full_buf_s"] = map_s
        layer_timing["extract_runtime_tensors_s"] = extract_s
        _concord_recovery_profile(
            recovery_role,
            "materialize_done",
            layer=job.layer_name,
            layer_idx=job.layer_idx,
            copied_bytes=copied,
            map_s=map_s,
            extract_runtime_tensors_s=extract_s,
            materialize_s=materialize_s,
            runtime_tensors=len(layer_tensors or {}),
        )
        record = _layerwise_record_from_layer_buf(
            job.layer_name,
            job.encode_iter,
            job.layer_infos,
            copied,
            materialize_s,
            tensors=layer_tensors,
            optimizer_layer_map=getattr(manager, "_concord_optimizer_layer_map", None),
            model_tensor_keys=(
                runtime._records_by_layer[job.layer_idx].model_tensor_keys
                if runtime is not None and job.layer_idx in runtime._records_by_layer
                else None
            ),
            optimizer_tensor_keys=(
                runtime._records_by_layer[job.layer_idx].optimizer_tensor_keys
                if runtime is not None and job.layer_idx in runtime._records_by_layer
                else None
            ),
        )
        if runtime is not None and job.layer_idx >= 0:
            t_mark = time.time()
            pending_record = runtime._records_by_layer.get(job.layer_idx)
            # The record already split the recovered views with the pending runtime
            # keys above; publish those same dictionaries without another traversal.
            model_tensors = record.model_tensors
            optimizer_tensors = record.optimizer_tensors
            runtime.mark_model_ready(
                job.layer_idx,
                materialize_s=materialize_s,
                nbytes=copied,
                model_tensors=model_tensors,
            )
            if pending_record is not None and pending_record.contains_optimizer_state:
                runtime.mark_optimizer_ready(job.layer_idx, optimizer_tensors=optimizer_tensors)
            else:
                runtime.mark_optimizer_ready(job.layer_idx)
            _concord_recovery_profile(
                recovery_role,
                "mark_layer_ready_done",
                layer=job.layer_name,
                layer_idx=job.layer_idx,
                elapsed_s=time.time() - t_mark,
                model_tensors=len(model_tensors or {}),
                optimizer_tensors=len(optimizer_tensors or {}),
            )
        if _concord_debug_enabled():
            destination = "tensor_views" if map_to_full_buf == "none" else "full_buf"
            logger.debug(
                "Concord recovery: %s materialized %d bytes into %s " "(expected %d) in %.4fs",
                job.layer_name,
                copied,
                destination,
                job.actual_size,
                materialize_s,
            )
    return record, layer_timing


def _run_layer_recovery_job(
    job: _ConcordLayerRecoveryJob,
    manager,
    native,
    n: int,
    rank: int,
    is_failed: bool,
    preloaded: Dict[int, Dict[int, torch.Tensor]],
    buf_pool: Optional[_RecoveryBufPool],
    full_buf: Optional[torch.Tensor],
    global_tensor_infos: List,
    runtime: Optional[_ConcordLayerwiseRuntime] = None,
    map_to_full_buf: str = "all",
    clone_runtime_tensors: bool = True,
    recovery_role: str = "unknown",
    tensor_views_by_key: Optional[Dict[str, torch.Tensor]] = None,
) -> Tuple[Optional[_ConcordLayerReadyRecord], Dict[str, float]]:
    t_job = time.time()
    _concord_recovery_profile(
        recovery_role,
        "job_start",
        layer=job.layer_name,
        layer_idx=job.layer_idx,
        encode_iter=job.encode_iter,
        map_to_full_buf=map_to_full_buf,
        preloaded_blocks=len(preloaded.get(job.encode_iter, {})),
    )
    layer_buf, layer_timing = _recover_one_layer_network(
        manager,
        native,
        job.layer_name,
        job.layer_idx,
        job.layer_block_size,
        job.actual_size,
        n,
        rank,
        preloaded_blocks=preloaded.get(job.encode_iter, {}),
        buf_pool=buf_pool,
        recovery_role=recovery_role,
    )

    record, materialize_timing = _materialize_recovered_layer(
        job,
        manager,
        is_failed,
        layer_buf,
        full_buf,
        global_tensor_infos,
        runtime=runtime,
        map_to_full_buf=map_to_full_buf,
        clone_runtime_tensors=clone_runtime_tensors,
        recovery_role=recovery_role,
        tensor_views_by_key=tensor_views_by_key,
    )
    layer_timing.update(materialize_timing)
    layer_timing["job_total_s"] = time.time() - t_job
    _concord_recovery_profile(
        recovery_role,
        "job_done",
        layer=job.layer_name,
        layer_idx=job.layer_idx,
        elapsed_s=layer_timing["job_total_s"],
        network_batch_s=layer_timing.get("network_batch_s", 0.0),
        materialize_s=layer_timing.get("materialize_s", 0.0),
    )
    return record, layer_timing


def _recovery_data_failed_pos(plan: Dict[str, Any], n: int) -> Optional[int]:
    """Return the first critical failed SOURCE column."""
    if plan.get('dual_failure'):
        positions = [
            int(target.get('failed_pos', n))
            for target in plan.get('failed_targets', [])
            if int(target.get('original_role', -1)) == int(StripeRole.SOURCE)
        ]
        return min(positions) if positions else None
    pos = int(plan.get('failed_pos', n))
    return pos if pos < int(ConcordManager().concord_k) else None


def _build_failed_source_block_indices(
    manager, plans: List[Dict[str, Any]], active_by_stripe: Dict[int, bool], n: int
) -> Dict[Tuple[int, int], int]:
    source_indices: Dict[Tuple[int, int], int] = {}
    for plan in plans:
        sid = int(plan['stripe_id'])
        if not active_by_stripe.get(sid, True):
            continue
        targets = plan.get('failed_targets', []) if plan.get('dual_failure') else [plan]
        for target in targets:
            failed_node = int(target.get('failed_node', -1))
            original_role = int(target.get('original_role', -1))
            if original_role != int(StripeRole.SOURCE):
                continue
            blk_idx = _source_blk_idx_for_node_stripe(manager.stripe_plans, sid, failed_node)
            if blk_idx < 0:
                raise RuntimeError(
                    "Concord recovery: failed SOURCE has no saved block index "
                    f"stripe={sid} node={failed_node}"
                )
            source_indices[(sid, failed_node)] = blk_idx
    return source_indices


def _group_recovery_data_windows_by_column(
    data_plans: List[Dict[str, Any]], n: int
) -> List[List[Dict[str, Any]]]:
    windows: List[List[Dict[str, Any]]] = []
    # Dual-failure critical recovery includes SOURCE columns only.
    for failed_pos in range(max(int(ConcordManager().concord_k), 0)):
        column_plans = [
            plan for plan in data_plans if _recovery_data_failed_pos(plan, n) == failed_pos
        ]
        column_plans.sort(key=lambda plan: int(plan['stripe_id']))
        for start in range(0, len(column_plans), max(n - 1, 1)):
            windows.append(column_plans[start : start + max(n - 1, 1)])
    return windows


def _iter_recovery_windows_for_job(
    job: _ConcordLayerRecoveryJob,
    manager,
    native,
    n: int,
    rank: int,
    preloaded_blocks: Dict[int, torch.Tensor],
    buf_pool: Optional[_RecoveryBufPool],
    recovery_role: str,
) -> Tuple[List[_ConcordRecoveryWindow], Dict[int, torch.Tensor], Dict[str, float]]:
    layer_timing: Dict[str, float] = {
        'rdma_xfer_s': 0.0,
        'decode_s': 0.0,
        'network_batch_s': 0.0,
        'network_submit_s': 0.0,
        'network_wait_s': 0.0,
        'submit_s': 0.0,
        'wait_s': 0.0,
        'waves': 0,
        'pipeline_overlap_s': 0.0,
    }
    if not manager.recovery_stripe_plans:
        return [], {}, layer_timing

    raw_data_plans, parity_plans, active_by_stripe, skipped_padding_stripes, n_filled_blocks = (
        _build_recovery_layer_context(manager, n, job, job.actual_size, job.layer_block_size)
    )
    data_plans = list(raw_data_plans)
    if not data_plans:
        if _concord_debug_enabled():
            logger.debug(
                "Concord recovery layer %s: rank %d has no critical SOURCE stripes "
                "(skipped parity stripes=%d padding stripes=%d)",
                job.layer_name,
                rank,
                len(parity_plans),
                skipped_padding_stripes,
            )
        return [], {}, layer_timing

    my_blocks, layer_buf, decoder_count, helper_count, failed_count = (
        _prepare_recovery_layer_buffers(
            native,
            manager,
            n,
            job.layer_idx,
            job.layer_block_size,
            data_plans,
            preloaded_blocks,
            buf_pool,
        )
    )
    num_source_stripes = (n - 1) * int(manager.concord_k)
    source_block_indices = _build_failed_source_block_indices(
        manager, data_plans, active_by_stripe, n
    )
    column_windows = _group_recovery_data_windows_by_column(data_plans, n)
    windows: List[_ConcordRecoveryWindow] = []
    for wave_plans in column_windows:
        windows.append(
            _ConcordRecoveryWindow(
                job=job,
                plans=wave_plans,
                active_by_stripe=active_by_stripe,
                wave_idx=len(windows),
                layer_buf=layer_buf,
                src_block_start=0,
                slot_start=0,
                source_block_indices=source_block_indices,
                decoder_stripes=decoder_count,
                helper_stripes=helper_count,
                failed_stripes=failed_count,
                skipped_padding_stripes=skipped_padding_stripes,
            )
        )

    max_window_size = max((len(window.plans) for window in windows), default=0)

    if _concord_debug_enabled():
        logger.debug(
            "Concord recovery layer %s: rank %d — critical=%d raw_critical=%d "
            "parity_deferred=%d padding_skipped=%d filled=%d/%d "
            "decoder=%d helper=%d failed=%d stripes windows=%d max_window_size=%d",
            job.layer_name,
            rank,
            len(data_plans),
            len(raw_data_plans),
            len(parity_plans),
            skipped_padding_stripes,
            n_filled_blocks,
            num_source_stripes,
            decoder_count,
            helper_count,
            failed_count,
            len(windows),
            max_window_size,
        )
    layer_timing['waves'] = len(windows)
    return windows, my_blocks, layer_timing


def _concord_recovery_parity_repair_enabled() -> bool:
    """Return whether the active Concord hardware recovery requires repair."""
    try:
        from megatron.training import get_args

        args = get_args()
    except Exception:
        return False
    return bool(getattr(args, "use_concord", False)) and bool(
        getattr(args, "use_concord_hardware_failure", False)
    )


def _concord_recovery_async_parity_enabled() -> bool:
    """Return whether recovery parity repair runs behind the load thread."""
    if not _concord_recovery_parity_repair_enabled():
        return False
    try:
        from megatron.training import get_args

        return bool(getattr(get_args(), "concord_recovery_async_parity", False))
    except Exception:
        return False


def _ensure_recovery_parity_layer_buffers(
    manager,
    native,
    jobs: List[_ConcordLayerRecoveryJob],
    all_layer_metadata: Dict[int, Dict[str, Dict[str, Any]]],
) -> None:
    """Initialize per-layer encode/parity buffers for HW recovery parity repair."""
    if native is None:
        return
    if manager._layer_block_sizes is None:
        manager._layer_block_sizes = {}
    if manager._layer_per_rank_bytes is None:
        manager._layer_per_rank_bytes = {}
    group_members = manager.group_member_ranks or []
    for job in jobs:
        if job.layer_idx < 0:
            continue
        layer_idx = job.layer_idx
        block_size = int(job.layer_block_size)
        manager._layer_block_sizes[layer_idx] = max(
            int(manager._layer_block_sizes.get(layer_idx, 0)), block_size
        )
        per_rank = manager._layer_per_rank_bytes.setdefault(layer_idx, {})
        if group_members:
            for rig, _global_rank in enumerate(group_members):
                per_rank[rig] = int(job.member_actual_sizes.get(rig + 1, 0))
        else:
            per_rank[int(manager.rank_in_group)] = int(job.actual_size)
        manager._allocate_layer_stripe_bufs(native, layer_idx, block_size, source_on_cpu=True)

        my_total_bytes = int(per_rank.get(int(manager.rank_in_group), job.actual_size) or 0)
        tail_bytes = my_total_bytes % block_size if block_size > 0 else 0
        if tail_bytes:
            layer_bufs = manager.get_layer_stripe_bufs(layer_idx)
            tail_offset = (my_total_bytes // block_size) * block_size + tail_bytes
            tail_end = ((my_total_bytes + block_size - 1) // block_size) * block_size
            layer_bufs.layer_mirror_cpu[tail_offset:tail_end].zero_()


def _flush_recovery_async_parity(reason: str, role: str = "unknown") -> None:
    global _recovery_async_parity_submitted
    if not _recovery_async_parity_submitted:
        return
    # The decode-batch repair core waits every native batch before returning.
    _recovery_async_parity_submitted = False


def _validate_recovery_alignment(
    jobs: List[_ConcordLayerRecoveryJob], plans: List[Dict[str, Any]], n: int, common_wave_size: int
) -> None:
    """Validate local protocol inputs without adding distributed synchronization."""
    encode_iters = [int(job.encode_iter) for job in jobs]
    if encode_iters != list(range(len(jobs))):
        raise RuntimeError(
            "Concord recovery: jobs must contain contiguous encode_iter values; "
            f"got {encode_iters}"
        )
    for job in jobs:
        if int(job.layer_block_size) <= 0:
            raise RuntimeError(
                "Concord recovery: invalid layer block size "
                f"encode_iter={job.encode_iter} size={job.layer_block_size}"
            )
    stripe_ids = [int(plan.get("stripe_id", -1)) for plan in plans]
    if stripe_ids != sorted(stripe_ids) or len(stripe_ids) != len(set(stripe_ids)):
        raise RuntimeError(
            "Concord recovery: recovery plans require unique ordered stripe IDs; "
            f"got {stripe_ids}"
        )
    if stripe_ids:
        manager = ConcordManager()
        dual_failure = bool(plans[0].get('dual_failure'))
        if any(bool(plan.get('dual_failure')) != dual_failure for plan in plans):
            raise RuntimeError(
                "Concord recovery: recovery plans cannot mix single and dual failures"
            )
        if dual_failure:
            expected_stripes = int(n) * max(int(n) - 1, 0)
            if stripe_ids != list(range(expected_stripes)):
                raise RuntimeError(
                    "Concord recovery: dual-failure recovery plan stripe IDs are incomplete; "
                    f"expected 0..{expected_stripes - 1}, got {stripe_ids}"
                )
        else:
            active_width = int(manager.concord_active_width)
            failed_node = int(plans[0].get('failed_node', -1))
            for plan in plans:
                failed_pos = int(plan.get('failed_pos', -1))
                if failed_pos < 0 or failed_pos >= active_width:
                    raise RuntimeError(
                        "Concord recovery: single-failure plan targets an inactive column; "
                        f"stripe={plan.get('stripe_id', -1)} "
                        f"failed_pos={failed_pos} active_width={active_width}"
                    )
                if int(plan.get('failed_node', -1)) != failed_node:
                    raise RuntimeError(
                        "Concord recovery: single-failure plans require one failed node; "
                        f"expected {failed_node}, got {plan.get('failed_node', -1)}"
                    )
            expected_stripe_ids = [
                int(stripe_plan.stripe_id)
                for stripe_plan in manager.stripe_plans
                if stripe_plan.row.index(failed_node) < active_width
            ]
            if stripe_ids != expected_stripe_ids:
                raise RuntimeError(
                    "Concord recovery: single-failure recovery plan stripe IDs are incomplete; "
                    f"expected {expected_stripe_ids}, got {stripe_ids}"
                )
    if common_wave_size <= 0:
        raise RuntimeError(f"Concord recovery: invalid common wave size {common_wave_size}")

    for plan in (plan for plan in plans if plan.get('dual_failure')):
        targets = list(plan.get('failed_targets', []))
        if len(targets) != 2:
            raise RuntimeError(
                "Concord dual-failure recovery (HW2 mode) requires exactly two failed targets; "
                f"stripe={plan.get('stripe_id', -1)} targets={len(targets)}"
            )
        covered_targets = 0
        for target in targets:
            role = int(target.get('original_role', -1))
            critical = role == int(StripeRole.SOURCE)
            deferred = role in (int(StripeRole.ENCODER), int(StripeRole.PARITY_TARGET))
            if critical == deferred:
                raise RuntimeError(
                    "Concord dual-failure target must be covered by exactly one recovery phase; "
                    f"stripe={plan.get('stripe_id', -1)} role={role}"
                )
            covered_targets += 1
        has_source = any(
            int(target.get('original_role', -1)) == int(StripeRole.SOURCE) for target in targets
        )
        has_parity = any(
            int(target.get('original_role', -1))
            in (int(StripeRole.ENCODER), int(StripeRole.PARITY_TARGET))
            for target in targets
        )
        if (
            covered_targets != len(targets)
            or _is_data_recovery_plan(plan, n) != has_source
            or _is_parity_recovery_plan(plan, n) != has_parity
        ):
            raise RuntimeError(
                "Concord dual-failure recovery target coverage mismatch; "
                f"stripe={plan.get('stripe_id', -1)}"
            )


def _build_recovery_parity_repair_context(
    manager, n: int, job: _ConcordLayerRecoveryJob
) -> Tuple[List[Dict[str, Any]], Dict[int, bool]]:
    parity_plans = [p for p in manager.recovery_stripe_plans if _is_parity_recovery_plan(p, n)]
    active_by_stripe = {int(plan['stripe_id']): True for plan in parity_plans}
    return parity_plans, active_by_stripe


def _prepare_recovery_parity_repair_buffers(
    native,
    manager,
    n: int,
    job: _ConcordLayerRecoveryJob,
    parity_plans: List[Dict[str, Any]],
    preloaded_blocks: Dict[int, torch.Tensor],
    buf_pool: Optional[_RecoveryBufPool],
) -> Tuple[Dict[int, torch.Tensor], int, int, int]:
    my_node = int(manager.rank_in_group) + 1
    decoder_plans = [p for p in parity_plans if my_node == p['decoder_node']]
    helper_plans = [p for p in parity_plans if my_node in p['helper_nodes']]
    failed_plans = [p for p in parity_plans if _is_failed_in_recovery_plan(p, my_node)]

    my_blocks: Dict[int, torch.Tensor] = {}
    for plan in decoder_plans + helper_plans:
        sid = int(plan['stripe_id'])
        blk = preloaded_blocks.get(sid)
        if blk is None:
            role = _stripe_role_for_node(manager, sid, my_node, n)
            raise RuntimeError(
                "Concord recovery parity repair: missing preloaded block "
                f"layer={job.layer_name} stripe={sid} role={role} rank_node={my_node}"
            )
        my_blocks[sid] = blk

    return my_blocks, len(decoder_plans), len(helper_plans), len(failed_plans)


def _submit_recovery_parity_repair_window(
    native,
    manager,
    job: _ConcordLayerRecoveryJob,
    plans: List[Dict[str, Any]],
    active_by_stripe: Dict[int, bool],
    my_blocks: Dict[int, torch.Tensor],
    buf_pool: Optional[_RecoveryBufPool],
    n: int,
    slot_start: int,
    low_priority: bool,
) -> Dict[str, float]:
    my_node = int(manager.rank_in_group) + 1
    t_reset = time.time()
    batch_id = native.begin_recovery_batch(True) if low_priority else native.begin_recovery_batch()
    reset_s = time.time() - t_reset
    t_submit = time.time()
    active_stripes = 0
    for submit_idx, stri_plan in enumerate(plans):
        sid = int(stri_plan['stripe_id'])
        active = active_by_stripe.get(sid, True)
        if active:
            active_stripes += 1
        buf_slot = slot_start + submit_idx
        helper_block_addr = 0
        decoder_self_block_addr = 0
        decoder_helper_recv_addrs: List[int] = []
        decoder_recovered_addrs: List[int] = []
        failed_recv_buf_addr = 0

        if my_node in stri_plan['helper_nodes']:
            blk = my_blocks.get(sid)
            if blk is not None:
                helper_block_addr = int(blk.data_ptr())

        if my_node == stri_plan['decoder_node']:
            blk = my_blocks.get(sid)
            if blk is not None:
                decoder_self_block_addr = int(blk.data_ptr())
            if buf_pool is not None:
                recv_bufs = (
                    buf_pool.decoder_recv_buf_slots[buf_slot]
                    if buf_slot < len(buf_pool.decoder_recv_buf_slots)
                    else buf_pool.decoder_recv_bufs
                )
                for hi in range(len(stri_plan['helper_nodes'])):
                    if hi < len(recv_bufs):
                        decoder_helper_recv_addrs.append(
                            int(recv_bufs[hi][: job.layer_block_size].data_ptr())
                        )
                if buf_slot < len(buf_pool.decoder_recovered_bufs):
                    decoder_recovered_addrs.append(
                        int(
                            buf_pool.decoder_recovered_bufs[buf_slot][
                                : job.layer_block_size
                            ].data_ptr()
                        )
                    )
                if stri_plan.get('dual_failure') and buf_slot < len(
                    buf_pool.decoder_recovered_buf2s
                ):
                    decoder_recovered_addrs.append(
                        int(
                            buf_pool.decoder_recovered_buf2s[buf_slot][
                                : job.layer_block_size
                            ].data_ptr()
                        )
                    )

        if _is_failed_in_recovery_plan(stri_plan, my_node):
            if buf_pool is not None and buf_slot < len(buf_pool.failed_recv_bufs):
                failed_recv_buf_addr = int(
                    buf_pool.failed_recv_bufs[buf_slot][: job.layer_block_size].data_ptr()
                )

        native.submit_recovery_stripe_to_batch(
            batch_id,
            sid,
            job.layer_block_size,
            helper_block_addr,
            decoder_self_block_addr,
            decoder_helper_recv_addrs,
            decoder_recovered_addrs,
            failed_recv_buf_addr,
            0,
            0,
            0,
            False,
            active,
            (
                [int(StripeRole.ENCODER), int(StripeRole.PARITY_TARGET)]
                if stri_plan.get('dual_failure')
                else []
            ),
        )

    native.end_recovery_batch(batch_id)
    return {
        "batch_id": int(batch_id),
        "reset_s": reset_s,
        "submit_s": time.time() - t_submit,
        "active_stripes": float(active_stripes),
    }


def _persist_recovered_parity_wave(
    plans: List[Dict[str, Any]],
    job: _ConcordLayerRecoveryJob,
    manager,
    buf_pool: Optional[_RecoveryBufPool],
    checkpoint_dir: Path,
    rank: int,
    persist_repaired_parity: bool,
    slot_start: int = 0,
) -> int:
    """Persist this failed rank's repaired parity shards before slot reuse."""
    if buf_pool is None or not persist_repaired_parity:
        return 0
    my_node = int(manager.rank_in_group) + 1
    written = 0
    for relative_slot, plan in enumerate(plans):
        slot = slot_start + relative_slot
        if not _is_failed_in_recovery_plan(plan, my_node):
            continue
        role = _recovery_original_role_for_node(plan, my_node)
        if role not in (int(StripeRole.ENCODER), int(StripeRole.PARITY_TARGET)):
            continue
        if slot >= len(buf_pool.failed_recv_bufs):
            raise RuntimeError("Concord parity persistence: missing failed receive slot")
        sid = int(plan['stripe_id'])
        parity_index = (
            0 if role == int(StripeRole.ENCODER) else int(manager.stripe_plans[sid].parity_index)
        )
        stripe_dir = checkpoint_dir / job.layer_name / f"stripe_{sid}"
        stripe_dir.mkdir(parents=True, exist_ok=True)
        path = stripe_dir / (f"concord_shard_rank{rank}{_parity_shard_suffix(parity_index)}.pt")
        block = buf_pool.failed_recv_bufs[slot][: job.layer_block_size]
        if block.device.type != "cpu":
            block = block.cpu()
        header = struct.pack(
            "<4sIIIQQ",
            b"CNBK",
            sid,
            int(role),
            parity_index,
            int(job.layer_block_size),
            int(job.layer_block_size),
        )
        temp_path = path.with_name(f".{path.name}.tmp.{os.getpid()}.{threading.get_ident()}")
        try:
            with open(temp_path, "wb") as file:
                file.write(header)
                file.write(memoryview(block.contiguous().numpy()))
                file.flush()
                os.fsync(file.fileno())
            os.replace(temp_path, path)
        finally:
            if temp_path.exists():
                temp_path.unlink()
        written += 1
    return written


def _submit_recovery_parity_repair(
    manager,
    native,
    job: _ConcordLayerRecoveryJob,
    preloaded_blocks: Dict[int, torch.Tensor],
    buf_pool: Optional[_RecoveryBufPool],
    recovery_role: str,
    low_priority: bool,
    checkpoint_dir: Path,
    rank: int,
    persist_repaired_parity: bool,
) -> Dict[str, float]:
    timing: Dict[str, float] = {
        "submit_s": 0.0,
        "wait_s": 0.0,
        "network_batch_s": 0.0,
        "decoder_stripes": 0.0,
        "helper_stripes": 0.0,
        "failed_stripes": 0.0,
        "parity_stripes": 0.0,
        "waves": 0.0,
    }
    if native is None:
        return timing
    n = int(native.n())
    parity_plans, active_by_stripe = _build_recovery_parity_repair_context(manager, n, job)
    if not parity_plans:
        return timing
    my_blocks, decoder_count, helper_count, failed_count = _prepare_recovery_parity_repair_buffers(
        native, manager, n, job, parity_plans, preloaded_blocks, buf_pool
    )
    timing["decoder_stripes"] = float(decoder_count)
    timing["helper_stripes"] = float(helper_count)
    timing["failed_stripes"] = float(failed_count)
    timing["parity_stripes"] = float(len(parity_plans))

    max_inflight = _recovery_common_wave_size(n)
    if buf_pool is not None and buf_pool.concurrency != max_inflight:
        raise RuntimeError(
            "Concord recovery parity: buffer concurrency differs from common wave size "
            f"({buf_pool.concurrency} != {max_inflight})"
        )
    t_network = time.time()
    waves = 0
    for start in range(0, len(parity_plans), max_inflight):
        wave_plans = parity_plans[start : start + max_inflight]
        batch_timing = _submit_recovery_parity_repair_window(
            native,
            manager,
            job,
            wave_plans,
            active_by_stripe,
            my_blocks,
            buf_pool,
            n,
            0,
            low_priority,
        )
        timing["submit_s"] += batch_timing.get("reset_s", 0.0) + batch_timing.get("submit_s", 0.0)
        wait_t0 = time.time()
        batch_id = int(batch_timing.get("batch_id", 0))
        native.wait_recovery_batch_id(batch_id)
        timing["wait_s"] += time.time() - wait_t0
        timing["persisted_shards"] = timing.get("persisted_shards", 0.0) + float(
            _persist_recovered_parity_wave(
                wave_plans, job, manager, buf_pool, checkpoint_dir, rank, persist_repaired_parity
            )
        )
        if hasattr(native, "get_recovery_batch_milestones"):
            # Milestone retrieval erases native batch state. Keep it alive through
            # persistence so completion/error state has a single lifetime boundary.
            native.get_recovery_batch_milestones(batch_id)
        waves += 1
    timing["waves"] = float(waves)
    timing["network_batch_s"] = time.time() - t_network
    return timing


def _set_pending_recovery_parity_repair(
    jobs: List[_ConcordLayerRecoveryJob],
    buf_pool: Optional[_RecoveryBufPool],
    checkpoint_dir: Path,
    rank: int,
    all_layer_metadata: Dict[int, Dict[str, Dict[str, Any]]],
    recovery_role: str,
    parity_preloaded: Optional[Dict[int, Dict[int, torch.Tensor]]] = None,
) -> None:
    global _pending_recovery_parity_repair
    if not jobs or not _concord_recovery_parity_repair_enabled():
        return
    _pending_recovery_parity_repair = {
        "jobs": list(jobs),
        "buf_pool": buf_pool,
        "checkpoint_dir": checkpoint_dir,
        "rank": rank,
        "all_layer_metadata": all_layer_metadata,
        "recovery_role": recovery_role,
        "parity_preloaded": parity_preloaded or {},
        "persist_repaired_parity": not _concord_inprocess_workspace_enabled(),
        "execution_mode": (
            "async_background" if _concord_recovery_async_parity_enabled() else "sync_data_worker"
        ),
    }


def _run_recovery_parity_repair_submissions(pending: Dict[str, Any], reason: str) -> None:
    """Recover deferred parity stripes after critical SOURCE recovery completes."""
    global _recovery_async_parity_error, _recovery_async_parity_submitted
    manager = ConcordManager()
    native = manager.get_native()
    if native is None:
        return
    recovery_role = str(pending.get("recovery_role", "unknown"))
    buf_pool = pending.get("buf_pool")
    jobs = list(pending["jobs"])
    preloaded = pending.get("parity_preloaded", {})
    execution_mode = str(pending.get("execution_mode", "sync_data_worker"))
    persist_repaired_parity = bool(pending["persist_repaired_parity"])
    t0 = time.time()
    pause_wait_start_s = 0.0
    pause_send_start = 0
    if hasattr(native, "get_recovery_batch_timing_stats"):
        native_timing = dict(native.get_recovery_batch_timing_stats())
        pause_wait_start_s = float(native_timing.get("low_priority_pause_wait_s", 0.0) or 0.0)
        pause_send_start = int(native_timing.get("low_priority_send_tasks", 0.0) or 0.0)
    total_stripes = 0
    total_waves = 0
    total_submit_s = 0.0
    total_wait_s = 0.0
    total_persisted_shards = 0
    _recovery_async_parity_submitted = True
    _concord_recovery_profile(
        recovery_role,
        "recovery_parity_repair_start",
        reason=reason,
        jobs=len(jobs),
        mode=execution_mode,
        pause_policy="save_style_send",
    )
    try:
        for job in jobs:
            timing = _submit_recovery_parity_repair(
                manager,
                native,
                job,
                preloaded.get(job.encode_iter, {}),
                buf_pool,
                recovery_role,
                True,
                Path(pending["checkpoint_dir"]),
                int(pending["rank"]),
                persist_repaired_parity,
            )
            total_stripes += int(timing.get("parity_stripes", 0.0))
            total_waves += int(timing.get("waves", 0.0))
            total_submit_s += float(timing.get("submit_s", 0.0))
            total_wait_s += float(timing.get("wait_s", 0.0))
            total_persisted_shards += int(timing.get("persisted_shards", 0.0))
            _concord_recovery_profile(
                recovery_role,
                "recovery_parity_repair_layer_done",
                layer=job.layer_name,
                layer_idx=job.layer_idx,
                mode=execution_mode,
                pause_policy="save_style_send",
                parity_stripes=int(timing.get("parity_stripes", 0.0)),
                decoder_stripes=int(timing.get("decoder_stripes", 0.0)),
                helper_stripes=int(timing.get("helper_stripes", 0.0)),
                failed_stripes=int(timing.get("failed_stripes", 0.0)),
                waves=int(timing.get("waves", 0.0)),
                submit_s=timing.get("submit_s", 0.0),
                wait_s=timing.get("wait_s", 0.0),
                network_batch_s=timing.get("network_batch_s", 0.0),
            )
        _record_concord_parity_done()
        pause_wait_s = 0.0
        pause_send_tasks = 0
        if hasattr(native, "get_recovery_batch_timing_stats"):
            native_timing = dict(native.get_recovery_batch_timing_stats())
            pause_wait_s = max(
                0.0,
                float(native_timing.get("low_priority_pause_wait_s", 0.0) or 0.0)
                - pause_wait_start_s,
            )
            pause_send_tasks = max(
                0, int(native_timing.get("low_priority_send_tasks", 0.0) or 0.0) - pause_send_start
            )
        _concord_recovery_profile(
            recovery_role,
            "recovery_parity_repair_done",
            jobs=len(jobs),
            tasks=total_stripes,
            waves=total_waves,
            mode=execution_mode,
            pause_policy="save_style_send",
            trigger="after_critical_recovery",
            submit_s=total_submit_s,
            wait_s=total_wait_s,
            pause_wait_s=pause_wait_s,
            pause_send_tasks=pause_send_tasks,
            persisted_shards=total_persisted_shards,
            persist_repaired_parity=int(persist_repaired_parity),
            elapsed_s=time.time() - t0,
        )
    except BaseException as exc:
        _concord_recovery_profile(
            recovery_role,
            "recovery_parity_repair_error",
            mode=execution_mode,
            error=f"{type(exc).__name__}: {exc}",
        )
        _reset_concord_parity_completion_timing()
        if execution_mode == "async_background":
            _recovery_async_parity_error = exc
            return
        raise


def _start_recovery_parity_repair_submissions(reason: str, role: str = "unknown") -> None:
    """Start parity repair submit work in the background after recovery completes."""
    global _pending_recovery_parity_repair, _recovery_async_parity_thread
    pending = _pending_recovery_parity_repair
    if pending is None or _recovery_async_parity_thread is not None:
        return
    _pending_recovery_parity_repair = None
    pending["execution_mode"] = "async_background"
    worker = threading.Thread(
        target=_run_recovery_parity_repair_submissions,
        args=(pending, reason),
        name=f"concord-recovery-parity-rank{pending['rank']}",
        daemon=False,
    )
    _recovery_async_parity_thread = worker
    try:
        worker.start()
    except BaseException:
        _recovery_async_parity_thread = None
        _pending_recovery_parity_repair = pending
        raise


def _finish_recovery_parity_repair_submissions(reason: str, role: str = "unknown") -> None:
    """Join background parity repair and propagate its error before teardown."""
    global _recovery_async_parity_thread, _recovery_async_parity_error
    worker = _recovery_async_parity_thread
    if worker is threading.current_thread():
        return
    if worker is not None:
        t_join = time.time()
        _concord_recovery_profile(role, "recovery_parity_join_start", reason=reason)
        worker.join()
        _recovery_async_parity_thread = None
        _concord_recovery_profile(
            role,
            "recovery_parity_join_done",
            reason=reason,
            elapsed_s=time.time() - t_join,
            mode="async_background",
        )
    if _recovery_async_parity_error is not None:
        exc = _recovery_async_parity_error
        _recovery_async_parity_error = None
        raise RuntimeError("Concord recovery parity repair failed") from exc


def _wait_recovery_data_before_parity(reason: str) -> _ConcordRecoveryService:
    """Drain critical SOURCE recovery without materializing optimizer state."""
    service = _get_active_concord_recovery_service()
    if service.worker is not None and service.worker is not threading.current_thread():
        service.wait_all(reason=f"{reason}_data_recovery")
    return service


def _concord_recovery_lifecycle_needs_finish(
    service: Optional[_ConcordRecoveryService] = None,
) -> bool:
    """Return whether this process owns recovery resources that still need cleanup."""
    if service is None:
        service = _get_active_concord_recovery_service()
    return bool(
        _pending_recovery_parity_repair is not None
        or _recovery_async_parity_thread is not None
        or _recovery_async_parity_error is not None
        or service.state not in (service.INIT, service.TORN_DOWN)
    )


def _dispatch_recovery_parity_after_data_recovery(role: str = "unknown") -> None:
    """Start deferred parity from the critical-phase completion context."""
    if _pending_recovery_parity_repair is None:
        return
    _concord_recovery_profile(
        role,
        "recovery_parity_dispatch",
        trigger="after_critical_recovery",
        mode=(
            "async_background" if _concord_recovery_async_parity_enabled() else "sync_data_worker"
        ),
    )
    if _concord_recovery_async_parity_enabled():
        _start_recovery_parity_repair_submissions("after_data_recovery", role)
    else:
        _run_pending_recovery_parity_repair_sync("after_data_recovery", role)


def concord_start_or_run_recovery_parity_after_forward_backward() -> bool:
    """Fallback-dispatch parity if the data-completion path did not start it."""
    service = _get_active_concord_recovery_service()
    service._check_worker_error()
    if service.worker is None and _pending_recovery_parity_repair is not None:
        _dispatch_recovery_parity_after_data_recovery(service.role)
    return _concord_recovery_lifecycle_needs_finish(service)


def concord_drain_recovery_parity(reason: str, allow_start_pending: bool = True) -> None:
    """Drain pending parity repair in either sync or async execution mode."""
    service = _wait_recovery_data_before_parity(reason)
    if _pending_recovery_parity_repair is not None:
        if not allow_start_pending:
            raise RuntimeError(f"Concord recovery parity remains pending at {reason}")
        if _concord_recovery_async_parity_enabled():
            try:
                _start_recovery_parity_repair_submissions(reason, service.role)
            except BaseException:
                _run_pending_recovery_parity_repair_sync(f"{reason}_start_failure", service.role)
                raise
        else:
            _run_pending_recovery_parity_repair_sync(reason, service.role)
    if _pending_recovery_parity_repair is not None:
        raise RuntimeError(f"Concord recovery parity remains pending at {reason}")
    _finish_recovery_parity_repair_submissions(reason, service.role)
    _flush_recovery_async_parity(reason, service.role)


def concord_wait_for_inline_parity_after_first_microbatch() -> bool:
    """Wait for synchronous hardware recovery parity after the first microbatch."""
    if not _concord_recovery_parity_repair_enabled() or _concord_recovery_async_parity_enabled():
        return False
    service = _get_active_concord_recovery_service()
    if not _concord_recovery_lifecycle_needs_finish(service):
        return False
    wait_t0 = time.time()
    _concord_recovery_profile(
        service.role, "inline_parity_tail_wait_start", point="after_first_microbatch"
    )
    concord_drain_recovery_parity("after_first_microbatch", allow_start_pending=True)
    _concord_recovery_profile(
        service.role,
        "inline_parity_tail_wait_done",
        point="after_first_microbatch",
        tail_wait_s=time.time() - wait_t0,
    )
    return True


def concord_finish_recovery_parity_after_optimizer(allow_start_pending: bool = True) -> None:
    """Drain repair and release recovery-native resources after optimizer work."""
    service = _get_active_concord_recovery_service()
    if not _concord_recovery_lifecycle_needs_finish(service):
        return
    concord_drain_recovery_parity("after_optimizer_step", allow_start_pending=allow_start_pending)
    if (
        _pending_recovery_parity_repair is None
        and _pending_optimizer_state is None
        and not service.safe_point_teardown_done
    ):
        _teardown_concord_native_after_load()
        service.safe_point_teardown_done = True
        service.state = service.TORN_DOWN


def _run_pending_recovery_parity_repair_sync(reason: str, role: str = "unknown") -> None:
    """Run deferred parity repair synchronously after critical recovery."""
    global _pending_recovery_parity_repair
    pending = _pending_recovery_parity_repair
    if pending is None:
        return
    _pending_recovery_parity_repair = None
    pending["execution_mode"] = "sync_data_worker"
    _run_recovery_parity_repair_submissions(pending, reason)
    # There is no worker to join in sync mode, but finish propagates and clears
    # any recorded repair error without flushing or tearing down recovery state.
    _finish_recovery_parity_repair_submissions(reason, role)


def _run_recovery_pipeline(
    jobs: List[_ConcordLayerRecoveryJob],
    manager,
    native,
    n: int,
    rank: int,
    is_failed: bool,
    preloaded: Dict[int, Dict[int, torch.Tensor]],
    buf_pool: Optional[_RecoveryBufPool],
    full_buf: Optional[torch.Tensor],
    global_tensor_infos: List,
    runtime: Optional[_ConcordLayerwiseRuntime] = None,
    map_to_full_buf: str = "all",
    clone_runtime_tensors: bool = True,
    recovery_role: str = "unknown",
    tensor_views_by_key: Optional[Dict[str, torch.Tensor]] = None,
    checkpoint_dir: Optional[Path] = None,
    persist_repaired_parity: bool = True,
    common_readiness: Optional[_ConcordCommonReadiness] = None,
) -> List[Tuple[Optional[_ConcordLayerReadyRecord], Dict[str, float]]]:
    t_pipeline = time.time()
    completed: "queue.Queue[Optional[_ConcordRecoveredWindow]]" = queue.Queue(maxsize=2)
    results: List[Tuple[Optional[_ConcordLayerReadyRecord], Dict[str, float]]] = []
    aggregate_timing: Dict[int, Dict[str, float]] = {}
    first_network_done = {"time": 0.0}
    last_materialize_done = {"time": 0.0}
    last_model_done = {"time": 0.0}
    last_optimizer_done = {"time": 0.0}
    last_common_done = {"time": 0.0}
    pipeline_start_delay_s = 0.0
    try:
        from megatron.training.global_vars import get_recovery_to_forward_timer_start

        recovery_to_forward_start_s = get_recovery_to_forward_timer_start()
        if recovery_to_forward_start_s > 0.0:
            pipeline_start_delay_s = max(0.0, t_pipeline - recovery_to_forward_start_s)
    except Exception:
        pipeline_start_delay_s = 0.0
    error_holder: Dict[str, Optional[BaseException]] = {"error": None}

    def _network_worker() -> None:
        def _alloc_slots(free_ranges: List[Tuple[int, int]], required: int) -> Optional[int]:
            for idx, (start_slot, length) in enumerate(free_ranges):
                if length < required:
                    continue
                alloc_start = start_slot
                if length == required:
                    free_ranges.pop(idx)
                else:
                    free_ranges[idx] = (start_slot + required, length - required)
                return alloc_start
            return None

        def _free_slots(free_ranges: List[Tuple[int, int]], start_slot: int, length: int) -> None:
            free_ranges.append((start_slot, length))
            free_ranges.sort()
            merged: List[Tuple[int, int]] = []
            for cur_start, cur_len in free_ranges:
                if not merged:
                    merged.append((cur_start, cur_len))
                    continue
                prev_start, prev_len = merged[-1]
                prev_end = prev_start + prev_len
                if cur_start <= prev_end:
                    merged[-1] = (prev_start, max(prev_end, cur_start + cur_len) - prev_start)
                else:
                    merged.append((cur_start, cur_len))
            free_ranges[:] = merged

        def _mark_window_done(recovered: _ConcordRecoveredWindow) -> None:
            job = recovered.window.job
            layer_timing = aggregate_timing.get(id(job), {})
            t_wait = time.time()
            batch_id = int(recovered.timing.get('batch_id', 0))
            native.wait_recovery_batch_id(batch_id)
            wait_s = time.time() - t_wait
            recovered.timing['wait_s'] = wait_s
            if checkpoint_dir is not None:
                persisted = _persist_recovered_parity_wave(
                    recovered.window.plans,
                    job,
                    manager,
                    buf_pool,
                    checkpoint_dir,
                    rank,
                    persist_repaired_parity,
                    recovered.window.slot_start,
                )
                layer_timing['persisted_mixed_parity_shards'] = layer_timing.get(
                    'persisted_mixed_parity_shards', 0.0
                ) + float(persisted)
            if hasattr(native, 'get_recovery_batch_milestones'):
                _record_concord_native_batch_milestones(native, batch_id, job.layer_idx)
            batch_timing = {}
            if hasattr(native, 'get_recovery_batch_timing_stats'):
                batch_timing = dict(native.get_recovery_batch_timing_stats())
            for start_key, end_key in (
                ('net_start_us', 'net_end_us'),
                ('decode_start_us', 'decode_end_us'),
            ):
                start_us = float(batch_timing.get(start_key, 0.0) or 0.0)
                end_us = float(batch_timing.get(end_key, 0.0) or 0.0)
                if start_us > 0.0:
                    old_start = float(layer_timing.get(start_key, 0.0) or 0.0)
                    layer_timing[start_key] = (
                        start_us if old_start == 0.0 else min(old_start, start_us)
                    )
                if end_us > 0.0:
                    layer_timing[end_key] = max(
                        float(layer_timing.get(end_key, 0.0) or 0.0), end_us
                    )
            layer_timing['failed_cpu_copy_s'] = layer_timing.get('failed_cpu_copy_s', 0.0) + float(
                batch_timing.get('failed_copy_s', 0.0) or 0.0
            )
            layer_timing['decoder_decode_sum_s'] = layer_timing.get(
                'decoder_decode_sum_s', 0.0
            ) + float(batch_timing.get('decoder_decode_sum_s', 0.0) or 0.0)
            layer_timing['network_wait_s'] += wait_s
            layer_timing['wait_s'] = layer_timing['network_wait_s']
            _concord_recovery_profile(
                recovery_role,
                "network_window_done",
                layer=job.layer_name,
                layer_idx=job.layer_idx,
                wave=recovered.window.wave_idx,
                batch_id=recovered.timing.get('batch_id', 0),
                wait_s=wait_s,
                net_s=batch_timing.get('net_s', 0.0),
                decode_s=batch_timing.get('decode_s', 0.0),
                failed_cpu_copy_s=batch_timing.get('failed_copy_s', 0.0),
            )
            first_network_done["time"] = first_network_done["time"] or time.time()
            if recovered.window.wave_idx + 1 == len(job_windows.get(id(job), [])):
                started = job_network_start.get(id(job), time.time())
                layer_timing['network_batch_s'] = time.time() - started
                layer_timing['rdma_xfer_s'] = layer_timing['network_batch_s']
            completed.put(recovered)

        try:
            pending_windows: List[Tuple[_ConcordRecoveryWindow, Dict[int, torch.Tensor]]] = []
            job_windows: Dict[int, List[_ConcordRecoveryWindow]] = {}
            job_network_start: Dict[int, float] = {}
            for job in jobs:
                windows, my_blocks, layer_timing = _iter_recovery_windows_for_job(
                    job,
                    manager,
                    native,
                    n,
                    rank,
                    preloaded.get(job.encode_iter, {}),
                    buf_pool,
                    recovery_role,
                )
                aggregate_timing[id(job)] = layer_timing
                job_windows[id(job)] = windows
                for window in windows:
                    pending_windows.append((window, my_blocks))

            max_inflight_stripes = _recovery_common_wave_size(n)
            if buf_pool is not None and buf_pool.concurrency != max_inflight_stripes:
                raise RuntimeError(
                    "Concord recovery: buffer concurrency differs from common wave size "
                    f"({buf_pool.concurrency} != {max_inflight_stripes})"
                )
            free_ranges: List[Tuple[int, int]] = [(0, max_inflight_stripes)]
            active_windows: List[Tuple[_ConcordRecoveredWindow, int, int]] = []
            idx = 0
            while idx < len(pending_windows):
                window, my_blocks = pending_windows[idx]
                required_slots = max(len(window.plans), 1)
                if required_slots > max_inflight_stripes:
                    raise RuntimeError(
                        "Concord recovery: one POA recovery window requires "
                        f"{required_slots} slots but buffer pool has {max_inflight_stripes}"
                    )
                slot_start = _alloc_slots(free_ranges, required_slots)
                if slot_start is None:
                    recovered, old_start, old_len = active_windows.pop(0)
                    _mark_window_done(recovered)
                    _free_slots(free_ranges, old_start, old_len)
                    continue

                window.slot_start = slot_start
                job = window.job
                layer_timing = aggregate_timing.get(id(job), {})
                if id(job) not in job_network_start:
                    job_network_start[id(job)] = time.time()
                timing = _submit_recovery_window(native, manager, window, my_blocks, buf_pool, n)
                layer_timing['network_submit_s'] += timing.get('reset_s', 0.0) + timing.get(
                    'submit_s', 0.0
                )
                layer_timing['submit_s'] = layer_timing['network_submit_s']
                recovered = _ConcordRecoveredWindow(window=window, timing=timing)
                active_windows.append((recovered, slot_start, required_slots))
                idx += 1
                _concord_recovery_profile(
                    recovery_role,
                    "network_window_submitted",
                    layer=job.layer_name,
                    layer_idx=job.layer_idx,
                    wave=window.wave_idx,
                    batch_id=timing.get('batch_id', 0),
                    stripes=len(window.plans),
                    active_stripes=int(timing.get('active_stripes', 0.0)),
                    skipped_padding_stripes=(
                        len(window.plans) - int(timing.get('active_stripes', 0.0))
                    ),
                    reset_s=timing.get('reset_s', 0.0),
                    submit_s=timing.get('submit_s', 0.0),
                    slot_start=window.slot_start,
                    inflight_windows=len(active_windows),
                )

            while active_windows:
                recovered, old_start, old_len = active_windows.pop(0)
                _mark_window_done(recovered)
                _free_slots(free_ranges, old_start, old_len)
        except BaseException as exc:
            error_holder["error"] = exc
            if common_readiness is not None:
                common_readiness.fail(exc)
        finally:
            completed.put(None)

    network_thread = threading.Thread(
        target=_network_worker, name=f"concord-recovery-network-rank{rank}", daemon=False
    )
    network_thread.start()
    materialized_jobs: Set[int] = set()
    while True:
        item = completed.get()
        if item is None:
            break
        job = item.window.job
        if id(job) in materialized_jobs:
            continue
        layer_timing = aggregate_timing.get(id(job), {})
        if error_holder["error"] is not None:
            break
        # A job can be materialized after its final window arrives.  Since windows
        # are submitted in job order, the last window has the highest wave index.
        if item.window.wave_idx + 1 < int(layer_timing.get('waves', 0)):
            continue
        record, materialize_timing = _materialize_recovered_layer(
            job,
            manager,
            is_failed,
            item.window.layer_buf,
            full_buf,
            global_tensor_infos,
            runtime=runtime,
            map_to_full_buf=map_to_full_buf,
            clone_runtime_tensors=clone_runtime_tensors,
            recovery_role=recovery_role,
            tensor_views_by_key=tensor_views_by_key,
        )
        layer_timing.update(materialize_timing)
        layer_timing['job_total_s'] = layer_timing.get('network_batch_s', 0.0) + layer_timing.get(
            'materialize_s', 0.0
        )
        results.append((record, layer_timing))
        if common_readiness is not None and is_failed:
            common_readiness.publish(
                _extract_layer_tensors_from_buf(
                    item.window.layer_buf, job.layer_infos, clone_storage=False
                )
            )
        materialized_jobs.add(id(job))
        done_time = time.time()
        last_materialize_done["time"] = done_time
        if record is not None and record.model_tensor_keys:
            last_model_done["time"] = done_time
        if record is not None and record.optimizer_tensor_keys:
            last_optimizer_done["time"] = done_time
        if record is None or job.layer_idx < 0:
            last_common_done["time"] = done_time
        _concord_recovery_profile(
            recovery_role,
            "pipeline_job_done",
            layer=job.layer_name,
            layer_idx=job.layer_idx,
            network_batch_s=layer_timing.get('network_batch_s', 0.0),
            network_submit_s=layer_timing.get('network_submit_s', 0.0),
            network_wait_s=layer_timing.get('network_wait_s', 0.0),
            materialize_s=layer_timing.get('materialize_s', 0.0),
            waves=layer_timing.get('waves', 0),
        )
    network_thread.join()
    if common_readiness is not None and error_holder["error"] is None:
        common_readiness.finish()
    if error_holder["error"] is not None:
        if common_readiness is not None:
            common_readiness.fail(error_holder["error"])
        raise error_holder["error"]
    elapsed = time.time() - t_pipeline
    serial_work_s = sum(
        timing.get('network_batch_s', 0.0) + timing.get('materialize_s', 0.0)
        for _record, timing in results
    )
    overlap_s = max(0.0, serial_work_s - elapsed)
    total_submit_s = sum(timing.get('network_submit_s', 0.0) for _record, timing in results)
    total_wait_s = sum(timing.get('network_wait_s', 0.0) for _record, timing in results)
    total_materialize_s = sum(timing.get('materialize_s', 0.0) for _record, timing in results)
    net_starts = [float(timing.get('net_start_us', 0.0) or 0.0) for _record, timing in results]
    net_ends = [float(timing.get('net_end_us', 0.0) or 0.0) for _record, timing in results]
    net_start_us = min((value for value in net_starts if value > 0.0), default=0.0)
    net_end_us = max(net_ends, default=0.0)
    total_recovery_net_s = (
        ((net_end_us - net_start_us) / 1.0e6)
        if net_start_us > 0.0 and net_end_us > net_start_us
        else 0.0
    )
    total_recovery_decode_s = sum(
        timing.get('decoder_decode_sum_s', 0.0) for _record, timing in results
    )
    total_failed_cpu_copy_s = sum(
        timing.get('failed_cpu_copy_s', 0.0) for _record, timing in results
    )
    for _record, timing in results:
        timing['pipeline_overlap_s'] = overlap_s
        timing['pipeline_critical_s'] = elapsed
    first_network_done_s = (
        first_network_done["time"] - t_pipeline if first_network_done["time"] else 0.0
    )
    last_model_done_s = last_model_done["time"] - t_pipeline if last_model_done["time"] else 0.0
    last_optimizer_done_s = (
        last_optimizer_done["time"] - t_pipeline if last_optimizer_done["time"] else 0.0
    )
    last_common_done_s = last_common_done["time"] - t_pipeline if last_common_done["time"] else 0.0
    last_materialize_done_s = (
        last_materialize_done["time"] - t_pipeline if last_materialize_done["time"] else 0.0
    )
    summary = {
        "pipeline_s": elapsed,
        "network_submit_s": total_submit_s,
        "network_wait_s": total_wait_s,
        "materialize_s": total_materialize_s,
        "recovery_net_s": total_recovery_net_s,
        "recovery_decode_s": total_recovery_decode_s,
        "failed_cpu_copy_s": total_failed_cpu_copy_s,
        "serial_work_s": serial_work_s,
        "pipeline_overlap_s": overlap_s,
        "first_network_done_s": first_network_done_s,
        "last_model_done_s": last_model_done_s,
        "last_optimizer_done_s": last_optimizer_done_s,
        "last_common_done_s": last_common_done_s,
        "last_materialize_done_s": last_materialize_done_s,
        "pipeline_start_delay_s": pipeline_start_delay_s,
    }
    try:
        from megatron.training.global_vars import stash_recovery_timing_summary

        stash_recovery_timing_summary("concord_hw_pipeline", summary)
    except Exception:
        pass
    return results


def _start_layer_recovery_worker(
    jobs: List[_ConcordLayerRecoveryJob],
    manager,
    native,
    n: int,
    rank: int,
    is_failed: bool,
    preloaded: Dict[int, Dict[int, torch.Tensor]],
    buf_pool: Optional[_RecoveryBufPool],
    full_buf: Optional[torch.Tensor],
    global_tensor_infos: List,
    runtime: Optional[_ConcordLayerwiseRuntime],
    cleanup_after: bool,
    map_to_full_buf: str = "all",
    clone_runtime_tensors: bool = True,
    recovery_role: str = "unknown",
    tensor_views_by_key: Optional[Dict[str, torch.Tensor]] = None,
    checkpoint_dir: Optional[Path] = None,
    persist_repaired_parity: bool = True,
    all_layer_metadata: Optional[Dict[int, Dict[str, Dict[str, Any]]]] = None,
    common_readiness: Optional[_ConcordCommonReadiness] = None,
) -> threading.Thread:
    error_holder: Dict[str, Optional[BaseException]] = {"error": None}

    def _worker() -> None:
        t_worker = time.time()
        _concord_recovery_profile(
            recovery_role,
            "worker_start",
            jobs=len(jobs),
            map_to_full_buf=map_to_full_buf,
            cleanup_after=cleanup_after,
        )
        try:
            _run_recovery_pipeline(
                jobs,
                manager,
                native,
                n,
                rank,
                is_failed,
                preloaded,
                buf_pool,
                full_buf,
                global_tensor_infos,
                runtime=runtime,
                map_to_full_buf=map_to_full_buf,
                clone_runtime_tensors=clone_runtime_tensors,
                recovery_role=recovery_role,
                tensor_views_by_key=tensor_views_by_key,
                checkpoint_dir=checkpoint_dir,
                persist_repaired_parity=persist_repaired_parity,
                common_readiness=common_readiness,
            )
            _dispatch_recovery_parity_after_data_recovery(recovery_role)
        except BaseException as exc:
            error_holder["error"] = exc
            if common_readiness is not None:
                common_readiness.fail(exc)
            if runtime is not None:
                error_text = f"{type(exc).__name__}: {exc}"
                for job in jobs:
                    if job.layer_idx >= 0:
                        runtime.mark_layer_error(job.layer_idx, error_text)
        finally:
            try:
                if cleanup_after:
                    _teardown_concord_native_after_load()
            except BaseException as exc:
                if error_holder["error"] is None:
                    error_holder["error"] = exc
                if common_readiness is not None:
                    common_readiness.fail(exc)
                if runtime is not None:
                    error_text = f"{type(exc).__name__}: {exc}"
                    for job in jobs:
                        if job.layer_idx >= 0:
                            runtime.mark_layer_error(job.layer_idx, error_text)
            _concord_recovery_profile(
                recovery_role,
                "worker_done",
                jobs=len(jobs),
                elapsed_s=time.time() - t_worker,
                cleanup_after=cleanup_after,
            )

    worker = threading.Thread(
        target=_worker, name=f"concord-layer-recovery-rank{rank}", daemon=False
    )
    setattr(worker, "_concord_error_holder", error_holder)
    setattr(worker, "_concord_recovery_role", recovery_role)
    setattr(worker, "_concord_job_count", len(jobs))
    worker.start()
    return worker


def _normalize_stripe_block(
    blk: Optional[torch.Tensor], layer_block_size: int, rank: int, layer_name: str, stripe_id: int
) -> torch.Tensor:
    """Pad/truncate a stripe block to layer_block_size."""
    if blk is None or blk.numel() == 0:
        raise RuntimeError(
            "Concord recovery: required stripe block is missing or empty "
            f"rank={rank} layer={layer_name} stripe={stripe_id}"
        )
    if blk.numel() < layer_block_size:
        padded = torch.zeros(layer_block_size, dtype=torch.uint8)
        padded[: blk.numel()] = blk
        return padded
    if blk.numel() > layer_block_size:
        logger.warning(
            "Concord recovery: rank %d layer %s stripe %d block exceeds "
            "layer_block_size (%d > %d), truncating",
            rank,
            layer_name,
            stripe_id,
            blk.numel(),
            layer_block_size,
        )
        return blk[:layer_block_size].contiguous()
    return blk.contiguous()


def _preload_recovery_stripe_blocks(
    n_encode_iters: int,
    all_layer_order: Dict[int, List[str]],
    all_layer_metadata: Dict[int, Dict[str, Dict[str, Any]]],
    recovery_stripe_plans: List[Dict],
    rank: int,
    my_node: int,
    saved_block_size: int,
    all_concord_dirs: List[Optional[Path]],
    block_cache: Optional[Dict[Tuple[str, int, int], torch.Tensor]] = None,
) -> Dict[int, Dict[int, torch.Tensor]]:
    """Read decoder/helper stripe blocks keyed by encode iteration index."""
    import concurrent.futures

    result: Dict[int, Dict[int, torch.Tensor]] = {i: {} for i in range(n_encode_iters)}
    if not recovery_stripe_plans:
        return result

    participating = [
        p
        for p in recovery_stripe_plans
        if my_node == p['decoder_node'] or my_node in p['helper_nodes']
    ]
    if not participating:
        return result

    my_order = all_layer_order.get(rank, [])
    participant_concord_dir = all_concord_dirs[rank] if rank < len(all_concord_dirs) else None
    if participant_concord_dir is None:
        logger.warning("Concord recovery: missing concord dir for participant=%d", rank)
        return result

    cache = block_cache if block_cache is not None else {}
    stripe_plans = ConcordManager().stripe_plans
    source_block_idx_by_sid: Dict[int, int] = {}
    for plan in sorted(participating, key=lambda p: int(p['stripe_id'])):
        sid = int(plan['stripe_id'])
        if _stripe_role_for_node(ConcordManager(), sid, my_node, ConcordManager().concord_n) == int(
            StripeRole.SOURCE
        ):
            source_block_idx_by_sid[sid] = len(source_block_idx_by_sid)
    n_source = (
        sum(1 for plan in stripe_plans if my_node in plan.source_node_ids)
        if stripe_plans
        else len(source_block_idx_by_sid)
    )

    def _load_one(job: Tuple[int, Dict]) -> Tuple[int, int, int, torch.Tensor]:
        encode_iter, plan = job
        sid = int(plan['stripe_id'])
        role = _stripe_role_for_node(ConcordManager(), sid, my_node, ConcordManager().concord_n)
        if encode_iter >= len(my_order):
            raise RuntimeError(
                "Concord recovery: group layer order mismatch during preload "
                f"rank={rank} encode_iter={encode_iter} order_len={len(my_order)}"
            )
        layer_name = my_order[encode_iter]
        meta = all_layer_metadata.get(rank, {}).get(layer_name, {})
        layer_block_size = int(meta.get("block_size", saved_block_size) or saved_block_size)
        sid = int(plan['stripe_id'])
        if role == int(StripeRole.SOURCE):
            blk_idx = (
                _source_blk_idx_for_node_stripe(stripe_plans, int(sid), my_node)
                if stripe_plans
                else source_block_idx_by_sid.get(int(sid), -1)
            )
            n_filled = _n_filled_blocks_for_layer(
                int(meta.get("actual_tensor_size", 0)), layer_block_size, n_source
            )
            if blk_idx >= n_filled:
                return encode_iter, sid, role, torch.zeros(layer_block_size, dtype=torch.uint8)
        cache_key = (layer_name, sid, role)
        cached = cache.get(cache_key)
        if cached is not None and cached.numel() >= layer_block_size:
            blk = cached
        else:
            blk = _read_stripe_block(participant_concord_dir, layer_name, sid, rank, role)
            blk = _normalize_stripe_block(blk, layer_block_size, rank, layer_name, sid)
            if cache_key not in cache:
                cache[cache_key] = blk
        return encode_iter, sid, role, blk

    jobs = [(encode_iter, plan) for encode_iter in range(n_encode_iters) for plan in participating]
    if not jobs:
        return result
    n_workers = min(len(jobs), 8)
    loaded_by_role: Dict[int, int] = {}
    loaded_bytes_by_role: Dict[int, int] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=n_workers) as executor:
        for encode_iter, sid, role, blk in executor.map(_load_one, jobs):
            result[encode_iter][sid] = blk
            loaded_by_role[role] = loaded_by_role.get(role, 0) + 1
            loaded_bytes_by_role[role] = loaded_bytes_by_role.get(role, 0) + int(blk.numel())
    if _concord_debug_enabled():
        logger.debug(
            "Concord recovery preload rank=%d: source=%d encoder_p1=%d parity_p2=%d "
            "source_bytes=%d encoder_p1_bytes=%d parity_p2_bytes=%d",
            rank,
            loaded_by_role.get(int(StripeRole.SOURCE), 0),
            loaded_by_role.get(int(StripeRole.ENCODER), 0),
            loaded_by_role.get(int(StripeRole.PARITY_TARGET), 0),
            loaded_bytes_by_role.get(int(StripeRole.SOURCE), 0),
            loaded_bytes_by_role.get(int(StripeRole.ENCODER), 0),
            loaded_bytes_by_role.get(int(StripeRole.PARITY_TARGET), 0),
        )
    return result


def _prep_survivor_hw_disk(
    manager: ConcordManager,
    checkpoint_dir: Path,
    rank: int,
    main_payload: Dict[str, Any],
    n_encode_iters: int,
    all_layer_order: Dict[int, List[str]],
    all_layer_metadata: Dict[int, Dict[str, Dict[str, Any]]],
    recovery_stripe_plans: List[Dict],
    saved_block_size: int,
    my_node: int,
    all_concord_dirs: List[Optional[Path]],
    preload_recovery: bool,
) -> Tuple[torch.Tensor, Dict[int, Dict[int, torch.Tensor]]]:
    """Assemble local full_buf and recovery preload blocks before network recovery."""
    total_tensor_size = int(main_payload.get("actual_tensor_size", 0))
    safety_margin = max(int(total_tensor_size * 0.01), 4096)
    full_buf = manager.allocate_full_buf(total_tensor_size + safety_margin)
    full_buf.zero_()

    cache_source_keys: Set[Tuple[str, int, int]] = set()
    my_order = all_layer_order.get(rank, [])
    if preload_recovery and recovery_stripe_plans:
        participating = [
            p
            for p in recovery_stripe_plans
            if my_node == p['decoder_node'] or my_node in p['helper_nodes']
        ]
        for encode_iter in range(n_encode_iters):
            if encode_iter >= len(my_order):
                continue
            layer_name = my_order[encode_iter]
            for plan in participating:
                sid = int(plan['stripe_id'])
                role = _stripe_role_for_node(manager, sid, my_node, manager.concord_n)
                if role == int(StripeRole.SOURCE):
                    cache_source_keys.add((layer_name, sid, role))

    block_cache: Dict[Tuple[str, int, int], torch.Tensor] = {}
    _build_full_buf_from_local_blocks(
        checkpoint_dir,
        rank,
        main_payload,
        out_buf=full_buf,
        source_block_cache=block_cache,
        cache_source_keys=cache_source_keys,
    )

    preloaded: Dict[int, Dict[int, torch.Tensor]] = {i: {} for i in range(n_encode_iters)}
    if preload_recovery:
        preloaded = _preload_recovery_stripe_blocks(
            n_encode_iters,
            all_layer_order,
            all_layer_metadata,
            recovery_stripe_plans,
            rank,
            my_node,
            saved_block_size,
            all_concord_dirs,
            block_cache=block_cache,
        )
    return full_buf, preloaded


# ---------------------------------------------------------------------------
# Per-layer recovery pipeline (C++ batch network)
# ---------------------------------------------------------------------------


def _is_data_recovery_plan(plan: Dict[str, Any], n: int) -> bool:
    """Return whether a plan has a target for the critical SOURCE phase."""
    if plan.get('dual_failure'):
        return any(
            int(target.get('original_role', -1)) == int(StripeRole.SOURCE)
            for target in plan.get('failed_targets', [])
        )
    return int(plan.get('failed_pos', n)) < int(ConcordManager().concord_k)


def _is_parity_recovery_plan(plan: Dict[str, Any], n: int) -> bool:
    """Return whether a plan has a target for deferred parity repair."""
    if plan.get('dual_failure'):
        return any(
            int(target.get('original_role', -1))
            in (int(StripeRole.ENCODER), int(StripeRole.PARITY_TARGET))
            for target in plan.get('failed_targets', [])
        )
    return not _is_data_recovery_plan(plan, n)


def _stripe_role_for_node(manager, sid: int, node_id: int, n: int) -> int:
    row = manager.stripe_plans[int(sid)].row
    pos = row.index(int(node_id))
    k = int(manager.concord_k)
    active_width = int(manager.concord_active_width)
    if pos < k:
        return int(StripeRole.SOURCE)
    if pos == k:
        return int(StripeRole.ENCODER)
    if pos < active_width:
        return int(StripeRole.PARITY_TARGET)
    return int(StripeRole.INACTIVE)


def _recovery_window_rows(n: int) -> int:
    return max(1, n)


def _build_recovery_layer_context(
    manager, n: int, job: _ConcordLayerRecoveryJob, layer_total_bytes: int, layer_block_size: int
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Dict[int, bool], int, int]:
    raw_data_plans = [p for p in manager.recovery_stripe_plans if _is_data_recovery_plan(p, n)]
    parity_plans = [p for p in manager.recovery_stripe_plans if _is_parity_recovery_plan(p, n)]
    num_source_stripes = (n - 1) * int(manager.concord_k)
    target_filled = {
        int(node): _n_filled_blocks_for_layer(size, layer_block_size, num_source_stripes)
        for node, size in job.target_actual_sizes.items()
    }
    active_by_stripe: Dict[int, bool] = {}
    skipped_padding_stripes = 0
    enable_padding_skip = os.environ.get("CONCORD_RECOVERY_SKIP_PADDING", "0") == "1"
    for plan in raw_data_plans:
        sid = int(plan['stripe_id'])
        targets = plan.get('failed_targets', []) if plan.get('dual_failure') else [plan]
        source_validity: List[bool] = []
        for target in targets:
            original_role = int(target.get('original_role', -1))
            if original_role != int(StripeRole.SOURCE):
                continue
            failed_node = int(target.get('failed_node', -1))
            blk_idx = _source_blk_idx_for_node_stripe(manager.stripe_plans, sid, failed_node)
            source_validity.append(blk_idx < target_filled.get(failed_node, 0))
        # The critical phase selects SOURCE targets only. Skip a stripe only when
        # every selected SOURCE target is padding.
        active = not source_validity or any(source_validity)
        if source_validity and not active:
            skipped_padding_stripes += 1
            active = not enable_padding_skip
        active_by_stripe[sid] = active
    local_filled = _n_filled_blocks_for_layer(
        layer_total_bytes, layer_block_size, num_source_stripes
    )
    return raw_data_plans, parity_plans, active_by_stripe, skipped_padding_stripes, local_filled


def _prepare_recovery_layer_buffers(
    native,
    manager,
    n: int,
    layer_idx: int,
    layer_block_size: int,
    data_plans: List[Dict[str, Any]],
    preloaded_blocks: Dict[int, torch.Tensor],
    buf_pool: Optional[_RecoveryBufPool],
) -> Tuple[Dict[int, torch.Tensor], Optional[torch.Tensor], int, int, int]:
    num_source_stripes = (n - 1) * int(manager.concord_k)
    my_node = int(manager.rank_in_group) + 1
    decoder_stripes = [p for p in data_plans if my_node == p['decoder_node']]
    helper_stripes = [p for p in data_plans if my_node in p['helper_nodes']]
    failed_stripes = [p for p in data_plans if _is_failed_in_recovery_plan(p, my_node)]

    my_blocks: Dict[int, torch.Tensor] = {}
    for plan in decoder_stripes + helper_stripes:
        sid = plan['stripe_id']
        blk = preloaded_blocks.get(sid)
        if blk is None:
            role = _stripe_role_for_node(manager, int(sid), my_node, n)
            raise RuntimeError(
                "Concord recovery: missing active preloaded block "
                f"layer_idx={layer_idx} stripe={sid} role={role} node={my_node}"
            )
        my_blocks[sid] = blk

    layer_buf = None
    if failed_stripes:
        stable_buf = None
        if buf_pool is not None and buf_pool.stable_failed_layer_bufs is not None:
            stable_buf = buf_pool.stable_failed_layer_bufs.get(layer_idx)
        if stable_buf is not None:
            layer_buf = stable_buf[: num_source_stripes * layer_block_size]
        elif buf_pool is not None and buf_pool.failed_layer_buf is not None:
            layer_buf = buf_pool.failed_layer_buf[: num_source_stripes * layer_block_size]
        else:
            layer_buf = allocate_hugepage_tensor(
                num_source_stripes * layer_block_size, fallback_pin_memory=True
            )
            native.register_recovery_buffer(layer_buf.data_ptr(), layer_buf.numel())

    return my_blocks, layer_buf, len(decoder_stripes), len(helper_stripes), len(failed_stripes)


def _recovery_original_role_for_node(plan: Dict[str, Any], my_node: int) -> Optional[int]:
    if plan.get('dual_failure'):
        for target in plan.get('failed_targets', []):
            if target.get('failed_node') == my_node:
                return target.get('original_role')
        return None
    return plan.get('original_role')


def _submit_recovery_window(
    native,
    manager,
    window: _ConcordRecoveryWindow,
    my_blocks: Dict[int, torch.Tensor],
    buf_pool: Optional[_RecoveryBufPool],
    n: int,
) -> Dict[str, float]:
    my_node = int(manager.rank_in_group) + 1
    job = window.job
    t_reset = time.time()
    batch_id = native.begin_recovery_batch()
    reset_s = time.time() - t_reset
    t_submit = time.time()
    wave_active_stripes = 0
    for submit_idx, stri_plan in enumerate(window.plans):
        sid = stri_plan['stripe_id']
        active = window.active_by_stripe.get(int(sid), True)
        if active:
            wave_active_stripes += 1
        buf_slot = window.slot_start + submit_idx
        helper_block_addr = 0
        decoder_self_block_addr = 0
        decoder_helper_recv_addrs: List[int] = []
        decoder_recovered_addrs: List[int] = []
        failed_recv_buf_addr = 0
        failed_layer_buf_addr = 0
        failed_layer_offset = 0
        failed_ncopy = 0
        store_to_layer_buf = False

        if my_node in stri_plan['helper_nodes']:
            blk = my_blocks.get(sid)
            if blk is not None:
                helper_block_addr = blk.data_ptr()

        if my_node == stri_plan['decoder_node']:
            blk = my_blocks.get(sid)
            if blk is not None:
                decoder_self_block_addr = blk.data_ptr()
            if buf_pool is not None:
                recv_bufs = (
                    buf_pool.decoder_recv_buf_slots[buf_slot]
                    if buf_slot < len(buf_pool.decoder_recv_buf_slots)
                    else buf_pool.decoder_recv_bufs
                )
                for hi in range(len(stri_plan['helper_nodes'])):
                    if hi < len(recv_bufs):
                        rb = recv_bufs[hi][: job.layer_block_size]
                        decoder_helper_recv_addrs.append(rb.data_ptr())
                if buf_slot < len(buf_pool.decoder_recovered_bufs):
                    rec_buf = buf_pool.decoder_recovered_bufs[buf_slot]
                    decoder_recovered_addrs.append(rec_buf[: job.layer_block_size].data_ptr())
                if stri_plan.get('dual_failure') and buf_slot < len(
                    buf_pool.decoder_recovered_buf2s
                ):
                    rec_buf2 = buf_pool.decoder_recovered_buf2s[buf_slot]
                    decoder_recovered_addrs.append(rec_buf2[: job.layer_block_size].data_ptr())

        if _is_failed_in_recovery_plan(stri_plan, my_node):
            if window.layer_buf is not None:
                failed_layer_buf_addr = window.layer_buf.data_ptr()
            original_role = _recovery_original_role_for_node(stri_plan, my_node)
            if active and window.layer_buf is not None and original_role == int(StripeRole.SOURCE):
                store_to_layer_buf = True
                blk_idx = window.source_block_indices.get((int(sid), my_node))
                if blk_idx is None:
                    raise RuntimeError(
                        "Concord recovery: missing source block index for "
                        f"stripe={sid} failed_node={my_node}"
                    )
                failed_layer_offset = blk_idx * job.layer_block_size
                failed_ncopy = min(
                    job.layer_block_size, max(0, job.actual_size - failed_layer_offset)
                )
                if failed_ncopy == job.layer_block_size:
                    failed_recv_buf_addr = window.layer_buf[
                        failed_layer_offset : failed_layer_offset + job.layer_block_size
                    ].data_ptr()
                    store_to_layer_buf = False
            if (
                failed_recv_buf_addr == 0
                and buf_pool is not None
                and buf_slot < len(buf_pool.failed_recv_bufs)
            ):
                failed_recv_buf_addr = buf_pool.failed_recv_bufs[buf_slot][
                    : job.layer_block_size
                ].data_ptr()

        native.submit_recovery_stripe_to_batch(
            batch_id,
            sid,
            job.layer_block_size,
            helper_block_addr,
            decoder_self_block_addr,
            decoder_helper_recv_addrs,
            decoder_recovered_addrs,
            failed_recv_buf_addr,
            failed_layer_buf_addr,
            failed_layer_offset,
            failed_ncopy,
            store_to_layer_buf,
            active,
            [int(StripeRole.SOURCE)] if stri_plan.get('dual_failure') else [],
        )

    native.end_recovery_batch(batch_id)
    submit_s = time.time() - t_submit
    return {
        "batch_id": int(batch_id),
        "reset_s": reset_s,
        "submit_s": submit_s,
        "wait_s": 0.0,
        "active_stripes": float(wave_active_stripes),
    }


def _submit_recovery_network(
    native,
    manager,
    layer_name: str,
    layer_idx: int,
    layer_block_size: int,
    layer_total_bytes: int,
    n: int,
    rank: int,
    preloaded_blocks: Dict[int, torch.Tensor],
    buf_pool: Optional[_RecoveryBufPool] = None,
    recovery_role: str = "unknown",
) -> Tuple[Optional[torch.Tensor], Dict[str, float]]:
    """Submit one layer of stripe recovery via C++ batch pipeline."""
    my_node = int(manager.rank_in_group) + 1
    layer_timing: Dict[str, float] = {
        'rdma_xfer_s': 0.0,
        'decode_s': 0.0,
        'network_batch_s': 0.0,
        'submit_s': 0.0,
        'wait_s': 0.0,
        'waves': 0,
    }

    if not manager.recovery_stripe_plans:
        return None, layer_timing

    raw_data_plans = [p for p in manager.recovery_stripe_plans if _is_data_recovery_plan(p, n)]
    parity_plans = [p for p in manager.recovery_stripe_plans if _is_parity_recovery_plan(p, n)]

    _dbg = _concord_debug_enabled()
    num_source_stripes = (n - 1) * int(manager.concord_k)
    n_filled_blocks = _n_filled_blocks_for_layer(
        layer_total_bytes, layer_block_size, num_source_stripes
    )
    data_plans: List[Dict[str, Any]] = []
    skipped_padding_stripes = 0
    active_by_stripe: Dict[int, bool] = {}
    enable_padding_skip = os.environ.get("CONCORD_RECOVERY_SKIP_PADDING", "0") == "1"
    for plan in raw_data_plans:
        active = True
        sid = int(plan['stripe_id'])
        if plan.get('dual_failure'):
            source_validity = []
            for target in plan.get('failed_targets', []):
                if int(target.get('original_role', -1)) != int(StripeRole.SOURCE):
                    continue
                failed_node = int(target.get('failed_node', -1))
                blk_idx = _source_blk_idx_for_node_stripe(manager.stripe_plans, sid, failed_node)
                source_validity.append(blk_idx < n_filled_blocks)
            if source_validity and not any(source_validity):
                skipped_padding_stripes += 1
                active = not enable_padding_skip
        else:
            original_role = int(plan.get('original_role', -1))
            if original_role == int(StripeRole.SOURCE):
                failed_node = int(plan.get('failed_node', -1))
                blk_idx = _source_blk_idx_for_node_stripe(manager.stripe_plans, sid, failed_node)
                if blk_idx >= n_filled_blocks:
                    skipped_padding_stripes += 1
                    active = not enable_padding_skip
        active_by_stripe[sid] = active
        data_plans.append(plan)

    if not data_plans:
        if _dbg:
            logger.debug(
                "Concord recovery layer %s: rank %d has no critical SOURCE stripes "
                "(skipped parity stripes=%d padding stripes=%d)",
                layer_name,
                rank,
                len(parity_plans),
                skipped_padding_stripes,
            )
        return None, layer_timing

    decoder_stripes = [p for p in data_plans if my_node == p['decoder_node']]
    helper_stripes = [p for p in data_plans if my_node in p['helper_nodes']]
    failed_stripes = [p for p in data_plans if _is_failed_in_recovery_plan(p, my_node)]
    is_failed = len(failed_stripes) > 0

    if _dbg:
        logger.debug(
            "Concord recovery layer %s: rank %d — critical=%d raw_critical=%d "
            "parity_deferred=%d padding_skipped=%d filled=%d/%d "
            "decoder=%d helper=%d failed=%d stripes",
            layer_name,
            rank,
            len(data_plans),
            len(raw_data_plans),
            len(parity_plans),
            skipped_padding_stripes,
            n_filled_blocks,
            num_source_stripes,
            len(decoder_stripes),
            len(helper_stripes),
            len(failed_stripes),
        )

    my_blocks: Dict[int, torch.Tensor] = {}
    for plan in decoder_stripes + helper_stripes:
        sid = plan['stripe_id']
        blk = preloaded_blocks.get(sid)
        if blk is None:
            role = _stripe_role_for_node(manager, int(sid), my_node, n)
            raise RuntimeError(
                "Concord recovery: missing active preloaded block "
                f"layer_idx={layer_idx} stripe={sid} role={role} node={my_node}"
            )
        my_blocks[sid] = blk

    layer_buf = None
    if is_failed:
        stable_buf = None
        if buf_pool is not None and buf_pool.stable_failed_layer_bufs is not None:
            stable_buf = buf_pool.stable_failed_layer_bufs.get(layer_idx)
        if stable_buf is not None:
            layer_buf = stable_buf[: num_source_stripes * layer_block_size]
        elif buf_pool is not None and buf_pool.failed_layer_buf is not None:
            layer_buf = buf_pool.failed_layer_buf[: num_source_stripes * layer_block_size]
        else:
            layer_buf = allocate_hugepage_tensor(
                num_source_stripes * layer_block_size, fallback_pin_memory=True
            )
            native.register_recovery_buffer(layer_buf.data_ptr(), layer_buf.numel())

    src_block_per_node: Dict[int, int] = {node: 0 for node in range(1, n + 1)}

    wave_size = buf_pool.concurrency if buf_pool is not None else max(n, 1)
    t_network = time.time()
    for wave_start in range(0, len(data_plans), wave_size):
        wave_plans = data_plans[wave_start : wave_start + wave_size]
        wave_idx = int(wave_start / wave_size)
        layer_timing['waves'] += 1
        t_reset = time.time()
        native.reset_recovery_batch()
        reset_s = time.time() - t_reset
        t_submit = time.time()
        wave_active_stripes = 0
        for submit_idx, stri_plan in enumerate(wave_plans):
            sid = stri_plan['stripe_id']
            active = active_by_stripe.get(int(sid), True)
            if active:
                wave_active_stripes += 1
            buf_slot = submit_idx
            helper_block_addr = 0
            decoder_self_block_addr = 0
            decoder_helper_recv_addrs: List[int] = []
            decoder_recovered_addrs: List[int] = []
            failed_recv_buf_addr = 0
            failed_layer_buf_addr = 0
            failed_layer_offset = 0
            failed_ncopy = 0
            store_to_layer_buf = False

            if my_node in stri_plan['helper_nodes']:
                blk = my_blocks.get(sid)
                if blk is not None:
                    helper_block_addr = blk.data_ptr()

            if my_node == stri_plan['decoder_node']:
                blk = my_blocks.get(sid)
                if blk is not None:
                    decoder_self_block_addr = blk.data_ptr()
                if buf_pool is not None:
                    recv_bufs = (
                        buf_pool.decoder_recv_buf_slots[buf_slot]
                        if buf_slot < len(buf_pool.decoder_recv_buf_slots)
                        else buf_pool.decoder_recv_bufs
                    )
                    for hi in range(len(stri_plan['helper_nodes'])):
                        if hi < len(recv_bufs):
                            rb = recv_bufs[hi][:layer_block_size]
                            decoder_helper_recv_addrs.append(rb.data_ptr())
                    if buf_slot < len(buf_pool.decoder_recovered_bufs):
                        rec_buf = buf_pool.decoder_recovered_bufs[buf_slot]
                        decoder_recovered_addrs.append(rec_buf[:layer_block_size].data_ptr())
                    if stri_plan.get('dual_failure') and buf_slot < len(
                        buf_pool.decoder_recovered_buf2s
                    ):
                        rec_buf2 = buf_pool.decoder_recovered_buf2s[buf_slot]
                        decoder_recovered_addrs.append(rec_buf2[:layer_block_size].data_ptr())

            if _is_failed_in_recovery_plan(stri_plan, my_node):
                if layer_buf is not None:
                    failed_layer_buf_addr = layer_buf.data_ptr()

                if stri_plan.get('dual_failure'):
                    original_role = None
                    for target in stri_plan['failed_targets']:
                        if target['failed_node'] == my_node:
                            original_role = target['original_role']
                            break
                else:
                    original_role = stri_plan.get('original_role')

                if active and layer_buf is not None and original_role == int(StripeRole.SOURCE):
                    store_to_layer_buf = True
                    blk_idx = src_block_per_node[my_node]
                    src_block_per_node[my_node] += 1
                    failed_layer_offset = blk_idx * layer_block_size
                    failed_ncopy = min(
                        layer_block_size, max(0, layer_total_bytes - failed_layer_offset)
                    )
                    if failed_ncopy == layer_block_size:
                        failed_recv_buf_addr = layer_buf[
                            failed_layer_offset : failed_layer_offset + layer_block_size
                        ].data_ptr()
                        store_to_layer_buf = False

                if (
                    failed_recv_buf_addr == 0
                    and buf_pool is not None
                    and buf_slot < len(buf_pool.failed_recv_bufs)
                ):
                    failed_recv_buf_addr = buf_pool.failed_recv_bufs[buf_slot][
                        :layer_block_size
                    ].data_ptr()

            native.submit_recovery_stripe(
                sid,
                layer_block_size,
                helper_block_addr,
                decoder_self_block_addr,
                decoder_helper_recv_addrs,
                decoder_recovered_addrs,
                failed_recv_buf_addr,
                failed_layer_buf_addr,
                failed_layer_offset,
                failed_ncopy,
                store_to_layer_buf,
                active,
            )

        native.submit_recovery_sentinel()
        submit_s = time.time() - t_submit
        t_wait = time.time()
        native.wait_recovery_batch()
        wait_s = time.time() - t_wait
        layer_timing['submit_s'] += submit_s + reset_s
        layer_timing['wait_s'] += wait_s
        _concord_recovery_profile(
            recovery_role,
            "network_wave_done",
            layer=layer_name,
            layer_idx=layer_idx,
            wave=wave_idx,
            stripes=len(wave_plans),
            wave_size=wave_size,
            pool_concurrency=(buf_pool.concurrency if buf_pool is not None else 0),
            active_stripes=wave_active_stripes,
            skipped_padding_stripes=len(wave_plans) - wave_active_stripes,
            reset_s=reset_s,
            submit_s=submit_s,
            wait_s=wait_s,
        )

    layer_timing['network_batch_s'] = time.time() - t_network
    layer_timing['rdma_xfer_s'] = layer_timing['network_batch_s']
    _concord_recovery_profile(
        recovery_role,
        "network_batch_done",
        layer=layer_name,
        layer_idx=layer_idx,
        stripes=len(data_plans),
        raw_stripes=len(raw_data_plans),
        active_stripes=sum(
            1 for plan in data_plans if active_by_stripe.get(int(plan['stripe_id']), True)
        ),
        skipped_padding_stripes=(
            sum(1 for plan in data_plans if not active_by_stripe.get(int(plan['stripe_id']), True))
        ),
        padding_candidate_stripes=skipped_padding_stripes,
        padding_skip_enabled=enable_padding_skip,
        n_filled_blocks=n_filled_blocks,
        decoder_stripes=len(decoder_stripes),
        helper_stripes=len(helper_stripes),
        failed_stripes=len(failed_stripes),
        waves=layer_timing['waves'],
        wave_size=wave_size,
        pool_concurrency=(buf_pool.concurrency if buf_pool is not None else 0),
        network_batch_s=layer_timing['network_batch_s'],
        submit_s=layer_timing['submit_s'],
        wait_s=layer_timing['wait_s'],
    )

    if is_failed:
        n_stored = src_block_per_node.get(my_node, 0)
        expected_stored = sum(
            1
            for plan in failed_stripes
            if int(plan.get('original_role', -1)) == int(StripeRole.SOURCE)
            and active_by_stripe.get(int(plan['stripe_id']), True)
        )
        if _dbg:
            logger.debug(
                "Concord recovery: %s — stored %d SOURCE blocks (expected %d)",
                layer_name,
                n_stored,
                expected_stored,
            )
        if n_stored != expected_stored:
            raise RuntimeError(
                f"Concord recovery: layer {layer_name} stored {n_stored} "
                f"SOURCE blocks, expected {expected_stored}"
            )

    return layer_buf, layer_timing


def _recover_one_layer_network(
    manager,
    native,
    layer_name: str,
    layer_idx: int,
    layer_block_size: int,
    layer_total_bytes: int,
    n: int,
    rank: int,
    preloaded_blocks: Dict[int, torch.Tensor],
    buf_pool: Optional[_RecoveryBufPool] = None,
    recovery_role: str = "unknown",
) -> Tuple[Optional[torch.Tensor], Dict[str, float]]:
    """Run stripe-level RS decode recovery for one layer via C++ batch pipeline."""
    return _submit_recovery_network(
        native,
        manager,
        layer_name,
        layer_idx,
        layer_block_size,
        layer_total_bytes,
        n,
        rank,
        preloaded_blocks,
        buf_pool,
        recovery_role=recovery_role,
    )


# ---------------------------------------------------------------------------
# Training exit teardown: explicit stop after eval, not in __del__
# ---------------------------------------------------------------------------


def _teardown_concord_after_training() -> None:
    """Synchronized Concord teardown at end of training/eval."""
    from megatron.training import get_args

    args = get_args()
    if not getattr(args, "use_concord", False):
        return
    from .legacy_async_save import get_legacy_async_save_manager
    get_legacy_async_save_manager("Concord").maybe_finalize(blocking=True)
    rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else 0
    debug = _concord_debug_enabled()
    if debug:
        logger.debug("CONCORD teardown trace rank=%d: enter Concord teardown", rank)
    service = _get_active_concord_recovery_service()
    manager = ConcordManager()
    if service.safe_point_teardown_done and manager.get_native() is None:
        if debug:
            logger.debug("CONCORD teardown trace rank=%d: teardown already completed", rank)
        return
    if debug:
        logger.debug("CONCORD teardown trace rank=%d: before recovery worker wait", rank)
    concord_wait_for_async_recovery()
    concord_drain_recovery_parity("after_training", allow_start_pending=True)
    if debug:
        logger.debug("CONCORD teardown trace rank=%d: after recovery worker wait", rank)
    if manager.get_native() is None:
        return
    if debug:
        logger.debug("Concord: tearing down native module after training (rank %d)", rank)
    _wait_previous_async_writers(debug=debug, rank=rank)
    if debug:
        logger.debug("CONCORD teardown trace rank=%d: save writers drained", rank)
    if debug:
        logger.debug("CONCORD teardown trace rank=%d: before manager cleanup", rank)
    manager.cleanup(teardown=True)
    if debug:
        logger.debug("CONCORD teardown trace rank=%d: after manager cleanup", rank)


# ---------------------------------------------------------------------------
# Load teardown: explicit cleanup after recovery only
# ---------------------------------------------------------------------------


def _teardown_concord_native_after_load() -> None:
    """Stop and release native module after load/recovery (not used on save path)."""
    _wait_previous_async_writers(debug=_concord_debug_enabled())
    manager = ConcordManager()
    if manager.get_native() is None:
        return
    rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else 0
    role = getattr(manager, "_concord_recovery_role", "unknown")
    service = _get_active_concord_recovery_service()
    if service.worker is not threading.current_thread():
        service.wait_all(reason="load_teardown")
    concord_drain_recovery_parity("load_teardown", allow_start_pending=True)
    try:
        from megatron.training import get_args

        args = get_args()
    except Exception:
        args = None

    inprocess_reuse = bool(
        args is not None and getattr(args, "ft_inprocess_recovery_benchmark", False)
    )
    if inprocess_reuse:
        _flush_recovery_async_parity("load_teardown_inprocess_reuse", role)
        manager.end_recovery()
        _concord_recovery_profile(role, "teardown_skipped_inprocess_reuse")
        if _concord_debug_enabled():
            logger.debug(
                "Concord legacy load: keeping native module alive for in-process reuse (rank %d)",
                rank,
            )
        return

    defer_teardown = bool(args is not None and getattr(args, "concord_defer_load_teardown", False))
    if defer_teardown:
        _concord_recovery_profile(role, "teardown_deferred")
        if _concord_debug_enabled():
            logger.debug("Concord legacy load: deferred native teardown after load (rank %d)", rank)
        return
    skip_barrier = bool(
        args is not None and getattr(args, "concord_skip_load_teardown_barrier", False)
    )
    _flush_recovery_async_parity("load_teardown", role)
    _concord_recovery_profile(role, "teardown_start", sync=not skip_barrier)
    t_cleanup = time.time()
    if _concord_debug_enabled():
        logger.debug("Concord legacy load: cleaning up native module (rank %d)", rank)
    recovery_only = bool(
        args is not None and getattr(args, "concord_recovery_only_teardown", False)
    )
    if recovery_only and hasattr(manager, "cleanup_recovery"):
        manager.cleanup_recovery(teardown=True, sync=not skip_barrier)
    else:
        manager.cleanup(teardown=True, sync=not skip_barrier)
    teardown_s = time.time() - t_cleanup
    try:
        from megatron.training.global_vars import add_recovery_teardown_time

        add_recovery_teardown_time(teardown_s)
    except Exception:
        pass
    _concord_recovery_profile(role, "teardown_done", elapsed_s=teardown_s, sync=not skip_barrier)


# ---------------------------------------------------------------------------
# Main recovery entry point
# ---------------------------------------------------------------------------


def _concord_inprocess_workspace_enabled() -> bool:
    try:
        from megatron.training import get_args

        args = get_args()
        return bool(
            getattr(args, "ft_inprocess_recovery_benchmark", False)
            and getattr(args, "_ft_inprocess_recovery_active", False)
        )
    except Exception:
        return False


def _concord_checkpoint_file_signature(
    checkpoint_dir: Path, failed_global_ranks: List[int]
) -> Tuple[Tuple[str, int, int], ...]:
    """Stat immutable Concord inputs; parity-repair outputs are excluded."""
    root = checkpoint_dir.resolve()
    entries: List[Tuple[str, int, int]] = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames.sort()
        for filename in sorted(filenames):
            if not (filename.startswith("concord_") or filename.endswith(".pt")):
                continue
            # Recovery parity repair intentionally rewrites failed-rank shards.
            # They are outputs, not preload inputs, and must not invalidate the cache.
            if filename.startswith("concord_shard_rank"):
                match = re.match(r"concord_shard_rank(\d+)(?:_|\.)", filename)
                if match and int(match.group(1)) in failed_global_ranks:
                    continue
            path = Path(dirpath) / filename
            stat = path.stat()
            entries.append((str(path.relative_to(root)), int(stat.st_size), int(stat.st_mtime_ns)))
    return tuple(entries)


def _concord_inprocess_workspace_key(
    checkpoint_dir: Path, manager: ConcordManager, failed_global_ranks: List[int]
) -> Tuple[Any, ...]:
    from megatron.training import get_args

    args = get_args()
    rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else 0
    world_size = torch.distributed.get_world_size() if torch.distributed.is_initialized() else 1
    table_path = Path(manager.get_resolved_table_path()).resolve()
    table_stat = table_path.stat()
    env_names = (
        "CONCORD_RDMA_LANES_PER_PEER",
        "CONCORD_RDMA_SEND_LANES_PER_PEER",
        "CONCORD_RDMA_RECV_LANES_PER_PEER",
        "CONCORD_INTERFACE",
        "CONCORD_BASE_IP",
        "CONCORD_BASE_PORT",
        "MASTER_ADDR",
        "MASTER_PORT",
        "CONCORD_RECOVERY_CONCURRENCY",
        "CONCORD_RECOVERY_SKIP_PADDING",
    )
    return (
        str(checkpoint_dir.resolve()),
        _concord_checkpoint_file_signature(checkpoint_dir, failed_global_ranks),
        (str(table_path), int(table_stat.st_size), int(table_stat.st_mtime_ns)),
        rank,
        world_size,
        int(manager.group_id),
        int(manager.rank_in_group),
        tuple(manager.group_member_ranks or ()),
        tuple(sorted(int(r) for r in failed_global_ranks)),
        int(manager.concord_n),
        int(manager.num_stripes),
        bool(getattr(args, "concord_async_recovery_forward", False)),
        bool(_concord_recovery_parity_repair_enabled()),
        bool(_concord_recovery_async_parity_enabled()),
        tuple((name, os.environ.get(name)) for name in env_names),
    )


def _prepare_concord_inprocess_workspace_reset(role: str) -> float:
    """Drain the previous generation before cached buffers can be overwritten."""
    start = time.time()
    service = _get_active_concord_recovery_service()
    service.wait_all(reason="inprocess_workspace_reset")
    concord_drain_recovery_parity("inprocess_workspace_reset", allow_start_pending=True)
    if _pending_optimizer_state is not None or _pending_optimizer_container is not None:
        raise RuntimeError(
            "Concord cannot reset the in-process recovery workspace while optimizer "
            "state still references the previous recovery generation."
        )
    return time.time() - start


def _log_concord_inprocess_setup_timing(cache_status: str, values: Dict[str, float]) -> None:
    maxima = _timing_max_dict(values)
    rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else 0
    if rank == 0:
        logger.info(
            "Concord in-process recovery setup (MAX): cache=%s metadata_plan_s=%.6fs "
            "disk_preload_s=%.6fs alloc_touch_register_s=%.6fs reset_s=%.6fs total_s=%.6fs",
            cache_status,
            maxima["metadata_plan_s"],
            maxima["disk_preload_s"],
            maxima["alloc_touch_register_s"],
            maxima["reset_s"],
            maxima["total_s"],
        )


def recover_concord_legacy_hardware(
    checkpoint_name: str, failed_global_ranks: List[int]
) -> Tuple[Dict[str, Any], Dict[str, float]]:
    """Main entry point for Concord hardware recovery.

    Phases (timed separately):
    1. prep — RDMA init, main I/O, disk assemble + recovery preload (before network_encode)
    2. network_encode — per-layer RDMA RS data recovery only; parity is profiled separately
    3. rebuild_sd — metadata-only state_dict reconstruct (survivors use prep full_buf)
    """
    rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else 0
    world_size = torch.distributed.get_world_size() if torch.distributed.is_initialized() else 1
    _dbg = _concord_debug_enabled()

    timings: Dict[str, float] = {
        'prep': 0.0,
        'main_io': 0.0,
        'disk_io': 0.0,
        'network_encode': 0.0,
        'network_submit': 0.0,
        'network_wait': 0.0,
        'materialize': 0.0,
        'pipeline_overlap': 0.0,
        'pipeline_critical': 0.0,
        'rebuild_sd': 0.0,
    }
    t_prep = time.time()

    manager = ConcordManager()
    manager.init_concord_if_enabled()
    native = manager.get_native()
    if native is None:
        raise RuntimeError("Concord hardware recovery: native module not available")

    n = native.n()
    rg = manager.rank_in_group
    gdr = True
    my_node = int(manager.rank_in_group) + 1

    if _dbg:
        logger.debug(
            "Concord hardware recovery: rank=%d group=%d rig=%d n=%d gdr=%s failed=%s",
            rank,
            manager.group_id,
            rg,
            n,
            gdr,
            failed_global_ranks,
        )

    is_failed = rank in failed_global_ranks
    is_survivor = not is_failed
    checkpoint_dir = _checkpoint_dir_from_path(checkpoint_name)
    workspace_enabled = _concord_inprocess_workspace_enabled()
    workspace_key = None
    workspace = None
    setup_start = time.time()
    setup_timing = {
        "metadata_plan_s": 0.0,
        "disk_preload_s": 0.0,
        "alloc_touch_register_s": 0.0,
        "reset_s": 0.0,
        "total_s": 0.0,
    }
    if workspace_enabled:
        setup_timing["reset_s"] = _prepare_concord_inprocess_workspace_reset(
            getattr(manager, "_concord_recovery_role", "unknown")
        )
        workspace_key = _concord_inprocess_workspace_key(
            checkpoint_dir, manager, failed_global_ranks
        )
        workspace = manager.get_inprocess_recovery_workspace(workspace_key)
    cache_hit = workspace is not None
    metadata_plan_start = time.time()
    if workspace is None:
        manager.init_concord_hardware_recovery(failed_global_ranks)
    else:
        manager.activate_cached_recovery_plans(
            failed_global_ranks,
            workspace["recovery_stripe_plans"],
            workspace["recovery_dual_failure"],
        )
    failed_group_ranks = [
        member
        for member in (manager.group_member_ranks or [])
        if member in set(failed_global_ranks)
    ]

    # All ranks must participate in the same metadata all_gather (failed ranks may
    # lack local main.pt).
    t_main = time.time()
    if workspace is None:
        main_payload = _load_concord_main_payload(
            checkpoint_dir, rank, world_size, load_tensor_buffer=False
        )
        all_tensor_infos, all_layer_order, all_layer_metadata = _concord_metadata_from_payload(
            main_payload, rank if is_failed else None
        )
    else:
        main_payload = copy.copy(workspace["main_payload"])
        main_payload["tensor_buffer"] = None
        all_tensor_infos = workspace["all_tensor_infos"]
        all_layer_order = workspace["all_layer_order"]
        all_layer_metadata = workspace["all_layer_metadata"]
    timings['main_io'] = time.time() - t_main
    saved_layout = {
        "n": int(main_payload["n"]),
        "k": int(main_payload["k"]),
        "m": int(main_payload["m"]),
        "active_width": int(main_payload["active_width"]),
    }
    runtime_layout = {
        "n": int(manager.concord_n),
        "k": int(manager.concord_k),
        "m": int(manager.concord_m),
        "active_width": int(manager.concord_active_width),
    }
    if saved_layout != runtime_layout:
        raise RuntimeError(
            "Concord checkpoint coding layout does not match runtime: "
            f"saved={saved_layout} runtime={runtime_layout}"
        )

    optimizer_layer_map = _optimizer_layer_map_for_rank(main_payload, rank)
    main_payload["optimizer_layer_map"] = optimizer_layer_map
    setattr(manager, "_concord_optimizer_layer_map", optimizer_layer_map)

    if is_failed and rank in all_tensor_infos:
        global_tensor_infos = all_tensor_infos[rank]
        main_payload["tensor_infos"] = global_tensor_infos
        all_sizes = main_payload.get("all_actual_tensor_sizes", {})
        if rank in all_sizes:
            total_tensor_size = int(all_sizes[rank])
        else:
            total_tensor_size = tensor_layout_size(global_tensor_infos)
        main_payload["actual_tensor_size"] = total_tensor_size
    else:
        global_tensor_infos = main_payload.get("tensor_infos", [])
        total_tensor_size = int(main_payload.get("actual_tensor_size", 0))

    flat_key_roots = main_payload.get("flat_key_roots", [])
    saved_block_size = int(main_payload.get("block_size", 64 * 1024 * 1024))

    group_members = manager.group_member_ranks or [rank]
    if all_layer_order:
        n_encode_iters = max(len(all_layer_order.get(r, [])) for r in group_members)
    else:
        n_encode_iters = len(main_payload.get("layer_names", []))
    if _dbg:
        logger.debug(
            "Concord recovery: main loaded encode_iters=%d group_layer_orders=%s",
            n_encode_iters,
            {r: all_layer_order.get(r, []) for r in group_members},
        )

    if workspace is None:
        all_concord_dirs = _gather_all_concord_dirs(checkpoint_dir, world_size)
    else:
        all_concord_dirs = workspace["all_concord_dirs"]
    involved = is_failed or bool(manager.recovery_stripe_plans)
    data_recovery_plans = [p for p in manager.recovery_stripe_plans if _is_data_recovery_plan(p, n)]
    parity_recovery_plans = [
        p for p in manager.recovery_stripe_plans if _is_parity_recovery_plan(p, n)
    ]
    setup_timing["metadata_plan_s"] = time.time() - metadata_plan_start

    if manager.recovery_stripe_plans and _dbg:
        logger.debug(
            "Concord recovery: critical SOURCE recovery critical_stripes=%d "
            "deferred_parity_stripes=%d",
            len(data_recovery_plans),
            len(parity_recovery_plans),
        )
    failed_by_group: Dict[int, int] = {}
    for failed_rank in failed_global_ranks:
        failed_group = manager._get_group_id(failed_rank, world_size, n)
        failed_by_group[failed_group] = failed_by_group.get(failed_group, 0) + 1
    dual_group_count = sum(count == 2 for count in failed_by_group.values())
    if rank == 0 and dual_group_count:
        critical_targets = sum(
            sum(
                int(target.get('original_role', -1)) == int(StripeRole.SOURCE)
                for target in plan.get('failed_targets', [])
            )
            for plan in data_recovery_plans
            if plan.get('dual_failure')
        )
        deferred_targets = sum(
            sum(
                int(target.get('original_role', -1))
                in (int(StripeRole.ENCODER), int(StripeRole.PARITY_TARGET))
                for target in plan.get('failed_targets', [])
            )
            for plan in parity_recovery_plans
            if plan.get('dual_failure')
        )
        logger.info(
            "Concord HW2 recovery: failed_ranks=%s dual_groups=%d "
            "local_critical_stripes=%d local_deferred_parity_stripes=%d "
            "local_critical_targets=%d local_deferred_parity_targets=%d "
            "group_synchronized_layers=%d",
            failed_global_ranks,
            dual_group_count,
            len(data_recovery_plans),
            len(parity_recovery_plans),
            critical_targets,
            deferred_targets,
            n_encode_iters,
        )

    t_disk = time.time()
    preloaded: Dict[int, Dict[int, torch.Tensor]] = {i: {} for i in range(n_encode_iters)}
    full_buf = None
    if workspace is not None:
        full_buf = workspace["full_buf"]
        preloaded = workspace["preloaded"]
    elif is_survivor:
        full_buf, preloaded = _prep_survivor_hw_disk(
            manager,
            checkpoint_dir,
            rank,
            main_payload,
            n_encode_iters,
            all_layer_order,
            all_layer_metadata,
            data_recovery_plans,
            saved_block_size,
            my_node,
            all_concord_dirs,
            preload_recovery=bool(data_recovery_plans),
        )
        for blocks in preloaded.values():
            for blk in blocks.values():
                if blk.numel() > 1:
                    native.register_recovery_buffer(blk.data_ptr(), blk.numel())
    timings['disk_io'] = time.time() - t_disk
    setup_timing["disk_preload_s"] = timings['disk_io']

    if is_survivor and not involved and _dbg:
        logger.debug("Concord recovery: rank %d not involved in recovery, local load only", rank)

    max_block_size = max(
        _max_layer_block_size(member, all_layer_order, all_layer_metadata, saved_block_size)
        for member in group_members
    )
    role_plans_for_buffers = (
        manager.recovery_stripe_plans
        if _concord_recovery_parity_repair_enabled()
        else data_recovery_plans
    )
    is_decoder = any(my_node == p['decoder_node'] for p in role_plans_for_buffers)
    is_helper = any(my_node in p['helper_nodes'] for p in role_plans_for_buffers)
    recovery_role = _concord_recovery_role(is_failed, is_decoder, is_helper, involved)
    setattr(manager, "_concord_recovery_role", recovery_role)
    _get_active_concord_recovery_service().reset_for_load(recovery_role)
    _concord_recovery_profile(
        recovery_role,
        "rank_role",
        is_failed=is_failed,
        is_decoder=is_decoder,
        is_helper=is_helper,
        involved=involved,
        critical_stripes=len(data_recovery_plans),
        deferred_parity_stripes=len(parity_recovery_plans),
        encode_iters=n_encode_iters,
        disk_io_s=timings['disk_io'],
    )
    try:
        from megatron.training.global_vars import update_recovery_to_forward_timer_context

        update_recovery_to_forward_timer_context(role=recovery_role)
    except Exception:
        pass

    buf_pool: Optional[_RecoveryBufPool] = None

    layerwise_records: List[_ConcordLayerReadyRecord] = []
    direct_tensor_views_by_key: Optional[Dict[str, torch.Tensor]] = {} if is_failed else None

    async_forward = False
    async_detach_safe = False
    try:
        from megatron.training import get_args

        args = get_args()
        async_forward = bool(getattr(args, "concord_async_recovery_forward", False))
        async_detach_safe = True
    except Exception:
        async_forward = False
        async_detach_safe = False
    runtime_for_recovery: Optional[_ConcordLayerwiseRuntime] = None
    if async_forward and is_failed:
        pending_records = _make_pending_layerwise_records(
            rank,
            is_failed,
            main_payload,
            all_layer_order,
            all_layer_metadata,
            all_concord_dirs,
            checkpoint_dir,
            saved_block_size,
            n_encode_iters,
            recovery_rank=rank,
        )
        runtime_for_recovery = _ConcordLayerwiseRuntime(pending_records)
        _set_active_concord_layerwise_runtime(runtime_for_recovery)
        if _dbg:
            logger.debug(
                "Concord recovery: async-forward runtime prepared layers=%d "
                "(worker-backed recovery joins before state_dict rebuild)",
                len(pending_records),
            )

    if workspace is not None:
        recovery_jobs = workspace["recovery_jobs"]
    else:
        recovery_jobs: List[_ConcordLayerRecoveryJob] = []
        for encode_iter in range(n_encode_iters):
            if not involved:
                continue
            job = _make_layer_recovery_job(
                encode_iter,
                rank,
                is_failed,
                main_payload,
                all_layer_order,
                all_layer_metadata,
                all_concord_dirs,
                checkpoint_dir,
                saved_block_size,
                recovery_rank=rank,
                failed_group_ranks=failed_group_ranks,
                group_members=manager.group_member_ranks or [rank],
            )
            if job is not None:
                recovery_jobs.append(job)
    common_wave_size = _recovery_common_wave_size(n)
    _validate_recovery_alignment(recovery_jobs, manager.recovery_stripe_plans, n, common_wave_size)
    if _dbg:
        logger.debug(
            "Concord recovery job order rank=%d role=%s: %s",
            rank,
            recovery_role,
            [(job.layer_name, job.layer_idx, job.encode_iter) for job in recovery_jobs],
        )

    alloc_start = time.time()
    if workspace is not None:
        buf_pool = workspace["buf_pool"]
    else:
        buf_pool = _allocate_recovery_buf_pool(
            native,
            n,
            max_block_size,
            is_failed,
            is_decoder,
            is_helper,
            dual_failure=getattr(manager, 'recovery_dual_failure', False),
            concurrency_override=common_wave_size,
        )

    # Recovery network ordering is an encode_iter protocol invariant. The detached
    # worker therefore owns the complete ordered job sequence without splitting it.
    detached_transformer_recovery = bool(
        async_forward
        and async_detach_safe
        and is_failed
        and runtime_for_recovery is not None
        and recovery_jobs
        and direct_tensor_views_by_key is not None
    )
    common_readiness: Optional[_ConcordCommonReadiness] = None
    if detached_transformer_recovery:
        optimizer_layer_map = main_payload.get("optimizer_layer_map", {})
        distributed_common_keys = _distributed_common_keys_for_payload(main_payload)
        required_common_keys = {
            getattr(info, "key", "")
            for info in main_payload.get("tensor_infos", [])
            if getattr(info, "key", "")
            and getattr(info, "key", "") not in distributed_common_keys
            and _classify_concord_tensor(getattr(info, "key", ""), optimizer_layer_map).kind
            not in ("model_layer", "optimizer_layer")
            and int(getattr(info, "size_bytes", 0)) > 0
        }
        common_readiness = _ConcordCommonReadiness(required_common_keys)
    if direct_tensor_views_by_key is not None:
        if workspace is None:
            _preallocate_stable_failed_layer_bufs(native, buf_pool, recovery_jobs, n)
        _concord_recovery_profile(
            recovery_role,
            "stable_failed_layer_bufs_enabled",
            jobs=len(recovery_jobs),
            direct_reconstruct=True,
        )

    parity_preloaded: Dict[int, Dict[int, torch.Tensor]] = {}
    if recovery_jobs and _concord_recovery_parity_repair_enabled():
        if workspace is not None:
            parity_preloaded = workspace["parity_preloaded"]
        else:
            parity_preloaded = _preload_recovery_stripe_blocks(
                n_encode_iters,
                all_layer_order,
                all_layer_metadata,
                parity_recovery_plans,
                rank,
                my_node,
                saved_block_size,
                all_concord_dirs,
            )
            for blocks in parity_preloaded.values():
                for blk in blocks.values():
                    if blk.numel() > 1:
                        native.register_recovery_buffer(blk.data_ptr(), blk.numel())
        _set_pending_recovery_parity_repair(
            recovery_jobs,
            buf_pool,
            checkpoint_dir,
            rank,
            all_layer_metadata,
            recovery_role,
            parity_preloaded=parity_preloaded,
        )
    if recovery_jobs and _concord_recovery_parity_repair_enabled():
        _concord_recovery_profile(
            recovery_role,
            "recovery_parity_repair_prepared",
            mode=(
                "async_background"
                if _concord_recovery_async_parity_enabled()
                else "sync_data_worker"
            ),
            jobs=len(recovery_jobs),
            parity_stripes=len(parity_recovery_plans),
        )

    # Direct recovery keeps failed-rank tensors in stable per-layer views.
    sync_map_to_full_buf = "none" if direct_tensor_views_by_key is not None else "all"
    sync_clone_runtime_tensors = False
    async_map_to_full_buf = "none"
    async_clone_runtime_tensors = False

    setup_timing["alloc_touch_register_s"] = time.time() - alloc_start
    if workspace_enabled and workspace is None:
        workspace = {
            "main_payload": copy.copy(main_payload),
            "all_tensor_infos": all_tensor_infos,
            "all_layer_order": all_layer_order,
            "all_layer_metadata": all_layer_metadata,
            "all_concord_dirs": all_concord_dirs,
            "recovery_stripe_plans": manager.recovery_stripe_plans,
            "recovery_dual_failure": manager.recovery_dual_failure,
            "recovery_jobs": recovery_jobs,
            "buf_pool": buf_pool,
            "full_buf": full_buf,
            "preloaded": preloaded,
            "parity_preloaded": parity_preloaded,
        }
        manager.set_inprocess_recovery_workspace(workspace_key, workspace)
    setup_timing["total_s"] = time.time() - setup_start
    if workspace_enabled:
        _log_concord_inprocess_setup_timing("hit" if cache_hit else "miss", setup_timing)

    timings['prep'] = time.time() - t_prep

    if world_size > 1 and torch.distributed.is_initialized():
        torch.distributed.barrier()

    first_recovery_layer_idx = min(
        (job.layer_idx for job in recovery_jobs if job.layer_idx >= 0), default=None
    )
    t_net = time.time()
    _start_concord_first_layer_recovery_timer(first_recovery_layer_idx)
    recovery_to_forward_started = False
    recovery_worker: Optional[threading.Thread] = None

    def _start_recovery_to_forward_from_pipeline_start() -> None:
        nonlocal recovery_to_forward_started
        if recovery_to_forward_started:
            return
        recovery_to_forward_started = True
        try:
            from megatron.training.global_vars import start_recovery_to_forward_timer

            start_recovery_to_forward_timer(
                "Concord", "recovery_pipeline_start", role=recovery_role, rank0_only_max=True
            )
            _arm_concord_first_layer_cuda_timer()
        except Exception:
            pass

    def _accumulate_layer_timings(
        layer_results: List[Tuple[Optional[_ConcordLayerReadyRecord], Dict[str, float]]]
    ) -> None:
        if not layer_results:
            return
        timings['network_submit'] += sum(
            item.get('network_submit_s', item.get('submit_s', 0.0))
            for _record, item in layer_results
        )
        timings['network_wait'] += sum(
            item.get('network_wait_s', item.get('wait_s', 0.0)) for _record, item in layer_results
        )
        timings['materialize'] += sum(
            item.get('materialize_s', 0.0) for _record, item in layer_results
        )
        timings['pipeline_overlap'] = max(
            timings['pipeline_overlap'],
            max(
                (item.get('pipeline_overlap_s', 0.0) for _record, item in layer_results),
                default=0.0,
            ),
        )
        timings['pipeline_critical'] += max(
            (item.get('pipeline_critical_s', 0.0) for _record, item in layer_results), default=0.0
        )

    if _dbg:
        logger.debug(
            "Concord recovery async decision: rank=%d async_forward=%s "
            "async_detach_safe=%s is_failed=%s involved=%s jobs=%d "
            "runtime=%s detached=%s",
            rank,
            async_forward,
            async_detach_safe,
            is_failed,
            involved,
            len(recovery_jobs),
            runtime_for_recovery is not None,
            detached_transformer_recovery,
        )
    if detached_transformer_recovery:
        _start_recovery_to_forward_from_pipeline_start()
        recovery_worker = _start_layer_recovery_worker(
            recovery_jobs,
            manager,
            native,
            n,
            rank,
            is_failed,
            preloaded,
            buf_pool,
            full_buf,
            global_tensor_infos,
            runtime_for_recovery,
            cleanup_after=False,
            map_to_full_buf=async_map_to_full_buf,
            clone_runtime_tensors=async_clone_runtime_tensors,
            recovery_role=recovery_role,
            tensor_views_by_key=None,
            checkpoint_dir=checkpoint_dir,
            persist_repaired_parity=not workspace_enabled,
            all_layer_metadata=all_layer_metadata,
            common_readiness=common_readiness,
        )
        _set_active_concord_recovery_worker(recovery_worker)
        if _dbg:
            logger.debug(
                "Concord recovery: detached ordered worker started rank=%d jobs=%d "
                "required_common=%d",
                rank,
                len(recovery_jobs),
                len(common_readiness.required_keys),
            )
    elif async_forward and involved and recovery_jobs:
        _start_recovery_to_forward_from_pipeline_start()
        recovery_worker = _start_layer_recovery_worker(
            recovery_jobs,
            manager,
            native,
            n,
            rank,
            is_failed,
            preloaded,
            buf_pool,
            full_buf,
            global_tensor_infos,
            runtime_for_recovery,
            cleanup_after=False,
            map_to_full_buf=sync_map_to_full_buf,
            clone_runtime_tensors=sync_clone_runtime_tensors,
            recovery_role=recovery_role,
            tensor_views_by_key=direct_tensor_views_by_key,
            checkpoint_dir=checkpoint_dir,
            persist_repaired_parity=not workspace_enabled,
            all_layer_metadata=all_layer_metadata,
        )
        _set_active_concord_recovery_worker(recovery_worker)
        if _dbg:
            logger.debug(
                "Concord recovery: async-forward worker started rank=%d jobs=%d",
                rank,
                len(recovery_jobs),
            )
        safe_point = getattr(args, "concord_recovery_safe_point", "load")
        if _dbg:
            logger.debug(
                "Concord recovery: deferring async worker join to safe_point=%s rank=%d",
                safe_point,
                rank,
            )
    else:
        _start_recovery_to_forward_from_pipeline_start()
        sync_results = _run_recovery_pipeline(
            recovery_jobs,
            manager,
            native,
            n,
            rank,
            is_failed,
            preloaded,
            buf_pool,
            full_buf,
            global_tensor_infos,
            runtime=runtime_for_recovery,
            map_to_full_buf=sync_map_to_full_buf,
            clone_runtime_tensors=sync_clone_runtime_tensors,
            recovery_role=recovery_role,
            tensor_views_by_key=direct_tensor_views_by_key,
            checkpoint_dir=checkpoint_dir,
            persist_repaired_parity=not workspace_enabled,
        )
        _dispatch_recovery_parity_after_data_recovery(recovery_role)
        _accumulate_layer_timings(sync_results)
        for record, _layer_timing in sync_results:
            if record is not None:
                layerwise_records.append(record)

    if (
        recovery_worker is not None
        and direct_tensor_views_by_key is not None
        and not detached_transformer_recovery
    ):
        concord_wait_for_async_recovery()

    # network_encode measures data recovery. Parity starts from the unified
    # pipeline-completion tail and is profiled independently.
    timings['network_encode'] = time.time() - t_net

    t_rebuild = time.time()
    try:
        if full_buf is not None:
            main_payload['tensor_buffer'] = full_buf[:total_tensor_size]
        if detached_transformer_recovery:
            common_snapshot = common_readiness.wait_snapshot()
            result = _reconstruct_common_from_tensor_views(
                main_payload, common_snapshot, flat_key_roots
            )
        elif direct_tensor_views_by_key is not None:
            result = _reconstruct_from_tensor_views(
                main_payload, direct_tensor_views_by_key, flat_key_roots
            )
        else:
            result = _reconstruct_from_main_payload(main_payload, flat_key_roots)
    except Exception:
        logger.exception(
            "Concord recovery: state_dict rebuild failed rank=%d role=%s "
            "detached=%s direct_views=%s full_buf=%s",
            rank,
            recovery_role,
            detached_transformer_recovery,
            direct_tensor_views_by_key is not None,
            full_buf is not None,
        )
        raise
    if is_failed and (layerwise_records or runtime_for_recovery is not None):
        records_to_export = (
            list(runtime_for_recovery._records_by_layer.values())
            if runtime_for_recovery is not None
            else layerwise_records
        )
        result["__concord_layerwise_runtime__"] = {
            "rank": rank,
            "active_runtime": runtime_for_recovery is not None,
            "records": [
                {
                    "layer_name": r.layer_name,
                    "layer_idx": r.layer_idx,
                    "encode_iter": r.encode_iter,
                    "tensor_keys": r.tensor_keys,
                    "model_tensor_keys": r.model_tensor_keys,
                    "optimizer_tensor_keys": r.optimizer_tensor_keys,
                    "contains_optimizer_state": r.contains_optimizer_state,
                    "nbytes": r.nbytes,
                    "materialize_s": r.materialize_s,
                    "ready": r.ready,
                    "model_ready": r.model_ready,
                    "optimizer_ready": r.optimizer_ready,
                    "error": r.error,
                    "tensors": r.tensors,
                    "model_tensors": r.model_tensors,
                    "optimizer_tensors": r.optimizer_tensors,
                }
                for r in records_to_export
            ],
        }
        if _dbg:
            logger.debug(
                "Concord recovery: layerwise runtime exported layers=%d " "materialize_total=%.4fs",
                len(records_to_export),
                sum(r.materialize_s for r in records_to_export),
            )
    timings['rebuild_sd'] = time.time() - t_rebuild

    safe_point = getattr(args, "concord_recovery_safe_point", "load")
    parity_pending = _pending_recovery_parity_repair is not None
    if safe_point == "load" and not detached_transformer_recovery and not parity_pending:
        _teardown_concord_native_after_load()
    elif safe_point != "load" or parity_pending:
        _concord_recovery_profile(
            recovery_role,
            "teardown_moved_to_safe_point",
            safe_point=("after_forward_backward" if parity_pending else safe_point),
        )
    return result, timings


def _reconstruct_from_main_payload(
    main_payload: Dict, flat_key_roots: list = None
) -> Dict[str, Any]:
    """Reconstruct state_dict from metadata + assembled tensor_buffer."""
    tensor_infos = main_payload.get("tensor_infos", [])
    non_tensor_data = main_payload.get("non_tensor_data", {})
    flat_key_roots = flat_key_roots or main_payload.get("flat_key_roots", [])

    tensor_buffer = main_payload.get("tensor_buffer")
    if tensor_buffer is None:
        raise RuntimeError(
            "Concord load: tensor_buffer missing in main payload; "
            "assemble from local CNBK SOURCE blocks before reconstruct."
        )
    buf = tensor_buffer.detach().contiguous().reshape(-1).view(torch.uint8)
    tensor_data = extract_tensors_from_continuous_buffer(buf, tensor_infos)

    decomposed = DecomposedStateDict(
        non_tensor_data=non_tensor_data,
        tensor_infos=tensor_infos,
        tensor_data=tensor_data,
        flat_key_roots=set(flat_key_roots) if flat_key_roots else set(),
    )
    result = reconstruct_state_dict(decomposed)
    from megatron.core.dist_checkpointing.strategies.state_dict_decomposer import (
        unflatten_optimizer_fp32_params,
    )

    unflatten_optimizer_fp32_params(result)
    return result


def _reconstruct_from_tensor_views(
    main_payload: Dict, tensor_views_by_key: Dict[str, torch.Tensor], flat_key_roots: list = None
) -> Dict[str, Any]:
    """Reconstruct state_dict from recovered per-layer tensor views."""
    tensor_infos = main_payload.get("tensor_infos", [])
    non_tensor_data = main_payload.get("non_tensor_data", {})
    flat_key_roots = flat_key_roots or main_payload.get("flat_key_roots", [])

    tensor_data: List[torch.Tensor] = []
    missing_keys: List[str] = []
    for info in tensor_infos:
        key = getattr(info, "key", "")
        tensor = tensor_views_by_key.get(key)
        if tensor is not None:
            tensor_data.append(tensor)
            continue
        size = int(getattr(info, "size_bytes", 0))
        dtype = getattr(info, "dtype", None)
        shape = tuple(getattr(info, "shape", ()))
        if dtype is not None and shape and size == 0:
            tensor_data.append(torch.empty(shape, dtype=dtype))
            continue
        missing_keys.append(key)
    if missing_keys:
        raise RuntimeError(
            "Concord load: missing tensor views for direct reconstruct: "
            f"actual_view_count={len(tensor_views_by_key)} "
            f"expected_tensor_count={len(tensor_infos)} "
            f"missing_count={len(missing_keys)} keys={missing_keys[:8]}"
        )

    decomposed = DecomposedStateDict(
        non_tensor_data=non_tensor_data,
        tensor_infos=tensor_infos,
        tensor_data=tensor_data,
        flat_key_roots=set(flat_key_roots) if flat_key_roots else set(),
    )
    result = reconstruct_state_dict(decomposed)
    from megatron.core.dist_checkpointing.strategies.state_dict_decomposer import (
        unflatten_optimizer_fp32_params,
    )

    unflatten_optimizer_fp32_params(result)
    return result


def _infer_distributed_common_keys_from_metadata(main_payload: Dict) -> set:
    """Infer common tensors that were distributed into real layer groups."""
    optimizer_layer_map = main_payload.get("optimizer_layer_map", {})
    inferred = set()
    all_layer_metadata = main_payload.get("all_layer_metadata") or {}
    for rank_meta in all_layer_metadata.values():
        if not isinstance(rank_meta, dict):
            continue
        for layer_name, layer_meta in rank_meta.items():
            # Only numeric transformer groups can contain common tensors moved by
            # distribute_common. layer_common owns immediate rebuild state and must
            # never be inferred as deferred merely because its name starts with layer_.
            if re.fullmatch(r"layer_\d+", str(layer_name)) is None:
                continue
            tensor_infos = (
                layer_meta.get("tensor_infos", []) if isinstance(layer_meta, dict) else []
            )
            for info in tensor_infos:
                key = getattr(info, "key", "")
                if not key:
                    continue
                ownership = _classify_concord_tensor(key, optimizer_layer_map)
                if ownership.kind in ("model_common", "optimizer_common"):
                    inferred.add(key)
    return inferred


def _distributed_common_keys_for_payload(main_payload: Dict) -> set:
    """Read explicit distribution metadata, inferring only for old payloads."""
    if "distributed_common_keys" in main_payload:
        return set(main_payload.get("distributed_common_keys") or [])
    return _infer_distributed_common_keys_from_metadata(main_payload)


def _reconstruct_common_from_tensor_views(
    main_payload: Dict, tensor_views_by_key: Dict[str, torch.Tensor], flat_key_roots: list = None
) -> Dict[str, Any]:
    """Reconstruct common state; layer tensors are injected by runtime."""
    tensor_infos = main_payload.get("tensor_infos", [])
    non_tensor_data = main_payload.get("non_tensor_data", {})
    flat_key_roots = flat_key_roots or main_payload.get("flat_key_roots", [])
    optimizer_layer_map = main_payload.get("optimizer_layer_map", {})
    distributed_common_keys = _distributed_common_keys_for_payload(main_payload)

    common_infos = []
    common_tensor_data: List[torch.Tensor] = []
    skipped = 0
    skipped_bytes = 0
    deferred = 0
    deferred_bytes = 0
    missing_keys: List[str] = []
    for info in tensor_infos:
        key = getattr(info, "key", "")
        ownership = _classify_concord_tensor(key, optimizer_layer_map)
        if ownership.layer_idx >= 0 and ownership.kind in ("model_layer", "optimizer_layer"):
            skipped += 1
            skipped_bytes += int(getattr(info, "size_bytes", 0))
            continue

        tensor = tensor_views_by_key.get(key)
        if tensor is not None:
            common_infos.append(info)
            common_tensor_data.append(tensor)
            continue

        size = int(getattr(info, "size_bytes", 0))
        dtype = getattr(info, "dtype", None)
        shape = tuple(getattr(info, "shape", ()))
        if dtype is not None and shape and size == 0:
            common_infos.append(info)
            common_tensor_data.append(torch.empty(shape, dtype=dtype))
            continue
        if key in distributed_common_keys:
            deferred += 1
            deferred_bytes += size
            continue
        missing_keys.append(key)

    if missing_keys:
        expected_tensor_count = len(common_infos) + len(missing_keys)
        raise RuntimeError(
            "Concord load: missing common tensor views for async reconstruct: "
            f"actual_view_count={len(tensor_views_by_key)} "
            f"expected_tensor_count={expected_tensor_count} "
            f"missing_count={len(missing_keys)} keys={missing_keys[:8]}"
        )

    decomposed = DecomposedStateDict(
        non_tensor_data=non_tensor_data,
        tensor_infos=common_infos,
        tensor_data=common_tensor_data,
        flat_key_roots=set(flat_key_roots) if flat_key_roots else set(),
    )
    result = reconstruct_state_dict(decomposed)
    if _concord_debug_enabled():
        logger.debug(
            "Concord recovery: reconstructed common tensor views "
            "count=%d skipped_layer_tensors=%d bytes=%d "
            "deferred_distributed_common=%d deferred_bytes=%d",
            len(common_infos),
            skipped,
            skipped_bytes,
            deferred,
            deferred_bytes,
        )
    return result


# ---------------------------------------------------------------------------
# Load from local SOURCE CNBK blocks (metadata-only main)
# ---------------------------------------------------------------------------


def _compile_stripe_plans_for_load(
    poa_path: str, rank_in_group: int, k: int, m: int
) -> List[StripePlan]:
    """Lightweight POA compile for load (no RDMA init)."""
    import glob
    import importlib.util
    import os

    from megatron.core.dist_checkpointing.strategies import concord_manager as _fm

    strategies_dir = os.path.dirname(os.path.abspath(_fm.__file__))
    so_files = glob.glob(os.path.join(strategies_dir, "concord_native*.so"))
    if not so_files:
        raise RuntimeError("Concord load: concord_native*.so not found")
    spec = importlib.util.spec_from_file_location("concord_native", so_files[0])
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    native = mod.ConcordNative(poa_path, int(k), int(m))
    native.compile_plans(rank_in_group)
    stripe_plans: List[StripePlan] = []
    for sid in range(native.num_stripes()):
        stripe_plans.append(
            StripePlan(
                stripe_id=sid,
                row=list(native.row(sid)),
                role=StripeRole(native.get_role_for_stripe(sid)),
                source_node_ids=list(native.get_source_node_ids(sid)),
                encoder_node_id=native.get_encoder_node_id(sid),
                parity_target_node_id=native.get_parity_target_node_id(sid),
                parity_owner_node_ids=list(native.get_parity_owner_node_ids(sid)),
                parity_index=native.get_parity_index_for_stripe(sid),
            )
        )
    return stripe_plans


def _enumerate_source_stripes(stripe_plans: List[StripePlan]) -> List[Tuple[int, int]]:
    """Return (stripe_id, blk_idx) for each SOURCE stripe (matches save order)."""
    result: List[Tuple[int, int]] = []
    blk_idx = 0
    for plan in stripe_plans:
        if plan.role == StripeRole.SOURCE:
            result.append((plan.stripe_id, blk_idx))
            blk_idx += 1
    return result


def _build_full_buf_from_local_blocks(
    checkpoint_dir: Path,
    rank: int,
    main_payload: Dict[str, Any],
    out_buf: Optional[torch.Tensor] = None,
    source_block_cache: Optional[Dict[Tuple[str, int, int], torch.Tensor]] = None,
    cache_source_keys: Optional[Set[Tuple[str, int, int]]] = None,
    timings: Optional[Dict[str, float]] = None,
) -> torch.Tensor:
    """Assemble rank-local tensor bytes into full_buf from SOURCE CNBK shards."""
    poa_path = main_payload.get("poa_path", "")
    if not poa_path:
        raise RuntimeError("Concord load: poa_path missing in main metadata")

    main_layout = _concord_coding_layout(main_payload, "main metadata")
    rank_in_group = int(main_payload.get("rank_in_group", 0))
    layer_names = main_payload.get("layer_names", [])
    if not layer_names:
        raise RuntimeError("Concord load: layer_names empty in main metadata")

    total_tensor_size = int(main_payload.get("actual_tensor_size", 0))
    global_tensor_infos = main_payload.get("tensor_infos", [])

    stripe_plans = _compile_stripe_plans_for_load(
        poa_path, rank_in_group, int(main_payload["k"]), int(main_payload["m"])
    )
    source_stripes = _enumerate_source_stripes(stripe_plans)
    num_source = len(source_stripes)

    if _concord_debug_enabled():
        logger.debug(
            "Concord load: rank=%d assembling from %d SOURCE stripes, layers=%d",
            rank,
            num_source,
            len(layer_names),
        )

    if timings is not None:
        timings.setdefault("alloc", 0.0)
        timings.setdefault("layer_meta", 0.0)
        timings.setdefault("read_blocks", 0.0)
        timings.setdefault("copy_to_full", 0.0)
        timings.setdefault("layers", float(len(layer_names)))
        timings.setdefault("source_blocks", 0.0)
        timings.setdefault("bytes_read", 0.0)
        timings.setdefault("bytes_copied", 0.0)
        timings.setdefault("direct_reads", 0.0)
        timings.setdefault("staged_blocks", 0.0)

    safety_margin = max(int(total_tensor_size * 0.01), 4096)
    t_alloc = time.time()
    if out_buf is not None:
        if out_buf.numel() < total_tensor_size + safety_margin:
            raise RuntimeError(
                f"Concord load: out_buf too small ({out_buf.numel()} "
                f"< {total_tensor_size + safety_margin})"
            )
        full_buf = out_buf
    else:
        # Match Gemini SW load: a regular CPU tensor is enough here. Hardware
        # recovery passes an RDMA-registered out_buf from the manager.
        full_buf = torch.empty(
            total_tensor_size + safety_margin,
            dtype=torch.uint8,
            pin_memory=torch.cuda.is_available(),
        )
    if timings is not None:
        timings["alloc"] += time.time() - t_alloc

    cache = source_block_cache if source_block_cache is not None else {}
    cache_keys = cache_source_keys if cache_source_keys is not None else set()
    use_staged_blocks = bool(cache_keys)
    global_info_by_key = {
        getattr(info, "key", ""): info for info in global_tensor_infos if getattr(info, "key", "")
    }

    for layer_name in layer_names:
        layer_dir = checkpoint_dir / layer_name
        layer_main_path = layer_dir / f"concord_layer_main_rank{rank}.pt"
        if not layer_main_path.is_file():
            raise RuntimeError(f"Concord load: missing layer metadata file {layer_main_path}")

        t_meta = time.time()
        layer_meta = torch.load(layer_main_path, map_location="cpu", weights_only=False)
        _validate_concord_layer_metadata(layer_meta, main_layout, layer_main_path)
        if timings is not None:
            timings["layer_meta"] += time.time() - t_meta
        layer_block_size = int(layer_meta.get("block_size", 0))
        if layer_block_size <= 0:
            raise RuntimeError(f"Concord load: invalid block_size for layer {layer_name}")
        layer_infos = layer_meta.get("tensor_infos", [])
        actual_tensor_size = int(layer_meta.get("actual_tensor_size", 0))
        n_filled_blocks = _n_filled_blocks_for_layer(
            actual_tensor_size, layer_block_size, num_source
        )

        if use_staged_blocks:
            layer_buf = torch.empty(num_source * layer_block_size, dtype=torch.uint8)
            for stripe_id, blk_idx in source_stripes:
                if blk_idx >= n_filled_blocks:
                    continue
                block_path = layer_dir / f"stripe_{stripe_id}" / f"concord_shard_rank{rank}.pt"
                src_offset = blk_idx * layer_block_size
                dst_slice = layer_buf[src_offset : src_offset + layer_block_size]
                t_read = time.time()
                copy_len = _read_frbk_block_into(dst_slice, str(block_path))
                if timings is not None:
                    timings["read_blocks"] += time.time() - t_read
                if copy_len == 0:
                    logger.warning("Concord load: missing block %s, skipping stripe", block_path)
                    continue
                if timings is not None:
                    timings["source_blocks"] += 1.0
                    timings["staged_blocks"] += 1.0
                    timings["bytes_read"] += float(copy_len)
                cache_key = (layer_name, stripe_id, int(StripeRole.SOURCE))
                if cache_key in cache_keys:
                    cache[cache_key] = dst_slice[:layer_block_size].clone()

            t_copy = time.time()
            for info in layer_infos:
                key = getattr(info, "key", "")
                global_info = global_info_by_key.get(key)
                if global_info is None:
                    continue
                local_offset = int(getattr(info, "offset", 0))
                global_offset = int(getattr(global_info, "offset", 0))
                size = int(getattr(global_info, "size_bytes", 0))
                if size > 0 and global_offset + size <= full_buf.numel():
                    full_buf[global_offset : global_offset + size].copy_(
                        layer_buf[local_offset : local_offset + size]
                    )
                    if timings is not None:
                        timings["bytes_copied"] += float(size)
            if timings is not None:
                timings["copy_to_full"] += time.time() - t_copy
            continue

        # Normal SW load does not need whole layer staging. Read only tensor ranges
        # directly into their final global offsets in full_buf.
        for info in layer_infos:
            key = getattr(info, "key", "")
            global_info = global_info_by_key.get(key)
            if global_info is None:
                continue
            local_offset = int(getattr(info, "offset", 0))
            global_offset = int(getattr(global_info, "offset", 0))
            remaining = int(getattr(global_info, "size_bytes", 0))
            if remaining <= 0 or global_offset + remaining > full_buf.numel():
                continue
            while remaining > 0:
                blk_idx = local_offset // layer_block_size
                within_block = local_offset - blk_idx * layer_block_size
                if blk_idx >= n_filled_blocks:
                    break
                source = None
                for stripe_id, source_blk_idx in source_stripes:
                    if source_blk_idx == blk_idx:
                        source = (stripe_id, source_blk_idx)
                        break
                if source is None:
                    break
                stripe_id, _source_blk_idx = source
                chunk = min(remaining, layer_block_size - within_block)
                block_path = layer_dir / f"stripe_{stripe_id}" / f"concord_shard_rank{rank}.pt"
                dst = full_buf[global_offset : global_offset + chunk]
                t_read = time.time()
                copy_len = _read_frbk_range_into(dst, str(block_path), within_block, chunk)
                if timings is not None:
                    timings["read_blocks"] += time.time() - t_read
                if copy_len <= 0:
                    logger.warning(
                        "Concord load: missing range %s offset=%d size=%d",
                        block_path,
                        within_block,
                        chunk,
                    )
                    break
                if timings is not None:
                    timings["source_blocks"] += 1.0
                    timings["direct_reads"] += 1.0
                    timings["bytes_read"] += float(copy_len)
                local_offset += copy_len
                global_offset += copy_len
                remaining -= copy_len

    return full_buf


def _assemble_state_dict_from_local_blocks(
    checkpoint_name: str,
    main_payload: Optional[Dict[str, Any]] = None,
    teardown_native: bool = True,
) -> Dict[str, Any]:
    """Assemble state_dict from metadata-only main + local SOURCE CNBK shards."""
    checkpoint_dir = _checkpoint_dir_from_path(checkpoint_name)
    rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else 0
    world_size = torch.distributed.get_world_size() if torch.distributed.is_initialized() else 1

    if main_payload is None:
        main_payload = _load_concord_main_payload(
            checkpoint_dir, rank, world_size, load_tensor_buffer=False
        )

    main_path = checkpoint_dir / f"concord_main_rank{rank}.pt"
    if main_path.is_file():
        _assert_concord_main_metadata_only(main_path)

    flat_key_roots = main_payload.get("flat_key_roots", [])
    total_tensor_size = int(main_payload.get("actual_tensor_size", 0))
    assemble_timings: Dict[str, float] = {}
    t_assemble = time.time()
    full_buf = _build_full_buf_from_local_blocks(
        checkpoint_dir, rank, main_payload, timings=assemble_timings
    )
    assemble_s = time.time() - t_assemble

    payload = dict(main_payload)
    payload["tensor_buffer"] = full_buf[:total_tensor_size]
    t_rebuild = time.time()
    result = _reconstruct_from_main_payload(payload, flat_key_roots)
    rebuild_sd_s = time.time() - t_rebuild
    try:
        from megatron.training import get_args

        args = get_args()
        if getattr(args, "use_concord", False):
            from megatron.training.global_vars import set_ft_load_timing_context

            timings = {
                "network_encode": 0.0,
                "assemble": assemble_s,
                "assemble_alloc": assemble_timings.get("alloc", 0.0),
                "assemble_layer_meta": assemble_timings.get("layer_meta", 0.0),
                "assemble_read": assemble_timings.get("read_blocks", 0.0),
                "assemble_copy": assemble_timings.get("copy_to_full", 0.0),
                "assemble_source_blocks": assemble_timings.get("source_blocks", 0.0),
                "assemble_bytes_read": assemble_timings.get("bytes_read", 0.0),
                "assemble_bytes_copied": assemble_timings.get("bytes_copied", 0.0),
                "prep_copy": assemble_s,
                "rebuild_sd": rebuild_sd_s,
                "total": rebuild_sd_s,
            }
            set_ft_load_timing_context("CONCORD", "SW", timings)
    except Exception:
        pass
    if teardown_native:
        args = None
        try:
            from megatron.training import get_args

            args = get_args()
            safe_point = getattr(args, "concord_recovery_safe_point", "load")
        except Exception:
            safe_point = "load"
        inprocess_software_active = bool(
            args is not None
            and getattr(args, "ft_inprocess_recovery_benchmark", False)
            and getattr(args, "_ft_inprocess_recovery_active", False)
            and getattr(args, "ft_inprocess_recovery_software_failure", False)
        )
        if inprocess_software_active:
            manager = ConcordManager()
            role = getattr(manager, "_concord_recovery_role", "local_load")
            _flush_recovery_async_parity("load_teardown_inprocess_software", role)
            manager.end_recovery()
            rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else 0
            if rank == 0:
                logger.info(
                    "Concord software in-process load: deferring native teardown "
                    "until training exit"
                )
            _concord_recovery_profile(role, "teardown_skipped_inprocess_software")
        elif safe_point == "load":
            _teardown_concord_native_after_load()
        else:
            _concord_recovery_profile(
                getattr(ConcordManager(), "_concord_recovery_role", "local_load"),
                "teardown_moved_to_safe_point",
                safe_point=safe_point,
            )
    return result


def load_concord_legacy_checkpoint(checkpoint_name: str) -> Dict[str, Any]:
    """Load Concord legacy checkpoint.

    Default: all ranks assemble tensor data from local SOURCE CNBK blocks;
    main files provide metadata only.

    Hardware recovery (--use-concord-hardware-failure): failed ranks recover
    via RDMA RS decode; survivors assemble from local blocks like normal load.
    """
    from megatron.training import get_args

    args = get_args()

    hw_failure = getattr(args, "use_concord_hardware_failure", False)
    failed_ranks_str = getattr(args, "concord_failed_ranks", None)
    failed_ranks_parsed = getattr(args, "concord_failed_ranks_parsed", None)
    if _concord_debug_enabled():
        logger.debug(
            "Concord load: hw_failure=%s failed_ranks_raw=%r failed_ranks_parsed=%r",
            hw_failure,
            failed_ranks_str,
            failed_ranks_parsed,
        )

    failed_ranks = failed_ranks_parsed
    if failed_ranks is None and failed_ranks_str:
        failed_ranks = [int(x.strip()) for x in failed_ranks_str.split(",")]

    if hw_failure and failed_ranks:
        if _concord_debug_enabled():
            logger.debug("Concord: hardware recovery mode — failed ranks %s", failed_ranks)
        result, _t_fr = recover_concord_legacy_hardware(checkpoint_name, failed_ranks)
        _t_fr['total'] = _t_fr['network_encode'] + _t_fr['rebuild_sd']
        try:
            from megatron.training.global_vars import set_ft_load_timing_context

            set_ft_load_timing_context("CONCORD", "HW", _t_fr)
        except Exception:
            pass
        if _concord_debug_enabled():
            logger.debug(
                "Concord legacy load timing (HW): "
                "total=%(total).2fs network_encode=%(network_encode).2fs "
                "rebuild_sd=%(rebuild_sd).2fs",
                _t_fr,
            )
        try:
            from megatron.training.global_vars import mark_recovery_to_forward_timer

            mark_recovery_to_forward_timer("concord_load_return")
        except Exception:
            pass
        return result

    return _assemble_state_dict_from_local_blocks(checkpoint_name)
