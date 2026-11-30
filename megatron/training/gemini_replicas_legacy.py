# Copyright (c) 2025, NVIDIA CORPORATION.  All rights reserved.

"""Legacy checkpoint path for Gemini Replicas multi-replica storage."""

import copy
import os
import pickle
import re
import struct
import time
from logging import getLogger
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple, Union

import torch

from megatron.core.dist_checkpointing.strategies.gemini_replicas_manager import (
    GeminiReplicasManager,
)
from megatron.core.dist_checkpointing.strategies.hugepage_alloc import (
    allocate_hugepage_tensor,
    is_hugepage_cuda_registered,
)
from megatron.core.dist_checkpointing.strategies.state_dict_decomposer import (
    DecomposedStateDict,
    TensorMetadata,
    assign_tensor_offsets,
    decompose_state_dict_for_save,
    extract_tensors_from_continuous_buffer,
    reconstruct_state_dict,
    tensor_layout_size,
    unflatten_optimizer_fp32_params,
)
from megatron.training.legacy_io_utils import (
    pin_payload_tensor_buffer_if_available,
    prefer_hugepage_recovery_buffers,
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


def _timed_barrier(process_group=None) -> float:
    if not torch.distributed.is_available() or not torch.distributed.is_initialized():
        return 0.0
    start = time.time()
    torch.distributed.barrier(group=process_group)
    return time.time() - start


def _collective_bool_and(value: bool) -> bool:
    """Return a process-group-wide AND without assuming NCCL or Gloo."""
    if not torch.distributed.is_available() or not torch.distributed.is_initialized():
        return bool(value)
    backend = str(torch.distributed.get_backend()).lower()
    if "nccl" in backend:
        if not torch.cuda.is_available():
            raise RuntimeError("Gemini Replicas: NCCL boolean collective requires CUDA")
        device = torch.device("cuda", torch.cuda.current_device())
    else:
        device = torch.device("cpu")
    flag = torch.tensor([1 if value else 0], dtype=torch.int32, device=device)
    torch.distributed.all_reduce(flag, op=torch.distributed.ReduceOp.MIN)
    return bool(flag.item())


def _gemini_recovery_profile(role: str, event: str, **fields) -> None:
    rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else 0
    parts = [f"rank={rank}", f"role={role}", f"event={event}"]
    for key, value in fields.items():
        if isinstance(value, float):
            parts.append(f"{key}={value:.6f}")
        else:
            parts.append(f"{key}={value}")
    logger.debug("Gemini profile: %s", " ".join(parts))


def _checkpoint_dir_from_path(checkpoint_name: str) -> Path:
    checkpoint_path = Path(checkpoint_name)
    return checkpoint_path if checkpoint_path.suffix == "" else checkpoint_path.parent


def _exchange_save_metadata(local_metadata, non_tensor_data, flat_key_roots, process_group=None):
    # Non-tensor state includes iteration/scheduler/args and MUST be exchanged
    # afresh for every generation, including the metadata stored in replicas.
    payload = (local_metadata, non_tensor_data, list(flat_key_roots or ()))
    gathered = [payload]
    if torch.distributed.is_initialized():
        gathered = [None] * torch.distributed.get_world_size(process_group)
        torch.distributed.all_gather_object(gathered, payload, group=process_group)
    return (
        {rank: item[0] for rank, item in enumerate(gathered)},
        {rank: item[1] for rank, item in enumerate(gathered)},
        {rank: item[2] for rank, item in enumerate(gathered)},
    )


def _tensor_infos_to_local_metadata(rank: int, tensor_infos: List[Any]) -> List[TensorMetadata]:
    out: List[TensorMetadata] = []
    for info in tensor_infos:
        out.append(
            TensorMetadata(
                key=info.key,
                shape=tuple(info.shape),
                dtype=str(info.dtype),
                size_bytes=info.size_bytes,
                offset=info.offset,
                global_offset=tuple(info.global_offset) if info.global_offset else tuple(),
                shard_index=info.shard_index if info.shard_index is not None else 0,
                chunk_type="data",
                target_rank=rank,
                source_rank=rank,
            )
        )
    return out


def _infer_flat_key_roots(main_payload: Dict[str, Any]) -> Set[str]:
    if "flat_key_roots" in main_payload:
        return set(main_payload["flat_key_roots"])
    flat_key_roots: Set[str] = set()
    for info in main_payload.get("tensor_infos", []):
        key = info["key"] if isinstance(info, dict) else info.key
        first_seg = key.split(".")[0]
        if first_seg == "model" or (
            first_seg.startswith("model") and len(first_seg) > 5 and first_seg[5:].isdigit()
        ):
            flat_key_roots.add(first_seg)
    return flat_key_roots


def state_dict_from_gemini_replicas_main_metadata_only(
    main_payload: Dict[str, Any]
) -> Dict[str, Any]:
    """Build state_dict from gemini_replicas main file payload (non-distributed)."""
    flat_key_roots = _infer_flat_key_roots(main_payload)
    if isinstance(main_payload.get("tensor_buffer"), torch.Tensor):
        tb = main_payload["tensor_buffer"]
        buf = tb.detach().contiguous().reshape(-1).view(torch.uint8)
        tensor_infos = main_payload["tensor_infos"]
        if tensor_infos and isinstance(tensor_infos[0], dict):
            tensor_infos = [_dict_to_tensor_info(info) for info in tensor_infos]
        elif (
            tensor_infos
            and hasattr(tensor_infos[0], 'dtype')
            and isinstance(tensor_infos[0].dtype, str)
        ):
            for info in tensor_infos:
                ds = info.dtype
                info.dtype = getattr(torch, ds.split(".")[-1]) if "." in ds else torch.float32
        tensor_data = extract_tensors_from_continuous_buffer(buf, tensor_infos)
        decomposed = DecomposedStateDict(
            non_tensor_data=main_payload["non_tensor_data"],
            tensor_infos=tensor_infos,
            tensor_data=tensor_data,
            flat_key_roots=flat_key_roots,
        )
        result = reconstruct_state_dict(decomposed)
    else:
        decomposed = DecomposedStateDict(
            non_tensor_data=main_payload["non_tensor_data"],
            tensor_infos=[],
            tensor_data=[],
            flat_key_roots=flat_key_roots,
        )
        result = reconstruct_state_dict(decomposed)
    unflatten_optimizer_fp32_params(result)
    return result


# ---------------------------------------------------------------------------
# Save
# ---------------------------------------------------------------------------

def prepare_gemini_replicas_async_save(
    state_dict, checkpoint_name, write_to_disk=True, model=(),
):
    from megatron.training import get_args
    from .gemini_async_save import (
        GeminiAsyncSaveRequest, capture_gemini_save_state,
        get_gemini_async_save_manager, validate_gemini_async_save,
    )

    args = get_args()
    validate_gemini_async_save(args)
    async_manager = get_gemini_async_save_manager()
    if not async_manager.is_empty():
        raise RuntimeError("Drain the previous Gemini save before capturing another generation")
    # Native initialization can issue training-group collectives. Do it only
    # on the main thread, before any concurrent training/save work starts.
    manager = GeminiReplicasManager()
    manager.init_gemini_replicas_if_enabled()
    native = manager.get_native_module()
    if native is None:
        raise RuntimeError("Gemini Replicas native module is unavailable for async save")
    if not getattr(native, "async_save_gil_safe", lambda: False)() or not hasattr(native, "set_async_save_sends"):
        raise RuntimeError(
            "Gemini --async-save requires the updated native GIL bindings. "
            "Run bash megatron/core/dist_checkpointing/strategies/build_gemini_replicas.sh"
        )
    process_group = async_manager.initialize_communication(
        timeout_seconds=getattr(args, "distributed_timeout_minutes", 10) * 60,
    )
    captured = capture_gemini_save_state(state_dict, model)
    device = torch.cuda.current_device()
    source_ready = torch.cuda.Event()
    source_ready.record(torch.cuda.current_stream())
    save_stream = torch.cuda.Stream(device=device)

    def run_save():
        native.set_async_save_sends(bool(getattr(args, 'async_save_communication_priority', False)))
        try:
            with torch.cuda.device(device), torch.cuda.stream(save_stream):
                save_stream.wait_event(source_ready)
                save_gemini_replicas_legacy_checkpoint(
                    captured, checkpoint_name, write_to_disk=write_to_disk,
                    process_group=process_group,
                )
                save_stream.synchronize()
        finally:
            native.set_async_save_sends(False)

    return GeminiAsyncSaveRequest(run_save, iteration=state_dict.get("iteration"))


def save_gemini_replicas_legacy_checkpoint(
    state_dict: Dict[str, Any], checkpoint_name: str, write_to_disk: bool = True,
    process_group=None,
) -> None:
    """Save a legacy Gemini Replicas checkpoint and distribute its replicas."""
    from megatron.training import get_args

    args = get_args()
    debug_enabled = getattr(args, "gemini_replicas_debug", False)

    rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else 0
    world_size = torch.distributed.get_world_size() if torch.distributed.is_initialized() else 1

    manager = GeminiReplicasManager()
    manager.init_gemini_replicas_if_enabled()
    if manager._gemini_replicas_native is None:
        raise RuntimeError("Gemini Replicas native module is not available in legacy save path")

    if manager.use_gdr:
        mirror_mode = os.environ.get("GEMINI_GDR_MIRROR_MODE", "eager").strip().lower()
        if mirror_mode not in {"eager", "batch", "after_network", "off"}:
            raise RuntimeError(
                f"Invalid GEMINI_GDR_MIRROR_MODE={mirror_mode!r}; expected "
                "eager, batch, after_network, or off. cpu_pipeline does not send from GPU."
            )
    else:
        mirror_mode = os.environ.get("GEMINI_MIRROR_MODE", "cpu_pipeline").strip().lower()
        if mirror_mode != "cpu_pipeline":
            raise RuntimeError(
                f"Invalid GEMINI_MIRROR_MODE={mirror_mode!r} for CPU transport; "
                "expected cpu_pipeline"
            )
    use_cpu_pipeline = not manager.use_gdr
    prefer_torch_pinned_env = os.environ.get("GEMINI_SAVE_PREFER_TORCH_PINNED", "0").strip()
    if prefer_torch_pinned_env not in {"0", "1"}:
        raise RuntimeError(
            "Invalid GEMINI_SAVE_PREFER_TORCH_PINNED="
            f"{prefer_torch_pinned_env!r}; expected 0 or 1"
        )
    prefer_torch_pinned = use_cpu_pipeline and prefer_torch_pinned_env == "1"
    t0 = time.time()
    decomposed, save_copy_s, save_flatten_s, decompose_s = decompose_state_dict_for_save(state_dict)
    total_tensor_size = decomposed.total_tensor_size_bytes
    if debug_enabled:
        logger.info(
            "GEMINI save timing: copy %.3fs flatten %.3fs decompose %.3fs",
            save_copy_s,
            save_flatten_s,
            decompose_s,
        )

    safety_margin = max(int(total_tensor_size * 0.01), 1024 * 1024)
    manager.allocate_preallocated_buffer(
        total_tensor_size + safety_margin, prefer_torch_pinned=prefer_torch_pinned
    )
    tensor_buffer = manager.preallocated_cpu_buffer

    # Pack once on the GPU; either send it directly or mirror segments to host memory.
    gpu_tensor_buffer = torch.zeros(total_tensor_size, dtype=torch.uint8, device="cuda")

    total_tensor_size = assign_tensor_offsets(decomposed.tensor_infos)
    decomposed.total_tensor_size_bytes = total_tensor_size
    local_tensor_metadata: List[TensorMetadata] = []
    for info in decomposed.tensor_infos:
        local_tensor_metadata.append(
            TensorMetadata(
                key=info.key,
                shape=info.shape,
                dtype=str(info.dtype),
                size_bytes=info.size_bytes,
                offset=info.offset,
                global_offset=tuple(info.global_offset) if info.global_offset else tuple(),
                shard_index=info.shard_index if info.shard_index is not None else 0,
                chunk_type="data",
                target_rank=rank,
                source_rank=rank,
            )
        )

    t0 = time.time()
    if manager.use_rdma:
        manager.register_buffer(tensor_buffer)
        if manager.use_gdr:
            manager.register_buffer(gpu_tensor_buffer)
    rdma_reg_s = time.time() - t0
    if debug_enabled:
        logger.info(f"GEMINI save timing: RDMA reg tensor {rdma_reg_s:.3f}s")

    metadata_start = time.time()
    rank_metadata, rank_non_tensor, rank_flat_key_roots = _exchange_save_metadata(
        local_tensor_metadata, decomposed.non_tensor_data, decomposed.flat_key_roots,
        process_group=process_group,
    )
    rank_tensor_infos = rank_metadata
    metadata_s = time.time() - metadata_start
    if debug_enabled:
        logger.info(f"GEMINI save timing: metadata exchange {metadata_s:.3f}s")

    # Compute buffer sizes from the exchanged metadata.
    rank_sizes = {r: tensor_layout_size(rank_metadata[r]) for r in range(world_size)}

    send_buffer_size = total_tensor_size

    pipeline_chunk_mb = 0
    num_seg = 1
    if use_cpu_pipeline:
        pipeline_chunk_mb_env = os.environ.get("GEMINI_PIPELINE_CHUNK_MB", "0").strip()
        pipeline_max_segments_env = os.environ.get("GEMINI_PIPELINE_MAX_SEGMENTS", "128").strip()
        pipeline_segments_env = os.environ.get("GEMINI_PIPELINE_SEGMENTS", "4").strip()
        try:
            pipeline_chunk_mb = int(pipeline_chunk_mb_env)
        except ValueError as exc:
            raise RuntimeError(
                f"Invalid GEMINI_PIPELINE_CHUNK_MB={pipeline_chunk_mb_env!r}; "
                "expected a non-negative integer"
            ) from exc
        if pipeline_chunk_mb < 0:
            raise RuntimeError(
                f"Invalid GEMINI_PIPELINE_CHUNK_MB={pipeline_chunk_mb_env!r}; "
                "expected a non-negative integer"
            )
        try:
            pipeline_max_segments = int(pipeline_max_segments_env)
        except ValueError as exc:
            raise RuntimeError(
                "Invalid GEMINI_PIPELINE_MAX_SEGMENTS="
                f"{pipeline_max_segments_env!r}; expected a positive integer"
            ) from exc
        if pipeline_max_segments <= 0:
            raise RuntimeError(
                "Invalid GEMINI_PIPELINE_MAX_SEGMENTS="
                f"{pipeline_max_segments_env!r}; expected a positive integer"
            )
        if pipeline_chunk_mb == 0:
            try:
                num_seg = int(pipeline_segments_env)
            except ValueError as exc:
                raise RuntimeError(
                    f"Invalid GEMINI_PIPELINE_SEGMENTS={pipeline_segments_env!r}; "
                    "expected a positive integer"
                ) from exc
            if num_seg <= 0:
                raise RuntimeError(
                    f"Invalid GEMINI_PIPELINE_SEGMENTS={pipeline_segments_env!r}; "
                    "expected a positive integer"
                )
        else:
            chunk_bytes = pipeline_chunk_mb * 1024 * 1024
            global_max_bytes = max(rank_sizes.values(), default=0)
            num_seg = max(1, (global_max_bytes + chunk_bytes - 1) // chunk_bytes)
            num_seg = min(num_seg, pipeline_max_segments)

    # Determine source ranks (ranks whose target list includes us)
    target_ranks = manager._calculate_target_ranks(rank, world_size)
    source_ranks = []
    for src_r in range(world_size):
        if src_r == rank:
            continue
        src_targets = manager._calculate_target_ranks(src_r, world_size)
        if rank in src_targets:
            source_ranks.append(src_r)

    if debug_enabled:
        logger.info(
            f"Gemini Replicas legacy save rank {rank}: "
            f"targets={target_ranks}, sources={source_ranks}, "
            f"buffer={send_buffer_size / (1024**2):.2f} MB"
        )

    # Allocate or reuse cached receive buffers
    receive_buffers: Dict[int, torch.Tensor] = {}
    for src_r in source_ranks:
        src_size = rank_sizes[src_r]
        recv_buf = manager.allocate_recv_buffer(src_r, src_size)
        if manager.use_rdma:
            manager.register_buffer(recv_buf)
        receive_buffers[src_r] = recv_buf
    native = manager._gemini_replicas_native
    native.reset_exchange_state()
    if world_size > 1:
        torch.distributed.barrier(group=process_group)
    e2e_t0 = time.time()

    pack_t0 = time.time()
    d2h_stream = torch.cuda.Stream()
    d2h_stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(d2h_stream):
        for i, (info, tensor) in enumerate(zip(decomposed.tensor_infos, decomposed.tensor_data)):
            tensor_bytes = info.size_bytes
            tensor_view = tensor.detach().contiguous().view(torch.uint8).reshape(-1)
            if tensor_view.numel() != tensor_bytes:
                raise RuntimeError(
                    f"Gemini Replicas legacy save: tensor bytes mismatch for {info.key}, "
                    f"expected={tensor_bytes}, got={tensor_view.numel()}"
                )
            gpu_tensor_buffer[info.offset : info.offset + tensor_bytes].copy_(
                tensor_view, non_blocking=True
            )
            decomposed.tensor_data[i] = None
    d2h_stream.synchronize()
    del decomposed.tensor_data
    pack_or_d2h_s = time.time() - pack_t0
    pack_s = pack_or_d2h_s
    d2h_s = 0.0
    if debug_enabled:
        logger.info(f"GEMINI save timing: pack {pack_or_d2h_s:.3f}s")

    mirror_d2h_s = 0.0
    _submit_elapsed = 0.0
    if use_cpu_pipeline:
        # The GPU buffer is already packed above. Send from
        # the CPU buffer (NIC reads host memory, no GPU-read contention with the
        # concurrent D2H), and overlap each segment's D2H (GPU->CPU) with the
        # network send of earlier segments. Segment count is shared by all ranks.
        manager.register_buffer(tensor_buffer)
        native.set_mirror_bases(0, 0)

        d2h_stream = torch.cuda.Stream()
        seg_ranges: List[Tuple[int, int]] = []
        seg_events: List[torch.cuda.Event] = []
        d2h_start_ev = torch.cuda.Event(enable_timing=True)
        d2h_end_ev = torch.cuda.Event(enable_timing=True)
        with torch.cuda.stream(d2h_stream):
            d2h_start_ev.record(d2h_stream)
            for k in range(num_seg):
                s0 = (send_buffer_size * k) // num_seg
                s1 = (send_buffer_size * (k + 1)) // num_seg
                if s1 <= s0:
                    continue
                tensor_buffer[s0:s1].copy_(gpu_tensor_buffer[s0:s1], non_blocking=True)
                ev = torch.cuda.Event()
                ev.record(d2h_stream)
                seg_ranges.append((s0, s1))
                seg_events.append(ev)
            d2h_end_ev.record(d2h_stream)

        send_base = tensor_buffer.data_ptr()
        pipeline_stats: Dict[str, float] = {}
        _exchange_t0 = time.time()
        for seg_idx, ((s0, s1), ev) in enumerate(zip(seg_ranges, seg_events)):
            ev.synchronize()  # later segments keep copying on d2h_stream
            native.reset_exchange_state()
            native.submit_send_buffer(send_base + s0, s1 - s0)
            for src_r, recv_buf in receive_buffers.items():
                src_total = recv_buf.numel()
                r0 = (src_total * seg_idx) // num_seg
                r1 = (src_total * (seg_idx + 1)) // num_seg
                if r1 > r0:
                    native.submit_recv_buffer(src_r, recv_buf.data_ptr() + r0, r1 - r0)
            native.wait_for_exchange_completion()
            if hasattr(native, "get_exchange_stats"):
                for key, value in native.get_exchange_stats().items():
                    pipeline_stats[key] = pipeline_stats.get(key, 0.0) + float(value)
        _exchange_elapsed = time.time() - _exchange_t0
        d2h_end_ev.synchronize()
        d2h_s = d2h_start_ev.elapsed_time(d2h_end_ev) / 1000.0
        exchange_stats = pipeline_stats
    else:
        if manager.use_gdr:
            send_addr = gpu_tensor_buffer.data_ptr()
            if mirror_mode == "batch":
                # Mirror each exact GPU range after all target sends for that range finish.
                native.set_mirror_bases(gpu_tensor_buffer.data_ptr(), tensor_buffer.data_ptr())
            else:
                native.set_mirror_bases(0, 0)
            if mirror_mode == "eager":
                mirror_chunk_mb = max(1, int(os.environ.get("GEMINI_MIRROR_CHUNK_MB", "64")))
                native.start_eager_mirror(
                    gpu_tensor_buffer.data_ptr(),
                    tensor_buffer.data_ptr(),
                    send_buffer_size,
                    mirror_chunk_mb * 1024 * 1024,
                )
            if debug_enabled:
                logger.info("GEMINI save timing: mirror mode=%s", mirror_mode)
        else:
            send_addr = tensor_buffer.data_ptr()
            native.set_mirror_bases(0, 0)
            mirror_mode = "cpu_send"

        exchange_completed = False
        try:
            _submit_t0 = time.time()
            native.submit_send_buffer(send_addr, send_buffer_size)

            for src_r, recv_buf in receive_buffers.items():
                native.submit_recv_buffer(src_r, recv_buf.data_ptr(), recv_buf.numel())
            _submit_elapsed = time.time() - _submit_t0

            if debug_enabled:
                logger.info(
                    f"Gemini Replicas legacy save rank {rank}: executing C++ exchange "
                    f"(send to {len(target_ranks) - 1} targets, "
                    f"recv from {len(source_ranks)} sources)..."
                )
            _exchange_t0 = time.time()
            native.wait_for_exchange_completion()
            _exchange_elapsed = time.time() - _exchange_t0
            exchange_completed = True
        finally:
            if manager.use_gdr:
                _mirror_t0 = time.time()
                if mirror_mode == "after_network" and exchange_completed:
                    mirror_chunk_mb = max(1, int(os.environ.get("GEMINI_MIRROR_CHUNK_MB", "64")))
                    native.start_eager_mirror(
                        gpu_tensor_buffer.data_ptr(),
                        tensor_buffer.data_ptr(),
                        send_buffer_size,
                        mirror_chunk_mb * 1024 * 1024,
                    )
                native.wait_mirror_completion()
                mirror_d2h_s = time.time() - _mirror_t0
                d2h_s = float(native.get_mirror_d2h_busy_s())
                native.start_mirror_worker()  # Prepare the worker for the next save.
                if debug_enabled:
                    logger.info(
                        "GEMINI save timing: mirror_d2h wall=%.3fs d2h_busy=%.3fs",
                        mirror_d2h_s,
                        d2h_s,
                    )
        exchange_stats = (
            native.get_exchange_stats() if hasattr(native, "get_exchange_stats") else {}
        )
    e2e_s = time.time() - e2e_t0
    if torch.cuda.is_available() and process_group is None:
        torch.cuda.synchronize()
    if world_size > 1:
        torch.distributed.barrier(group=process_group)
    if debug_enabled:
        logger.info(
            "Gemini Replicas legacy save rank %d: C++ exchange done "
            "(submit=%.3fs wait=%.3fs e2e_s=%.3fs)",
            rank,
            _submit_elapsed,
            _exchange_elapsed,
            e2e_s,
        )

    summary = _timing_max_dict(
        {
            "e2e_s": e2e_s,
            "pack_s": pack_s,
            "d2h_s": d2h_s,
            "mirror_d2h_s": mirror_d2h_s,
            "network_encode_s": _exchange_elapsed,
            "native_net_s": float(exchange_stats.get("net_s", 0.0)),
        },
        process_group=process_group,
    )
    byte_summary = _timing_max_dict(
        {
            "send_bytes": float(exchange_stats.get("send_bytes", 0.0)),
            "recv_bytes": float(exchange_stats.get("recv_bytes", 0.0)),
            "send_tasks": float(exchange_stats.get("send_tasks", 0.0)),
            "recv_tasks": float(exchange_stats.get("recv_tasks", 0.0)),
            "mirror_tasks": float(exchange_stats.get("mirror_tasks", 0.0)),
            "mirror_bytes": float(exchange_stats.get("mirror_bytes", 0.0)),
            "mirror_d2h_busy_s": float(exchange_stats.get("mirror_d2h_busy_s", 0.0)),
        },
        process_group=process_group,
    )
    if rank == 0:
        if is_hugepage_cuda_registered(tensor_buffer):
            cpu_buffer_kind = "hugepage_registered"
        elif tensor_buffer.is_pinned():
            cpu_buffer_kind = "torch_pinned"
        else:
            cpu_buffer_kind = "host"
        summary["mirror_mode"] = mirror_mode
        summary["gdr_requested"] = manager.gdr_requested
        summary["gdr_enabled"] = manager.use_gdr
        summary["send_from_gpu"] = manager.use_gdr
        summary["cpu_buffer_kind"] = cpu_buffer_kind
        summary["pipeline_segments"] = num_seg
        summary["pipeline_chunk_mb"] = pipeline_chunk_mb
        logger.info(
            "GEMINI save transport: gdr_requested=%(gdr_requested)s "
            "gdr_enabled=%(gdr_enabled)s send_from_gpu=%(send_from_gpu)s "
            "mirror_mode=%(mirror_mode)s cpu_buffer_kind=%(cpu_buffer_kind)s "
            "pipeline_segments=%(pipeline_segments)d "
            "pipeline_chunk_mb=%(pipeline_chunk_mb)d",
            summary,
        )
        logger.info(
            "GEMINI save timing: e2e_s=%(e2e_s).2fs "
            "pack_s=%(pack_s).2fs d2h_s=%(d2h_s).2fs "
            "mirror_d2h_s=%(mirror_d2h_s).2fs network_encode_s=%(network_encode_s).2fs "
            "native_net_s=%(native_net_s).2fs",
            summary,
        )
        logger.info(
            "GEMINI save network bytes: send_bytes=%(send_bytes).0f recv_bytes=%(recv_bytes).0f "
            "send_tasks=%(send_tasks).0f recv_tasks=%(recv_tasks).0f "
            "mirror_tasks=%(mirror_tasks).0f mirror_bytes=%(mirror_bytes).0f "
            "mirror_d2h_busy_s=%(mirror_d2h_busy_s).4f",
            byte_summary,
        )

    # Build rank_meta from pre-exchanged data (meta exchange already done before C++ transfer).
    # Format is compatible with the file writing code below.
    rank_meta = {}
    for r in range(world_size):
        rank_meta[r] = {
            "tensor_infos": rank_tensor_infos.get(r, []),
            "non_tensor_data": rank_non_tensor.get(r, {}),
            "tensor_buffer_size": rank_sizes.get(r, 0),
            "flat_key_roots": rank_flat_key_roots.get(r, []),
        }

    # Save .pt files
    checkpoint_dir = _checkpoint_dir_from_path(checkpoint_name)

    from megatron.training.legacy_io_utils import (
        MAGIC_GEMINI,
        MAGIC_GEMINI_REPLICA,
        write_block_prepared,
        write_main_prepared,
    )

    # ---- Pre-serialize main file ----
    main_meta1 = pickle.dumps(decomposed.non_tensor_data)
    main_meta2 = pickle.dumps(rank_meta[rank]["tensor_infos"])
    main_extra = pickle.dumps(
        {
            "version": 1,
            "format": "gemini_replicas_torch_legacy",
            "rank": rank,
            "tensor_buffer_size": total_tensor_size,
            "flat_key_roots": rank_meta[rank]["flat_key_roots"],
            "world_size": world_size,
            "num_replicas": manager.num_replicas,
            "group_size": manager.group_size,
            "target_ranks": target_ranks,
            "source_ranks": source_ranks,
            "all_tensor_infos": {r: rank_meta[r]["tensor_infos"] for r in range(world_size)},
            "all_flat_key_roots": {r: rank_meta[r]["flat_key_roots"] for r in range(world_size)},
            "all_tensor_buffer_sizes": {
                r: rank_meta[r]["tensor_buffer_size"] for r in range(world_size)
            },
        }
    )
    buf = tensor_buffer[:total_tensor_size]
    if not buf.is_contiguous():
        buf = buf.contiguous()
    main_mv = memoryview(buf.numpy())

    # ---- Pre-serialize replica files ----
    replica_tasks = []
    for src_r, recv_buf in receive_buffers.items():
        replica_file = checkpoint_dir / f"gemini_replicas_replica_rank{rank}_from{src_r}.pt"
        meta_bytes = pickle.dumps(
            {
                "version": 1,
                "format": "gemini_replicas_torch_legacy",
                "rank": rank,
                "source_rank": src_r,
                "buffer_size": recv_buf.numel(),
                "source_tensor_infos": rank_meta[src_r]["tensor_infos"],
                "source_non_tensor_data": rank_meta[src_r]["non_tensor_data"],
                "source_flat_key_roots": rank_meta[src_r]["flat_key_roots"],
                "source_tensor_buffer_size": rank_meta[src_r]["tensor_buffer_size"],
            }
        )
        b = recv_buf[: recv_buf.numel()]
        if not b.is_contiguous():
            b = b.contiguous()
        replica_tasks.append((str(replica_file), meta_bytes, memoryview(b.numpy())))

    _timed_barrier(process_group)

    if write_to_disk:
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        # ---- Parallel writes ----
        import concurrent.futures

        with concurrent.futures.ThreadPoolExecutor(max_workers=1 + len(replica_tasks)) as ex:
            main_file = checkpoint_dir / f"gemini_replicas_main_rank{rank}.pt"
            futs = [
                ex.submit(
                    write_main_prepared,
                    str(main_file),
                    MAGIC_GEMINI,
                    main_meta1,
                    main_meta2,
                    main_extra,
                    main_mv,
                    total_tensor_size,
                )
            ]
            for rep_path, rep_meta, rep_mv in replica_tasks:
                futs.append(
                    ex.submit(_write_replica_file, rep_path, MAGIC_GEMINI_REPLICA, rep_meta, rep_mv)
                )
            for f in futs:
                f.result()

    # This GPU buffer is per-save, unlike the manager-owned reusable CPU
    # buffers. Release its MR only after network, mirror and all file I/O finish.
    if manager.use_rdma and manager.use_gdr:
        manager.unregister_buffer(gpu_tensor_buffer)


def _write_replica_file(path, magic, meta_bytes, mv):
    import struct as _struct

    with open(path, "wb") as f:
        f.write(_struct.pack("<4sQ", magic, len(meta_bytes)))
        f.write(meta_bytes)
        f.write(mv)


# ---------------------------------------------------------------------------
# Load
# ---------------------------------------------------------------------------


def _dict_to_tensor_info(info: Dict) -> Any:
    """Convert a serialized tensor info dict back to an object with the
    attributes expected by extract_tensors_from_continuous_buffer and
    reconstruct_state_dict (.offset, .size_bytes, .dtype, .shape, .key)."""
    from types import SimpleNamespace

    dtype_str = info.get("dtype", "torch.float32")
    dtype = getattr(torch, dtype_str.split(".")[-1]) if "." in dtype_str else torch.float32
    return SimpleNamespace(
        key=info.get("key", ""),
        offset=info["offset"],
        size_bytes=info["size_bytes"],
        dtype=dtype,
        shape=tuple(info["shape"]),
    )


def _reconstruct_from_payload(
    tensor_infos: Union[List[Dict], List[Any]],
    non_tensor_data: Dict[str, Any],
    tensor_buffer: torch.Tensor,
    flat_key_roots: Optional[Set[str]] = None,
) -> Dict[str, Any]:
    """Reconstruct state_dict from metadata + tensor buffer.

    Supports both old format (tensor_infos as list of dicts) and new format
    (tensor_infos as list of TensorMetadata objects, matching erasure-coded checkpoint metadata).
    """
    tb = tensor_buffer.detach().contiguous().reshape(-1).view(torch.uint8)
    if tensor_infos and isinstance(tensor_infos[0], dict):
        # Old format: dicts need full conversion (key, offset, dtype, etc.)
        ti_objs = [_dict_to_tensor_info(info) for info in tensor_infos]
    elif (
        tensor_infos
        and hasattr(tensor_infos[0], 'dtype')
        and isinstance(tensor_infos[0].dtype, str)
    ):
        # New format: TensorMetadata has str dtype → convert to torch.dtype for extract
        ti_objs = []
        for info in tensor_infos:
            info_copy = copy.copy(info)
            dtype_str = info_copy.dtype
            dt = getattr(torch, dtype_str.split(".")[-1]) if "." in dtype_str else torch.float32
            info_copy.dtype = dt
            ti_objs.append(info_copy)
    else:
        ti_objs = tensor_infos
    tensor_data = extract_tensors_from_continuous_buffer(tb, ti_objs)
    decomposed = DecomposedStateDict(
        non_tensor_data=non_tensor_data,
        tensor_infos=ti_objs,
        tensor_data=tensor_data,
        flat_key_roots=flat_key_roots or set(),
    )
    result = reconstruct_state_dict(decomposed)
    unflatten_optimizer_fp32_params(result)
    return result


def _collect_metadata_for_failed_rank(
    checkpoint_dir: Path,
    rank: int,
    world_size: int,
    local_main_payload: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Gather metadata (tensor_infos, non_tensor_data) for a failed rank.

    Every healthy rank loads its own main file which contains all-to-all
    metadata tables.  Failed ranks contribute None.  After all_gather,
    each failed rank picks its own metadata from any healthy source.
    """
    main_path = checkpoint_dir / f"gemini_replicas_main_rank{rank}.pt"

    my_all_meta: Optional[Dict[str, Any]] = None
    if main_path.is_file():
        if local_main_payload is not None:
            own = local_main_payload
        else:
            from megatron.training.legacy_io_utils import (
                MAGIC_GEMINI,
                is_raw_format,
                read_raw_checkpoint_metadata,
            )

            own = (
                read_raw_checkpoint_metadata(str(main_path), MAGIC_GEMINI)
                if is_raw_format(str(main_path), MAGIC_GEMINI)
                else torch.load(main_path, map_location="cpu", weights_only=False)
            )
        my_all_meta = {
            "all_tensor_infos": own.get("all_tensor_infos", {}),
            "all_non_tensor_data": own.get("all_non_tensor_data", {}),
            "all_flat_key_roots": own.get("all_flat_key_roots", {}),
            "all_tensor_buffer_sizes": own.get("all_tensor_buffer_sizes", {}),
        }

    gathered: List[Any] = [None for _ in range(world_size)]
    torch.distributed.all_gather_object(gathered, my_all_meta)

    # Find metadata for THIS specific rank from any healthy source
    for meta in gathered:
        if meta is None:
            continue
        ti = meta["all_tensor_infos"].get(rank)
        if ti is not None:
            return {
                "tensor_infos": ti,
                "non_tensor_data": meta["all_non_tensor_data"].get(rank, {}),
                "flat_key_roots": meta["all_flat_key_roots"].get(rank, []),
                "tensor_buffer_size": meta["all_tensor_buffer_sizes"].get(rank, 0),
            }

    raise RuntimeError(
        f"Gemini Replicas legacy load rank {rank}: "
        "no metadata available for recovery. "
        "At least one healthy rank must have a main file."
    )


def _load_replica_metadata(replica_path: Path) -> Optional[Dict[str, Any]]:
    """Load only the metadata portion of a replica file (no tensor data).

    Used in Phase 2 to compute combined transfer size without loading the
    full multi-GB tensor buffer into memory.
    """
    from megatron.training.legacy_io_utils import MAGIC_GEMINI_REPLICA, is_raw_format

    try:
        if is_raw_format(str(replica_path), MAGIC_GEMINI_REPLICA):
            with open(str(replica_path), "rb") as _f:
                _f.read(4)  # skip magic
                meta_len = struct.unpack("<Q", _f.read(8))[0]
                return pickle.loads(_f.read(meta_len))
        else:
            rp = torch.load(replica_path, map_location="cpu", weights_only=False)
            return {
                "source_tensor_infos": rp.get("source_tensor_infos", []),
                "source_non_tensor_data": rp.get("source_non_tensor_data", {}),
                "source_flat_key_roots": rp.get("source_flat_key_roots", []),
                "source_tensor_buffer_size": rp.get("source_tensor_buffer_size", 0),
            }
    except Exception as e:
        logger.warning(
            "Gemini Replicas: failed to load replica metadata from %s: %s", replica_path, e
        )
        return None


def _load_replica_full(replica_path: Path) -> Dict[str, Any]:
    """Load a replica file including its tensor buffer."""
    from megatron.training.legacy_io_utils import MAGIC_GEMINI_REPLICA, is_raw_format

    if is_raw_format(str(replica_path), MAGIC_GEMINI_REPLICA):
        with open(str(replica_path), "rb") as _f:
            _f.read(4)  # skip magic
            meta_len = struct.unpack("<Q", _f.read(8))[0]
            rp = pickle.loads(_f.read(meta_len))
            tensor_size = int(rp.get("source_tensor_buffer_size", 0))
            from megatron.training.legacy_io_utils import _allocate_read_buffer

            tensor_buffer = _allocate_read_buffer(tensor_size, pin=True)
            view = memoryview(tensor_buffer.numpy())
            bytes_read = _f.readinto(view)
            if bytes_read != tensor_size:
                raise EOFError(f"Expected {tensor_size} bytes in {replica_path}, got {bytes_read}")
            rp["tensor_buffer"] = tensor_buffer
            return rp
    else:
        payload = torch.load(replica_path, map_location="cpu", weights_only=False)
        pin_payload_tensor_buffer_if_available(payload)
        return payload


def _as_uint8_send_buf(tensor: torch.Tensor) -> torch.Tensor:
    """Normalize a tensor buffer to a 1-D contiguous uint8 native-send view."""
    return tensor.detach().contiguous().reshape(-1).view(torch.uint8)


# Module-level caches pass collective results from preparation to transfer.
_hw_assignments: Dict[int, Dict] = {}  # rank → {failed → sender, sender_rank, combined_size}
_replica_needed: Dict[int, Dict] = {}  # rank → {src → sender}
_replica_sizes: Dict[int, int] = {}  # src → combined_size
_replica_failed_sources: Dict[int, List] = {}  # rank → [sources]
_replica_failed: Set[int] = set()
_replica_healthy: Set[int] = set()


def _hw_recovery_prepare(
    manager: GeminiReplicasManager,
    checkpoint_dir: Path,
    rank: int,
    world_size: int,
    rank_to_group: Dict[int, List[int]],
    healthy: Set[int],
    failed: Set[int],
) -> None:
    """Collect replica availability once and build one deterministic global plan."""
    local_available: Dict[int, int] = {}
    if rank in healthy:
        for failed_rank in sorted(failed):
            if rank not in manager._calculate_target_ranks(failed_rank, world_size):
                continue
            replica_path = (
                checkpoint_dir / f"gemini_replicas_replica_rank{rank}_from{failed_rank}.pt"
            )
            if not replica_path.is_file():
                continue
            replica = _load_replica_metadata(replica_path)
            if replica is None:
                continue
            tensor_size = int(replica.get("source_tensor_buffer_size", 0))
            meta = {
                "tensor_infos": replica["source_tensor_infos"],
                "non_tensor_data": replica["source_non_tensor_data"],
                "flat_key_roots": replica["source_flat_key_roots"],
                "tensor_buffer_size": tensor_size,
            }
            local_available[failed_rank] = 8 + len(pickle.dumps(meta)) + tensor_size

    gathered: List[Any] = [None for _ in range(world_size)]
    torch.distributed.all_gather_object(gathered, local_available)

    sender_load: Dict[int, int] = {}
    assignments: Dict[int, int] = {}
    combined_sizes: Dict[int, int] = {}
    unavailable: List[int] = []
    for failed_rank in sorted(failed):
        group = set(rank_to_group.get(failed_rank, []))
        candidates = [
            candidate
            for candidate in sorted(healthy & group)
            if failed_rank in (gathered[candidate] or {})
        ]
        if not candidates:
            unavailable.append(failed_rank)
            continue
        sender = min(candidates, key=lambda candidate: (sender_load.get(candidate, 0), candidate))
        sender_load[sender] = sender_load.get(sender, 0) + 1
        assignments[failed_rank] = sender
        combined_sizes[failed_rank] = int(gathered[sender][failed_rank])

    if unavailable:
        raise RuntimeError(
            "Gemini Replicas: no healthy on-disk replica file is available for "
            f"failed source ranks {unavailable}; failed={sorted(failed)}"
        )

    if rank in failed:
        _hw_assignments[rank] = {
            "sender": assignments[rank],
            "combined_size": combined_sizes[rank],
            "is_sender": False,
            "assignments": assignments,
            "combined_sizes": combined_sizes,
        }
    else:
        _hw_assignments[rank] = {
            "assignments": assignments,
            "combined_sizes": combined_sizes,
            "is_sender": True,
        }


def _hw_recovery_preload(
    checkpoint_dir: Path, rank: int, world_size: int
) -> Optional[torch.Tensor]:
    """Pre-barrier: read replica files from disk + exchange metadata via NCCL.

    Disk reads run back-to-back on each sender (no per-failed-rank collective).
    A single all_gather_object exchanges all sender metadata at once.
    """
    info = _hw_assignments.get(rank, {})
    my_meta_by_failed: Dict[int, Dict[str, Any]] = {}

    if info.get("is_sender"):
        global_assignments = info["assignments"]
        for f, s in global_assignments.items():
            if s != rank:
                continue
            replica_path = checkpoint_dir / f"gemini_replicas_replica_rank{rank}_from{f}.pt"
            logger.debug(f"Gemini Replicas recovery rank {rank}: preloading replica for rank {f}")
            rp = _load_replica_full(replica_path)
            meta = {
                "tensor_infos": rp["source_tensor_infos"],
                "non_tensor_data": rp["source_non_tensor_data"],
                "flat_key_roots": rp["source_flat_key_roots"],
                "tensor_buffer_size": rp["source_tensor_buffer_size"],
            }
            my_meta_by_failed[f] = meta
            _hw_preloaded.setdefault(rank, {})[f] = rp["tensor_buffer"]
            logger.debug(
                f"Gemini Replicas recovery rank {rank}: preloaded "
                f"{rp['tensor_buffer'].numel() / (1024**2):.2f} MB for rank {f}"
            )

    all_contrib: List[Any] = [None for _ in range(world_size)]
    torch.distributed.all_gather_object(all_contrib, my_meta_by_failed)

    for f, meta in my_meta_by_failed.items():
        _recovery_meta[f] = meta

    if info and not info.get("is_sender"):
        sender = info["sender"]
        sender_meta = all_contrib[sender] or {}
        meta = sender_meta.get(rank)
        if meta is not None:
            _recovery_meta[rank] = meta
        return None

    return torch.zeros(0, dtype=torch.uint8)


def _recovery_workspace_base_key(
    manager: GeminiReplicasManager,
    checkpoint_dir: Path,
    rank: int,
    world_size: int,
    failed: Set[int],
) -> tuple:
    """Build a stable identity for in-process transport scratch and topology."""
    local_files = []
    local_rank_pattern = re.compile(
        rf"^gemini_replicas_(?:main_rank{rank}|replica_rank{rank}_from\d+|"
        rf"replica_rank\d+_from{rank})\.pt$"
    )
    for path in sorted(checkpoint_dir.glob("gemini_replicas_*.pt")):
        name = path.name
        if local_rank_pattern.fullmatch(name) is None:
            continue
        stat = path.stat()
        local_files.append((name, stat.st_size, stat.st_mtime_ns))
    backend = "rdma" if manager.use_rdma else "asio"
    return (
        str(checkpoint_dir.resolve()),
        rank,
        world_size,
        manager.group_size,
        manager.num_replicas,
        tuple(sorted(failed)),
        "hardware",
        manager.gemini_replicas_pin_memory,
        manager.use_gdr,
        manager.use_rdma,
        manager.channels_per_peer,
        backend,
        tuple(local_files),
    )


def _recovery_workspace_size_key(rank: int) -> tuple:
    hw = _hw_assignments.get(rank, {})
    return (
        tuple(sorted(hw.get("combined_sizes", {}).items())),
        int(hw.get("combined_size", 0)),
        tuple(sorted(_replica_sizes.items())),
    )


def _reset_recovery_planning_caches() -> None:
    """Clear every module-level object tied to a recovery plan or workspace."""
    global _replica_failed, _replica_healthy
    _hw_assignments.clear()
    _replica_needed.clear()
    _replica_sizes.clear()
    _replica_failed_sources.clear()
    _replica_failed = set()
    _replica_healthy = set()
    _recovery_meta.clear()
    _hw_preloaded.clear()
    _hw_recv_bufs.clear()
    _replica_preloaded.clear()
    _replica_recv_bufs.clear()
    _replica_tensor_sizes.clear()


def release_gemini_replicas_inprocess_workspace() -> None:
    """Explicitly release Gemini-only in-process recovery resources."""
    manager = GeminiReplicasManager()
    try:
        manager.release_recovery_workspace()
    finally:
        _reset_recovery_planning_caches()


def _recovery_prealloc_buffers(
    manager: GeminiReplicasManager,
    rank: int,
    failed: Set[int],
    healthy: Set[int],
    reuse_workspace: bool = False,
) -> None:
    """Prepare native send/receive buffers and register them when using RDMA."""
    pin = manager.gemini_replicas_pin_memory and torch.cuda.is_available()

    info = _hw_assignments.get(rank, {})
    if info.get("is_sender"):
        for f, s in info.get("assignments", {}).items():
            if s != rank:
                continue
            pre = _hw_preloaded.get(rank, {}).get(f)
            if pre is None:
                continue
            buf = _as_uint8_send_buf(pre)
            _hw_preloaded[rank][f] = buf
            if manager.use_rdma:
                manager.register_buffer(buf)
    elif info and not info.get("is_sender"):
        tensor_size = sum(
            m.size_bytes for m in _recovery_meta.get(rank, {}).get("tensor_infos", [])
        ) or info.get("combined_size", 0)
        if tensor_size > 0:
            if reuse_workspace:
                buf = manager.get_recovery_buffer(
                    ("main_recv", rank), tensor_size, prefer_torch_pinned=True
                )
            else:
                buf = None
                if pin and not prefer_hugepage_recovery_buffers():
                    try:
                        buf = torch.empty(tensor_size, dtype=torch.uint8, pin_memory=True)
                    except Exception:
                        # Preserve the existing hugepage allocation as the fallback.
                        pass
                if buf is None:
                    buf = allocate_hugepage_tensor(
                        tensor_size, fallback_pin_memory=pin, touch_pages=True
                    )
                if manager.use_rdma:
                    manager.register_buffer(buf)
            _hw_recv_bufs[rank] = buf

    global_needed = _replica_needed
    if rank in healthy:
        for src, tensor_buf in _replica_preloaded.get(rank, {}).items():
            if global_needed.get(src) != rank:
                continue
            send_buf = _as_uint8_send_buf(tensor_buf)
            _replica_preloaded[rank][src] = send_buf
            if manager.use_rdma:
                manager.register_buffer(send_buf)

    if rank in failed:
        my_sources = set(_replica_failed_sources.get(rank, []))
        for src in my_sources:
            tensor_size = _replica_tensor_sizes.get(src)
            if tensor_size is None:
                tensor_size = _replica_sizes.get(src, 0)
            if tensor_size <= 0:
                continue
            if reuse_workspace:
                buf = manager.get_recovery_buffer(("replica_recv", rank, src), tensor_size)
            else:
                buf = allocate_hugepage_tensor(
                    tensor_size, fallback_pin_memory=pin, touch_pages=True
                )
                if manager.use_rdma:
                    manager.register_buffer(buf)
            _replica_recv_bufs.setdefault(rank, {})[src] = buf


def _hw_recovery_transfer(manager: GeminiReplicasManager, rank: int) -> torch.Tensor:
    """Run the timed native tensor transfer after metadata exchange."""
    info = _hw_assignments.get(rank, {})
    if not info:
        return torch.zeros(0, dtype=torch.uint8)

    if info["is_sender"]:
        global_assignments = info["assignments"]
        for f, s in global_assignments.items():
            if s != rank:
                continue
            buf = _hw_preloaded.get(rank, {}).get(f)
            if buf is None:
                raise RuntimeError(
                    f"Gemini Replicas recovery rank {rank}: "
                    f"send buffer for failed rank {f} not preloaded"
                )
            logger.debug(
                f"Gemini Replicas recovery rank {rank}: sending "
                f"{buf.numel() / (1024**2):.2f} MB to rank {f}"
            )
            manager.send_to_rank(f, buf, register=False)
            logger.debug(f"Gemini Replicas recovery rank {rank}: sent to rank {f}")
        return torch.zeros(0, dtype=torch.uint8)
    else:
        sender = info["sender"]
        tensor_size = (
            sum(m.size_bytes for m in _recovery_meta.get(rank, {}).get("tensor_infos", []))
            or info["combined_size"]
        )
        recv_buf = _hw_recv_bufs.get(rank)
        if recv_buf is None:
            raise RuntimeError(
                f"Gemini Replicas recovery rank {rank}: "
                f"main recv buffer not pre-allocated (size={tensor_size})"
            )
        logger.debug(
            f"Gemini Replicas recovery rank {rank}: receiving "
            f"{tensor_size / (1024**2):.2f} MB from sender rank {sender}"
        )
        recovered_buffer = manager.recv_from_rank(sender, tensor_size, buffer=recv_buf)
        logger.debug(
            f"Gemini Replicas recovery rank {rank}: received "
            f"{recovered_buffer.numel() / (1024**2):.2f} MB from sender {sender}"
        )
        return recovered_buffer


def _replica_recovery_prepare(
    manager: GeminiReplicasManager,
    checkpoint_dir: Path,
    rank: int,
    world_size: int,
    failed: Set[int],
    healthy: Set[int],
) -> None:
    """Build replica-restoration assignments from globally observed files."""
    global _replica_failed, _replica_failed_sources, _replica_healthy
    global _replica_needed, _replica_sizes

    failed_sources: Dict[int, List[int]] = {}
    all_sources: Set[int] = set()
    for failed_rank in failed:
        sources = [
            source
            for source in range(world_size)
            if source != failed_rank
            and failed_rank in manager._calculate_target_ranks(source, world_size)
        ]
        if sources:
            failed_sources[failed_rank] = sources
            all_sources.update(sources)

    _replica_failed_sources = failed_sources
    _replica_failed = set(failed)
    _replica_healthy = set(healthy)
    if not all_sources:
        _replica_needed = {}
        _replica_sizes = {}
        return

    local_available: Dict[int, int] = {}
    if rank in healthy:
        for source in sorted(all_sources):
            if rank == source:
                info = _read_source_data_for_replica(
                    checkpoint_dir / f"gemini_replicas_main_rank{rank}.pt", None, rank, source
                )
            elif rank in manager._calculate_target_ranks(source, world_size):
                info = _read_source_data_for_replica(
                    checkpoint_dir / f"gemini_replicas_main_rank{rank}.pt",
                    checkpoint_dir / f"gemini_replicas_replica_rank{rank}_from{source}.pt",
                    rank,
                    source,
                )
            else:
                info = None
            if info is not None:
                local_available[source] = int(info[3])

    gathered: List[Any] = [None for _ in range(world_size)]
    torch.distributed.all_gather_object(gathered, local_available)

    sender_load: Dict[int, int] = {}
    for sender in _hw_assignments.get(rank, {}).get("assignments", {}).values():
        sender_load[sender] = sender_load.get(sender, 0) + 1
    needed: Dict[int, int] = {}
    sizes: Dict[int, int] = {}
    unavailable: List[int] = []
    for source in sorted(all_sources):
        candidates = [
            candidate for candidate in sorted(healthy) if source in (gathered[candidate] or {})
        ]
        if not candidates:
            unavailable.append(source)
            continue
        sender = min(candidates, key=lambda candidate: (sender_load.get(candidate, 0), candidate))
        sender_load[sender] = sender_load.get(sender, 0) + 1
        needed[source] = sender
        sizes[source] = int(gathered[sender][source])

    if unavailable:
        raise RuntimeError(
            "Gemini Replicas: no healthy on-disk source is available to restore "
            f"replicas for source ranks {unavailable}"
        )
    _replica_needed = needed
    _replica_sizes = sizes


def _replica_recovery_preload(checkpoint_dir: Path, rank: int, world_size: int) -> None:
    """Pre-barrier: read replica files + single all_gather for all metadata."""
    global_needed = _replica_needed
    failed_sources = _replica_failed_sources
    healthy = _replica_healthy

    if not global_needed:
        return

    my_meta_by_source: Dict[int, Dict[str, Any]] = {}

    if rank in healthy:
        for src, snd in sorted(global_needed.items()):
            if snd != rank:
                continue

            if src == rank:
                mp = checkpoint_dir / f"gemini_replicas_main_rank{rank}.pt"
                from megatron.training.legacy_io_utils import MAGIC_GEMINI, read_raw_checkpoint

                payload = read_raw_checkpoint(str(mp), MAGIC_GEMINI, pin_tensor_buffer=True)
                meta = {
                    "tensor_infos": payload["tensor_infos"],
                    "non_tensor_data": payload["non_tensor_data"],
                    "flat_key_roots": payload.get("flat_key_roots", []),
                    "tensor_buffer_size": payload["tensor_buffer"].numel(),
                }
                buf = payload["tensor_buffer"]
            else:
                rp = _load_replica_full(
                    checkpoint_dir / f"gemini_replicas_replica_rank{rank}_from{src}.pt"
                )
                meta = {
                    "tensor_infos": rp["source_tensor_infos"],
                    "non_tensor_data": rp["source_non_tensor_data"],
                    "flat_key_roots": rp.get("source_flat_key_roots", []),
                    "tensor_buffer_size": rp["source_tensor_buffer_size"],
                }
                buf = rp["tensor_buffer"]

            my_meta_by_source[src] = meta
            _replica_preloaded.setdefault(rank, {})[src] = buf
            logger.debug(
                f"Gemini Replicas replica recovery rank {rank}: "
                f"preloaded source {src} ({buf.numel() / (1024**2):.2f} MB)"
            )

    all_contrib: List[Any] = [None for _ in range(world_size)]
    torch.distributed.all_gather_object(all_contrib, my_meta_by_source)

    if rank not in healthy:
        my_sources = set(failed_sources.get(rank, []))
        for src in my_sources:
            snd = global_needed.get(src)
            if snd is None:
                continue
            sender_meta = all_contrib[snd] or {}
            meta = sender_meta.get(src)
            if meta is None:
                continue
            tensor_size = sum(m.size_bytes for m in meta.get("tensor_infos", []))
            _replica_tensor_sizes[src] = tensor_size


def _recover_missing_replicas_transfer(
    manager: GeminiReplicasManager, rank: int, world_size: int, failed: Set[int]
) -> None:
    """Restore replica tensors through the configured native transport."""
    global_needed = _replica_needed
    failed_sources = _replica_failed_sources
    healthy = _replica_healthy

    if not global_needed:
        return

    if rank in healthy:
        for src, snd in sorted(global_needed.items()):
            if snd != rank:
                continue
            # Use preloaded tensor (disk read already done)
            buf = _replica_preloaded.get(rank, {}).get(src)
            if buf is None:
                raise RuntimeError(f"Replica for source {src} not preloaded on rank {rank}")
            for f in sorted(failed):
                if src not in failed_sources.get(f, []):
                    continue
                targets = manager._calculate_target_ranks(src, world_size)
                if f in targets:
                    logger.debug(
                        f"Gemini Replicas replica recovery rank {rank}: "
                        f"sending source {src} to rank {f} "
                        f"({buf.numel() / (1024**2):.2f} MB)"
                    )
                    manager.send_to_rank(f, buf, register=False)
    else:
        my_sources = set(failed_sources.get(rank, []))
        for src, snd in sorted(global_needed.items()):
            if src not in my_sources:
                continue
            tensor_size = _replica_tensor_sizes.get(src)
            if tensor_size is None:
                tensor_size = _replica_sizes.get(src, 0)
            recv_buf = _replica_recv_bufs.get(rank, {}).get(src)
            if recv_buf is None:
                raise RuntimeError(
                    f"Gemini Replicas replica recovery rank {rank}: "
                    f"recv buffer for source {src} not pre-allocated"
                )
            logger.debug(
                f"Gemini Replicas replica recovery rank {rank}: "
                f"receiving source {src} ({tensor_size / (1024**2):.2f} MB)"
            )
            combined = manager.recv_from_rank(snd, tensor_size, buffer=recv_buf)
            logger.debug(
                f"Gemini Replicas replica recovery rank {rank}: "
                f"received source {src} "
                f"({combined.numel() / (1024**2):.2f} MB)"
            )


def _read_source_data_for_replica(
    main_path: Path, replica_path: Optional[Path], rank: int, src_r: int
) -> Optional[Tuple]:
    """Read source data for replica recovery size computation."""
    if src_r == rank:
        from megatron.training.legacy_io_utils import (
            MAGIC_GEMINI,
            is_raw_format,
            read_raw_checkpoint,
        )

        if not main_path.is_file():
            return None
        if is_raw_format(str(main_path), MAGIC_GEMINI):
            payload = read_raw_checkpoint(str(main_path), MAGIC_GEMINI, pin_tensor_buffer=True)
            buf = payload["tensor_buffer"].detach().contiguous().view(torch.uint8)
            meta = {
                "tensor_infos": payload["tensor_infos"],
                "non_tensor_data": payload["non_tensor_data"],
                "flat_key_roots": payload.get("flat_key_roots", []),
                "tensor_buffer_size": buf.numel(),
            }
            mb = pickle.dumps(meta)
            return meta, mb, buf, 8 + len(mb) + buf.numel()
        return None
    else:
        if replica_path is None:
            return None
        rp = _load_replica_metadata(replica_path)
        if rp is None:
            return None
        meta = {
            "tensor_infos": rp["source_tensor_infos"],
            "non_tensor_data": rp["source_non_tensor_data"],
            "flat_key_roots": rp.get("source_flat_key_roots", []),
            "tensor_buffer_size": rp["source_tensor_buffer_size"],
        }
        mb = pickle.dumps(meta)
        return meta, mb, None, 8 + len(mb) + meta["tensor_buffer_size"]


# Recovery state shared across the staged recovery helpers.
_recovery_meta: Dict[int, Dict[str, Any]] = {}
_hw_preloaded: Dict[int, Dict[int, torch.Tensor]] = {}
_hw_recv_bufs: Dict[int, torch.Tensor] = {}
_replica_preloaded: Dict[int, Dict[int, torch.Tensor]] = {}
_replica_recv_bufs: Dict[int, Dict[int, torch.Tensor]] = {}
_replica_tensor_sizes: Dict[int, int] = {}


def load_gemini_replicas_legacy_checkpoint(checkpoint_name: str) -> Dict[str, Any]:
    """Load Gemini Replicas torch legacy checkpoint.

    Normal load (main file present):
      Each rank loads its own main .pt directly.  Replicas are not touched.

    Hardware recovery (main file missing, or --gemini-replicas-recovery-rank):
      Failed ranks recover from other ranks' replica files.  After recovery,
      the main .pt file is regenerated.
    """
    checkpoint_dir = _checkpoint_dir_from_path(checkpoint_name)
    rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else 0
    world_size = torch.distributed.get_world_size() if torch.distributed.is_initialized() else 1

    from megatron.training import get_args

    args = get_args()
    if not getattr(args, "use_gemini_replicas", False):
        logger.warning(
            "Gemini Replicas legacy load: args.use_gemini_replicas is False; "
            "enabling for native module init"
        )
        args.use_gemini_replicas = True

    manager = GeminiReplicasManager()
    recovery_rank_str = getattr(args, "gemini_replicas_recovery_rank", None)
    inprocess_recovery_active = bool(
        getattr(args, "ft_inprocess_recovery_benchmark", False)
        and getattr(args, "_ft_inprocess_recovery_active", False)
    )
    manager.init_gemini_replicas_if_enabled(initialize_transport=False)

    recovery_ranks: Set[int] = set()
    if recovery_rank_str:
        try:
            requested_ranks = [
                int(token.strip()) for token in recovery_rank_str.split(",") if token.strip()
            ]
        except ValueError as exc:
            raise ValueError(
                f"Gemini Replicas: invalid recovery rank list {recovery_rank_str!r}"
            ) from exc
        recovery_ranks = manager.validate_recovery_ranks(requested_ranks, world_size)

    # ---- Determine which ranks need recovery ----
    main_path = checkpoint_dir / f"gemini_replicas_main_rank{rank}.pt"
    main_file_exists = main_path.is_file()
    health_list = [None for _ in range(world_size)]
    torch.distributed.all_gather_object(health_list, main_file_exists)

    if recovery_rank_str:
        # Explicit ranks treated as failed (for testing)
        is_failed = rank in recovery_ranks
        logger.debug(
            f"Gemini Replicas load rank {rank}: "
            f"recovery_ranks={recovery_ranks}, is_failed={is_failed}"
        )
    else:
        # Auto-detect from file existence
        is_failed = not main_file_exists

    main_payload: Optional[Dict[str, Any]] = None

    def _load_local_main_payload(load_tensor_buffer: bool) -> Dict[str, Any]:
        if not main_file_exists:
            raise FileNotFoundError(f"Gemini Replicas load: missing main file {main_path}")
        from megatron.training.legacy_io_utils import (
            MAGIC_GEMINI,
            is_raw_format,
            read_raw_checkpoint,
            read_raw_checkpoint_metadata,
        )

        if is_raw_format(str(main_path), MAGIC_GEMINI):
            payload = (
                read_raw_checkpoint(str(main_path), MAGIC_GEMINI, pin_tensor_buffer=True)
                if load_tensor_buffer
                else read_raw_checkpoint_metadata(str(main_path), MAGIC_GEMINI)
            )
        else:
            payload = torch.load(main_path, map_location="cpu", weights_only=False)
            if not load_tensor_buffer:
                payload["tensor_buffer"] = None
        if load_tensor_buffer:
            pin_payload_tensor_buffer_if_available(payload)
        return payload

    def _validate_main_payload(payload: Any, source: str) -> Dict[str, Any]:
        if not isinstance(payload, dict):
            raise RuntimeError(
                f"Gemini recovery healthy main payload from {source} must be a dict "
                f"on rank {rank}, got {type(payload).__name__}"
            )
        tensor_buffer = payload.get("tensor_buffer")
        if not isinstance(tensor_buffer, torch.Tensor):
            raise RuntimeError(
                f"Gemini recovery healthy main payload from {source} has invalid "
                f"tensor_buffer on rank {rank}: expected torch.Tensor, got "
                f"{type(tensor_buffer).__name__}"
            )
        if "tensor_buffer_size" not in payload:
            raise RuntimeError(
                f"Gemini recovery healthy main payload from {source} is missing "
                f"tensor_buffer_size on rank {rank}"
            )
        expected_numel = payload["tensor_buffer_size"]
        if tensor_buffer.numel() != expected_numel:
            raise RuntimeError(
                f"Gemini recovery healthy main payload from {source} has tensor "
                f"size mismatch on rank {rank}: "
                f"tensor_buffer.numel()={tensor_buffer.numel()} metadata "
                f"tensor_buffer_size={expected_numel!r}"
            )
        return payload

    # ---- Timing collection ----
    # prep_copy: disk read / CPU buffer copy / pin (excluded from total)
    # network_encode: native send/receive and buffer assembly (hardware recovery only).
    # rebuild_sd: extract + reconstruct + unflatten only
    # total: network_encode + rebuild_sd
    _t: Dict[str, float] = {'prep_copy': 0.0}
    recovery_role = "failed" if is_failed else "survivor"
    try:
        from megatron.training.global_vars import update_recovery_to_forward_timer_context

        update_recovery_to_forward_timer_context(role=recovery_role)
    except Exception:
        pass
    _gemini_recovery_profile(
        recovery_role,
        "rank_role",
        is_failed=is_failed,
        main_file_exists=main_file_exists,
        recovery_rank_str=bool(recovery_rank_str),
    )

    # ---- Software failure path ----
    sw_failure = bool(getattr(args, "use_gemini_replicas_software_failure", False))
    if sw_failure:
        if inprocess_recovery_active:
            try:
                from megatron.training.global_vars import update_recovery_to_forward_timer_context

                update_recovery_to_forward_timer_context(role="SW")
            except Exception:
                pass
        if rank == 0 and inprocess_recovery_active:
            logger.info("Gemini software in-process workspace cache=disabled")
        prep_copy_s = 0.0
        if main_payload is None:
            t_prep = time.time()
            main_payload = _load_local_main_payload(load_tensor_buffer=True)
            prep_copy_s = time.time() - t_prep
        _t['prep_copy'] = prep_copy_s
        _t['network_encode'] = 0.0
        _t0 = time.time()
        state_dict = _reconstruct_from_payload(
            tensor_infos=main_payload["tensor_infos"],
            non_tensor_data=main_payload["non_tensor_data"],
            tensor_buffer=main_payload["tensor_buffer"],
            flat_key_roots=_infer_flat_key_roots(main_payload),
        )
        _t['rebuild_sd'] = time.time() - _t0
        _t['barrier'] = 0.0
        _t['total'] = _t['network_encode'] + _t['rebuild_sd']
        from megatron.training.global_vars import set_ft_load_timing_context

        set_ft_load_timing_context("GEMINI", "SW", _t)
        logger.debug(
            "GEMINI load timing (SW local): e2e_s=%(total).2fs "
            "network_encode_s=%(network_encode).2fs rebuild_sd_s=%(rebuild_sd).2fs "
            "barrier_s=%(barrier).2fs",
            _t,
        )
        return state_dict

    if not is_failed and all(health_list) and not recovery_rank_str:
        # ---- Normal load (no recovery ranks specified, all files present) ----
        prep_copy_s = 0.0
        if main_payload is None:
            t_prep = time.time()
            main_payload = _load_local_main_payload(load_tensor_buffer=True)
            prep_copy_s = time.time() - t_prep
        _t['prep_copy'] = prep_copy_s
        _t['network_encode'] = 0.0
        _t0 = time.time()
        state_dict = _reconstruct_from_payload(
            tensor_infos=main_payload["tensor_infos"],
            non_tensor_data=main_payload["non_tensor_data"],
            tensor_buffer=main_payload["tensor_buffer"],
            flat_key_roots=_infer_flat_key_roots(main_payload),
        )
        _t['rebuild_sd'] = time.time() - _t0
        _t['barrier'] = 0.0
        _t['total'] = _t['network_encode'] + _t['rebuild_sd']
        from megatron.training.global_vars import set_ft_load_timing_context

        set_ft_load_timing_context("GEMINI", "normal", _t)
        logger.debug(
            "GEMINI load timing (normal local): e2e_s=%(total).2fs "
            "network_encode_s=%(network_encode).2fs rebuild_sd_s=%(rebuild_sd).2fs "
            "barrier_s=%(barrier).2fs",
            _t,
        )
    else:
        # ---- Hardware recovery ----
        logger.debug(
            f"Gemini Replicas legacy load rank {rank}: "
            f"{sum(health_list)}/{world_size} healthy, entering recovery"
        )

        if recovery_rank_str:
            failed_override = recovery_ranks
        else:
            failed_override = None

        t_setup = time.perf_counter()
        _gemini_recovery_profile(recovery_role, "setup_start")

        if failed_override:
            healthy = {r for r in range(world_size) if r not in failed_override}
            failed = failed_override
        else:
            healthy = {r for r, ok in enumerate(health_list) if ok}
            failed = {r for r in range(world_size) if r not in healthy}

        failed = manager.validate_recovery_ranks(failed, world_size)
        healthy = set(range(world_size)) - failed

        workspace_base_key = _recovery_workspace_base_key(
            manager, checkpoint_dir, rank, world_size, failed
        )
        workspace_hit = _collective_bool_and(
            inprocess_recovery_active and manager.recovery_workspace_matches(workspace_base_key)
        )
        if not workspace_hit and inprocess_recovery_active:
            # A base-key change on any rank invalidates planning and transport everywhere.
            release_gemini_replicas_inprocess_workspace()

        # Keep the healthy rank's complete pinned payload in the object workspace.
        # This cache is deliberately separate from RDMA transport buffers.
        healthy_main_preload_s = 0.0
        main_payload_cache_key = ("main_payload", rank)
        if inprocess_recovery_active and not is_failed:
            if workspace_hit:
                try:
                    main_payload = manager.get_recovery_workspace_object(
                        workspace_base_key, main_payload_cache_key
                    )
                except KeyError as exc:
                    raise RuntimeError(
                        "Gemini recovery workspace hit without cached healthy main "
                        f"payload for rank {rank}"
                    ) from exc
                main_payload = _validate_main_payload(main_payload, "workspace cache")

        t_meta = time.perf_counter()
        if workspace_hit:
            meta = {}
        else:
            if main_payload is None and main_file_exists:
                # Metadata is sufficient for planning. Delay the full main read
                # until replica preload may already have loaded the same storage.
                main_payload = _load_local_main_payload(load_tensor_buffer=False)
            meta = _collect_metadata_for_failed_rank(
                checkpoint_dir,
                rank,
                world_size,
                local_main_payload=main_payload if inprocess_recovery_active else None,
            )
        metadata_s = time.perf_counter() - t_meta

        t_plan = time.perf_counter()
        if not workspace_hit:
            rank_to_group: Dict[int, List[int]] = {}
            for r in range(world_size):
                if r not in rank_to_group:
                    members = manager.get_group_members(r, world_size)
                    for m in members:
                        rank_to_group[m] = members
            _hw_recovery_prepare(
                manager, checkpoint_dir, rank, world_size, rank_to_group, healthy, failed
            )
            _replica_recovery_prepare(manager, checkpoint_dir, rank, world_size, failed, healthy)
        plan_s = time.perf_counter() - t_plan

        t_reset = time.perf_counter()
        main_assignments = _hw_assignments.get(rank, {}).get("assignments", {})
        manager.reinit_for_recovery(
            failed,
            main_assignments=main_assignments,
            replica_needed=_replica_needed,
            replica_failed_sources=_replica_failed_sources,
            reuse_connections=inprocess_recovery_active,
        )
        reset_s = time.perf_counter() - t_reset

        # Setup (not timed): preload files + exchange metadata via NCCL.
        t_recovery_preload = time.perf_counter()
        if not workspace_hit:
            _hw_recovery_preload(checkpoint_dir, rank, world_size)
            _replica_recovery_preload(checkpoint_dir, rank, world_size)
        recovery_preload_s = time.perf_counter() - t_recovery_preload

        # Prepare the complete healthy payload before preallocation and the setup
        # barrier, reusing a self-source replica preload when possible.
        if inprocess_recovery_active and not workspace_hit and not is_failed:
            t_main_preload = time.perf_counter()
            replica_main = _replica_preloaded.get(rank, {}).get(rank)
            expected_numel = main_payload.get("tensor_buffer_size")
            replica_main_uint8 = (
                _as_uint8_send_buf(replica_main) if isinstance(replica_main, torch.Tensor) else None
            )
            if replica_main_uint8 is not None and replica_main_uint8.numel() == expected_numel:
                main_payload["tensor_buffer"] = replica_main_uint8
                main_payload_source = "replica self-source preload"
            else:
                main_payload = _load_local_main_payload(load_tensor_buffer=True)
                main_payload_source = "local file"
            main_payload = _validate_main_payload(main_payload, main_payload_source)
            healthy_main_preload_s = time.perf_counter() - t_main_preload

        _gemini_recovery_profile(
            recovery_role, "preload_done", elapsed_s=healthy_main_preload_s + recovery_preload_s
        )

        # Setup (not timed): prepare buffers and register them when using RDMA.
        if not workspace_hit:
            _hw_recv_bufs.pop(rank, None)
            _replica_recv_bufs.pop(rank, None)
        t_prealloc = time.perf_counter()
        _recovery_prealloc_buffers(
            manager, rank, failed, healthy, reuse_workspace=inprocess_recovery_active
        )
        alloc_register_s = time.perf_counter() - t_prealloc
        if not workspace_hit and inprocess_recovery_active:
            if not is_failed:
                manager.set_recovery_workspace_object(
                    workspace_base_key, main_payload_cache_key, main_payload
                )
            manager.begin_recovery_workspace(workspace_base_key, _recovery_workspace_size_key(rank))
        # metadata_s is reported separately; do not count it again here.
        disk_preload_s = recovery_preload_s + healthy_main_preload_s
        setup_s = time.perf_counter() - t_setup
        setup_summary = _timing_max_dict(
            {
                "metadata": metadata_s,
                "plan": plan_s,
                "alloc_register": alloc_register_s,
                "reset": reset_s,
                "disk_preload": disk_preload_s,
                "healthy_main_preload": healthy_main_preload_s,
                "total": setup_s,
            }
        )
        if rank == 0 and inprocess_recovery_active:
            logger.info(
                "Gemini recovery workspace: cache=%s setup_s=%.3f "
                "metadata_s=%.3f plan_s=%.3f alloc_register_s=%.3f "
                "reset_s=%.3f disk_preload_s=%.3f healthy_main_preload_s=%.3f",
                "hit" if workspace_hit else "miss",
                setup_summary["total"],
                setup_summary["metadata"],
                setup_summary["plan"],
                setup_summary["alloc_register"],
                setup_summary["reset"],
                setup_summary["disk_preload"],
                setup_summary["healthy_main_preload"],
            )
        _gemini_recovery_profile(
            recovery_role,
            "setup_done",
            elapsed_s=setup_s,
            failed_count=len(failed),
            healthy_count=len(healthy),
        )

        # Sync all ranks after setup so network timing excludes setup skew.
        barrier_s = _timed_barrier()

        # Time only the native tensor-transfer phase.
        _t0 = time.time()
        try:
            from megatron.training.global_vars import start_recovery_to_forward_timer

            start_recovery_to_forward_timer(
                "Gemini Replicas", "network_transfer", role=recovery_role, rank0_only_max=True
            )
        except Exception:
            pass
        _gemini_recovery_profile(recovery_role, "network_transfer_start")
        recovered_buffer = _hw_recovery_transfer(manager, rank)
        _recover_missing_replicas_transfer(manager, rank, world_size, failed)
        _t['network_encode'] = time.time() - _t0
        try:
            from megatron.training.global_vars import mark_recovery_to_forward_timer

            mark_recovery_to_forward_timer("gemini_network_done")
            mark_recovery_to_forward_timer("gemini_transport_buffer_ready")
        except Exception:
            pass
        _gemini_recovery_profile(
            recovery_role,
            "network_transfer_done",
            elapsed_s=_t['network_encode'],
            is_failed=is_failed,
        )
        # Rebuild happens after network transfer completion; no extra timing barrier needed.
        prep_copy_s = 0.0
        if not is_failed and (main_payload is None or main_payload.get("tensor_buffer") is None):
            if inprocess_recovery_active:
                raise RuntimeError(
                    "Gemini in-process recovery reached post-network rebuild without "
                    f"a cached healthy main payload on rank {rank}"
                )
            t_prep = time.time()
            main_payload = _load_local_main_payload(load_tensor_buffer=True)
            prep_copy_s = time.time() - t_prep
        _t['prep_copy'] = prep_copy_s
        _t0_sd = time.time()
        _gemini_recovery_profile(recovery_role, "rebuild_start")
        if is_failed:
            if rank in _recovery_meta:
                cached_meta = _recovery_meta[rank]
                meta.update(cached_meta)
                if not inprocess_recovery_active:
                    _recovery_meta.pop(rank, None)
            state_dict = _reconstruct_from_payload(
                tensor_infos=meta["tensor_infos"],
                non_tensor_data=meta["non_tensor_data"],
                tensor_buffer=recovered_buffer,
                flat_key_roots=set(meta.get("flat_key_roots", [])),
            )
        else:
            state_dict = _reconstruct_from_payload(
                tensor_infos=main_payload["tensor_infos"],
                non_tensor_data=main_payload["non_tensor_data"],
                tensor_buffer=main_payload["tensor_buffer"],
                flat_key_roots=_infer_flat_key_roots(main_payload),
            )
        _t['rebuild_sd'] = time.time() - _t0_sd
        _gemini_recovery_profile(recovery_role, "rebuild_done", elapsed_s=_t['rebuild_sd'])
        _t['barrier'] = barrier_s
        _t['total'] = _t['network_encode'] + _t['rebuild_sd']
        from megatron.training.global_vars import set_ft_load_timing_context

        hw_mode = "HW1" if len(failed) == 1 else ("HW2" if len(failed) == 2 else "HWN")
        set_ft_load_timing_context("GEMINI", hw_mode, _t)

        logger.debug(
            f"GEMINI load timing ({hw_mode} local): e2e_s=%(total).2fs "
            "network_encode_s=%(network_encode).2fs rebuild_sd_s=%(rebuild_sd).2fs "
            "barrier_s=%(barrier).2fs",
            _t,
        )
        try:
            from megatron.training.global_vars import mark_recovery_to_forward_timer

            mark_recovery_to_forward_timer("gemini_load_rebuild_done")
        except Exception:
            pass

    skip_cleanup = bool(getattr(args, "ft_inprocess_recovery_benchmark", False))
    if manager._gemini_replicas_native is not None and not skip_cleanup:
        logger.debug(f"Gemini Replicas legacy load: cleaning up native module (rank {rank})")
        _gemini_recovery_profile(recovery_role, "cleanup_start")
        t_cleanup = time.time()
        manager.cleanup()
        manager._gemini_replicas_native = None
        cleanup_s = time.time() - t_cleanup
        try:
            from megatron.training.global_vars import add_recovery_teardown_time

            add_recovery_teardown_time(cleanup_s)
        except Exception:
            pass
        _gemini_recovery_profile(recovery_role, "cleanup_done", elapsed_s=cleanup_s)
    elif skip_cleanup:
        _gemini_recovery_profile(recovery_role, "cleanup_skipped_inprocess")

    try:
        from megatron.training.global_vars import mark_recovery_to_forward_timer

        mark_recovery_to_forward_timer("gemini_final_barrier_start")
    except Exception:
        pass
    # All ranks must participate after cleanup in normal load. In in-process
    # benchmark mode cleanup is skipped, so this barrier only adds skew.
    if torch.distributed.is_initialized() and not skip_cleanup:
        torch.distributed.barrier()
        try:
            from megatron.training.global_vars import mark_recovery_to_forward_timer

            mark_recovery_to_forward_timer("gemini_final_barrier_done")
        except Exception:
            pass
    elif skip_cleanup:
        try:
            from megatron.training.global_vars import mark_recovery_to_forward_timer

            mark_recovery_to_forward_timer("gemini_final_barrier_skipped_inprocess")
        except Exception:
            pass

    try:
        from megatron.training.global_vars import mark_recovery_to_forward_timer

        mark_recovery_to_forward_timer("gemini_load_return")
    except Exception:
        pass
    return state_dict
