# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
"""GDN checkpoint export from FP32 chunk-start recurrent states."""

from collections.abc import Sequence

import torch
from vllm.logger import logger

from vllm_ascend.ascend_config import get_ascend_config
from vllm_ascend.device.device_op import DeviceOperator
from vllm_ascend.device.hardware_profile import DeviceAdaptorFamily, HardwareCapability, get_current_hardware_profile
from vllm_ascend.ops.triton.fla.chunk import chunk_gated_delta_rule_checkpoint
from vllm_ascend.utils import get_mamba_cache_mode

GDN_CHECKPOINT_ALIGNMENT = 64


def _supports_checkpoint_boundary_policy(config) -> bool:
    # Connector split rules can diverge from the upstream checkpoint planner.
    return config.kv_transfer_config is None


def initialize_gdn_checkpoints(layer) -> None:
    if not get_ascend_config().gdn_internal_prefill_checkpoints:
        return
    # Do not advertise unsupported layers: the upstream all-layer capability
    # check keeps the scheduler's split fallback when any layer cannot export.
    config = layer.vllm_config
    if (
        get_mamba_cache_mode(config.cache_config) != "align"
        or config.parallel_config.prefill_context_parallel_size != 1
        or config.model_config.dtype != torch.bfloat16
        or config.parallel_config.use_ubatching
        or layer.head_k_dim != 128
        or layer.head_v_dim != 128
    ):
        return
    if not _supports_checkpoint_boundary_policy(config):
        logger.warning_once("GDN internal prefill checkpoints use existing prefill scheduling with KV transfer.")
        return
    from vllm.model_executor.layers.mamba.checkpoint import MambaPrefillCheckpointExporter

    layer._ascend_internal_checkpoint_enabled = True
    layer.register_buffer("_ascend_checkpoint_workspace", None, persistent=False)
    layer._checkpoint_alignment = GDN_CHECKPOINT_ALIGNMENT
    layer._max_num_batched_tokens = config.scheduler_config.max_num_batched_tokens
    layer._checkpoint_exporter = MambaPrefillCheckpointExporter(state_len=layer.conv_kernel_size - 1)


def ensure_gdn_checkpoint_workspace(layer, tensor):
    if getattr(layer, "_exports_checkpoints", False) and layer._ascend_checkpoint_workspace is None:
        # Allocate during the profiling forward, including when its metadata is
        # None, so KV-cache sizing accounts for the persistent FP32 snapshots.
        shape = (
            layer.vllm_config.scheduler_config.max_num_seqs,
            layer.num_v_heads // layer.tp_size,
            layer.head_v_dim,
            layer.head_k_dim,
        )
        # With ubatching excluded, layer export is ordered before the next
        # layer's recurrence on the worker stream. Share scratch, not KV state.
        context = getattr(layer.vllm_config.compilation_config, "static_forward_context", None) or {}
        for candidate in context.values():
            workspace = getattr(candidate, "_ascend_checkpoint_workspace", None)
            if (
                workspace is not None
                and getattr(candidate, "vllm_config", None) is layer.vllm_config
                and tuple(workspace.shape) == shape
                and workspace.dtype == torch.float32
                and workspace.device == tensor.device
            ):
                layer._ascend_checkpoint_workspace = workspace
                return
        layer._ascend_checkpoint_workspace = tensor.new_empty(shape, dtype=torch.float32)


def supports_fla_gdn_checkpoints() -> bool:
    """Return True when the active A2/A3 runtime can export checkpoints via FLA."""
    profile = get_current_hardware_profile()
    if profile.device_adaptor_family != DeviceAdaptorFamily.STANDARD or not profile.supports(
        HardwareCapability.FLA_GDN_PREFILL
    ):
        return False
    from vllm_ascend.attention.gdn import _get_fla_gdn_prefill_op

    return _get_fla_gdn_prefill_op() is not None


def has_aligned_fla_checkpoints(offsets: Sequence[int] | None, starts: Sequence[int]) -> bool:
    if offsets is None:
        return False
    return all(
        off == 0 or (off % GDN_CHECKPOINT_ALIGNMENT == 0 and off < int(starts[row + 1]) - int(starts[row]))
        for row, off in enumerate(offsets)
    )


def compute_fla_checkpoint_rows(offsets: Sequence[int], starts: Sequence[int]) -> list[int]:
    """Map each request's chunk-aligned checkpoint offset to its flat chunk row in `h`."""
    chunk_start = 0
    ckpt_rows: list[int] = []
    for row, offset in enumerate(offsets):
        seq_len = int(starts[row + 1]) - int(starts[row])
        ckpt_rows.append(chunk_start + int(offset) // GDN_CHECKPOINT_ALIGNMENT if offset > 0 else 0)
        chunk_start += (seq_len + GDN_CHECKPOINT_ALIGNMENT - 1) // GDN_CHECKPOINT_ALIGNMENT
    return ckpt_rows


def run_gdn_checkpoint_prefill(layer, metadata, raw_qkv, q, k, v, g, beta, initial_state):
    checkpoint = metadata.checkpoint
    cu_seqlens = metadata.prefill_query_start_loc
    states = None if checkpoint is None else layer._ascend_checkpoint_workspace[: initial_state.shape[0]]
    chunk = metadata.non_spec_prefill_metadata.chunk
    use_fla = (
        q.device.type == "npu"
        and q.dtype == torch.bfloat16
        and supports_fla_gdn_checkpoints()
        and (checkpoint is None or has_aligned_fla_checkpoints(checkpoint.offsets, chunk.cu_seqlens_host))
    )
    direct_ckpt = None
    direct_rows = None
    if use_fla:
        from vllm_ascend.attention.gdn import _get_fla_gdn_prefill_op

        need_ckpt = checkpoint is not None and checkpoint.offsets is not None and any(checkpoint.offsets)
        fla_res = DeviceOperator.fla_gdn_prefill(
            q=q,
            k=k,
            v=v,
            g=g,
            beta=beta,
            initial_state=initial_state,
            scale=k.shape[-1] ** -0.5,
            prebuilt_meta=chunk,
            fused_fwd=_get_fla_gdn_prefill_op(),
            return_intermediate_states=need_ckpt,
        )
        if need_ckpt:
            output, final_state, h_all = fla_res
            # ChunkFwdH emits [B=1, NT, Hv, Dk, Dv] for varlen prefill.
            direct_ckpt = h_all[0]
            direct_rows = getattr(metadata, "fla_checkpoint_rows", None)
            if direct_rows is None:
                direct_rows = torch.tensor(
                    compute_fla_checkpoint_rows(checkpoint.offsets, chunk.cu_seqlens_host),
                    dtype=torch.int32,
                    device=direct_ckpt.device,
                )
        else:
            output, final_state = fla_res
    else:
        output, final_state = chunk_gated_delta_rule_checkpoint(
            q,
            k,
            v,
            g,
            beta,
            initial_state.transpose(-1, -2),
            cu_seqlens,
            chunk,
            states,
            None if checkpoint is None else checkpoint.checkpoint_offsets,
            checkpoint_state_dtype=layer.kv_cache[1].dtype,
        )
        final_state = final_state.transpose(-1, -2).contiguous()
    if checkpoint is not None:
        # Ascend's conv state is [page, history, channel]; the shared exporter
        # accepts [page, channel, history]. Preserve its padded page strides.
        export_kwargs = {
            "raw_qkv": raw_qkv,
            "conv_state": layer.kv_cache[0].transpose(-1, -2),
            "recurrent_checkpoint": direct_ckpt if direct_ckpt is not None else states,
            "recurrent_state": layer.kv_cache[1],
            "cu_seqlens": cu_seqlens,
        }
        if direct_rows is not None:
            export_kwargs["recurrent_rows"] = direct_rows
        layer._checkpoint_exporter.export(checkpoint, **export_kwargs)
    return output, final_state
