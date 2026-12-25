# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
"""GDN checkpoint export from FP32 chunk-start recurrent states."""

from functools import lru_cache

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


@lru_cache(maxsize=32)
def _segment_metadata(lengths: tuple[int, ...]):
    # All GDN layers in a batch share the same host descriptors.
    from vllm_ascend.attention.gdn_attn_builder import _build_non_spec_chunked_prefill_metadata

    starts = torch.tensor((0, *lengths), dtype=torch.int32, device="cpu").cumsum(0, dtype=torch.int32)
    return _build_non_spec_chunked_prefill_metadata(None, starts, starts.device, build_device_metadata=False)


def _run_fla_prefill(inputs, initial_state, chunk, checkpoint, states, cache_dtype, fused_fwd):
    scale = inputs[1].shape[-1] ** -0.5

    def run(tensors, state, meta, *, return_intermediate: bool = False):
        return DeviceOperator.fla_gdn_prefill(
            q=tensors[0],
            k=tensors[1],
            v=tensors[2],
            g=tensors[3],
            beta=tensors[4],
            initial_state=state,
            scale=scale,
            prebuilt_meta=meta,
            fused_fwd=fused_fwd,
            return_intermediate_states=return_intermediate,
        )

    if checkpoint is None or not any(checkpoint.offsets):
        return run(inputs, initial_state, chunk, return_intermediate=False)

    offsets = checkpoint.offsets
    starts = chunk.cu_seqlens_host
    # Fast single-pass path: keep contiguous BNSD inputs untouched and extract
    # chunk-start recurrent states directly from ChunkFwdH intermediate buffer `h`.
    can_single_pass = all(
        off == 0 or (off % GDN_CHECKPOINT_ALIGNMENT == 0 and off < int(starts[row + 1]) - int(starts[row]))
        for row, off in enumerate(offsets)
    )
    if can_single_pass:
        output, final, h_all = run(inputs, initial_state, chunk, return_intermediate=True)
        h_flat = h_all.squeeze(0) if h_all.ndim == 5 else h_all
        chunk_start = 0
        ckpt_rows = []
        for row, offset in enumerate(offsets):
            seq_len = int(starts[row + 1]) - int(starts[row])
            if offset > 0:
                ckpt_rows.append(chunk_start + (int(offset) // GDN_CHECKPOINT_ALIGNMENT))
            else:
                ckpt_rows.append(0)
            chunk_start += (seq_len + GDN_CHECKPOINT_ALIGNMENT - 1) // GDN_CHECKPOINT_ALIGNMENT
        # Pass h_flat + ckpt_rows directly so the exporter reads h without an extra copy.
        rows_t = torch.tensor(ckpt_rows, dtype=torch.int32, device=h_flat.device)
        return output, final, h_flat, rows_t

    # Fallback: split only rows with a non-aligned checkpoint.
    prefixes, suffixes, rows = [], [], []
    for row, offset in enumerate(offsets):
        start, end = starts[row], starts[row + 1]
        prefixes.append((start, start + offset if offset else end))
        if offset:
            rows.append(row)
            suffixes.append((start + offset, end))

    def segments(spans):
        if len(spans) == 1:
            start, end = spans[0]
            return tuple(t[:, start:end] for t in inputs)
        return tuple(torch.cat([t[:, start:end] for start, end in spans], dim=1) for t in inputs)

    lengths = tuple(end - start for start, end in prefixes)
    output, final = run(segments(prefixes), initial_state, _segment_metadata(lengths))
    if final.dtype != cache_dtype:
        valid = checkpoint.checkpoint_offsets.to(device=final.device).view(-1, 1, 1, 1) > 0
        states.copy_(torch.where(valid, final.to(cache_dtype).to(final.dtype), final))
    else:
        states.copy_(final)
    suffix_lengths = tuple(end - start for start, end in suffixes)
    suffix_state = states if len(rows) == len(offsets) else states[rows]
    tail, tail_final = run(segments(suffixes), suffix_state.to(initial_state.dtype), _segment_metadata(suffix_lengths))
    if len(offsets) == 1:
        return torch.cat((output, tail), dim=1), tail_final

    parts = []
    tails = iter(tail.split(suffix_lengths, dim=1))
    for prefix, offset in zip(output.split(lengths, dim=1), offsets):
        parts.append(prefix)
        if offset:
            parts.append(next(tails))
    final[rows] = tail_final
    return torch.cat(parts, dim=1), final


def run_gdn_checkpoint_prefill(layer, metadata, raw_qkv, q, k, v, g, beta, initial_state):
    checkpoint = metadata.checkpoint
    cu_seqlens = metadata.prefill_query_start_loc
    states = None if checkpoint is None else layer._ascend_checkpoint_workspace[: initial_state.shape[0]]
    chunk = metadata.non_spec_prefill_metadata.chunk
    profile = get_current_hardware_profile()
    fused_fwd = None
    if (
        q.device.type == "npu"
        and q.dtype == torch.bfloat16
        and profile.device_adaptor_family == DeviceAdaptorFamily.STANDARD
        and profile.supports(HardwareCapability.FLA_GDN_PREFILL)
        and (checkpoint is None or getattr(checkpoint, "offsets", None) is not None)
    ):
        from vllm_ascend.attention.gdn import _get_fla_gdn_prefill_op

        fused_fwd = _get_fla_gdn_prefill_op()

    direct_ckpt = None
    direct_rows = None
    if fused_fwd is not None:
        fla_res = _run_fla_prefill(
            (q, k, v, g, beta), initial_state, chunk, checkpoint, states, layer.kv_cache[1].dtype, fused_fwd
        )
        if len(fla_res) == 4:
            output, final_state, direct_ckpt, direct_rows = fla_res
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
