# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
"""Vectorized Ascend Triton kernels for Mamba/GDN/PLE prefill checkpoint export."""

from __future__ import annotations

import torch
from vllm.triton_utils import tl, triton

_SUPPORTED_FAST_CONV_WIDTHS = (1024, 2048, 4096, 8192)
_FAST_BLOCK_W_CAP = 2048
_FAST_BLOCK_REC = 8192


@triton.jit(
    do_not_specialize_on_alignment=["recurrent_rows_ptr"],
)
def _fast_store_cache_checkpoints_kernel(
    x_ptr,
    conv_state_ptr,
    recurrent_checkpoint_ptr,
    recurrent_state_ptr,
    query_start_loc_ptr,
    checkpoint_offsets_ptr,
    checkpoint_state_indices_ptr,
    recurrent_rows_ptr,
    x_stride_0,
    conv_state_stride_0,
    conv_state_stride_2,
    checkpoint_stride_0,
    recurrent_state_stride_0,
    checkpoint_offset_stride,
    STATE_LEN: tl.constexpr,
    WIDTH: tl.constexpr,
    RECURRENT_ROW_SIZE: tl.constexpr,
    NULL_STATE_IDX: tl.constexpr,
    HAS_RECURRENT_ROWS: tl.constexpr,
    BLOCK_REC: tl.constexpr,
    BLOCK_W: tl.constexpr,
):
    seq_idx = tl.program_id(0)
    pid = tl.program_id(1)
    state_idx = tl.load(checkpoint_state_indices_ptr + seq_idx).to(tl.int64)
    checkpoint_offset = tl.load(checkpoint_offsets_ptr + seq_idx * checkpoint_offset_stride)
    if (state_idx == NULL_STATE_IDX) | (checkpoint_offset <= 0):
        return
    if pid == 0:
        if checkpoint_offset >= STATE_LEN:
            checkpoint_end = tl.load(query_start_loc_ptr + seq_idx) + checkpoint_offset
            for w_base in tl.static_range(0, WIDTH, BLOCK_W):
                w_offs = w_base + tl.arange(0, BLOCK_W)
                w_mask = w_offs < WIDTH
                for h_i in range(STATE_LEN):
                    tok = (checkpoint_end - STATE_LEN + h_i).to(tl.int64)
                    vals = tl.load(x_ptr + tok * x_stride_0 + w_offs, mask=w_mask)
                    tl.store(
                        conv_state_ptr + state_idx * conv_state_stride_0 + h_i * conv_state_stride_2 + w_offs,
                        vals,
                        mask=w_mask,
                    )
    else:
        rec_pid = pid - 1
        if HAS_RECURRENT_ROWS:
            recurrent_row = tl.load(recurrent_rows_ptr + seq_idx).to(tl.int64)
        else:
            recurrent_row = seq_idx.to(tl.int64)
        offs = rec_pid * BLOCK_REC + tl.arange(0, BLOCK_REC)
        mask = offs < RECURRENT_ROW_SIZE
        vals = tl.load(
            recurrent_checkpoint_ptr + recurrent_row * checkpoint_stride_0 + offs,
            mask=mask,
        )
        tl.store(
            recurrent_state_ptr + state_idx * recurrent_state_stride_0 + offs,
            vals.to(recurrent_state_ptr.dtype.element_ty),
            mask=mask,
        )


@triton.jit
def _fast_store_conv_only_checkpoint_kernel(
    x_ptr,
    conv_state_ptr,
    query_start_loc_ptr,
    checkpoint_offsets_ptr,
    checkpoint_state_indices_ptr,
    x_stride_0,
    conv_state_stride_0,
    conv_state_stride_2,
    checkpoint_offset_stride,
    STATE_LEN: tl.constexpr,
    WIDTH: tl.constexpr,
    NULL_STATE_IDX: tl.constexpr,
    BLOCK_W: tl.constexpr,
):
    seq_idx = tl.program_id(0)
    w_pid = tl.program_id(1)
    state_idx = tl.load(checkpoint_state_indices_ptr + seq_idx).to(tl.int64)
    checkpoint_offset = tl.load(checkpoint_offsets_ptr + seq_idx * checkpoint_offset_stride)
    if (state_idx == NULL_STATE_IDX) | (checkpoint_offset < STATE_LEN):
        return
    checkpoint_end = tl.load(query_start_loc_ptr + seq_idx) + checkpoint_offset
    w_offs = w_pid * BLOCK_W + tl.arange(0, BLOCK_W)
    mask = w_offs < WIDTH
    for h_i in range(STATE_LEN):
        tok = (checkpoint_end - STATE_LEN + h_i).to(tl.int64)
        vals = tl.load(x_ptr + tok * x_stride_0 + w_offs, mask=mask)
        tl.store(
            conv_state_ptr + state_idx * conv_state_stride_0 + h_i * conv_state_stride_2 + w_offs,
            vals,
            mask=mask,
        )


def try_fast_export_mamba_checkpoint(
    state_len: int,
    checkpoint,
    *,
    raw_qkv: torch.Tensor,
    conv_state: torch.Tensor,
    cu_seqlens: torch.Tensor,
    recurrent_checkpoint: torch.Tensor | None = None,
    recurrent_state: torch.Tensor | None = None,
    recurrent_rows: torch.Tensor | None = None,
    token_indices: torch.Tensor | None = None,
    null_block_id: int = -1,
) -> bool:
    """Export Mamba/GDN/PLE checkpoints with vectorized NPU Triton kernels when eligible."""
    width = raw_qkv.shape[-1]
    if (
        raw_qkv.device.type != "npu"
        or token_indices is not None
        or raw_qkv.stride(1) != 1
        or conv_state.stride(1) != 1
        or width not in _SUPPORTED_FAST_CONV_WIDTHS
    ):
        return False

    assert checkpoint.offsets is None or all(offset == 0 or offset >= state_len for offset in checkpoint.offsets)
    assert recurrent_rows is None or recurrent_rows.numel() == checkpoint.checkpoint_offsets.numel()

    block_w = min(width, _FAST_BLOCK_W_CAP)
    if recurrent_checkpoint is None:
        _fast_store_conv_only_checkpoint_kernel[
            (
                checkpoint.checkpoint_offsets.numel(),
                triton.cdiv(width, block_w),
            )
        ](
            raw_qkv,
            conv_state,
            cu_seqlens,
            checkpoint.checkpoint_offsets,
            checkpoint.state_indices,
            raw_qkv.stride(0),
            conv_state.stride(0),
            conv_state.stride(2),
            checkpoint.checkpoint_offsets.stride(0),
            state_len,
            width,
            null_block_id,
            block_w,
        )
        return True

    assert recurrent_state is not None
    recurrent_row_size = recurrent_checkpoint[0].numel()
    _fast_store_cache_checkpoints_kernel[
        (
            checkpoint.checkpoint_offsets.numel(),
            1 + triton.cdiv(recurrent_row_size, _FAST_BLOCK_REC),
        )
    ](
        raw_qkv,
        conv_state,
        recurrent_checkpoint,
        recurrent_state,
        cu_seqlens,
        checkpoint.checkpoint_offsets,
        checkpoint.state_indices,
        recurrent_rows if recurrent_rows is not None else checkpoint.state_indices,
        raw_qkv.stride(0),
        conv_state.stride(0),
        conv_state.stride(2),
        recurrent_checkpoint.stride(0),
        recurrent_state.stride(0),
        checkpoint.checkpoint_offsets.stride(0),
        state_len,
        width,
        recurrent_row_size,
        null_block_id,
        recurrent_rows is not None,
        _FAST_BLOCK_REC,
        block_w,
    )
    return True
