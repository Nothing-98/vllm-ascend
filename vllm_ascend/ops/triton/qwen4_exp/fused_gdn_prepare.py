# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from dataclasses import dataclass

import torch
from vllm.model_executor.warmup.jit_warmup_triton_helper import TritonWarmupTensor
from vllm.triton_utils import tl, triton

from vllm_ascend.ops.triton.ascend_jit_warmup import AscendTritonJitKernel
from vllm_ascend.ops.triton.fla.fused_gdn_prepare import GdnPrepareWarmupDescriptor
from vllm_ascend.ops.triton.triton_utils import get_vectorcore_num, init_device_properties_triton


@triton.jit(do_not_specialize=["tokens", "total_tasks"])
def fused_gdn_projection_prepare_kernel(
    mixed_qkv,
    b,
    a,
    core_attn_out,
    mixed_qkvz,
    mixed_ba,
    tokens,
    total_tasks,
    QKVZ_ROW_STRIDE: tl.constexpr,
    BA_ROW_STRIDE: tl.constexpr,
    QKV_WIDTH: tl.constexpr,
    BA_WIDTH: tl.constexpr,
    CORE_WIDTH: tl.constexpr,
    FEATURE_BLOCKS: tl.constexpr,
    BLOCK_TOKENS: tl.constexpr,
    BLOCK_FEATURES: tl.constexpr,
):
    """Copy and initialize packed GDN projections with balanced per-core work."""
    program = tl.program_id(0)
    programs = tl.num_programs(0)
    tasks_per_program = total_tasks // programs
    remainder = total_tasks % programs
    first_task = program * tasks_per_program + tl.minimum(program, remainder)
    last_task = first_task + tasks_per_program + (program < remainder)
    token_offsets = tl.arange(0, BLOCK_TOKENS)
    columns = tl.arange(0, BLOCK_FEATURES)
    heads = tl.arange(0, triton.next_power_of_2(BA_WIDTH))

    for task in tl.range(first_task, last_task):
        token = (task // FEATURE_BLOCKS).to(tl.int64) * BLOCK_TOKENS + token_offsets
        block = task % FEATURE_BLOCKS
        offsets = block * BLOCK_FEATURES + columns
        valid = token[:, None] < tokens
        qkv_mask = valid & (offsets[None, :] < QKV_WIDTH)
        values = tl.load(mixed_qkvz + token[:, None] * QKVZ_ROW_STRIDE + offsets[None, :], mask=qkv_mask, other=0)
        tl.store(mixed_qkv + token[:, None] * QKV_WIDTH + offsets[None, :], values, mask=qkv_mask)
        tl.store(
            core_attn_out + token[:, None] * CORE_WIDTH + offsets[None, :],
            0.0,
            mask=valid & (offsets[None, :] < CORE_WIDTH),
        )

        if block == 0:
            ba_mask = valid & (heads[None, :] < BA_WIDTH)
            ba_offsets = token[:, None] * BA_ROW_STRIDE + heads[None, :]
            b_values = tl.load(mixed_ba + ba_offsets, mask=ba_mask, other=0)
            a_values = tl.load(mixed_ba + ba_offsets + BA_WIDTH, mask=ba_mask, other=0)
            dense_ba_offsets = token[:, None] * BA_WIDTH + heads[None, :]
            tl.store(b + dense_ba_offsets, b_values, mask=ba_mask)
            tl.store(a + dense_ba_offsets, a_values, mask=ba_mask)


class PackedGdnPrepareKernel(AscendTritonJitKernel["PackedGdnPrepareKernel.CompileKey"]):
    kernel = fused_gdn_projection_prepare_kernel

    @dataclass(frozen=True)
    class CompileKey:
        width: int
        heads: int
        dim: int
        dtype: torch.dtype
        ba_dtype: torch.dtype

    def get_warmup_keys(self, descriptor: GdnPrepareWarmupDescriptor) -> list["PackedGdnPrepareKernel.CompileKey"]:
        if min(descriptor.width, descriptor.heads, descriptor.dim, descriptor.max_tokens) <= 0:
            return []
        return [
            self.CompileKey(descriptor.width, descriptor.heads, descriptor.dim, descriptor.dtype, descriptor.ba_dtype)
        ]

    def warmup_inputs(self, key: "PackedGdnPrepareKernel.CompileKey") -> dict[str, TritonWarmupTensor]:
        # Token and task counts are runtime values. One token is enough to compile the layout.
        tokens = 1
        return dict(
            qkv=TritonWarmupTensor(key.dtype, shape=(tokens, key.width)),
            b=TritonWarmupTensor(key.ba_dtype, shape=(tokens, key.heads)),
            a=TritonWarmupTensor(key.ba_dtype, shape=(tokens, key.heads)),
            core=TritonWarmupTensor(key.dtype, shape=(tokens, key.heads, key.dim)),
            packed=TritonWarmupTensor(key.dtype, shape=(tokens, key.width + key.heads * key.dim)),
            ba=TritonWarmupTensor(key.ba_dtype, shape=(tokens, 2 * key.heads)),
        )

    def __call__(self, qkv, b, a, core, packed, ba) -> None:
        tokens, width = qkv.shape
        _, heads, dim = core.shape
        core_width = heads * dim
        block_tokens, block_features = 8, 1024
        feature_blocks = triton.cdiv(max(width, core_width), block_features)
        total_tasks = triton.cdiv(tokens, block_tokens) * feature_blocks
        init_device_properties_triton()
        grid = (min(get_vectorcore_num(), total_tasks),)
        args = (
            tokens,
            total_tasks,
            packed.stride(0),
            ba.stride(0),
            width,
            heads,
            core_width,
            feature_blocks,
            block_tokens,
            block_features,
        )
        if self._warming:
            self.kernel.warmup(qkv, b, a, core, packed, ba, *args, grid=grid)
        else:
            self.kernel[grid](qkv, b, a, core, packed, ba, *args)


_PACKED_GDN_PREPARE_KERNEL = PackedGdnPrepareKernel()


def register_packed_gdn_prepare_warmup(descriptor: GdnPrepareWarmupDescriptor) -> None:
    _PACKED_GDN_PREPARE_KERNEL.register_warmup(descriptor)
    _PACKED_GDN_PREPARE_GATING_KERNEL.register_warmup(descriptor)


def fused_gdn_prepare(
    mixed_qkvz: torch.Tensor,
    mixed_ba: torch.Tensor,
    qkv_width: int,
    num_v_heads: int,
    head_v_dim: int,
    core_attn_out: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Split packed QKVZ/BA projections and zero the padded GDN output.

    QKV, B, and A are materialized because their consumers require dense rows.
    Z remains a view over the packed projection. The output buffer is fully
    initialized so graph-padding rows remain deterministic when the GDN core
    only writes ``num_actual_tokens`` rows.
    """
    if mixed_qkvz.ndim != 2 or mixed_ba.ndim != 2:
        raise ValueError("GDN projections must be rank-2 tensors")
    if mixed_qkvz.shape[0] != mixed_ba.shape[0]:
        raise ValueError("QKVZ and BA projections must have the same token count")
    if mixed_qkvz.device != mixed_ba.device:
        raise ValueError("QKVZ and BA projections must be on the same device")
    if mixed_qkvz.stride(-1) != 1 or mixed_ba.stride(-1) != 1:
        raise ValueError("QKVZ and BA projection feature dimensions must be contiguous")
    if mixed_ba.shape[1] != 2 * num_v_heads:
        raise ValueError("BA projection width must be twice the local V-head count")
    if mixed_qkvz.shape[1] != qkv_width + num_v_heads * head_v_dim:
        raise ValueError("QKVZ projection width is inconsistent with the GDN dimensions")

    num_tokens = mixed_qkvz.shape[0]
    mixed_qkv = torch.empty(
        (num_tokens, qkv_width),
        dtype=mixed_qkvz.dtype,
        device=mixed_qkvz.device,
    )
    b = torch.empty(
        (num_tokens, num_v_heads),
        dtype=mixed_ba.dtype,
        device=mixed_ba.device,
    )
    a = torch.empty_like(b)
    expected_core_shape = (num_tokens, num_v_heads, head_v_dim)
    if core_attn_out is None:
        core_attn_out = torch.empty(
            expected_core_shape,
            dtype=mixed_qkvz.dtype,
            device=mixed_qkvz.device,
        )
    elif (
        core_attn_out.shape != expected_core_shape
        or core_attn_out.dtype != mixed_qkvz.dtype
        or core_attn_out.device != mixed_qkvz.device
        or not core_attn_out.is_contiguous()
    ):
        raise ValueError("core_attn_out must be contiguous and match the expected shape, dtype, and device")

    if num_tokens > 0:
        _PACKED_GDN_PREPARE_KERNEL(mixed_qkv, b, a, core_attn_out, mixed_qkvz, mixed_ba)

    z = mixed_qkvz[:, qkv_width:].reshape(num_tokens, num_v_heads, head_v_dim)
    return mixed_qkv, z, b, a, core_attn_out


@triton.jit(do_not_specialize=["tokens", "total_tasks"])
def _fused_gdn_prepare_gating_kernel(
    qkv_ptr,
    g_ptr,
    beta_ptr,
    packed_ptr,
    ba_ptr,
    a_log_ptr,
    dt_bias_ptr,
    tokens,
    total_tasks,
    PACKED_S0: tl.constexpr,
    BA_S0: tl.constexpr,
    WIDTH: tl.constexpr,
    HEADS: tl.constexpr,
    BLOCK_H: tl.constexpr,
    FEATURE_BLOCKS: tl.constexpr,
    BLOCK_TOKENS: tl.constexpr,
    BLOCK_FEATURES: tl.constexpr,
):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    h_offs = tl.arange(0, BLOCK_H)
    h_mask = h_offs < HEADS
    a_log_val = tl.load(a_log_ptr + h_offs, mask=h_mask, other=0.0).to(tl.float32)
    neg_exp_a_log = -tl.exp(a_log_val)
    dt_bias_val = tl.load(dt_bias_ptr + h_offs, mask=h_mask, other=0.0).to(tl.float32)

    for task_id in range(pid, total_tasks, num_progs):
        tb = task_id // FEATURE_BLOCKS
        fb = task_id % FEATURE_BLOCKS
        t_offs = tb.to(tl.int64) * BLOCK_TOKENS + tl.arange(0, BLOCK_TOKENS)
        t_mask = t_offs < tokens
        f_offs = fb * BLOCK_FEATURES + tl.arange(0, BLOCK_FEATURES)
        f_mask = f_offs < WIDTH
        mask = t_mask[:, None] & f_mask[None, :]
        vals = tl.load(packed_ptr + t_offs[:, None] * PACKED_S0 + f_offs[None, :], mask=mask)
        tl.store(qkv_ptr + t_offs[:, None] * WIDTH + f_offs[None, :], vals, mask=mask)
        if fb == 0:
            ba_mask = t_mask[:, None] & h_mask[None, :]
            ba_base = ba_ptr + t_offs[:, None] * BA_S0
            b_val = tl.load(ba_base + h_offs[None, :], mask=ba_mask, other=0.0).to(tl.float32)
            a_val = tl.load(ba_base + HEADS + h_offs[None, :], mask=ba_mask, other=0.0).to(tl.float32)
            x = a_val + dt_bias_val[None, :]
            sp = tl.where(x <= 20.0, tl.log(1.0 + tl.exp(x)), x)
            g_val = neg_exp_a_log[None, :] * sp
            beta_val = tl.sigmoid(b_val)
            out_off = t_offs[:, None] * HEADS + h_offs[None, :]
            tl.store(g_ptr + out_off, g_val, mask=ba_mask)
            tl.store(beta_ptr + out_off, beta_val.to(beta_ptr.dtype.element_ty), mask=ba_mask)


class PackedGdnPrepareGatingKernel(AscendTritonJitKernel["PackedGdnPrepareGatingKernel.CompileKey"]):
    kernel = _fused_gdn_prepare_gating_kernel

    @dataclass(frozen=True)
    class CompileKey:
        width: int
        heads: int
        dim: int
        dtype: torch.dtype
        ba_dtype: torch.dtype

    def get_warmup_keys(
        self, descriptor: GdnPrepareWarmupDescriptor
    ) -> list["PackedGdnPrepareGatingKernel.CompileKey"]:
        if min(descriptor.width, descriptor.heads, descriptor.dim, descriptor.max_tokens) <= 0:
            return []
        return [
            self.CompileKey(descriptor.width, descriptor.heads, descriptor.dim, descriptor.dtype, descriptor.ba_dtype)
        ]

    def warmup_inputs(self, key: "PackedGdnPrepareGatingKernel.CompileKey") -> dict[str, TritonWarmupTensor]:
        tokens = 1
        return dict(
            qkv=TritonWarmupTensor(key.dtype, shape=(tokens, key.width)),
            g=TritonWarmupTensor(torch.float32, shape=(1, tokens, key.heads)),
            beta=TritonWarmupTensor(key.ba_dtype, shape=(1, tokens, key.heads)),
            packed=TritonWarmupTensor(key.dtype, shape=(tokens, key.width + key.heads * key.dim)),
            ba=TritonWarmupTensor(key.ba_dtype, shape=(tokens, 2 * key.heads)),
            a_log=TritonWarmupTensor(torch.float32, shape=(key.heads,)),
            dt_bias=TritonWarmupTensor(torch.float32, shape=(key.heads,)),
        )

    def __call__(self, qkv, g, beta, packed, ba, a_log, dt_bias) -> None:
        tokens, width = qkv.shape
        heads = g.shape[-1]
        block_tokens, block_features = 16, 1024
        block_h = triton.next_power_of_2(heads)
        feature_blocks = triton.cdiv(width, block_features)
        total_tasks = triton.cdiv(tokens, block_tokens) * feature_blocks
        init_device_properties_triton()
        grid = (min(get_vectorcore_num(), total_tasks),)
        args = (
            tokens,
            total_tasks,
            packed.stride(0),
            ba.stride(0),
            width,
            heads,
            block_h,
            feature_blocks,
            block_tokens,
            block_features,
        )
        if self._warming:
            self.kernel.warmup(qkv, g, beta, packed, ba, a_log, dt_bias, *args, grid=grid)
        else:
            self.kernel[grid](qkv, g, beta, packed, ba, a_log, dt_bias, *args)


_PACKED_GDN_PREPARE_GATING_KERNEL = PackedGdnPrepareGatingKernel()


def fused_gdn_prepare_and_gating(
    mixed_qkvz: torch.Tensor,
    mixed_ba: torch.Tensor,
    a_log: torch.Tensor,
    dt_bias: torch.Tensor,
    qkv_width: int,
    num_v_heads: int,
    head_v_dim: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Single-kernel fused QKV unpack + GDN gating (skips redundant core_attn_out zero-fill for pure prefill)."""
    if mixed_qkvz.ndim != 2 or mixed_ba.ndim != 2:
        raise ValueError("GDN projections must be rank-2 tensors")
    if mixed_qkvz.shape[0] != mixed_ba.shape[0]:
        raise ValueError("QKVZ and BA projections must have the same token count")
    if mixed_qkvz.device != mixed_ba.device:
        raise ValueError("QKVZ and BA projections must be on the same device")
    if mixed_qkvz.stride(-1) != 1 or mixed_ba.stride(-1) != 1:
        raise ValueError("QKVZ and BA projection feature dimensions must be contiguous")
    if mixed_ba.shape[1] != 2 * num_v_heads:
        raise ValueError("BA projection width must be twice the local V-head count")
    if mixed_qkvz.shape[1] != qkv_width + num_v_heads * head_v_dim:
        raise ValueError("QKVZ projection width is inconsistent with the GDN dimensions")
    if a_log.numel() != num_v_heads or dt_bias.numel() != num_v_heads:
        raise ValueError("A_log and dt_bias must match the local V-head count")
    if a_log.stride(-1) != 1 or dt_bias.stride(-1) != 1:
        raise ValueError("A_log and dt_bias must be contiguous")

    num_tokens = mixed_qkvz.shape[0]
    mixed_qkv = torch.empty((num_tokens, qkv_width), dtype=mixed_qkvz.dtype, device=mixed_qkvz.device)
    g = torch.empty((1, num_tokens, num_v_heads), dtype=torch.float32, device=mixed_qkvz.device)
    beta = torch.empty((1, num_tokens, num_v_heads), dtype=mixed_ba.dtype, device=mixed_qkvz.device)
    if num_tokens > 0:
        _PACKED_GDN_PREPARE_GATING_KERNEL(mixed_qkv, g, beta, mixed_qkvz, mixed_ba, a_log, dt_bias)
    z = mixed_qkvz[:, qkv_width:].reshape(num_tokens, num_v_heads, head_v_dim)
    return mixed_qkv, z, g, beta
